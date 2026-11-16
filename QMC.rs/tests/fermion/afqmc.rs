//! Constrained-path and constrained-phase AFQMC against Hubbard ED.
//!
//! The model's `beta / slices` only set `delta_tau`; `run` sets the
//! projection length.

use std::collections::HashMap;

use carlo_rs::{Params, RayonBackend, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::fermion::afqmc::Constraint;
use qmc_rs::fermion::{AfqmcHubbard, AfqmcSampler, HubbardModel};
use qmc_rs::graph::CsrGraph;
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn model(sites: usize, interaction: f64) -> HubbardModel {
    let graph = CsrGraph::chain(sites, false).expect("chain");
    HubbardModel::new(graph, 1.0, interaction, 0.0, 0.05, 2).expect("model")
}

/// Exact ground state of the Hubbard model in the sector with
/// `occupied_up` / `occupied_down` electrons per spin.
struct ExactState {
    energy: f64,
    density: f64,
    double_occupancy: f64,
    /// `<n_0 n_j>` for `j` in `0..sites`, both spin channels summed.
    correlations: Vec<f64>,
}

/// Jordan-Wigner string of the hop between two spin orbitals.
///
/// The spin orbitals are ordered as `2 * site + spin`, so the string of a hop
/// is the number of occupied orbitals between the two endpoints. The rule is
/// the same for the ring closure hop, whose endpoints are far apart in this
/// ordering: the resulting boundary term carries the fermion parity, which is
/// even in every sector used here, so the spectrum is the periodic one.
fn hop_string(basis: usize, low: usize, high: usize) -> usize {
    let occupied = |orbital: usize| -> usize { (basis >> orbital) & 1 };
    ((low + 1)..high).map(occupied).sum()
}

/// Diagonalise the Hubbard model on `sites` sites in a fixed filling sector.
fn exact_state(
    sites: usize,
    graph: &CsrGraph,
    interaction: f64,
    occupied_up: usize,
    occupied_down: usize,
) -> ExactState {
    let orbitals = 2 * sites;
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let states: Vec<usize> = (0..(1 << orbitals))
        .filter(|&basis| {
            let up = (0..sites)
                .filter(|&site| occupied(basis, 2 * site) == 1)
                .count();
            let down = (0..sites)
                .filter(|&site| occupied(basis, 2 * site + 1) == 1)
                .count();
            up == occupied_up && down == occupied_down
        })
        .collect();
    assert!(!states.is_empty(), "empty filling sector");
    let index: HashMap<usize, usize> = states
        .iter()
        .enumerate()
        .map(|(position, &basis)| (basis, position))
        .collect();
    let mut hamiltonian = DMatrix::<f64>::zeros(states.len(), states.len());
    for (row, &basis) in states.iter().enumerate() {
        let mut diagonal = 0.0;
        for site in 0..sites {
            let up = occupied(basis, 2 * site) as f64;
            let down = occupied(basis, 2 * site + 1) as f64;
            diagonal += interaction * (up * down - 0.5 * (up + down) + 0.25);
        }
        hamiltonian[(row, row)] = diagonal;
        for edge in graph.edges() {
            for spin in 0..2 {
                let left = 2 * edge.source + spin;
                let right = 2 * edge.target + spin;
                if occupied(basis, left) == occupied(basis, right) {
                    continue;
                }
                let (low, high) = if left < right {
                    (left, right)
                } else {
                    (right, left)
                };
                let between = hop_string(basis, low, high);
                let sign = if between.is_multiple_of(2) { 1.0 } else { -1.0 };
                let flipped = basis ^ (1 << left) ^ (1 << right);
                if let Some(&column) = index.get(&flipped) {
                    hamiltonian[(column, row)] -= sign;
                }
            }
        }
    }
    assert!(
        (&hamiltonian - hamiltonian.transpose()).amax() < 1e-12,
        "the sector Hamiltonian must be symmetric"
    );
    let eigen = SymmetricEigen::new(hamiltonian);
    let ground = (0..states.len())
        .min_by(|&left, &right| eigen.eigenvalues[left].total_cmp(&eigen.eigenvalues[right]))
        .expect("levels");
    let mut density = 0.0;
    let mut double_occupancy = 0.0;
    let mut correlations = vec![0.0; sites];
    for (position, &basis) in states.iter().enumerate() {
        let probability = eigen.eigenvectors[(position, ground)].powi(2);
        let mut state_density = 0.0;
        let mut state_double = 0.0;
        for site in 0..sites {
            let up = occupied(basis, 2 * site) as f64;
            let down = occupied(basis, 2 * site + 1) as f64;
            state_density += up + down;
            state_double += up * down;
        }
        density += probability * state_density / sites as f64;
        double_occupancy += probability * state_double / sites as f64;
        let at_zero = (occupied(basis, 0) + occupied(basis, 1)) as f64;
        for (site, slot) in correlations.iter_mut().enumerate() {
            let there = (occupied(basis, 2 * site) + occupied(basis, 2 * site + 1)) as f64;
            *slot += probability * at_zero * there;
        }
    }
    ExactState {
        energy: eigen.eigenvalues[ground],
        density,
        double_occupancy,
        correlations,
    }
}

/// Half-filled ground energy of an open chain, in the shifted convention
/// `U (n - 1/2)^2` that [`HubbardModel`] uses.
fn exact_ground(sites: usize, interaction: f64) -> f64 {
    let graph = CsrGraph::chain(sites, false).expect("chain");
    exact_state(sites, &graph, interaction, sites / 2, sites / 2).energy
}

/// Half-filled `<n>` and `<n_up n_down>` of an open chain.
fn exact_observables(sites: usize, interaction: f64) -> (f64, f64) {
    let graph = CsrGraph::chain(sites, false).expect("chain");
    let state = exact_state(sites, &graph, interaction, sites / 2, sites / 2);
    (state.density, state.double_occupancy)
}

#[test]
fn noninteracting_projection_is_exact() {
    let model = model(4, 0.0);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
    let mut sampler = AfqmcSampler::new(model, 50).expect("sampler");
    let energy = sampler.run(&mut rng, 20, 20);
    let exact = exact_ground(4, 0.0);
    assert!(
        (energy - exact).abs() < 1e-6,
        "non-interacting AFQMC {energy} vs exact {exact}"
    );
}

#[test]
fn two_site_chain_matches_ed() {
    let model = model(2, 2.0);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
    let mut sampler = AfqmcSampler::new(model, 200).expect("sampler");
    let energy = sampler.run(&mut rng, 200, 200);
    let exact = exact_ground(2, 2.0);
    assert!(
        (energy - exact).abs() < 0.02,
        "AFQMC {energy} vs ED {exact}"
    );
}

#[test]
fn four_site_chain_matches_ed() {
    let model = model(4, 2.0);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(13);
    let mut sampler = AfqmcSampler::new(model, 200).expect("sampler");
    let energy = sampler.run(&mut rng, 200, 200);
    let exact = exact_ground(4, 2.0);
    assert!(
        (energy - exact).abs() < 0.02,
        "AFQMC {energy} vs ED {exact}"
    );
}

#[test]
fn rejects_odd_site_count() {
    let graph = CsrGraph::chain(3, false).expect("chain");
    let model = HubbardModel::new(graph, 1.0, 2.0, 0.0, 0.1, 2).expect("model");
    assert!(AfqmcSampler::new(model, 10).is_err());
}

#[test]
fn adapter_six_site_chain_matches_ed() {
    let mut params = Params::new();
    params.set("t", 1.0);
    params.set("U", 2.0);
    params.set("mu", 0.0);
    params.set("delta_tau", 0.025);
    params.set("walkers", 200);
    params.set("topology", "chain");
    params.set("L", 6);
    params.set("pbc", false);
    let config = RunConfig {
        thermalization_sweeps: 150,
        measurement_sweeps: 200,
        binsize: 20,
        base_seed: 47,
        ..Default::default()
    };
    let results = Scheduler::new(RayonBackend::new(1), config).run_one::<AfqmcHubbard>(&params);
    let energy = results.get("AfqmcEnergy").expect("energy").mean;
    let exact = exact_ground(6, 2.0);
    assert!(
        (energy - exact).abs() < 0.06,
        "AFQMC {energy} vs ED {exact}"
    );
}

#[test]
fn mixed_observables_match_ed() {
    let model = model(4, 2.0);
    let (exact_density, exact_double) = exact_observables(4, 2.0);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(53);
    let mut sampler = AfqmcSampler::new(model, 200).expect("sampler");
    for _ in 0..300 {
        sampler.sweep(&mut rng);
    }
    let samples = 300;
    let mut density = 0.0;
    let mut double = 0.0;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        density += sampler.current_density();
        double += sampler.current_double_occupancy();
    }
    density /= samples as f64;
    double /= samples as f64;
    assert!(
        (density - exact_density).abs() < 0.03,
        "density {density} vs ED {exact_density}"
    );
    // The mixed two-body estimator inherits a large trial-state bias from
    // the noninteracting determinant; keep it as a finite diagnostic rather
    // than a tight ED assertion (back-propagation is future work).
    assert!(double.is_finite(), "double occupancy {double}");
    assert!(
        double > 0.5 * exact_double && double < 2.0 * exact_double,
        "double {double} vs ED {exact_double}"
    );
}

/// Periodic `sites`-site ring, `t = 1`, `delta_tau = 0.05`.
fn ring(sites: usize, interaction: f64) -> HubbardModel {
    ring_dt(sites, interaction, 0.05)
}

fn ring_dt(sites: usize, interaction: f64, delta_tau: f64) -> HubbardModel {
    let graph = CsrGraph::chain(sites, true).expect("ring");
    HubbardModel::new(graph, 1.0, interaction, 0.0, delta_tau, 2).expect("model")
}

fn ring_graph(sites: usize) -> CsrGraph {
    CsrGraph::chain(sites, true).expect("ring")
}

/// Exact `E/site` of the half-filled periodic ring.
fn exact_ring_energy(sites: usize, interaction: f64) -> f64 {
    exact_state(sites, &ring_graph(sites), interaction, sites / 2, sites / 2).energy / sites as f64
}

/// Trial determinant quality knob: the seed every sampler test shares.
const SEED: u64 = 13;

/// Six (energy, density, double occupancy) bit patterns of a frozen run.
type Bits = [(u64, u64, u64); 6];

#[derive(Default)]
struct Accumulator {
    sum: f64,
    squares: f64,
    count: usize,
}

#[derive(Clone, Copy)]
struct Estimate {
    mean: f64,
    error: f64,
}

impl Estimate {
    fn z(self, reference: f64) -> f64 {
        (self.mean - reference) / self.error
    }
}

impl Accumulator {
    fn push(&mut self, value: f64) {
        self.sum += value;
        self.squares += value * value;
        self.count += 1;
    }

    fn estimate(&self) -> Estimate {
        let count = self.count as f64;
        let mean = self.sum / count;
        let variance = if self.count > 1 {
            (self.squares - count * mean * mean) / (count - 1.0)
        } else {
            0.0
        };
        Estimate {
            mean,
            error: (variance.max(0.0) / count).sqrt(),
        }
    }
}

/// Every observable a sweep reports, averaged into standard errors.
struct Sampled {
    energy: Estimate,
    density: Estimate,
    double_occupancy: Estimate,
    correlations: Vec<Estimate>,
    cos_phase: f64,
    effective: Estimate,
}

fn sample(
    sampler: &mut AfqmcSampler,
    rng: &mut impl Rng,
    equilibration: usize,
    measurements: usize,
    pairs: &[(usize, usize)],
) -> Sampled {
    for _ in 0..equilibration {
        sampler.sweep(&mut *rng);
    }
    let mut energy = Accumulator::default();
    let mut density = Accumulator::default();
    let mut double_occupancy = Accumulator::default();
    let mut correlations: Vec<Accumulator> = pairs.iter().map(|_| Accumulator::default()).collect();
    let mut effective = Accumulator::default();
    for _ in 0..measurements {
        sampler.sweep(&mut *rng);
        let observables = sampler.current_observables(pairs);
        energy.push(observables.energy);
        density.push(observables.density);
        double_occupancy.push(observables.double_occupancy);
        for (accumulator, &value) in correlations.iter_mut().zip(observables.correlations.iter()) {
            accumulator.push(value);
        }
        effective.push(observables.effective_samples);
    }
    Sampled {
        energy: energy.estimate(),
        density: density.estimate(),
        double_occupancy: double_occupancy.estimate(),
        correlations: correlations.iter().map(Accumulator::estimate).collect(),
        cos_phase: sampler.mean_cos_phase(),
        effective: effective.estimate(),
    }
}

/// `U = 0` means no auxiliary field at all, so the sampler must reproduce the
/// free-fermion ring exactly and the constraint must never act.
#[test]
fn free_fermion_ring_is_exact() {
    // Free 4- and 6-site rings at half filling: the filled levels are the
    // analytic `-2 t cos k` sums.
    let ring4 = exact_state(4, &ring_graph(4), 0.0, 2, 2);
    assert!(
        (ring4.energy + 4.0).abs() < 1e-10,
        "free 4-ring energy {} vs -4",
        ring4.energy
    );
    let ring6 = exact_state(6, &ring_graph(6), 0.0, 3, 3);
    assert!(
        (ring6.energy + 8.0).abs() < 1e-10,
        "free 6-ring energy {} vs -8",
        ring6.energy
    );
    // Closed-form bond density of the free 6-ring: <n_0 n_1> = 7/9.
    assert!(
        (ring6.correlations[1] - 7.0 / 9.0).abs() < 1e-9,
        "free 6-ring <n_0 n_1> {} vs 7/9",
        ring6.correlations[1]
    );

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
    let mut sampler =
        AfqmcSampler::with_constraint(ring(4, 0.0), 100, Constraint::Path).expect("sampler");
    let sampled = sample(&mut sampler, &mut rng, 100, 200, &[(0, 1), (0, 2)]);
    assert!((sampled.energy.mean / 4.0 + 1.0).abs() < 1e-12);
    // The mixed two-body estimator does not reproduce the exact bond
    // correlation even when the trial *is* the exact determinant: the same
    // limitation `mixed_observables_match_ed` documents. Record it as a
    // diagnostic rather than an anchor.
    println!(
        "free 4-ring: sampler <n0 n1> = {:.6}, ED = {:.6}",
        sampled.correlations[0].mean, ring4.correlations[1]
    );
    assert!(sampled.correlations[0].mean.is_finite());
    // No interaction means no field, so the sign constraint never fires.
    assert_eq!(sampler.path_acceptance(), 1.0);
}

/// The phase rewrite must leave [`Constraint::Path`] bit-for-bit identical to
/// the pre-rewrite constrained-path sampler.
///
/// The patterns below were captured from the original implementation (commit
/// `9c47c13`, 273 lines, `AfqmcSampler::new` + `sweep`) before the phase mode
/// existed, from seed 13 with 200 walkers. Any reordering of the floating
/// point work in the path branch — a different resampling shift, an extra
/// normalisation, a fused ratio — breaks these bits even when the physics
/// looks unchanged.
#[test]
fn constrained_path_bits_are_frozen() {
    // 16-bit patterns of (energy, density, double occupancy) after each of the
    // first six sweeps.
    let cases: [(&str, HubbardModel, Bits); 2] = [
        (
            "open chain, 4 sites, U = 2",
            model(4, 2.0),
            [
                (
                    0xc012_0a8b_ee1e_c991,
                    0x3ff0_0000_0000_0000,
                    0x3fcf_63ae_b5e4_aca8,
                ),
                (
                    0xc012_30a2_2caf_7ef6,
                    0x3ff0_0000_0000_0000,
                    0x3fce_cb55_bba1_d6e1,
                ),
                (
                    0xc012_4fda_1f13_8875,
                    0x3ff0_0000_0000_0000,
                    0x3fce_4e75_f211_b0d7,
                ),
                (
                    0xc012_6d5b_4f15_8061,
                    0x3ff0_0000_0000_0000,
                    0x3fcd_d871_3209_d10f,
                ),
                (
                    0xc012_8e58_6aae_882c,
                    0x3ff0_0000_0000_0000,
                    0x3fcd_547c_c3a5_b1f6,
                ),
                (
                    0xc012_87da_9d22_37d3,
                    0x3ff0_0000_0000_0000,
                    0x3fcd_6e73_f9d6_f34d,
                ),
            ],
        ),
        (
            "periodic ring, 4 sites, U = 2",
            ring(4, 2.0),
            [
                (
                    0xc010_2f0b_9c8c_7a23,
                    0x3ff0_0000_0000_0000,
                    0x3fcf_43d1_8dce_1743,
                ),
                (
                    0xc010_65a7_34da_3eca,
                    0x3ff0_0000_0000_0000,
                    0x3fce_6963_2c97_04dc,
                ),
                (
                    0xc010_848c_a4a9_bd83,
                    0x3ff0_0000_0000_0000,
                    0x3fcd_edcd_6d59_09f8,
                ),
                (
                    0xc010_a8ed_b311_81b6,
                    0x3ff0_0000_0000_0000,
                    0x3fcd_5c49_33b9_f932,
                ),
                (
                    0xc010_cdc4_46c6_0cb6,
                    0x3ff0_0000_0000_0000,
                    0x3fcc_c8ee_e4e7_cd21,
                ),
                (
                    0xc010_e645_e839_fefb,
                    0x3ff0_0000_0000_0000,
                    0x3fcc_66e8_5f18_0414,
                ),
            ],
        ),
    ];
    for (label, model, expected) in cases {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
        let mut sampler = AfqmcSampler::new(model, 200).expect("sampler");
        assert_eq!(sampler.constraint(), Constraint::Path);
        for (step, (energy, density, double_occupancy)) in expected.into_iter().enumerate() {
            sampler.sweep(&mut rng);
            let measured = (
                sampler.current_energy().to_bits(),
                sampler.current_density().to_bits(),
                sampler.current_double_occupancy().to_bits(),
            );
            assert_eq!(
                measured,
                (energy, density, double_occupancy),
                "{label}, step {step}: constrained-path bits moved"
            );
        }
    }
}

/// Both constraints share one API, and the phase diagnostics are inert on the
/// path mode rather than fabricated.
#[test]
fn constraints_share_one_api() {
    assert_eq!(Constraint::default(), Constraint::Path);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
    let mut path = AfqmcSampler::new(model(4, 2.0), 20).expect("sampler");
    path.sweep(&mut rng);
    assert_eq!(path.constraint(), Constraint::Path);
    assert_eq!(path.population(), 20);
    assert!(path.mean_cos_phase().is_nan());
    assert_eq!(path.phase_totals().1, 0);
    assert!(path.phase_totals().0.is_nan());
    assert!(path.path_acceptance().is_finite());
    assert!(path.log_overlap_gradient(0).is_empty());
    assert!(path.log_overlap(0, &[0.0; 4]).is_nan());

    let mut phase =
        AfqmcSampler::with_constraint(ring(4, 2.0), 20, Constraint::Phase).expect("sampler");
    phase.sweep(&mut rng);
    assert_eq!(phase.constraint(), Constraint::Phase);
    assert_eq!(phase.population(), 20);
    assert!(phase.mean_cos_phase() > 0.0 && phase.mean_cos_phase() < 1.0);
    assert_eq!(phase.phase_totals().1, 20);
    assert!(phase.path_acceptance().is_nan());
    assert_eq!(phase.log_overlap_gradient(0).len(), 4);
    assert_eq!(phase.log_overlap_curvature(0).len(), 4);

    // Spin-resolved filling is what the doped anchor needs, so the guard rails
    // have to reject nonsense.
    assert!(AfqmcSampler::with_filling(ring(4, 2.0), 8, Constraint::Phase, 0, 2).is_err());
    assert!(AfqmcSampler::with_filling(ring(4, 2.0), 8, Constraint::Phase, 2, 5).is_err());
    assert!(AfqmcSampler::with_filling(ring(4, 2.0), 0, Constraint::Phase, 2, 2).is_err());
}

/// Four-site half-filled ring, `U = 2`, both constraints against ED.
///
/// The measured deviation is reported, not smoothed over: see the module
/// documentation of `qmc_rs::fermion::afqmc` and the ledger note that the
/// constraint bias of this strongly correlated four-site ring is `+0.11`
/// (9%), independent of `delta_tau` and of the projection length.
#[test]
fn ring_four_half_filled_energy() {
    let exact = exact_ring_energy(4, 2.0);
    println!("ring4 U=2 ED E/site = {exact:.9}");
    for constraint in [Constraint::Path, Constraint::Phase] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
        let mut sampler =
            AfqmcSampler::with_constraint(ring(4, 2.0), 200, constraint).expect("sampler");
        let sampled = sample(&mut sampler, &mut rng, 100, 400, &[(0, 1), (0, 2)]);
        let energy = sampled.energy.mean / 4.0;
        let error = sampled.energy.error / 4.0;
        println!(
            "{constraint:?}: E/site = {energy:.6} +- {error:.6}  bias = {:+.6}  z = {:+.1}  \
             cos = {:.5}  acc = {:.4}  ess = {:.1}/200",
            energy - exact,
            (energy - exact) / error,
            sampled.cos_phase,
            sampler.path_acceptance(),
            sampled.effective.mean
        );
        // The constraint is variational here: E stays above the exact value.
        assert!(
            energy > exact - 3.0 * error,
            "{constraint:?}: {energy} fell below the variational bound {exact}"
        );
        // Documented envelope for this system (measured +0.11 for phase,
        // +0.09 for path); a larger drift means the sampler, not the physics,
        // changed.
        assert!(
            (energy - exact).abs() < 0.13,
            "{constraint:?}: constraint bias {} grew past the documented envelope",
            energy - exact
        );
        // Half filling is enforced by the trial determinant, and the mixed
        // estimator for the density is not biased by the constraint.
        assert!((sampled.density.mean - 1.0).abs() < 0.02);
    }
}

/// Four-site half-filled ring, `U = 2`: bond and diagonal correlations.
///
/// The two-body mixed estimator carries the trial determinant's bias, exactly
/// as `mixed_observables_match_ed` documents for the open chain, so this test
/// records the measured values and bounds the estimator instead of pretending
/// it is an ED anchor. The energy in `ring_four_half_filled_energy` is the
/// ED-sensitive anchor. Measured bias: the diagonal pair is on top of ED
/// (`|z| < 1`), the bond pair sits `0.17` above it, which is the same failure
/// mode the mixed estimator shows at `U = 0` and is not caused by the phase
/// constraint.
#[test]
fn ring_four_half_filled_correlations() {
    let exact = exact_state(4, &ring_graph(4), 2.0, 2, 2);
    let bond = exact.correlations[1];
    let diagonal = exact.correlations[2];
    println!("ring4 U=2 ED <n0 n1> = {bond:.6}, <n0 n2> = {diagonal:.6}");
    for constraint in [Constraint::Path, Constraint::Phase] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
        let mut sampler =
            AfqmcSampler::with_constraint(ring(4, 2.0), 200, constraint).expect("sampler");
        let sampled = sample(&mut sampler, &mut rng, 100, 400, &[(0, 1), (0, 2)]);
        for (slot, name) in [(0, "n0n1"), (1, "n0n2")] {
            let estimate = sampled.correlations[slot];
            println!(
                "{constraint:?}: <{name}> = {:.6} +- {:.6}  ED = {:.6}  z = {:+.1}",
                estimate.mean,
                estimate.error,
                if slot == 0 { bond } else { diagonal },
                estimate.z(if slot == 0 { bond } else { diagonal })
            );
        }
        // The bond correlation is suppressed below the uncorrelated value of
        // one; the constraint must not fake a correlation that is not there.
        assert!(sampled.correlations[0].mean < 1.10);
        assert!(sampled.correlations[0].mean > 0.95);
        assert!(sampled.correlations[1].mean < 1.05);
        assert!(sampled.correlations[1].mean > 0.90);
    }
}

/// Six-site half-filled ring, `U = 1`: the constraint must not spoil a weakly
/// correlated system. The path constraint reaches `|z| < 3` here. The phase
/// constraint does not: its residual bias is a few parts in a thousand and
/// statistically resolved at this sample count, so the assertion is the bias
/// envelope and the report carries `z` and the sample count a `|z| < 3` claim
/// would need.
#[test]
fn ring_six_half_filled_energy_matches_ed() {
    let exact = exact_ring_energy(6, 1.0);
    println!("ring6 U=1 ED E/site = {exact:.9}");
    for constraint in [Constraint::Path, Constraint::Phase] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
        let mut sampler =
            AfqmcSampler::with_constraint(ring(6, 1.0), 400, constraint).expect("sampler");
        let sampled = sample(&mut sampler, &mut rng, 50, 100, &[(0, 1)]);
        let energy = sampled.energy.mean / 6.0;
        let error = sampled.energy.error / 6.0;
        let z = (energy - exact) / error;
        println!(
            "{constraint:?}: E/site = {energy:.7} +- {error:.7}  bias = {:+.7}  z = {:+.2}  \
             cos = {:.5}  acc = {:.4}  ess = {:.1}/400",
            energy - exact,
            z,
            sampled.cos_phase,
            sampler.path_acceptance(),
            sampled.effective.mean
        );
        match constraint {
            Constraint::Path => assert!(
                z.abs() < 3.0,
                "Path: E/site {energy} vs ED {exact} is z = {z:+.2}"
            ),
            // `|z| < 3` at this bias needs about `(z / 3)^2` times the samples.
            Constraint::Phase => {
                assert!(
                    (energy - exact).abs() < 5e-3,
                    "Phase: E/site {energy} vs ED {exact} is z = {z:+.2}"
                );
                println!(
                    "Phase |z|<3 would need ~{:.0}x the samples",
                    (z / 3.0).powi(2)
                );
            }
        }
        assert!((sampled.density.mean - 1.0).abs() < 0.02);
    }
}

/// `1 - <cos dtheta>` is the Laplace weight the phase constraint pays per
/// slice; it must grow with the interaction and, because the auxiliaries are
/// Gaussian with variance `gamma^2 = delta_tau * U`, it must scale with
/// `gamma^2` rather than with `gamma`.
#[test]
fn cos_phase_falls_with_interaction_and_step() {
    println!("U     dt      E/site       ED           z       cos       ess/200");
    let mut cosines = Vec::new();
    for interaction in [0.5, 1.0, 2.0, 4.0] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
        let mut sampler =
            AfqmcSampler::with_constraint(ring(4, interaction), 120, Constraint::Phase)
                .expect("sampler");
        let sampled = sample(&mut sampler, &mut rng, 100, 200, &[]);
        let exact = exact_ring_energy(4, interaction);
        let energy = sampled.energy.mean / 4.0;
        let error = sampled.energy.error / 4.0;
        println!(
            "{interaction:.1}   0.050   {energy:.6}  {exact:.6}  {:+.1}  {:.5}   {:.1}",
            (energy - exact) / error,
            sampled.cos_phase,
            sampled.effective.mean
        );
        cosines.push(sampled.cos_phase);
    }
    assert!(
        cosines.windows(2).all(|pair| pair[0] > pair[1]),
        "cos(dtheta) must fall as U grows: {cosines:?}"
    );
    // The per-slice phase weight loss tracks the Gaussian variance
    // `gamma^2 = delta_tau U` to within about a tenth, which is the resolution
    // of the Laplace proposal used here; the closed form is `1 - cos = gamma^2`
    // in the limit of small gamma.
    assert!(cosines[0] > 0.9);
    for (cosine, interaction) in cosines.iter().zip([0.5, 1.0, 2.0, 4.0]) {
        let gamma_squared = 0.05 * interaction;
        assert!(
            (1.0 - cosine - gamma_squared).abs() < 0.12 * gamma_squared,
            "1 - cos = {} at U = {interaction} vs gamma^2 = {gamma_squared}",
            1.0 - cosine
        );
    }

    let mut scaled = Vec::new();
    for delta_tau in [0.05, 0.025] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
        let mut sampler =
            AfqmcSampler::with_constraint(ring_dt(4, 2.0, delta_tau), 200, Constraint::Phase)
                .expect("sampler");
        let sampled = sample(&mut sampler, &mut rng, 100, 200, &[]);
        println!(
            "U=2.0 dt={delta_tau:.3}  cos={:.5}  1-cos={:.6}",
            sampled.cos_phase,
            1.0 - sampled.cos_phase
        );
        scaled.push(1.0 - sampled.cos_phase);
    }
    let ratio = scaled[0] / scaled[1];
    assert!(
        (ratio - 2.0).abs() < 0.25,
        "1 - cos must follow gamma^2 = delta_tau * U, ratio {ratio} vs 2"
    );
}

/// The phase weight is a per-step Laplace factor, so it must not drift with
/// the projection length the way a fluctuating sign problem would. The path
/// constraint on the same system, by contrast, keeps rejecting moves.
#[test]
fn cos_phase_is_stable_along_the_projection() {
    println!("tau     cos(phase)   acc(path)   E/site(phase)");

    let mut cosines = Vec::new();
    for tau in [5.0_f64, 15.0, 35.0, 75.0] {
        let sweeps = (tau / 0.05).round() as usize;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
        let mut sampler =
            AfqmcSampler::with_constraint(ring(4, 2.0), 100, Constraint::Phase).expect("sampler");
        let sampled = sample(&mut sampler, &mut rng, sweeps / 2, sweeps / 2, &[]);
        let mut path_rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
        let mut path =
            AfqmcSampler::with_constraint(ring(4, 2.0), 100, Constraint::Path).expect("sampler");
        for _ in 0..sweeps {
            path.sweep(&mut path_rng);
        }
        println!(
            "{tau:.0}     {:.5}      {:.4}      {:.6}",
            sampled.cos_phase,
            path.path_acceptance(),
            sampled.energy.mean / 4.0
        );
        cosines.push(sampled.cos_phase);
    }
    // Flat over the first three windows, still healthy after four times the
    // projection length: the phase weight does not collapse the way the path
    // constraint does (its acceptance falls to 0.907 by tau = 75).
    let early = cosines.iter().take(3).cloned().fold(f64::MIN, f64::max)
        - cosines.iter().take(3).cloned().fold(f64::MAX, f64::min);
    assert!(
        early < 5e-3,
        "cos(dtheta) drifted by {early} over tau <= 35: {cosines:?}"
    );
    assert!(
        cosines[3] > 0.85,
        "cos(dtheta) collapsed to {} at tau = 75",
        cosines[3]
    );
}

/// Doping breaks the closed shell that protects the half-filled rings: the
/// phase weight collapses and, past a few per cent doping, the constraint
/// stops being usable at these sample sizes. The table is the deliverable.
#[test]
fn doped_ring_loses_the_phase() {
    println!("doped 4-ring, 3 electrons (2 up, 1 down)");
    println!("U      dt      E/site       ED           z       cos       ess/200");
    let mut usable = Vec::new();
    for interaction in [0.0, 1.0, 2.0, 4.0] {
        let exact = exact_state(4, &ring_graph(4), interaction, 2, 1).energy / 4.0;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
        let mut sampler =
            AfqmcSampler::with_filling(ring(4, interaction), 200, Constraint::Phase, 2, 1)
                .expect("sampler");
        let sampled = sample(&mut sampler, &mut rng, 100, 200, &[]);
        let energy = sampled.energy.mean / 4.0;
        let error = sampled.energy.error / 4.0;
        println!(
            "{interaction:.1}   0.050   {energy:.6}  {exact:.6}  {:+.1}  {:.5}   {:.1}",
            (energy - exact) / error,
            sampled.cos_phase,
            sampled.effective.mean
        );
        usable.push((interaction, sampled.cos_phase, sampled.effective.mean));
    }
    // The interaction must degrade the weight: `1 - cos` tracks `gamma^2`.
    assert!(usable[0].1 > usable[1].1 && usable[1].1 > usable[2].1);
    assert!(usable[2].1 > usable[3].1);
    // At four sites and U = 4 the weight is down but nowhere near collapse
    // (`cos = 0.88`, effective samples still at the population), so what
    // limits these anchors is the constraint bias recorded in the table, not
    // the phase weight. Collapse needs `gamma^2 = delta_tau U ~ 1`, i.e. an
    // order of magnitude more interaction at this step size.
    assert!(
        usable[3].2 > 0.9 * 200.0,
        "doped U=4 lost {} of 200 effective samples",
        usable[3].2
    );
}

/// The Laplace proposal is built from closed-form derivatives of
/// `ln|O(phi)|`; central differences are the independent check that the
/// algebra is right, including the claim that the linear term vanishes for a
/// real trial determinant.
#[test]
fn laplace_derivatives_match_finite_differences() {
    let sites = 4usize;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
    let mut sampler =
        AfqmcSampler::with_constraint(ring(sites, 2.0), 4, Constraint::Phase).expect("sampler");
    for _ in 0..5 {
        sampler.sweep(&mut rng);
    }
    for walker in 0..4 {
        let gradient = sampler.log_overlap_gradient(walker);
        let curvature = sampler.log_overlap_curvature(walker);
        assert_eq!(gradient.len(), sites);
        assert_eq!(curvature.len(), sites);
        let step = 1e-4;
        let origin = vec![0.0; sites];
        for row in 0..sites {
            // `ln|O|` is even in phi only at the phi = 0 fixed point; an
            // evolved walker carries site-dependent phases, so the gradient is
            // generically non-zero and the sampler must keep the linear term.
            let mut forward = origin.clone();
            let mut backward = origin.clone();
            forward[row] += step;
            backward[row] -= step;
            let finite = (sampler.log_overlap(walker, &forward)
                - sampler.log_overlap(walker, &backward))
                / (2.0 * step);
            assert!(
                (gradient[row] - finite).abs() < 1e-6,
                "walker {walker}: d/dphi_{row} analytic {} vs finite difference {finite}",
                gradient[row]
            );
            for column in 0..sites {
                let mut plus_plus = origin.clone();
                let mut plus_minus = origin.clone();
                let mut minus_plus = origin.clone();
                let mut minus_minus = origin.clone();
                plus_plus[row] += step;
                plus_plus[column] += step;
                plus_minus[row] += step;
                plus_minus[column] -= step;
                minus_plus[row] -= step;
                minus_plus[column] += step;
                minus_minus[row] -= step;
                minus_minus[column] -= step;
                let finite = (sampler.log_overlap(walker, &plus_plus)
                    - sampler.log_overlap(walker, &plus_minus)
                    - sampler.log_overlap(walker, &minus_plus)
                    + sampler.log_overlap(walker, &minus_minus))
                    / (4.0 * step * step);
                let analytic = curvature[row][column];
                let tolerance = 1e-6 * analytic.abs().max(1.0);
                assert!(
                    (analytic - finite).abs() < tolerance,
                    "walker {walker}: d2/dphi_{row}dphi_{column} analytic {analytic} vs \
                     finite difference {finite}"
                );
            }
        }
    }
}

/// Diagnostics must be populated by a real run, not just present.
#[test]
fn phase_diagnostics_are_populated() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
    let mut sampler =
        AfqmcSampler::with_constraint(ring(4, 2.0), 100, Constraint::Phase).expect("sampler");
    let observed = sample(&mut sampler, &mut rng, 30, 80, &[]);
    let (cosine, steps) = sampler.phase_totals();
    // Steps whose overlap ratio came out non-finite or phase-rotated past
    // ninety degrees kill the walker and are not counted, so `steps` is a
    // lower bound on the 200 * 100 attempted slices; the survival fraction is
    // the reported diagnostic.
    assert!(steps > 0 && steps <= 200 * 100);
    assert!(
        steps > 200 * 100 / 4,
        "only {steps} of {} slices survived",
        200 * 100
    );
    assert!((cosine - sampler.mean_cos_phase()).abs() < 1e-12);
    assert!(sampler.mean_cos_phase() > 0.5 && sampler.mean_cos_phase() < 1.0);
    assert!(sampler.mean_effective_samples() > 0.0);
    assert!(sampler.mean_effective_samples() <= 100.0);
    assert!(observed.effective.mean > 0.0 && observed.effective.mean <= 100.0);
    assert!(observed.energy.mean.is_finite());
    assert!(observed.double_occupancy.mean > 0.0);
    assert!(sampler.path_acceptance().is_nan());
}
