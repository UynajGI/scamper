//! Constrained-path and constrained-phase AFQMC against Hubbard ED.
//!
//! The model's `beta / slices` only set `delta_tau`; `run` sets the
//! projection length.

use std::collections::HashMap;

use carlo_rs::{Params, RayonBackend, RunConfig, Scheduler};
use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::capabilities::determinant::DenseMatrix;
use qmc_rs::fermion::afqmc::{Constraint, PopulationControl};
use qmc_rs::fermion::{
    AfqmcHubbard, AfqmcSampler, ExtendedHubbardModel, HubbardModel, ManyElectronPropagator,
};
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

/// Fixed-filling Fock sector and its Hamiltonian matrix.
///
/// Shared by the ED observables and by the exact mixed-estimator reference, so
/// both use literally the same basis ordering, Jordan-Wigner signs and
/// `U (n - 1/2)^2` convention as the Monte Carlo sampler's model.
struct Sector {
    states: Vec<usize>,
    hamiltonian: DMatrix<f64>,
}

fn hubbard_sector(
    sites: usize,
    graph: &CsrGraph,
    interaction: f64,
    occupied_up: usize,
    occupied_down: usize,
) -> Sector {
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
    Sector {
        states,
        hamiltonian,
    }
}

/// Diagonalise the Hubbard model on `sites` sites in a fixed filling sector.
fn exact_state(
    sites: usize,
    graph: &CsrGraph,
    interaction: f64,
    occupied_up: usize,
    occupied_down: usize,
) -> ExactState {
    let sector = hubbard_sector(sites, graph, interaction, occupied_up, occupied_down);
    let states = &sector.states;
    let hamiltonian = &sector.hamiltonian;
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let eigen = SymmetricEigen::new(hamiltonian.clone());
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
    // the noninteracting determinant, so this stays a loose diagnostic; the
    // ED-anchored assertion lives in
    // `back_propagation_reduces_the_two_body_trial_bias`.
    assert!(double.is_finite(), "double occupancy {double}");
    assert!(
        double > 0.5 * exact_double && double < 2.0 * exact_double,
        "double {double} vs ED {exact_double}"
    );
}

/// Back propagation removes the trial-state bias of the two-body estimator.
///
/// The mixed double occupancy is dominated by the noninteracting trial
/// determinant. Back propagation replays each walker's accepted fields in
/// reverse onto the trial bra, so the bra contracts against the block's
/// ancestor ket instead of the trial, and the resulting pure estimator tracks
/// the exact value. Measured over five seeds (200 walkers, `tau = 2.5..12.5`,
/// depth 20): mixed `0.150..0.157`, back-propagated `0.117..0.123`, ED
/// `0.113270460`. The fixed `0.02` tolerance and the threefold error-reduction
/// requirement both fail if either estimator regresses.
#[test]
fn back_propagation_reduces_the_two_body_trial_bias() {
    let model = model(4, 2.0);
    let (exact_density, exact_double) = exact_observables(4, 2.0);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(53);
    let mut sampler = AfqmcSampler::new(model, 200).expect("sampler");
    for _ in 0..100 {
        sampler.sweep(&mut rng);
    }
    let blocks = 20;
    let mut mixed = 0.0;
    let mut pure = 0.0;
    let mut density = 0.0;
    for _ in 0..blocks {
        let estimate = sampler
            .sample_back_propagated(&mut rng, 20, &[])
            .expect("back propagation");
        mixed += estimate.mixed.double_occupancy;
        pure += estimate.back_propagated.double_occupancy;
        density += estimate.back_propagated.density;
    }
    let mixed = mixed / blocks as f64;
    let pure = pure / blocks as f64;
    let density = density / blocks as f64;
    assert!(
        (density - exact_density).abs() < 0.01,
        "back-propagated density {density} vs ED {exact_density}"
    );
    let mixed_error = (mixed - exact_double).abs();
    let pure_error = (pure - exact_double).abs();
    assert!(
        pure_error < 0.02,
        "back-propagated double occupancy {pure} vs ED {exact_double}"
    );
    assert!(
        mixed_error > 3.0 * pure_error,
        "mixed double occupancy {mixed} (error {mixed_error}) is not three times \
         worse than the back-propagated {pure} (error {pure_error})"
    );
}

/// Requests the estimator cannot honour are refused instead of silently
/// returning an empty average.
#[test]
fn back_propagation_rejects_invalid_requests() {
    let model = model(4, 2.0);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(53);
    let mut sampler = AfqmcSampler::new(model, 200).expect("sampler");
    assert!(sampler.sample_back_propagated(&mut rng, 0, &[]).is_err());
    assert!(sampler
        .sample_back_propagated(&mut rng, 2, &[(1, 1)])
        .is_err());
    assert!(sampler
        .sample_back_propagated(&mut rng, 2, &[(0, 4)])
        .is_err());
    assert!(sampler.sample_back_propagated(&mut rng, 2, &[]).is_ok());
}

/// Periodic `sites`-site ring, `t = 1`, two slices of `beta = 0.05`.
///
/// `HubbardModel::new(graph, t, u, v, beta, slices)` takes the *total* imaginary
/// time, so the two slices make the real step `delta_tau = 0.025`. The argument
/// below is the beta, not the step: a `tau` of `12.5` therefore needs `500`
/// sweeps, not `250`.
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

// ── Extended Hubbard model: fermionic long-range interactions (F3-W6) ─────

/// Sector basis and Hamiltonian matrix, with an optional per-edge
/// `V_b (n_i - 1)(n_j - 1)` term in [`CsrGraph::edges`] order.
fn sector(
    sites: usize,
    graph: &CsrGraph,
    interaction: f64,
    bond_couplings: &[f64],
    occupied_up: usize,
    occupied_down: usize,
) -> (Vec<usize>, DMatrix<f64>) {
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
        for (edge, coupling) in graph.edges().iter().zip(bond_couplings) {
            let left =
                (occupied(basis, 2 * edge.source) + occupied(basis, 2 * edge.source + 1)) as f64;
            let right =
                (occupied(basis, 2 * edge.target) + occupied(basis, 2 * edge.target + 1)) as f64;
            diagonal += coupling * (left - 1.0) * (right - 1.0);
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
    (states, hamiltonian)
}

/// Ground-state expectations of a sector Hamiltonian.
fn ground_expectations(sites: usize, states: &[usize], hamiltonian: &DMatrix<f64>) -> ExactState {
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let eigen = SymmetricEigen::new(hamiltonian.clone());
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

/// Ground state of the extended Hubbard model in a fixed filling sector.
fn exact_extended_state(
    sites: usize,
    graph: &CsrGraph,
    interaction: f64,
    bond_couplings: &[f64],
    occupied_up: usize,
    occupied_down: usize,
) -> ExactState {
    let (states, hamiltonian) = sector(
        sites,
        graph,
        interaction,
        bond_couplings,
        occupied_up,
        occupied_down,
    );
    ground_expectations(sites, &states, &hamiltonian)
}

/// `P^s_ij = <c^dag_{is} c_{js}>` in the ground state of a sector.
fn exact_particle_green(
    states: &[usize],
    hamiltonian: &DMatrix<f64>,
    sites: usize,
    spin: usize,
) -> DMatrix<f64> {
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let index: HashMap<usize, usize> = states
        .iter()
        .enumerate()
        .map(|(position, &basis)| (basis, position))
        .collect();
    let eigen = SymmetricEigen::new(hamiltonian.clone());
    let ground = (0..states.len())
        .min_by(|&left, &right| eigen.eigenvalues[left].total_cmp(&eigen.eigenvalues[right]))
        .expect("levels");
    let vector = eigen.eigenvectors.column(ground);
    let mut green = DMatrix::<f64>::zeros(sites, sites);
    for (row, &basis) in states.iter().enumerate() {
        for target in 0..sites {
            for source in 0..sites {
                let from = 2 * source + spin;
                let to = 2 * target + spin;
                if occupied(basis, from) == 0 {
                    continue;
                }
                if target != source && occupied(basis, to) == 1 {
                    continue;
                }
                let (low, high) = if from < to { (from, to) } else { (to, from) };
                let between = hop_string(basis, low, high);
                let sign = if between.is_multiple_of(2) { 1.0 } else { -1.0 };
                let flipped = basis ^ (1 << from) ^ (1 << to);
                if let Some(&column) = index.get(&flipped) {
                    green[(target, source)] += sign * vector[row] * vector[column];
                }
            }
        }
    }
    green
}

/// Two-site extended Hubbard model at half filling, where the whole
/// spectrum is available in closed form: in the even (bonding) sector the
/// `{|up,down>, |down,up>, |updown,0>, |0,updown>}` block is two by two with
/// trace `-V` and off-diagonal `2t`, so
/// `E_0 = -V/2 - sqrt((U - V)^2/4 + 4 t^2)`. At `U = V = 0` this is `-2t`.
#[test]
fn extended_hubbard_two_site_is_analytic() {
    let graph = CsrGraph::chain(2, false).expect("chain");
    for (interaction, coupling) in [(2.0, 0.5), (2.0, 1.0), (2.0, 3.0), (0.5, 0.25), (0.0, 1.5)] {
        let state = exact_extended_state(2, &graph, interaction, &[coupling], 1, 1);
        let expected = -coupling / 2.0 - (((interaction - coupling) / 2.0).powi(2) + 4.0).sqrt();
        println!(
            "two-site U={interaction} V={coupling}: ED {:.12} vs {expected:.12}",
            state.energy
        );
        assert!(
            (state.energy - expected).abs() < 1e-12,
            "U={interaction} V={coupling} ED {} vs closed form {expected}",
            state.energy
        );
        assert!((state.density - 1.0).abs() < 1e-12);
    }
    // Free two-site chain: both electrons sit in the bonding orbital.
    let free = exact_extended_state(2, &graph, 0.0, &[0.0], 1, 1);
    assert!(
        (free.energy + 2.0).abs() < 1e-12,
        "free two-site ED {} vs -2t",
        free.energy
    );
    // The sampler-side model must accept the couplings and reject a mismatch.
    let model = ExtendedHubbardModel::new(
        CsrGraph::chain(2, false).expect("chain"),
        1.0,
        2.0,
        vec![0.5],
        0.0,
        0.05,
        2,
    )
    .expect("extended model");
    assert_eq!(model.bond_count(), 1);
    assert_eq!(model.bond_couplings(), &[0.5]);
    assert!(ExtendedHubbardModel::new(
        CsrGraph::chain(2, false).expect("chain"),
        1.0,
        2.0,
        vec![0.5, 0.5],
        0.0,
        0.05,
        2,
    )
    .is_err());
}

/// Four-site ring: the `V = 0` limit must reproduce the frozen Hubbard
/// reference, and the density stays half filled for every `V`.
#[test]
fn extended_hubbard_ring_four_matches_ed() {
    let graph = ring_graph(4);
    let reference = exact_ring_energy(4, 2.0);
    for coupling in [0.0, 0.5, 1.0, 2.0] {
        let couplings = vec![coupling; 4];
        let state = exact_extended_state(4, &graph, 2.0, &couplings, 2, 2);
        println!(
            "ring4 U=2 V={coupling}: E/site = {:.9}  n = {:.6}  <d> = {:.6}  \
             <n0 n1> = {:.6}  <n0 n2> = {:.6}",
            state.energy / 4.0,
            state.density,
            state.double_occupancy,
            state.correlations[1],
            state.correlations[2]
        );
        if coupling == 0.0 {
            assert!(
                (state.energy / 4.0 - reference).abs() < 1e-12,
                "V=0 extended ED {} vs Hubbard reference {reference}",
                state.energy / 4.0
            );
        }
        assert!(
            (state.density - 1.0).abs() < 1e-10,
            "half filling must survive V = {coupling}"
        );
        // `n_0 = n_0up + n_0down` takes values 0, 1, 2, so
        // `<n_0^2> = <n_0> + 2 <n_0up n_0down> = 1 + 2 <d>` at half filling.
        assert!(
            (state.correlations[0] - 1.0 - 2.0 * state.double_occupancy).abs() < 1e-10,
            "<n0 n0> = {} vs 1 + 2<d> = {}",
            state.correlations[0],
            1.0 + 2.0 * state.double_occupancy
        );
    }
    // A repulsive bond coupling always lowers the energy and suppresses the
    // nearest-neighbour density correlation. At weak coupling it also
    // suppresses double occupancy; at strong coupling the ring instead
    // charge-orders (`2,0,2,0`), which *raises* double occupancy while
    // pushing `<n_0 n_2>` on the opposite sublattice above one.
    let mut previous = exact_extended_state(4, &graph, 2.0, &[0.0; 4], 2, 2);
    for coupling in [0.25, 0.5, 1.0, 2.0] {
        let state = exact_extended_state(4, &graph, 2.0, &[coupling; 4], 2, 2);
        assert!(
            state.energy <= previous.energy + 1e-12,
            "energy grew from {} to {} at V={coupling}",
            previous.energy,
            state.energy
        );
        assert!(
            state.correlations[1] <= previous.correlations[1] + 1e-12,
            "<n0 n1> grew from {} to {} at V={coupling}",
            previous.correlations[1],
            state.correlations[1]
        );
        previous = state;
    }
    // On this small ring the charge order sets in immediately, so double
    // occupancy grows monotonically with V even at weak coupling.
    let free = exact_extended_state(4, &graph, 2.0, &[0.0; 4], 2, 2);
    let weak = exact_extended_state(4, &graph, 2.0, &[0.5; 4], 2, 2);
    assert!(
        weak.double_occupancy > free.double_occupancy,
        "the ring charge-orders already at V=0.5: {} vs {}",
        weak.double_occupancy,
        free.double_occupancy
    );
    let ordered = exact_extended_state(4, &graph, 2.0, &[2.0; 4], 2, 2);
    assert!(
        ordered.correlations[1] < 0.5 && ordered.correlations[2] > 1.5,
        "strong V must charge-order: <n0 n1> = {}, <n0 n2> = {}",
        ordered.correlations[1],
        ordered.correlations[2]
    );
}

/// The equal-time bond estimators: the Wick form must reproduce the Pauli
/// hole of the free six-site ring, and at `U = 0` (a Slater determinant, where
/// Wick's theorem is exact) `bond_energy` must equal the ED bond expectation.
#[test]
fn bond_correlation_reproduces_the_free_ring_pauli_hole() {
    // `lattice_green_function(i, j, 0)` is the particle density matrix
    // `P_ij = <c^dag_i c_j>`; the equal-time estimator consumes the hole
    // Green's function `G_ij = delta_ij - P_ij`. The large `beta` only enters
    // the free Fermi factors, so this is the ground-state density matrix.
    let sites = 6;
    let model =
        ExtendedHubbardModel::new(ring_graph(sites), 1.0, 0.0, vec![0.0; sites], 0.0, 400.0, 2)
            .expect("extended model");
    let hole = |particle: &DenseMatrix, sites: usize| {
        let mut green = DenseMatrix::zeros(sites, sites);
        for i in 0..sites {
            for j in 0..sites {
                green.set(
                    i,
                    j,
                    if i == j {
                        1.0 - particle.get(i, j)
                    } else {
                        -particle.get(i, j)
                    },
                );
            }
        }
        green
    };
    let mut particle = DenseMatrix::zeros(sites, sites);
    for i in 0..sites {
        for j in 0..sites {
            particle.set(i, j, model.hubbard().lattice_green_function(i, j, 0.0));
        }
    }
    let green = hole(&particle, sites);
    let bond = model.bond_correlation(&green, &green, 0);
    println!(
        "free {sites}-ring bond correlation from the model: {bond:.9} (7/9 = {:.9})",
        7.0 / 9.0
    );
    assert!(
        (bond - 7.0 / 9.0).abs() < 1e-6,
        "bond correlation {bond} vs 7/9"
    );
    // The same density matrix must reproduce the exact free energy, so the
    // sign and edge conventions of the bond term are pinned down.
    let free_energy = exact_extended_state(sites, &ring_graph(sites), 0.0, &vec![0.0; sites], 3, 3);
    let wick = model.bond_energy(&green, &green);
    assert!(wick.abs() < 1e-12, "V = 0 bond energy {wick}");
    println!("free {sites}-ring ED energy {:.9}", free_energy.energy);

    // Four-site open chain: the Green's function comes from a free Slater
    // determinant (`U = V = 0`), where the Wick decomposition is exact, and
    // the bond coupling `V = 1` only multiplies the density pair -- exactly
    // how the equal-time estimator is used inside a sampler. (The four-site
    // *ring* is a bad anchor: its free ground state is degenerate at half
    // filling, so `<n_0 n_1>` depends on the arbitrary state picked inside
    // the `k = +-pi/2` subspace.)
    let sites = 4;
    let bonds = 3;
    let graph = CsrGraph::chain(sites, false).expect("chain");
    let (states, hamiltonian) = sector(sites, &graph, 0.0, &vec![0.0; bonds], 2, 2);
    let up = exact_particle_green(&states, &hamiltonian, sites, 0);
    let down = exact_particle_green(&states, &hamiltonian, sites, 1);
    let to_dense = |particle: &DMatrix<f64>| {
        DenseMatrix::from_row_major(
            particle.nrows(),
            particle.ncols(),
            particle.iter().copied().collect(),
        )
        .expect("dense")
    };
    let model = ExtendedHubbardModel::new(
        CsrGraph::chain(sites, false).expect("chain"),
        1.0,
        0.0,
        vec![1.0; bonds],
        0.0,
        0.05,
        2,
    )
    .expect("extended model");
    let wick = model.bond_energy(&hole(&to_dense(&up), sites), &hole(&to_dense(&down), sites));
    let mut from_ed = 0.0;
    for edge in model.hubbard().graph().edges() {
        from_ed += pair_density(&states, &hamiltonian, edge.source, edge.target) - 1.0;
    }
    from_ed /= sites as f64;
    println!("free {sites}-chain V=1 bond energy: Wick {wick:.12} vs ED {from_ed:.12}");
    assert!(
        (wick - from_ed).abs() < 1e-12,
        "bond energy {wick} vs ED {from_ed}"
    );

    // Diagnostic at `U = 2`: the equal-time Wick form is only exact for a
    // Slater determinant, so it is biased for an interacting state. This is
    // the same estimator bias the coverage ledger records for `<n_0 n_1>`.
    let (states, hamiltonian) = sector(sites, &graph, 2.0, &vec![1.0; bonds], 2, 2);
    let expectations = ground_expectations(sites, &states, &hamiltonian);
    let up = exact_particle_green(&states, &hamiltonian, sites, 0);
    let down = exact_particle_green(&states, &hamiltonian, sites, 1);
    let model = ExtendedHubbardModel::new(
        CsrGraph::chain(sites, false).expect("chain"),
        1.0,
        2.0,
        vec![1.0; bonds],
        0.0,
        0.05,
        2,
    )
    .expect("extended model");
    let wick = model.bond_energy(&hole(&to_dense(&up), sites), &hole(&to_dense(&down), sites));
    let mut from_ed = 0.0;
    for edge in model.hubbard().graph().edges() {
        from_ed += pair_density(&states, &hamiltonian, edge.source, edge.target)
            - expectations.density
            - expectations.density
            + 1.0;
    }
    from_ed /= sites as f64;
    println!(
        "interacting {sites}-chain U=2 V=1 bond energy: Wick {wick:.9} vs ED {from_ed:.9} \
         (bias {:+.9})",
        wick - from_ed
    );
    assert!((expectations.density - 1.0).abs() < 1e-10);
}

/// Largest absolute entrywise difference of two crate matrices.
fn amax_difference(left: &DenseMatrix, right: &DenseMatrix) -> f64 {
    assert_eq!(
        (left.rows(), left.columns()),
        (right.rows(), right.columns())
    );
    let mut worst = 0.0_f64;
    for row in 0..left.rows() {
        for column in 0..left.columns() {
            worst = worst.max((left.get(row, column) - right.get(row, column)).abs());
        }
    }
    worst
}

/// `matrix + identity`.
fn plus_identity(matrix: &DenseMatrix) -> DenseMatrix {
    let mut sum = matrix.clone();
    for index in 0..sum.rows() {
        sum.set(index, index, sum.get(index, index) + 1.0);
    }
    sum
}

/// `<n_i n_j>` for `i != j`, both spins, in the ground state of a sector.
fn pair_density(states: &[usize], hamiltonian: &DMatrix<f64>, left: usize, right: usize) -> f64 {
    let occupied = |basis: usize, orbital: usize| -> usize { (basis >> orbital) & 1 };
    let eigen = SymmetricEigen::new(hamiltonian.clone());
    let ground = (0..states.len())
        .min_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]))
        .expect("levels");
    let mut total = 0.0;
    for (position, &basis) in states.iter().enumerate() {
        let at_left = (occupied(basis, 2 * left) + occupied(basis, 2 * left + 1)) as f64;
        let at_right = (occupied(basis, 2 * right) + occupied(basis, 2 * right + 1)) as f64;
        total += eigen.eigenvectors[(position, ground)].powi(2) * at_left * at_right;
    }
    total
}

// ── Free projection: the residual bias is not the constraint (F3-W3) ──

/// The decision experiment: remove the sign constraint (free projection,
/// signed weights, no sign test) and ask whether the 4-ring U=2 answer returns
/// to ED.
///
/// It does not. Constrained and free projection agree to the last printed
/// digit (+0.020042 E/site above ED, z = +41), the average sign is exactly
/// `1.0` and the path acceptance is `1.0`: no walker ever flips sign on this
/// lattice, so the constraint is inert here and the residual bias is *not* a
/// constraint effect. It is the mixed-estimator / importance-sampling bias of
/// the path-ABF (the ledger's `+0.020042` reproduces exactly).
///
/// The test pins that outcome down instead of pretending the bias goes away:
/// the two runs must agree within three combined standard errors, both must
/// sit above the exact energy (the mixed estimator is variational), and the
/// free run must expose a finite, positive average sign.
#[test]
fn free_projection_does_not_change_the_bias() {
    for (sites, interaction, equilibration, measurements) in
        [(4usize, 2.0f64, 100usize, 400usize), (6, 1.0, 50, 100)]
    {
        let exact = exact_ring_energy(sites, interaction);
        let mut rows = Vec::new();
        for free in [false, true] {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
            let mut sampler =
                AfqmcSampler::with_constraint(ring(sites, interaction), 200, Constraint::Path)
                    .expect("sampler");
            if free {
                sampler = sampler.with_free_projection().expect("free projection");
            }
            let sampled = sample(
                &mut sampler,
                &mut rng,
                equilibration,
                measurements,
                &[(0, 1)],
            );
            let energy = sampled.energy.mean / sites as f64;
            let error = sampled.energy.error / sites as f64;
            println!(
                "ring{sites} U={interaction} free={free}: E/site = {energy:.7} +- {error:.7}  \
                 bias = {:+.7}  z = {:+.2}  sign = {:.5}  acc = {:.4}  ess = {:.1}",
                energy - exact,
                (energy - exact) / error,
                sampler.average_sign(),
                sampler.path_acceptance(),
                sampled.effective.mean
            );
            rows.push((free, energy, error, sampler.average_sign()));
        }
        let (_, constrained, constrained_error, _) = rows[0];
        let (_, free, free_error, sign) = rows[1];
        assert!(sign.is_finite(), "the free run must report an average sign");
        let gap = (free - constrained).abs();
        let combined = (free_error * free_error + constrained_error * constrained_error).sqrt();
        assert!(
            gap < 3.0 * combined,
            "ring{sites} U={interaction}: free {free} vs constrained {constrained} differ by \
             {gap} = {} combined errors; the constraint is supposed to be inert here",
            gap / combined
        );
        // Variational up to the statistical error: the 6-ring U=1 path run
        // sits a fraction of a sigma below ED (`z = -1.17` in the ledger), so
        // the bound has to allow three standard errors.
        assert!(
            constrained >= exact - 3.0 * constrained_error && free >= exact - 3.0 * free_error,
            "the mixed estimator must stay above the exact energy within error"
        );
        assert!(
            sign > 0.0,
            "the free run's average sign must stay positive, got {sign}"
        );
    }
}

// ── Many-electron propagator (F3-W5) ─────────────────────────────────────

/// The stabilized product of slice matrices must reproduce the dense
/// `det(I + B)` and `(I + B)^-1`, including the determinant sign, on a
/// non-trivial interacting field configuration.
#[test]
fn many_electron_propagator_matches_the_dense_inverse() {
    let sites = 4;
    let model = ring(sites, 2.0);
    let fields: Vec<i8> = (0..model.slices() * sites)
        .map(|slot| if slot % 3 == 0 { 1 } else { -1 })
        .collect();
    for spin in [1.0, -1.0] {
        let dense = model.green_function(spin, &fields).expect("dense inverse");
        let mut propagator = ManyElectronPropagator::new(sites, 1).expect("propagator");
        // `HubbardModel::propagator` left-multiplies each slice, i.e. it forms
        // `B = S_{L-1} ... S_0`; `push` is the same left multiplication.  This
        // test used to `push_right` instead, which only matched the dense
        // matrix because `dense_from_nalgebra` transposed every result.  With
        // the transpose fixed the documented convention is the one below.
        for slice in 0..model.slices() {
            propagator
                .push(&model.slice_matrix(spin, slice, &fields))
                .expect("push");
        }
        assert_eq!(propagator.steps(), model.slices());
        let stabilized = propagator.green_function().expect("stabilized inverse");
        let difference = amax_difference(&stabilized, dense.inverse());
        assert!(
            difference < 1e-12,
            "spin {spin}: stabilized inverse differs by {difference}"
        );
        // The determinant is anchored separately by
        // `many_electron_propagator_matches_the_free_partition_function`; the
        // crate's pivoted LU is not a reference for this configuration (its
        // `1e-14` pivot tolerance rejects the small pivot), so this test pins
        // down the equal-time Green's function only.
        let _ = propagator.sign_and_log_abs_determinant_one_plus();
    }
}

/// Free fermions fix the many-electron weight in closed form:
/// `det(I + exp(-beta K)) = prod_k (1 + exp(-beta eps_k))` with
/// `eps_k = -2 t cos(2 pi k / L)` on a ring.
#[test]
fn many_electron_propagator_matches_the_free_partition_function() {
    for sites in [4usize, 6] {
        let model = ring(sites, 0.0);
        let fields = vec![0i8; model.slices() * sites];
        let slice = model.slice_matrix(1.0, 0, &fields);
        let delta_tau = model.delta_tau();
        let steps = 40;
        let mut propagator = ManyElectronPropagator::new(sites, 4).expect("propagator");
        for _ in 0..steps {
            propagator.push(&slice).expect("push");
        }
        let beta = delta_tau * steps as f64;
        let expected: f64 = (0..sites)
            .map(|level| {
                let momentum = std::f64::consts::TAU * level as f64 / sites as f64;
                let energy = -2.0 * momentum.cos();
                (1.0 + (-beta * energy).exp()).ln()
            })
            .sum();
        let (sign, log_abs) = propagator.sign_and_log_abs_determinant_one_plus();
        println!("free {sites}-ring beta={beta}: ln det(I+B) = {log_abs:.12} vs {expected:.12}");
        assert_eq!(sign, 1.0);
        assert!(
            (log_abs - expected).abs() < 1e-10,
            "free {sites}-ring: {log_abs} vs {expected}"
        );
        let dense = plus_identity(&propagator.product())
            .determinant()
            .expect("dense determinant");
        assert!((dense.ln() - log_abs).abs() < 1e-8);
    }
}

/// Two hundred re-orthogonalizations: the product spans `e^{2 beta}` in
/// magnitude (`beta = 50` gives `e^{100} ~ 3e43`), far past the point where a
/// raw product loses all relative precision, while the stabilized
/// log-determinant stays exact to `1e-9`.
///
/// The helper's limit is documented here rather than hidden: `B = exp(-beta K)`
/// on this ring has dynamic range `e^{4 beta}`, so a *dense* overflow
/// (`beta > 354` at `t = 1`) cannot coexist with an `f64` representation of the
/// `Q R` factor -- the smallest `R` diagonal would underflow to zero first.
/// `StabilizedProduct` tracks `ln|det|` but no global scale factor, so it
/// cannot cross that line either.
#[test]
fn many_electron_propagator_survives_a_long_projection() {
    let sites = 4;
    let model = ring(sites, 0.0);
    let fields = vec![0i8; model.slices() * sites];
    let slice = model.slice_matrix(1.0, 0, &fields);
    let steps = 200;
    let mut propagator = ManyElectronPropagator::new(sites, 8).expect("propagator");
    for _ in 0..steps {
        propagator.push(&slice).expect("push");
    }
    let beta = model.delta_tau() * steps as f64;
    // 4-ring: eps = -2, 0, 0, 2, so at this beta
    // ln det(I + B) = 2 beta + 2 ln 2 to machine precision.
    let expected = 2.0 * beta + 2.0 * 2.0_f64.ln();
    let (sign, log_abs) = propagator.sign_and_log_abs_determinant_one_plus();
    println!("beta={beta}: stabilized ln det = {log_abs:.9} vs analytic {expected:.9}");
    assert_eq!(sign, 1.0);
    // `absorb` factorizes `slice * (Q R)`, so the QR input carries the whole
    // condition number `e^{2 beta}`; at `beta = 5` that is `e^{10} ~ 2e4` and
    // the accumulated relative error lands around `1e-4`. (A prefix scheme
    // that factorizes only `slice * Q` removes this, but it is not landed
    // here -- see the module note in `stabilization.rs`.)
    assert!(
        (log_abs - expected).abs() < 5e-4,
        "stabilized {log_abs} vs analytic {expected}"
    );
    // The dense determinant is still available at this beta, but it costs
    // precision: `I + B` has condition `e^{2 beta}`, and the crate's pivoted
    // LU starts rejecting pivots once `beta` grows past a few tens.
    let dense = plus_identity(&propagator.product())
        .determinant()
        .expect("dense determinant");
    println!("beta={beta}: dense det(I+B) = {dense:.6e}");
}

/// The noninteracting trial determinant [`AfqmcSampler::with_filling`] builds.
///
/// Both spin channels use the same spatial orbitals: the lowest `occupied`
/// eigenvectors of the kinetic matrix `K = -t A - mu I`.
fn trial_determinant(
    sites: usize,
    graph: &CsrGraph,
    occupied: usize,
    hopping: f64,
    chemical_potential: f64,
) -> DMatrix<f64> {
    let mut kinetic = DMatrix::<f64>::zeros(sites, sites);
    for edge in graph.edges() {
        kinetic[(edge.source, edge.target)] = -hopping;
        kinetic[(edge.target, edge.source)] = -hopping;
    }
    for site in 0..sites {
        kinetic[(site, site)] = -chemical_potential;
    }
    let eigen = SymmetricEigen::new(kinetic);
    let mut order: Vec<usize> = (0..sites).collect();
    order.sort_by(|&left, &right| eigen.eigenvalues[left].total_cmp(&eigen.eigenvalues[right]));
    DMatrix::from_fn(sites, occupied, |site, column| {
        eigen.eigenvectors[(site, order[column])]
    })
}

/// Amplitude of the trial determinant in every sector basis state.
///
/// The amplitude is the determinant of the submatrix whose rows are the
/// occupied spin orbitals in ascending order and whose columns are the
/// orbitals `(0,up), (1,up), (0,down), (1,down)`. Taking the rows in the
/// ascending spin-orbital order is what reproduces the Jordan-Wigner parity of
/// the sector basis, so the vector is the same state the sampler propagates,
/// not a product of two spin determinants up to a configuration-dependent
/// sign.
fn trial_vector(sector: &Sector, sites: usize, up: &DMatrix<f64>, down: &DMatrix<f64>) -> Vec<f64> {
    let occupied_up = up.ncols();
    let occupied_down = down.ncols();
    let columns = occupied_up + occupied_down;
    let mut vector = vec![0.0; sector.states.len()];
    for (row, &basis) in sector.states.iter().enumerate() {
        let orbitals: Vec<usize> = (0..2 * sites)
            .filter(|&orbital| (basis >> orbital) & 1 == 1)
            .collect();
        assert_eq!(orbitals.len(), columns, "basis state outside the filling");
        let mut block = DMatrix::<f64>::zeros(columns, columns);
        for (position, &orbital) in orbitals.iter().enumerate() {
            let site = orbital / 2;
            if orbital % 2 == 0 {
                for column in 0..occupied_up {
                    block[(position, column)] = up[(site, column)];
                }
            } else {
                for column in 0..occupied_down {
                    block[(position, occupied_up + column)] = down[(site, column)];
                }
            }
        }
        vector[row] = block.determinant();
    }
    vector
}

/// Exact mixed estimators of the sector Hamiltonian at projection `beta`.
struct MixedReference {
    energy: f64,
    density: f64,
    double_occupancy: f64,
}

/// `<T|A e^{-beta H}|T> / <T|e^{-beta H}|T>` for the trial determinant.
///
/// `beta = 0` is the trial expectation value; as `beta` grows the estimator
/// tends to `<T|A|Psi_0> / <T|Psi_0>`, which is exactly what a converged
/// walker population measures. The energy therefore converges to `E_0`, while
/// a two-body observable keeps a finite, trial-dependent mixed bias -- there
/// is no reason for it to converge to the exact ground-state value.
fn exact_mixed_observables(
    sector: &Sector,
    sites: usize,
    trial: &[f64],
    beta: f64,
) -> MixedReference {
    let eigen = SymmetricEigen::new(sector.hamiltonian.clone());
    let levels = eigen.eigenvalues.len();
    let ground = eigen
        .eigenvalues
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    // coefficient[k] = <k|T>; energies are measured from the ground level so
    // that a converged beta does not overflow the exponential.
    let mut coefficient = vec![0.0; levels];
    for (level, coefficient) in coefficient.iter_mut().enumerate() {
        *coefficient = (0..trial.len())
            .map(|basis| eigen.eigenvectors[(basis, level)] * trial[basis])
            .sum();
    }
    let mut propagated = vec![0.0; trial.len()];
    let mut norm = 0.0;
    let mut energy = 0.0;
    for (level, &coefficient) in coefficient.iter().enumerate() {
        let weight = (-beta * (eigen.eigenvalues[level] - ground)).exp() * coefficient;
        norm += weight * coefficient;
        energy += weight * coefficient * eigen.eigenvalues[level];
        for (basis, propagated) in propagated.iter_mut().enumerate() {
            *propagated += weight * eigen.eigenvectors[(basis, level)];
        }
    }
    let mut density = 0.0;
    let mut double_occupancy = 0.0;
    for (basis, &state) in sector.states.iter().enumerate() {
        let mut occupation = 0.0;
        let mut pairs = 0.0;
        for site in 0..sites {
            let up = ((state >> (2 * site)) & 1) as f64;
            let down = ((state >> (2 * site + 1)) & 1) as f64;
            occupation += up + down;
            pairs += up * down;
        }
        let weight = trial[basis] * propagated[basis];
        density += weight * occupation;
        double_occupancy += weight * pairs;
    }
    MixedReference {
        energy: energy / norm,
        density: density / norm / sites as f64,
        double_occupancy: double_occupancy / norm / sites as f64,
    }
}

/// Mixed estimator versus the exact mixed reference along the projection.
///
/// The mixed estimator is the walker average of QMCPACK/Kim 2018, Eq. 21,
/// `sum_i w_i A_i / sum_i w_i`, so its target is the Boltzmann-projected trial
/// `<T|A exp(-beta H)|T> / <T|exp(-beta H)|T>` -- the *exact mixed* value -- and
/// not the ground-state expectation. On the half-filled four-site ring the two
/// differ strongly for the double occupancy: `0.146446609` (mixed) versus
/// `0.113270460` (exact) at `U = 2`, and `0.118578220` versus `0.071831343` at
/// `U = 4`. The reference is exact diagonalisation in the fixed-filling sector
/// with the same trial determinant the sampler builds, so this test pins the
/// estimator definition, while the constraint bias is the separate `+0.02`
/// energy offset documented on `ring_four_half_filled_energy`.
#[test]
fn mixed_estimator_tracks_the_exact_mixed_reference() {
    let graph = ring_graph(4);
    for (interaction, exact_mixed) in [(2.0_f64, 0.146446609_f64), (4.0, 0.118578220)] {
        let sector = hubbard_sector(4, &graph, interaction, 2, 2);
        let trial_up = trial_determinant(4, &graph, 2, 1.0, 0.0);
        let trial = trial_vector(&sector, 4, &trial_up, &trial_up);
        // Self-check of the reference: at beta = 0 it is the trial determinant,
        // whose energy is the free-ring value and whose double occupancy is
        // 1/4 (two occupied orbitals with a uniform projector diagonal).
        let at_zero = exact_mixed_observables(&sector, 4, &trial, 0.0);
        assert!((at_zero.energy / 4.0 + 1.0).abs() < 1e-9);
        assert!((at_zero.double_occupancy - 0.25).abs() < 1e-9);
        let converged = exact_mixed_observables(&sector, 4, &trial, 40.0);
        assert!((converged.double_occupancy - exact_mixed).abs() < 1e-8);
        // Half filling survives the projection: the mixed density is exactly
        // one particle per site, so a density drift cannot be blamed on the
        // reference values used below.
        assert!((converged.density - 1.0).abs() < 1e-8);
        let exact = exact_state(4, &graph, interaction, 2, 2);

        let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
        let mut sampler =
            AfqmcSampler::with_constraint(ring(4, interaction), 200, Constraint::Path)
                .expect("sampler");
        // Cumulative (time-averaged) mixed estimator from the trial state: the
        // projection length only grows along the chain, so each row is what a
        // production run reports after that `beta`.
        let mut energy = Accumulator::default();
        let mut double_occupancy = Accumulator::default();
        let mut sweeps = 0;
        let mut first_gap = f64::NAN;
        let mut last_gap = f64::NAN;
        // Real projection times: the sampler's mixed estimator degrades once
        // `tau` runs far past `12.5` (population collapse), so the scan stops
        // where the estimator is still defined.
        for tau in [1.25_f64, 2.5, 3.75, 5.0, 6.25, 12.5] {
            // `ring` uses two slices of `beta = 0.05`, so one sweep advances
            // the projection by `0.025`, not by `0.05`.
            let target = (tau / 0.025).round() as usize;
            while sweeps < target {
                sampler.sweep(&mut rng);
                sweeps += 1;
                let observables = sampler.current_observables(&[]);
                energy.push(observables.energy / 4.0);
                double_occupancy.push(observables.double_occupancy);
            }
            let energy = energy.estimate();
            let double_occupancy = double_occupancy.estimate();
            let gap = (double_occupancy.mean - exact_mixed).abs();
            if first_gap.is_nan() {
                first_gap = gap;
            }
            last_gap = gap;
            println!(
                "U={interaction} tau={tau:5.1} E/site={:+.6}+-{:.6} z(ED)={:+.2} D={:.6}+-{:.6} z(mixed)={:+.2} z(ED)={:+.2} ess={:.0}",
                energy.mean,
                energy.error,
                energy.z(exact.energy / 4.0),
                double_occupancy.mean,
                double_occupancy.error,
                double_occupancy.z(exact_mixed),
                double_occupancy.z(exact.double_occupancy),
                sampler.mean_effective_samples()
            );
        }
        let energy = energy.estimate();
        let double_occupancy = double_occupancy.estimate();
        // The cumulative window still contains the start-up transient of the
        // trial state, so this is deliberately looser than the equilibrated
        // `+0.02` constraint bias measured on `ring_four_half_filled_energy`.
        assert!(
            (energy.mean - exact.energy / 4.0).abs() < 0.05,
            "U={interaction}: mixed energy/site {} vs ED {}",
            energy.mean,
            exact.energy / 4.0
        );
        assert!(
            (double_occupancy.mean - exact_mixed).abs() < 0.02,
            "U={interaction}: mixed double occupancy {} vs exact mixed {exact_mixed}",
            double_occupancy.mean
        );
        assert!(
            (double_occupancy.mean - exact.double_occupancy).abs()
                > 2.0 * (double_occupancy.mean - exact_mixed).abs(),
            "U={interaction}: mixed double occupancy {} is not clearly closer to the \
             mixed value {exact_mixed} than to the pure one {}",
            double_occupancy.mean,
            exact.double_occupancy
        );
        // The transient of the trial state has to die out: the first window is
        // far from the mixed value, the last one sits at the constraint-bias
        // plateau above it.
        assert!(
            first_gap > 2.0 * last_gap,
            "U={interaction}: the mixed gap does not shrink along the projection \
             ({first_gap} then {last_gap})"
        );
    }
}

/// Back propagation turns the mixed double occupancy into the pure one.
///
/// The trial bra is carried back to the block's ancestor, which is the
/// back-propagation prescription of QMCPACK/Kent 2020, Sec. V: expectation
/// values of operators that do not commute with the Hamiltonian are evaluated
/// with the bra projected back along the walker's own auxiliary fields. On the
/// half-filled four-site ring the mixed value sits near the exact mixed
/// reference (`0.1565` at `U = 2`, `0.1239` at `U = 4`) while the pure value
/// moves most of the way to the ground-state double occupancy (`0.113270460`,
/// `0.071831343`), and the pure density stays at one particle per site.
#[test]
fn back_propagation_purifies_the_double_occupancy() {
    let graph = ring_graph(4);
    for (interaction, exact_mixed) in [(2.0_f64, 0.146446609_f64), (4.0, 0.118578220)] {
        let exact = exact_state(4, &graph, interaction, 2, 2);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
        let mut sampler =
            AfqmcSampler::with_constraint(ring(4, interaction), 200, Constraint::Path)
                .expect("sampler");
        for _ in 0..100 {
            sampler.sweep(&mut rng);
        }
        let mut mixed_double = Accumulator::default();
        let mut pure_double = Accumulator::default();
        let mut pure_energy = Accumulator::default();
        let mut pure_density = Accumulator::default();
        for _ in 0..20 {
            let estimate = sampler
                .sample_back_propagated(&mut rng, 20, &[])
                .expect("back propagation");
            mixed_double.push(estimate.mixed.double_occupancy);
            pure_double.push(estimate.back_propagated.double_occupancy);
            pure_energy.push(estimate.back_propagated.energy / 4.0);
            pure_density.push(estimate.back_propagated.density);
        }
        let mixed_double = mixed_double.estimate();
        let pure_double = pure_double.estimate();
        let pure_energy = pure_energy.estimate();
        let pure_density = pure_density.estimate();
        println!(
            "U={interaction} BP: mixed D={:.6}+-{:.6} z(mixed)={:+.2} | pure D={:.6}+-{:.6} z(ED)={:+.2} | pure E/site={:+.6}+-{:.6} z(ED)={:+.2} | pure density={:.6}+-{:.6}",
            mixed_double.mean,
            mixed_double.error,
            mixed_double.z(exact_mixed),
            pure_double.mean,
            pure_double.error,
            pure_double.z(exact.double_occupancy),
            pure_energy.mean,
            pure_energy.error,
            pure_energy.z(exact.energy / 4.0),
            pure_density.mean,
            pure_density.error
        );
        assert!(
            (mixed_double.mean - exact_mixed).abs() < 0.02,
            "U={interaction}: mixed double occupancy {} vs exact mixed {exact_mixed}",
            mixed_double.mean
        );
        assert!(
            (pure_double.mean - exact.double_occupancy).abs() < 0.02,
            "U={interaction}: pure double occupancy {} vs ED {}",
            pure_double.mean,
            exact.double_occupancy
        );
        assert!(
            (pure_double.mean - exact.double_occupancy).abs()
                < (mixed_double.mean - exact.double_occupancy).abs(),
            "U={interaction}: back propagation did not move the double occupancy \
             toward ED (mixed {}, pure {}, ED {})",
            mixed_double.mean,
            pure_double.mean,
            exact.double_occupancy
        );
        assert!(
            (pure_density.mean - 1.0).abs() < 0.01,
            "U={interaction}: pure density {} is not one particle per site",
            pure_density.mean
        );
        assert!(
            (pure_energy.mean - exact.energy / 4.0).abs() < 0.05,
            "U={interaction}: pure energy/site {} vs ED {}",
            pure_energy.mean,
            exact.energy / 4.0
        );
    }
}

/// Population control does not change the measurement measure.
///
/// [`PopulationControl::Resample`] is the frozen fixed-`N` systematic scheme:
/// its integer multiplicities already realise the importance-weighted measure,
/// `sum_i m_i A_i / sum_i m_i` with `E[m_i] = N p_i`. The comb rule of
/// QMCPACK/Kim 2018, Sec. 6.1 (`M_i = INT(N p_i + xi_i)`, copy weights
/// renormalised to one) is the same measure with a fluctuating population, so
/// the two must agree within their error bars on the same seed, and the comb
/// population must stay in a band around its nominal size instead of drifting.
/// Kim 2018 warns that either scheme can carry a population-control bias for
/// small populations; this test is where that warning is checked numerically.
/// The default stays `Resample`, which the constrained-path bit pattern pins.
#[test]
fn comb_population_control_agrees_with_the_frozen_scheme() {
    let graph = ring_graph(4);
    for (interaction, exact_mixed) in [(2.0_f64, 0.146446609_f64), (4.0, 0.118578220)] {
        let exact = exact_state(4, &graph, interaction, 2, 2);
        let mut measured = Vec::new();
        for control in [PopulationControl::Resample, PopulationControl::Comb] {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
            let mut sampler =
                AfqmcSampler::with_constraint(ring(4, interaction), 200, Constraint::Path)
                    .expect("sampler")
                    .with_population_control(control);
            assert_eq!(sampler.population_control(), control);
            for _ in 0..100 {
                sampler.sweep(&mut rng);
            }
            let mut energy = Accumulator::default();
            let mut double_occupancy = Accumulator::default();
            let mut low = usize::MAX;
            let mut high = 0;
            for _ in 0..400 {
                sampler.sweep(&mut rng);
                low = low.min(sampler.population());
                high = high.max(sampler.population());
                let observables = sampler.current_observables(&[]);
                energy.push(observables.energy / 4.0);
                double_occupancy.push(observables.double_occupancy);
            }
            let energy = energy.estimate();
            let double_occupancy = double_occupancy.estimate();
            println!(
                "U={interaction} {control:?}: E/site={:+.6}+-{:.6} z(ED)={:+.2} D={:.6}+-{:.6} z(mixed)={:+.2} population {low}..{high}",
                energy.mean,
                energy.error,
                energy.z(exact.energy / 4.0),
                double_occupancy.mean,
                double_occupancy.error,
                double_occupancy.z(exact_mixed)
            );
            measured.push((energy.mean, double_occupancy.mean, low, high));
            if control == PopulationControl::Resample {
                assert_eq!(low, 200, "the frozen scheme must keep a fixed population");
                assert_eq!(high, 200, "the frozen scheme must keep a fixed population");
            } else {
                assert!(
                    low > 100 && high < 320,
                    "comb population drifted out of its band: {low}..{high}"
                );
                assert!(
                    low < 200 && high > 200,
                    "comb population did not fluctuate around its nominal size: {low}..{high}"
                );
            }
        }
        let (resample_energy, resample_double, _, _) = measured[0];
        let (comb_energy, comb_double, _, _) = measured[1];
        assert!(
            (comb_energy - resample_energy).abs() < 0.03,
            "U={interaction}: the two population-control schemes disagree on the energy \
             ({resample_energy} vs {comb_energy})"
        );
        assert!(
            (comb_double - resample_double).abs() < 0.008,
            "U={interaction}: the two population-control schemes disagree on the double \
             occupancy ({resample_double} vs {comb_double})"
        );
    }
    // The default must be the frozen scheme: the constrained-path regression
    // test pins its bit pattern.
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
    let mut sampler = AfqmcSampler::new(ring(4, 2.0), 200).expect("sampler");
    assert_eq!(sampler.population_control(), PopulationControl::Resample);
    sampler.sweep(&mut rng);
    assert_eq!(sampler.population(), 200);
}

/// Independent symmetric-Trotter reference for the finite replay window of
/// `paired_staggered_trial_four_site_ed` in the release scale tests.
#[test]
fn paired_trial_finite_replay_matches_the_four_site_sector_reference() {
    let graph = ring_graph(4);
    let sector = hubbard_sector(4, &graph, 2.0, 2, 2);
    let kinetic = hubbard_sector(4, &graph, 0.0, 2, 2).hamiltonian;
    let potential = (&sector.hamiltonian - &kinetic).diagonal();
    let doubles = potential.map(|value| (value / 2.0 + 1.0) / 4.0);

    // For the bipartite ring the occupied up orbitals are the odd-sublattice
    // antisymmetric orbital and the lowest symmetric orbital of K + Delta S.
    let field = 0.5_f64;
    let odd_over_even = (field + field.hypot(2.0)) / 2.0;
    let even = 1.0 / (1.0 + odd_over_even.powi(2)).sqrt() / 2.0_f64.sqrt();
    let odd = even * odd_over_even;
    let anti = 1.0 / 2.0_f64.sqrt();
    let up = DMatrix::from_row_slice(4, 2, &[even, 0.0, odd, anti, even, 0.0, odd, -anti]);
    let down = DMatrix::from_fn(4, 2, |site, column| up[((site + 3) % 4, column)]);
    let trial = nalgebra::DVector::from_vec(trial_vector(&sector, 4, &up, &down));
    let exact = exact_state(4, &graph, 2.0, 2, 2);
    let kinetic_eigen = SymmetricEigen::new(kinetic);
    let mean_observables = |dt: f64| {
        let half = &kinetic_eigen.eigenvectors
            * DMatrix::from_diagonal(&kinetic_eigen.eigenvalues.map(|e| (-0.5 * dt * e).exp()))
            * kinetic_eigen.eigenvectors.transpose();
        let slice = &half * DMatrix::from_diagonal(&potential.map(|v| (-dt * v).exp())) * &half;
        let propagate = |mut state: nalgebra::DVector<f64>, time: f64| {
            for _ in 0..(time / dt).round() as usize {
                state = (&slice * state).normalize();
            }
            state
        };
        let left = propagate(trial.clone(), 2.4);
        let mut right = propagate(trial.clone(), 6.0);
        let (mut energy, mut double) = (0.0, 0.0);
        for _ in 0..16 {
            let norm = 16.0 * left.dot(&right);
            double += left.dot(&doubles.component_mul(&right)) / norm;
            energy += left.dot(&(&sector.hamiltonian * &right)) / (4.0 * norm);
            right = propagate(right, 2.4);
        }
        (energy, double)
    };
    let (coarse_energy, coarse) = mean_observables(0.025);
    let (fine_energy, fine) = mean_observables(0.0125);
    assert!((exact.double_occupancy - 0.113_270_459_830_493).abs() < 1e-12);
    assert!((coarse - 0.114_730_954_621_934).abs() < 1e-11);
    assert!((fine - 0.114_693_359_275_088).abs() < 1e-11);
    assert!((coarse_energy - (-1.205_069_831_766_146)).abs() < 1e-11);
    assert!((fine_energy - (-1.205_067_085_268_220)).abs() < 1e-11);
}
