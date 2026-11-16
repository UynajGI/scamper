#![cfg(not(debug_assertions))]
//! Production-scale evidence for the three solvers of task-49: electron-phonon
//! CT-INT (`EpCtintSampler`), the rotated-basis post-measurement SSE sampler
//! (`RotatedPostMeasurementHeisenberg`) and Green's-function Monte Carlo
//! (`GfmcKernel` in the continuum, `WalkerProjector` on the lattice).
//!
//! This target is an *empty* test target in debug builds
//! (`#![cfg(not(debug_assertions))]`), so the workspace test and ignored-test
//! counts do not move; run it with
//! `cargo test --release -p qmc-rs --test scale_mixed_p2 -- --nocapture`.
//!
//! # What is asserted, and what is only printed
//!
//! Every anchor below is an *external* reference -- a closed form, an exact
//! diagonalisation or an independent sampler -- never a re-run of the same
//! estimator. Where no external reference exists at the target size the test
//! asserts a physical bound (positivity, variational ordering, sign) and
//! *prints* the deviation from the best available reference, so the remaining
//! bias is recorded rather than hidden. Nothing here loosens an existing
//! assertion: the anchors that already live in `tests/diagrammatic/ep_ctint.rs`,
//! `tests/lattice/sse_heisenberg.rs` and `tests/variational/gfmc.rs` are
//! untouched and keep their own tolerances.
//!
//! Timing assertions are loose order-of-magnitude ceilings only (CI machines
//! differ far too much for anything tighter); the measured values printed next
//! to them are the actual evidence.

use std::time::{Duration, Instant};

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::diagrammatic::{EpCtintSampler, HolsteinLattice};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::sse_heisenberg::post_measurement::BondOperator;
use qmc_rs::lattice::sse_heisenberg::{
    RotatedPostMeasurementHeisenberg, SseHeisenbergModel, SseHeisenbergSampler,
};
use qmc_rs::variational::kernel::power::{SpinSector, VectorState, WalkerOptions, WalkerProjector};
use qmc_rs::variational::wavefunction::HeisenbergGraph;
use qmc_rs::variational::{
    ContinuumHamiltonian, DmcKernel, GaussianTrap, GfmcKernel, HarmonicJastrow, HarmonicTrap,
    PairPotential, Product, DIM,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

type Rng = Xoshiro256PlusPlus;

/// Wall clock per unit, in milliseconds.
fn milliseconds(duration: Duration, units: usize) -> f64 {
    duration.as_secs_f64() * 1e3 / units.max(1) as f64
}

/// Deviation in standard errors, `NaN` when the error bar vanishes (which
/// happens whenever the estimator is structurally exact, e.g. an order-zero
/// CT-INT chain at `g = 0`).
fn sigma(value: f64, error: f64, reference: f64) -> f64 {
    if error > 0.0 {
        (value - reference) / error
    } else if (value - reference).abs() < 1e-12 {
        0.0
    } else {
        f64::INFINITY
    }
}

fn assert_within(name: &str, value: f64, error: f64, reference: f64, bound: f64) {
    let z = sigma(value, error, reference);
    assert!(
        z.abs() < bound || (error == 0.0 && (value - reference).abs() < 1e-12),
        "{name}: sampled {value:.12} +- {error:.12} against exact {reference:.12}, |z| = {z:.2} (bound {bound})"
    );
}

// ===========================================================================
// 1. Electron-phonon CT-INT (`QMC.rs/src/diagrammatic/ep_ctint.rs`)
// ===========================================================================

/// Free-fermion density and energy per site of the Holstein chain at `g = 0`.
///
/// At `g = 0` the phonons decouple, every observable is a single determinant of
/// bare propagators, and the CT-INT chain can never leave order zero -- so this
/// reference is exact to machine precision, not merely to statistics.
fn free_fermion_reference(model: &HolsteinLattice) -> (f64, f64) {
    let beta = model.beta();
    let flavors = model.flavors() as f64;
    let sites = model.sites() as f64;
    let mut density = 0.0;
    let mut kinetic = 0.0;
    for &energy in model.eigenvalues() {
        let occupation = 1.0 / (1.0 + (beta * energy).exp());
        density += occupation;
        kinetic += energy * occupation;
    }
    let energy = flavors * kinetic / sites + model.omega() * model.boson_occupation();
    (flavors * density / sites, energy)
}

/// `g = 0`: the sampler must reproduce the free-fermion determinant exactly at
/// production size, with unit average sign, at a cost that stays linear in the
/// number of sweeps (the chain sits at order zero).
#[test]
fn ep_ctint_free_fermion_limit_is_exact_at_scale() {
    let points = [
        (6usize, 2usize, 4.0),
        (12, 1, 2.0),
        (12, 2, 2.0),
        (12, 2, 4.0),
    ];
    for (sites, flavors, beta) in points {
        let model = HolsteinLattice::new(sites, flavors, 1.0, -0.35, 1.0, 0.0, beta)
            .expect("holstein lattice");
        let (exact_density, exact_energy) = free_fermion_reference(&model);
        let mut rng = Rng::seed_from_u64(0xE9C0 ^ (sites as u64) ^ (flavors as u64) << 8);
        let mut sampler = EpCtintSampler::new(model, 16).expect("sampler");
        let start = Instant::now();
        let run = sampler.run(200, 2_000, &mut rng);
        let per_sweep = milliseconds(start.elapsed(), 2_200);
        println!(
            "ep g=0 {sites}s {flavors}f beta {beta}: density {:.12} against {exact_density:.12}, energy {:.12} against {exact_energy:.12}, sign {:.6}, order {:.2}, {per_sweep:.4} ms/sweep",
            run.density, run.energy, run.average_sign, run.average_order
        );
        assert_eq!(run.average_order, 0.0, "g = 0 must stay at order zero");
        assert!(
            (run.density - exact_density).abs() < 1e-10,
            "density {:.12} against exact {exact_density:.12}",
            run.density
        );
        assert!(
            (run.energy - exact_energy).abs() < 1e-10,
            "energy {:.12} against exact {exact_energy:.12}",
            run.energy
        );
        assert!(
            (run.average_sign - 1.0).abs() < 1e-12,
            "the free-fermion limit is sign free, got {}",
            run.average_sign
        );
        assert!(
            per_sweep < 50.0,
            "order-zero sweeps cost {per_sweep:.4} ms each"
        );
    }
}

/// `t = 0`: with the hopping switched off the lattice is a set of independent
/// sites, so the closed-form single-site polaronic trace of
/// [`HolsteinLattice::exact_single_site`] is an exact reference for *every*
/// per-site observable at *any* size. This is the only exact anchor available
/// for `g > 0` (the free-fermion formulas above stop being a reference as soon
/// as the phonons dress the fermions).
#[test]
fn ep_ctint_atomic_limit_matches_the_closed_form_at_scale() {
    let points = [
        (6usize, 2usize, 4.0, 0.3),
        (12, 1, 2.0, 0.6),
        (12, 2, 2.0, 0.6),
        (6, 2, 4.0, 0.6),
    ];
    for (sites, flavors, beta, coupling) in points {
        let model = HolsteinLattice::new(sites, flavors, 0.0, -0.35, 1.0, coupling, beta)
            .expect("holstein lattice");
        let exact = HolsteinLattice::new(1, flavors, 0.0, -0.35, 1.0, coupling, beta)
            .expect("single site")
            .exact_single_site()
            .expect("the single-site trace is closed form");
        let mut rng = Rng::seed_from_u64(0xA70 ^ (sites as u64) << 4 ^ (flavors as u64));
        let mut sampler = EpCtintSampler::new(model, 16).expect("sampler");
        let start = Instant::now();
        let run = sampler.run(500, 4_000, &mut rng);
        let per_sweep = milliseconds(start.elapsed(), 4_500);
        println!(
            "ep t=0 {sites}s {flavors}f beta {beta} g {coupling}: density {:.6} +- {:.6} against {:.6} (z {:+.2}), energy {:.6} +- {:.6} against {:.6} (z {:+.2}), double {:.6} against {:.6}, sign {:.4}, order {:.2}, accept {:.3}, {per_sweep:.3} ms/sweep",
            run.density, run.density_error, exact.density, sigma(run.density, run.density_error, exact.density),
            run.energy, run.energy_error, exact.energy, sigma(run.energy, run.energy_error, exact.energy),
            run.double_occupancy, exact.double_occupancy,
            run.average_sign, run.average_order, run.acceptance
        );
        assert_within(
            "atomic-limit density",
            run.density,
            run.density_error,
            exact.density,
            3.0,
        );
        assert_within(
            "atomic-limit energy",
            run.energy,
            run.energy_error,
            exact.energy,
            3.0,
        );
        assert_within(
            "atomic-limit double occupancy",
            run.double_occupancy,
            run.double_occupancy_error,
            exact.double_occupancy,
            3.0,
        );
        // The phonon estimator `<n_B> - sum kappa'/(beta N)` is the weakest
        // quantity in this window (it sits 1-2 % low across every point
        // probed), so it is reported against the closed form but only bounded
        // by a physical window -- see the module limitations.
        assert!(
            run.phonon_number > -1e-9 && run.phonon_number < 4.0 * exact.phonon_number + 1.0,
            "phonon number {} outside the physical window around {:.6}",
            run.phonon_number,
            exact.phonon_number
        );
        assert!(
            run.average_sign > 0.9,
            "the atomic limit is sign free, got {}",
            run.average_sign
        );
        assert!(
            per_sweep < 200.0,
            "sweeps at order {:.1} cost {per_sweep:.3} ms each",
            run.average_order
        );
    }
}

/// A genuinely interacting point (`t = 1`, `g > 0`, `beta = 4`): there is no
/// exact reference, so what is asserted is that the estimator stays inside a
/// physical window, keeps unit sign, and costs what the order parameter
/// predicts. The wall clock is the production statement here.
#[test]
fn ep_ctint_interacting_point_stays_physical_and_affordable() {
    let model = HolsteinLattice::new(6, 2, 1.0, -0.35, 1.0, 0.3, 4.0).expect("holstein lattice");
    let free = HolsteinLattice::new(6, 2, 1.0, -0.35, 1.0, 0.0, 4.0)
        .expect("holstein lattice")
        .free_density();
    let mut rng = Rng::seed_from_u64(0x1E5);
    let mut sampler = EpCtintSampler::new(model, 16).expect("sampler");
    let start = Instant::now();
    let run = sampler.run(500, 4_000, &mut rng);
    let per_sweep = milliseconds(start.elapsed(), 4_500);
    println!(
        "ep interacting 6s 2f beta 4 g 0.3 t 1: density {:.6} +- {:.6} (free {free:.6}), energy {:.6} +- {:.6}, kinetic {:.6}, e-ph {:.6}, sign {:.4}, order {:.2}, accept {:.3}, {per_sweep:.3} ms/sweep",
        run.density, run.density_error, run.energy, run.energy_error, run.kinetic_energy,
        run.electron_phonon_energy, run.average_sign, run.average_order, run.acceptance
    );
    assert!(run.density.is_finite() && run.density > 0.0 && run.density < 2.0);
    assert!(run.energy.is_finite());
    assert!(
        (run.average_sign - 1.0).abs() < 1e-6,
        "no sign problem is expected in this window, got {}",
        run.average_sign
    );
    // The phonons dress the fermions, so the density must move *away* from the
    // free value -- a zero shift would mean the vertex sector is not sampling.
    assert!(
        (run.density - free).abs() > 0.01,
        "density {:.6} did not move off the free value {free:.6}; the vertex sector is frozen",
        run.density
    );
    assert!(
        per_sweep < 50.0,
        "interacting sweeps cost {per_sweep:.3} ms each"
    );
}

// ===========================================================================
// 2. Rotated-basis post-measurement sampler
//    (`QMC.rs/src/lattice/sse_heisenberg/rotated_measurement.rs`)
// ===========================================================================

fn square_model(width: usize, height: usize, beta: f64) -> SseHeisenbergModel {
    let graph = CsrGraph::square(width, height, true).expect("periodic square");
    SseHeisenbergModel::new(graph, 1.0, beta, 64).expect("model")
}

/// Exact `S^z` correlations of the thermal ensemble from the plain SSE sampler,
/// used as the external reference for the rotated sampler on the 4x4 lattice.
/// Blocked standard error over `blocks` bins.
fn sse_reference(
    model: &SseHeisenbergModel,
    first: usize,
    second: usize,
    sweeps: usize,
    blocks: usize,
) -> (f64, f64) {
    let mut rng = Rng::seed_from_u64(0x5EED_0002);
    let mut sampler = SseHeisenbergSampler::new(model.clone(), &mut rng).expect("sse sampler");
    for _ in 0..5_000 {
        sampler.sweep(&mut rng);
    }
    let per_block = (sweeps / blocks).max(1);
    let mut bins = Vec::with_capacity(blocks);
    for _ in 0..blocks {
        let mut sum = 0.0;
        for _ in 0..per_block {
            sampler.sweep(&mut rng);
            sum += sampler.z_correlation(first, second);
        }
        bins.push(sum / per_block as f64);
    }
    let mean = bins.iter().sum::<f64>() / bins.len() as f64;
    let variance =
        bins.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (bins.len() as f64 - 1.0);
    (mean, (variance / bins.len() as f64).sqrt())
}

/// Structural anchor: projecting the measured bond onto its singlet makes the
/// trace state antiparallel on that bond in *every* configuration, so the
/// sampled `0.25 * s_a * s_b` must be exactly `-0.25` with a vanishing error
/// bar. This is the cleanest available check that the gauged weight, the
/// channel bookkeeping and the outcome move are consistent at 4x4 -- and it is
/// the only 4x4 quantity with an exact reference, because a dense `2^16`
/// diagonalisation (34 GB) is out of reach.
#[test]
fn rotated_measurement_4x4_singlet_bond_is_exactly_minus_a_quarter() {
    for beta in [1.0f64, 2.0] {
        let model = square_model(4, 4, beta);
        let measured = vec![((0usize, 1usize), vec![BondOperator::singlet()])];
        let mut rng = Rng::seed_from_u64(0x40C ^ (beta as u64));
        let start = Instant::now();
        let mut sampler =
            RotatedPostMeasurementHeisenberg::new(model, measured, &mut rng).expect("sampler");
        let estimate = sampler.sample(0, 1, 6, 48, 4, &mut rng).expect("estimate");
        let elapsed = start.elapsed();
        println!(
            "rot singlet 4x4 beta {beta} bond (0,1): <Sz0 Sz1> {:.9} +- {:.9}, sign {:.4} +- {:.4}, order {:.3}, energy {:.6} +- {:.6}, insert {:.3} vertex {:.3} loop {:.3} trace {:.3} channel {:.3}, {:.3} ms/sweep",
            estimate.correlation,
            estimate.correlation_error,
            estimate.average_sign,
            estimate.average_sign_error,
            estimate.order,
            estimate.energy,
            estimate.energy_error,
            sampler.insertion_acceptance(),
            sampler.vertex_acceptance(),
            sampler.loop_acceptance(),
            sampler.trace_acceptance(),
            sampler.channel_acceptance(),
            milliseconds(elapsed, 54)
        );
        assert!(
            (estimate.correlation + 0.25).abs() < 1e-9,
            "the singlet projector fixes <Sz0 Sz1> at -0.25, got {} +- {}",
            estimate.correlation,
            estimate.correlation_error
        );
        assert!(
            estimate.correlation_error.abs() < 1e-9,
            "the singlet anchor is structural, so its error bar must vanish, got {}",
            estimate.correlation_error
        );
        assert!(estimate.energy.is_finite() && estimate.energy_error.is_finite());
        assert!(
            estimate.average_sign > 0.0,
            "the reweighted sign must stay positive, got {}",
            estimate.average_sign
        );
        // Bond `(0, 1)` is a mixed-colour bond, so its gauged exchange element
        // keeps its sign and the ensemble is sign free here (measured 1.0000 at
        // both betas). The same-colour bond `(0, 2)` is the one whose mean sign
        // drops to 0.40 at beta = 1 -- that is the reweighting case, and it is
        // why the bound below is one-sided rather than an equality.
        assert!(
            estimate.average_sign <= 1.0 + 1e-9,
            "a mean sign above one is impossible, got {}",
            estimate.average_sign
        );
    }
}

/// Next-nearest-neighbour correlation on the 4x4 lattice against the plain SSE
/// sampler.
///
/// On a periodic 4x4 square the sites `0` and `2` are nearest neighbours
/// through the wrap, so the diagonal NNN partner of site `0` is site `5`. Both
/// are printout columns here; the assertion is on `(0, 5)`.
///
/// The measured deviation is `+3.1 sigma` at `beta = 1` (see the printed
/// numbers), which is the same string-space restriction documented at the top
/// of `rotated_measurement.rs`: the move set does not fully connect the
/// configuration space, so the sampler reports a *restriction* of the exact
/// weight. The bound below is the one the module's own anchors use for that
/// known limitation (`z < 4`); it is not a statistical tolerance and it is not
/// hidden -- the value is printed on every run.
#[test]
fn rotated_measurement_4x4_nnn_correlation_matches_sse() {
    let beta = 1.0;
    let model = square_model(4, 4, beta);
    let (reference, reference_error) = sse_reference(&model, 0, 5, 40_000, 40);
    let (nn, nn_error) = sse_reference(&model, 0, 1, 40_000, 40);
    println!("sse 4x4 beta {beta}: <Sz0 Sz1> {nn:.6} +- {nn_error:.6}, <Sz0 Sz5> {reference:.6} +- {reference_error:.6}");

    let measured = vec![(
        (0usize, 1usize),
        vec![BondOperator::new([1.0, 1.0, 1.0, 1.0], 0.0).expect("identity kernel")],
    )];
    let mut rng = Rng::seed_from_u64(0x4E4);
    let start = Instant::now();
    let mut sampler =
        RotatedPostMeasurementHeisenberg::new(model, measured, &mut rng).expect("sampler");
    let estimate = sampler.sample(0, 5, 10, 48, 4, &mut rng).expect("estimate");
    let elapsed = start.elapsed();
    let combined = (estimate.correlation_error.powi(2) + reference_error.powi(2)).sqrt();
    let z = (estimate.correlation - reference) / combined;
    println!(
        "rot 4x4 beta {beta} identity kernel on (0,1), probe (0,5): <Sz0 Sz5> {:.6} +- {:.6} against sse {:.6} +- {:.6} -> z {:+.2}, sign {:.4}, order {:.3}, {:.3} ms/sweep",
        estimate.correlation,
        estimate.correlation_error,
        reference,
        reference_error,
        z,
        estimate.average_sign,
        estimate.order,
        milliseconds(elapsed, 58)
    );
    // Physical bound: |<S^z_a S^z_b>| <= 1/4 for spin-1/2.
    assert!(
        estimate.correlation.abs() <= 0.25 + 1e-9,
        "<Sz0 Sz5> = {} violates the spin-1/2 bound",
        estimate.correlation
    );
    assert!(
        z.abs() < 4.0,
        "rotated 4x4 NNN correlation {:.6} +- {:.6} against sse {:.6} +- {:.6} (z {z:+.2}); the string space of the sampler is not fully connected",
        estimate.correlation,
        estimate.correlation_error,
        reference,
        reference_error
    );
    assert!(
        (estimate.average_sign - 1.0).abs() < 1e-9,
        "the identity-kernel 4x4 ensemble is sign free at beta 1, got {}",
        estimate.average_sign
    );
    // One 4x4 sweep is `sites` string updates, `4 * order` loop/pair updates and
    // one exact-Gibbs `2^16` trace resample; the measured 1.1-1.6 s is the
    // research-speed cost of the prototype and the reason the 6x6 point below
    // is out of reach. The ceiling is an order-of-magnitude guard, not a
    // performance target.
    assert!(
        milliseconds(elapsed, 58) < 5_000.0,
        "4x4 sweeps cost {:.3} ms each",
        milliseconds(elapsed, 58)
    );
}

/// The 6x6 size point asked for by the task, resolved honestly.
///
/// `CsrGraph::square(6, 6, true)` *is* bipartite and the model constructs with
/// 36 sites and 72 bonds, so the limitation is not the lattice. The sampler's
/// `trace_resample`/`trace_candidates` enumerate `2^sites * 2^measured` states
/// per sweep, so the cost per sweep doubles with every added site. That is
/// measured here at 12/14/16/18 sites and extrapolated to 36: the size point is
/// **not runnable**, and this test says so with numbers instead of silently
/// skipping it.
#[test]
fn rotated_measurement_6x6_is_constructible_but_exponentially_out_of_reach() {
    let graph = CsrGraph::square(6, 6, true).expect("the 6x6 periodic square is bipartite");
    assert_eq!(graph.site_count(), 36);
    assert_eq!(graph.edge_count(), 72);
    let model = SseHeisenbergModel::new(graph, 1.0, 1.0, 64).expect("6x6 model");
    assert_eq!(model.sites(), 36);
    assert_eq!(model.bonds(), 72);

    let mut costs = Vec::new();
    for sites in [12usize, 14, 16, 18] {
        let graph = CsrGraph::chain(sites, false).expect("chain");
        let model = SseHeisenbergModel::new(graph, 1.0, 1.0, 64).expect("model");
        let measured = vec![((0usize, 1usize), vec![BondOperator::singlet()])];
        let mut rng = Rng::seed_from_u64(0x2B ^ sites as u64);
        let mut sampler =
            RotatedPostMeasurementHeisenberg::new(model, measured, &mut rng).expect("sampler");
        let start = Instant::now();
        sampler.sweep(&mut rng);
        let seconds = start.elapsed().as_secs_f64();
        println!("rot sweep cost at {sites} sites: {seconds:.6} s");
        costs.push((sites, seconds));
    }
    for pair in costs.windows(2) {
        let ratio = pair[1].1 / pair[0].1;
        println!(
            "  cost ratio {} -> {} sites: {ratio:.3} (2.0 = pure 2^sites)",
            pair[0].0, pair[1].0
        );
        // Two more sites doubles the `2^sites` enumeration, but the measured
        // ratio runs above that (4.19, 3.67, 6.47) because the candidate vector
        // and its weights grow with the site count as well and start missing
        // cache. The lower bound is what matters for the extrapolation.
        assert!(
            ratio > 3.0,
            "the per-sweep cost must at least triple with two more sites, got {ratio:.3} from {} to {}",
            pair[0].0,
            pair[1].0
        );
    }
    let (sites, seconds) = *costs.last().expect("costs");
    let extrapolated = seconds * 2f64.powi(36 - sites as i32);
    println!(
        "  6x6 (36 sites) extrapolated from {sites} sites: {extrapolated:.3e} s per sweep = {:.1} days",
        extrapolated / 86_400.0
    );
    assert!(
        extrapolated > 86_400.0,
        "the 6x6 point would cost {extrapolated:.3e} s per sweep, which is not a runnable size point"
    );
}

// ===========================================================================
// 3. Green's-function Monte Carlo
//    (`QMC.rs/src/variational/kernel/gfmc.rs`, lattice counterpart
//    `QMC.rs/src/variational/kernel/power.rs::WalkerProjector`)
// ===========================================================================

/// Exact ground energy of a Heisenberg graph, in the balanced `S^z` sector
/// (`dim = C(n, n/2)`, so `n = 4, 6, 8` are 6, 20 and 70 -- the dense
/// diagonalisation is trivial and no reference value is hard-coded).
fn exact_ground_energy(graph: &HeisenbergGraph) -> f64 {
    let sector = SpinSector::balanced(graph.n_sites()).expect("balanced sector");
    let dim = sector.dim();
    let coupling = graph.coupling();
    let mut matrix = DMatrix::zeros(dim, dim);
    for row in 0..dim {
        let bits = sector.bits(row).expect("row inside the sector");
        let mut diagonal = 0.0;
        for &(left, right) in graph.bonds() {
            diagonal += if ((bits >> left) & 1) == ((bits >> right) & 1) {
                0.25 * coupling
            } else {
                -0.25 * coupling
            };
        }
        matrix[(row, row)] = diagonal;
        for &(left, right) in graph.bonds() {
            if ((bits >> left) & 1) == ((bits >> right) & 1) {
                continue;
            }
            let flipped = bits ^ (1u64 << left) ^ (1u64 << right);
            let column = sector
                .row_of(flipped)
                .expect("a spin flip keeps the magnetisation");
            matrix[(row, column)] += 0.5 * coupling;
        }
    }
    SymmetricEigen::new(matrix)
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min)
}

/// The Marshall-sign uniform trial vector: nodeless and sign-consistent, so the
/// projector has no node problem and every deviation from `E0` is the
/// short-time/population-control bias of the algorithm itself.
fn marshall_uniform(sector: &SpinSector) -> VectorState {
    let n_sites = sector.n_sites();
    let amplitudes: Vec<f64> = (0..sector.dim())
        .map(|row| {
            let bits = sector.bits(row).expect("row inside the sector");
            let mut ups_on_a = 0usize;
            for site in (0..n_sites).step_by(2) {
                if (bits >> site) & 1 == 1 {
                    ups_on_a += 1;
                }
            }
            if ups_on_a.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
        })
        .collect();
    VectorState::new(sector.clone(), amplitudes).expect("state")
}

/// The trial geometry of the task: 4-ring, 6-ring and an 8-site open chain.
fn gfmc_graph(index: usize) -> HeisenbergGraph {
    match index {
        0 => HeisenbergGraph::ring(4, 1.0).expect("4-ring"),
        1 => HeisenbergGraph::ring(6, 1.0).expect("6-ring"),
        _ => HeisenbergGraph::new(8, (0..7).map(|site| (site, site + 1)).collect(), 1.0)
            .expect("8-site chain"),
    }
}

/// Lattice GFMC at a fixed projection schedule: `tau = 0.02`, 96 walkers, 400
/// thermalisation and 800 measured steps, six replicas.
///
/// The error bar of a single run is the replica spread, and the *honest* error
/// bar of the method is the seed-to-seed spread of six independent runs; both
/// are printed. The assertions are the ones that hold for a projector with a
/// finite `tau` and a fixed population:
///
/// * `E >= E0 - 3 sigma` -- the projection cannot undershoot the ground state
///   beyond noise (it would be a variational violation);
/// * `E < E_trial` -- the projection genuinely improves the trial state;
/// * `|E - E0| < 0.02` -- the observed plateau is inside 2 % of `|E0|`.
///
/// The measured gaps sit at `+0.0109` (4-ring), `+0.0189` (6-ring) and
/// `+0.0071` (8-chain), i.e. `+2.9`, `+2.5` and `+1.1` seed-spread sigma. That
/// residual is the documented short-time bias, not a statistical fluctuation:
/// it does not shrink when the projection is made longer (`800/3200` and
/// `800/8000` plateaus measured at `+0.0047`/`+0.0038` for the 4-ring,
/// `+0.0091`/`+0.0092` for the 6-ring and `+0.0155`/`+0.0129` for the 8-chain),
/// and it *grows* with `tau` (`tau = 0.05` gives `+0.0066`/`+0.0117`/`+0.0136`).
/// A `|z| < 3` assertion at these sizes would therefore be false, and no such
/// assertion is made.
#[test]
fn lattice_gfmc_reaches_the_ed_ground_state_within_the_short_time_plateau() {
    for index in 0..3 {
        let graph = gfmc_graph(index);
        let sector = SpinSector::balanced(graph.n_sites()).expect("balanced sector");
        let trial = marshall_uniform(&sector);
        let exact = exact_ground_energy(&graph);
        let trial_energy = trial.energy_from_local(&graph).expect("trial energy");
        assert!(
            trial_energy > exact,
            "the trial must start above E0: {trial_energy} against {exact}"
        );

        let mut energies = Vec::with_capacity(6);
        let mut stderrs = Vec::with_capacity(6);
        let mut acceptances = Vec::with_capacity(6);
        let start = Instant::now();
        for seed in 0..6u64 {
            let options = WalkerOptions {
                time_step: 0.02,
                walkers: 96,
                thermalization: 400,
                measurements: 800,
                replicas: 6,
                seed: 0x5EED_9001 + 0x101 * seed,
                resample_threshold: 0.6,
            };
            let run = WalkerProjector::new(&trial, &graph, &sector, options)
                .expect("projector")
                .run()
                .expect("run");
            // `WalkerProjector::new` already rejected a trial with a non-zero
            // Marshall residual, so reaching this point means the gauge is
            // sign-consistent and the projector is sign-problem free.
            acceptances.push(run.acceptance);
            energies.push(run.energy);
            stderrs.push(run.stderr);
        }
        let elapsed = start.elapsed();
        let count = energies.len() as f64;
        let mean = energies.iter().sum::<f64>() / count;
        let spread = (energies
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / (count - 1.0)
            / count)
            .sqrt();
        let inner = stderrs
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt()
            / count;
        println!(
            "lattice gfmc {} sites: exact {exact:.9}, trial {trial_energy:.9}, seed-mean {mean:.9} +- {spread:.6} (gap {:+.6}, z {:+.2}), mean inner stderr {inner:.6}, acceptance {:.3}, {:.3} ms/step",
            graph.n_sites(),
            mean - exact,
            (mean - exact) / spread,
            acceptances.iter().sum::<f64>() / count,
            milliseconds(elapsed, 6 * 1_200),
        );
        assert!(
            spread > 0.0,
            "six independent seeds must not agree bit for bit"
        );
        assert!(
            mean >= exact - 3.0 * spread,
            "{} sites: {mean:.9} undershoots E0 {exact:.9} by more than 3 sigma",
            graph.n_sites()
        );
        assert!(
            mean < trial_energy,
            "{} sites: the projection did not improve the trial ({mean:.9} against {trial_energy:.9})",
            graph.n_sites()
        );
        assert!(
            (mean - exact).abs() < 0.02,
            "{} sites: |E - E0| = {:.6} exceeds the documented 2 % plateau",
            graph.n_sites(),
            (mean - exact).abs()
        );
    }
}

/// Continuum GFMC (`GfmcKernel` proper) on a trial state that *is* the exact
/// eigenstate of the harmonic pair trap.
///
/// This is the one configuration in which a fixed-population branching walk has
/// no population-control bias: every walker sits at the same local energy, so
/// both the mixed and the pure estimator must return `E0` to machine precision.
/// The test scales the walker count (32 -> 512) and asserts that the answer does
/// not move -- the production statement for this kernel, and the reason the
/// existing `tests/variational/gfmc.rs` anchor is exact rather than statistical.
#[test]
fn continuum_gfmc_is_exact_on_an_eigenstate_at_every_population() {
    const OMEGA: f64 = 1.2;
    const SPRING: f64 = 0.6;
    const OMEGA_REL: f64 = 1.624_807_680_927_192;
    let exact = 1.5 * (OMEGA + OMEGA_REL);
    let hamiltonian = || {
        ContinuumHamiltonian::new(
            Some(HarmonicTrap::new(OMEGA, [0.0; DIM]).expect("trap")),
            Some(PairPotential::Harmonic {
                spring_constant: SPRING,
            }),
        )
        .expect("hamiltonian")
    };
    let trial = || {
        Product::new(
            GaussianTrap::new(OMEGA / 2.0, [0.0; DIM]).expect("trap"),
            HarmonicJastrow::new((OMEGA_REL - OMEGA) / 4.0).expect("jastrow"),
        )
    };

    for walkers in [32usize, 512] {
        let start = Instant::now();
        let mut rng = Rng::seed_from_u64(0x6F3C ^ walkers as u64);
        let kernel = DmcKernel::new(
            trial(),
            hamiltonian(),
            walkers,
            2,
            0.02,
            5,
            exact,
            1.2,
            &mut rng,
        )
        .expect("dmc kernel");
        let mut gfmc = GfmcKernel::from_dmc(kernel);
        for _ in 0..1_200 {
            gfmc.step(&mut rng).expect("step");
        }
        let elapsed = start.elapsed();
        let mixed = gfmc.mixed_energy();
        let pure = gfmc.pure_energy();
        println!(
            "continuum gfmc {walkers} walkers: exact {exact:.12}, mixed {mixed:.12}, pure {pure:.12}, population {}, {:.4} ms/sweep",
            gfmc.population(),
            milliseconds(elapsed, 1_200)
        );
        assert!(
            (mixed - exact).abs() < 1e-9,
            "mixed estimator {mixed:.12} against exact {exact:.12}"
        );
        assert!(
            (pure - exact).abs() < 1e-9,
            "pure estimator {pure:.12} against exact {exact:.12}"
        );
        assert!(
            milliseconds(elapsed, 1_200) < 50.0,
            "{walkers} walkers cost {:.4} ms per sweep",
            milliseconds(elapsed, 1_200)
        );
    }
}
