//! Power-method (projection) kernels on the Heisenberg lattice.
//!
//! What each check is worth:
//!
//! * `two_site_projector_reproduces_singlet_and_triplet` — the smallest
//!   problem there is (S^z = 0 sector of two spins, a 2 x 2 matrix) against
//!   the hand values E0 = -0.75 and E1 = +0.25. It pins the operator
//!   convention (diagonal +-J/4, off-diagonal J/2) and the deflation.
//! * `four_ring_matches_dense_ed` — the 4-site ring against a dense
//!   diagonalisation written in this file, so the sparse projector is checked
//!   against an independent implementation instead of against itself.
//! * `local_energy_agrees_with_the_rvb_implementation` — the projector's
//!   local energy against `RvbWavefunction::local_energy`, and the Rayleigh
//!   quotient against the local-energy weighted mean.
//! * `monte_carlo_estimator_matches_the_variational_energy` — the Metropolis
//!   `Sum w E_L / Sum w` estimator against the exact Rayleigh quotient of the
//!   same trial vector (and a zero-variance check at an exact eigenvector).
//! * `walker_projection_improves_a_variational_trial` — the weighted-walker
//!   power method on the 6-site ring with the RVB trial: the mixed estimator
//!   must beat the trial energy and approach the exact ground state as the
//!   time step shrinks.
//! * `shift_and_step_budget` — measured lambda/k sensitivity, printed.
//! * `marshall_guards` — the sign-problem guard rails.
//!
//! Nothing here needs a release build; every problem is at most 20
//! configurations wide.

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::variational::kernel::power::{
    bipartition, norm, normalised_overlap, sample_energy, PowerProjector, SampleOptions,
    SpinSector, VectorState, WalkerOptions, WalkerProjector,
};
use qmc_rs::variational::wavefunction::{HeisenbergGraph, RvbWavefunction};
use qmc_rs::variational::VariationalError;

/// Tight tolerance for the exact (dense) part of the checks.
const EXACT_TOL: f64 = 1e-10;
/// Tolerance on normalised overlaps of deflated vectors.
const OVERLAP_TOL: f64 = 1e-9;

#[test]
fn two_site_projector_reproduces_singlet_and_triplet() {
    let graph = HeisenbergGraph::ring(2, 1.0).expect("two-site ring");
    let sector = SpinSector::balanced(2).expect("S^z = 0 sector");
    assert_eq!(
        sector.dim(),
        2,
        "two spins have a two-dimensional S^z = 0 sector"
    );
    let spectrum = dense_spectrum(&graph);
    // Hand values: H = [[-1/4, 1/2], [1/2, -1/4]].
    assert!((spectrum[0] + 0.75).abs() < 1e-12, "E0 = {}", spectrum[0]);
    assert!((spectrum[1] - 0.25).abs() < 1e-12, "E1 = {}", spectrum[1]);

    let rvb = RvbWavefunction::ring(2).expect("RVB on two sites");
    let start = start_vector(&sector, &rvb);
    let lambda = PowerProjector::safe_lambda(&graph, 0.5).expect("shift");
    let projector = PowerProjector::new(&graph, &sector, lambda).expect("projector");

    let variational = projector.rayleigh(&start).expect("rayleigh");
    assert!(
        variational >= spectrum[0] - 1e-12,
        "Rayleigh quotient {variational} must not fall below E0 {}",
        spectrum[0]
    );

    let ground = projector.project(&start, 200, &[]).expect("ground state");
    assert!(
        ground.error(spectrum[0]).abs() < 1e-12,
        "ground energy {} vs {}",
        ground.energy,
        spectrum[0]
    );
    assert!(
        ground.residual < 1e-12,
        "ground residual {}",
        ground.residual
    );
    assert!(
        ground.variance < 1e-24,
        "ground variance {}",
        ground.variance
    );
    // Singlet: the two amplitudes are opposite.
    assert!(
        ground.amplitudes[0] * ground.amplitudes[1] < 0.0,
        "singlet amplitudes {:?}",
        ground.amplitudes
    );
    assert!((ground.amplitudes[0].abs() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);

    let excited = projector
        .project(&start, 200, std::slice::from_ref(&ground.amplitudes))
        .expect("excited state");
    assert!(
        excited.error(spectrum[1]).abs() < 1e-12,
        "excited energy {} vs {}",
        excited.energy,
        spectrum[1]
    );
    assert!(
        excited.max_overlap < 1e-12,
        "deflated overlap {}",
        excited.max_overlap
    );
    assert!(
        excited.residual < 1e-12,
        "excited residual {}",
        excited.residual
    );
    // Triplet m = 0: the two amplitudes are equal.
    assert!(
        excited.amplitudes[0] * excited.amplitudes[1] > 0.0,
        "triplet amplitudes {:?}",
        excited.amplitudes
    );
    let overlap = normalised_overlap(&ground.amplitudes, &excited.amplitudes).expect("overlap");
    assert!(overlap.abs() < 1e-12, "| <psi1|psi0> | = {}", overlap.abs());

    println!(
        "two-site: E0 = {:.15} (exact {:.15}), E1 = {:.15} (exact {:.15}), |overlap| = {:.3e}",
        ground.energy,
        spectrum[0],
        excited.energy,
        spectrum[1],
        overlap.abs()
    );
}

#[test]
fn four_ring_matches_dense_ed() {
    let graph = ring(4);
    let sector = SpinSector::balanced(4).expect("S^z = 0 sector");
    assert_eq!(sector.dim(), 6, "C(4, 2) = 6 configurations");
    let spectrum = dense_spectrum(&graph);
    assert!((spectrum[0] + 2.0).abs() < 1e-12, "E0 = {}", spectrum[0]);
    assert!((spectrum[1] + 1.0).abs() < 1e-12, "E1 = {}", spectrum[1]);

    let rvb = RvbWavefunction::ring(4).expect("RVB ring");
    let start = start_vector(&sector, &rvb);
    let lambda = PowerProjector::safe_lambda(&graph, 0.5).expect("shift");
    let projector = PowerProjector::new(&graph, &sector, lambda).expect("projector");
    assert!(
        projector.rayleigh(&start).expect("rayleigh") >= spectrum[0] - 1e-12,
        "the trial energy must not beat the exact ground state"
    );

    let ground = projector.project(&start, 400, &[]).expect("ground state");
    assert!(
        ground.error(spectrum[0]).abs() < EXACT_TOL,
        "ground energy {} vs {} (residual {})",
        ground.energy,
        spectrum[0],
        ground.residual
    );
    assert!(
        ground.variance < 1e-20,
        "ground variance {}",
        ground.variance
    );

    let excited = projector
        .project(&start, 400, std::slice::from_ref(&ground.amplitudes))
        .expect("excited state");
    assert!(
        excited.error(spectrum[1]).abs() < EXACT_TOL,
        "excited energy {} vs {}",
        excited.energy,
        spectrum[1]
    );
    let overlap = normalised_overlap(&ground.amplitudes, &excited.amplitudes).expect("overlap");
    assert!(
        overlap.abs() < OVERLAP_TOL,
        "| <psi1|psi0> | = {}",
        overlap.abs()
    );

    println!(
        "four-ring: E0 = {:.15} (exact {:.15}), E1 = {:.15} (exact {:.15}), |overlap| = {:.3e}, \
         residual = {:.3e}",
        ground.energy,
        spectrum[0],
        excited.energy,
        spectrum[1],
        overlap.abs(),
        excited.residual
    );
}

#[test]
fn local_energy_agrees_with_the_rvb_implementation() {
    for n_sites in [2usize, 4, 6] {
        let graph = ring(n_sites);
        let sector = SpinSector::balanced(n_sites).expect("S^z = 0 sector");
        let rvb = RvbWavefunction::ring(n_sites).expect("RVB ring");
        let state = VectorState::from_trial(sector.clone(), &rvb).expect("project the trial");
        let lambda = PowerProjector::safe_lambda(&graph, 0.5).expect("shift");
        let projector = PowerProjector::new(&graph, &sector, lambda).expect("projector");
        let spectrum = dense_spectrum(&graph);

        let mut nodes = 0usize;
        for row in 0..sector.dim() {
            let config = sector.config(row).expect("row inside the sector");
            let mine = projector
                .local_energy(state.amplitudes(), row)
                .expect("local energy");
            let theirs = rvb.local_energy(&config, &graph);
            match (mine, theirs) {
                (None, Err(_)) => nodes += 1,
                (Some(ours), Ok(reference)) => assert!(
                    (ours - reference).abs() < 1e-12,
                    "{n_sites} sites, row {row}: {ours} vs {reference}"
                ),
                (ours, reference) => panic!(
                    "{n_sites} sites, row {row}: node disagreement {ours:?} vs {reference:?}"
                ),
            }
        }

        let rayleigh = projector.rayleigh(state.amplitudes()).expect("rayleigh");
        let weighted = state.energy_from_local(&graph).expect("weighted mean");
        assert!(
            (rayleigh - weighted).abs() < 1e-12,
            "{n_sites} sites: Rayleigh {rayleigh} vs local-energy mean {weighted}"
        );
        assert!(
            rayleigh >= spectrum[0] - 1e-12,
            "{n_sites} sites: variational energy {rayleigh} below E0 {}",
            spectrum[0]
        );
        println!(
            "{n_sites}-ring trial: E_var = {:.12} (E0 = {:.12}, gap {:+.3e}), nodes = {nodes}/{}",
            rayleigh,
            spectrum[0],
            rayleigh - spectrum[0],
            sector.dim()
        );
    }
}

#[test]
fn monte_carlo_estimator_matches_the_variational_energy() {
    let graph = ring(4);
    let sector = SpinSector::balanced(4).expect("S^z = 0 sector");
    let spectrum = dense_spectrum(&graph);
    let rvb = RvbWavefunction::ring(4).expect("RVB ring");
    let start = start_vector(&sector, &rvb);
    let lambda = PowerProjector::safe_lambda(&graph, 0.5).expect("shift");
    let projector = PowerProjector::new(&graph, &sector, lambda).expect("projector");

    // (a) An exact eigenvector has a constant local energy: the estimator must
    // return E0 with (numerically) zero variance, which is the strongest
    // possible statement about the chain's stationary distribution.
    let ground = projector.project(&start, 400, &[]).expect("ground state");
    let exact_state =
        VectorState::new(sector.clone(), ground.amplitudes.clone()).expect("exact state");
    let options = SampleOptions {
        walkers: 32,
        thermalization: 40,
        measurements: 80,
        replicas: 4,
        seed: 0x5EED_9001,
    };
    let exact = sample_energy(&exact_state, &sector, &graph, &options).expect("sampled energy");
    assert!(
        exact.error(spectrum[0]).abs() < 1e-9,
        "exact-state energy {} vs {}",
        exact.energy,
        spectrum[0]
    );
    assert!(
        exact.variance.sqrt() < 1e-9,
        "an eigenvector has zero local-energy variance, got {}",
        exact.variance.sqrt()
    );

    // (b) An imperfect (but sign-consistent) trial: the chain samples |psi|^2,
    // so the mean local energy is the Rayleigh quotient of that trial.
    let trial = VectorState::new(sector.clone(), start.clone()).expect("trial state");
    let reference = projector.rayleigh(&start).expect("rayleigh");
    let loose = SampleOptions {
        walkers: 32,
        thermalization: 100,
        measurements: 200,
        replicas: 6,
        seed: 0x5EED_9002,
    };
    let sampled = sample_energy(&trial, &sector, &graph, &loose).expect("sampled energy");
    let z = sampled.z_score(reference);
    assert!(
        z.abs() < 4.0,
        "MC mean {} vs Rayleigh {} (z = {z})",
        sampled.energy,
        reference
    );
    println!(
        "sample_energy: exact eigenstate E = {:.12} (variance {:.1e}), imperfect trial E = {:.12} \
         vs Rayleigh {:.12} (z = {z:+.2}, acceptance {:.3})",
        exact.energy,
        exact.variance.sqrt(),
        sampled.energy,
        reference,
        sampled.acceptance
    );
}

#[test]
fn walker_projection_improves_a_variational_trial() {
    // 6-site ring with a deliberately crude but nodeless trial: every
    // amplitude has unit magnitude in the gauged basis, so the trial energy
    // sits far above the ground state and the projection has real work to do.
    let graph = ring(6);
    let sector = SpinSector::balanced(6).expect("S^z = 0 sector");
    assert_eq!(sector.dim(), 20, "C(6, 3) = 20 configurations");
    let spectrum = dense_spectrum(&graph);
    let exact = spectrum[0];
    assert!((exact + 2.802_775_637_732).abs() < 1e-9, "E0 = {exact}");

    let trial = marshall_uniform(&sector);
    let lambda = PowerProjector::safe_lambda(&graph, 0.5).expect("shift");
    let reference = PowerProjector::new(&graph, &sector, lambda)
        .expect("projector")
        .rayleigh(trial.amplitudes())
        .expect("rayleigh");
    assert!(
        reference > exact + 0.5,
        "the crude trial should sit well above E0: {reference} vs {exact}"
    );

    let total_steps = 400 + 800;
    let mut best = f64::INFINITY;
    for &time_step in &[0.10f64, 0.05, 0.02] {
        let options = WalkerOptions {
            time_step,
            walkers: 96,
            thermalization: 400,
            measurements: 800,
            replicas: 6,
            seed: 0x5EED_9001,
            resample_threshold: 0.6,
        };
        let projector = WalkerProjector::new(&trial, &graph, &sector, options)
            .expect("the Marshall-uniform trial is nodeless and sign-consistent");
        assert_eq!(projector.marshall_residual().expect("residual"), 0);
        let run = projector.run().expect("walker run");
        assert!(
            run.energy < reference,
            "tau = {time_step}: projection ({}) must improve on the trial ({reference})",
            run.energy
        );
        assert!(
            run.energy >= exact - 4.0 * run.stderr,
            "tau = {time_step}: {} is more than 4 sigma below E0 {exact}",
            run.energy
        );
        if time_step <= 0.02 {
            assert!(
                run.z_score(exact).abs() < 3.0,
                "tau = {time_step}: E = {} is {} sigma from E0 = {exact}",
                run.energy,
                run.z_score(exact)
            );
        }
        println!(
            "6-ring walker: tau = {time_step:.3} (beta = {:.2}), E = {:.12}, stderr = {:.2e}, \
             z = {:+.2}, acceptance = {:.3}, resamples = {}, ESS = {:.2}",
            time_step * total_steps as f64,
            run.energy,
            run.stderr,
            run.z_score(exact),
            run.acceptance,
            run.resamples,
            run.ess_fraction
        );
        best = best.min(run.energy);
    }
    assert!(
        best - exact < 2.0e-2,
        "the smallest time step should approach E0 = {exact}, best {best}"
    );

    // 4-site ring with a perturbed but sign-consistent trial: the projection
    // must recover E0 = -2 from a state that is not an eigenvector.
    let small = ring(4);
    let small_sector = SpinSector::balanced(4).expect("sector");
    let small_spectrum = dense_spectrum(&small);
    let small_rvb = RvbWavefunction::ring(4).expect("RVB ring");
    let small_start = start_vector(&small_sector, &small_rvb);
    let small_lambda = PowerProjector::safe_lambda(&small, 0.5).expect("shift");
    let exact_projector =
        PowerProjector::new(&small, &small_sector, small_lambda).expect("projector");
    let ground = exact_projector
        .project(&small_start, 400, &[])
        .expect("ground state");
    let perturbed: Vec<f64> = ground
        .amplitudes
        .iter()
        .enumerate()
        .map(|(row, amplitude)| amplitude * (1.0 + 0.30 * ((row as f64) * 2.3 + 0.7).sin()))
        .collect();
    let trial = VectorState::new(small_sector.clone(), perturbed).expect("trial state");
    let reference = exact_projector
        .rayleigh(trial.amplitudes())
        .expect("rayleigh");
    assert!(
        reference > small_spectrum[0],
        "the perturbed state must sit above E0"
    );
    let options = WalkerOptions {
        time_step: 0.01,
        walkers: 32,
        thermalization: 100,
        measurements: 200,
        replicas: 4,
        seed: 0x5EED_9003,
        resample_threshold: 0.6,
    };
    let projector =
        WalkerProjector::new(&trial, &small, &small_sector, options).expect("projector");
    let run = projector.run().expect("walker run");
    assert!(
        run.energy < reference,
        "projection ({}) must beat the trial energy {reference}",
        run.energy
    );
    assert!(
        run.energy >= small_spectrum[0] - 4.0 * run.stderr,
        "{} is more than 4 sigma below E0 {}",
        run.energy,
        small_spectrum[0]
    );
    println!(
        "4-ring walker: trial E_var = {reference:.12}, projected E = {:.12}, stderr = {:.2e}, \
         z = {:+.2}, acceptance = {:.3}",
        run.energy,
        run.stderr,
        run.z_score(small_spectrum[0]),
        run.acceptance
    );
}

#[test]
fn shift_and_step_budget() {
    let graph = ring(4);
    let sector = SpinSector::balanced(4).expect("S^z = 0 sector");
    let spectrum = dense_spectrum(&graph);
    let rvb = RvbWavefunction::ring(4).expect("RVB ring");
    let start = start_vector(&sector, &rvb);
    let bound = PowerProjector::spectral_bound(&graph);
    assert!((bound - 3.0).abs() < 1e-12, "Gershgorin bound {bound}");

    let mut ground_errors = Vec::new();
    for &margin in &[0.5f64, 2.0, 10.0] {
        let lambda = PowerProjector::safe_lambda(&graph, margin).expect("shift");
        let projector = PowerProjector::new(&graph, &sector, lambda).expect("projector");
        for &steps in &[5usize, 20, 100] {
            let ground = projector.project(&start, steps, &[]).expect("ground state");
            let excited = projector
                .project(&start, steps, std::slice::from_ref(&ground.amplitudes))
                .expect("excited state");
            println!(
                "lambda = {lambda:.2} (bound + {margin}), k = {steps:3}: |dE0| = {:.3e}, |dE1| = \
                 {:.3e}",
                ground.error(spectrum[0]).abs(),
                excited.error(spectrum[1]).abs()
            );
            ground_errors.push((margin, steps, ground.error(spectrum[0]).abs()));
        }
    }
    // More steps never hurt, and a larger shift is never faster.
    for &margin in &[0.5f64, 2.0, 10.0] {
        let short = ground_errors
            .iter()
            .find(|(m, k, _)| *m == margin && *k == 5)
            .expect("entry")
            .2;
        let long = ground_errors
            .iter()
            .find(|(m, k, _)| *m == margin && *k == 100)
            .expect("entry")
            .2;
        assert!(
            long <= short + 1e-15,
            "more steps must not increase the error ({margin})"
        );
    }
    let at_five: Vec<f64> = ground_errors
        .iter()
        .filter(|(_, k, _)| *k == 5)
        .map(|(_, _, e)| *e)
        .collect();
    assert!(
        at_five[0] <= at_five[1] && at_five[1] <= at_five[2],
        "a larger shift must not converge faster: {at_five:?}"
    );
}

#[test]
fn marshall_guards() {
    // Bipartition of a ring is the even/odd parity split.
    let graph = ring(4);
    assert_eq!(bipartition(&graph), Some(vec![1, -1, 1, -1]));
    // A triangle is not bipartite.
    let triangle = HeisenbergGraph::new(3, vec![(0, 1), (1, 2), (0, 2)], 1.0).expect("triangle");
    assert_eq!(bipartition(&triangle), None);

    let sector = SpinSector::balanced(2).expect("sector");
    let two = HeisenbergGraph::ring(2, 1.0).expect("two-site ring");
    let rvb = RvbWavefunction::ring(2).expect("RVB ring");

    // The RVB ring is in the Marshall gauge.
    let projector = WalkerProjector::new(&rvb, &two, &sector, WalkerOptions::default())
        .expect("the RVB singlet is sign-consistent");
    assert_eq!(projector.marshall_residual().expect("residual"), 0);
    assert!(projector.max_parallel_diagonal() >= -0.25 - 1e-12);

    // The m = 0 triplet (1, 1)/sqrt(2) is not: its two amplitudes share a sign
    // while the Marshall phase alternates. Refuse it instead of biasing.
    let triplet = VectorState::new(sector.clone(), vec![1.0, 1.0]).expect("triplet");
    let error = expect_error(
        WalkerProjector::new(&triplet, &two, &sector, WalkerOptions::default()),
        "the triplet is outside the Marshall gauge",
    );
    assert!(
        error.to_string().contains("Marshall"),
        "unexpected error: {error}"
    );

    // A shift below the spectral bound is rejected.
    let low = expect_error(
        PowerProjector::new(&two, &sector, 0.1),
        "shift below the spectral bound",
    );
    assert!(
        low.to_string().contains("spectral bound"),
        "unexpected error: {low}"
    );

    // A time step that would make the diagonal weight negative is rejected.
    let long_step = WalkerOptions {
        time_step: 3.0,
        ..Default::default()
    };
    let error = expect_error(
        WalkerProjector::new(&rvb, &two, &sector, long_step),
        "time step too large",
    );
    assert!(
        error.to_string().contains("time_step"),
        "unexpected error: {error}"
    );

    // A non-bipartite graph has no Marshall gauge.
    let odd_sector = SpinSector::balanced(4).expect("sector");
    let big_triangle = HeisenbergGraph::new(4, vec![(0, 1), (1, 2), (2, 0), (2, 3)], 1.0)
        .expect("triangle plus a tail");
    let four_rvb = RvbWavefunction::ring(4).expect("RVB ring");
    let error = expect_error(
        WalkerProjector::new(
            &four_rvb,
            &big_triangle,
            &odd_sector,
            WalkerOptions::default(),
        ),
        "no Marshall gauge on an odd cycle",
    );
    assert!(
        error.to_string().contains("bipartite"),
        "unexpected error: {error}"
    );

    // An odd site count has no balanced sector.
    assert!(SpinSector::balanced(3).is_err());
    // One replica cannot give an error bar.
    let one_replica = SampleOptions {
        replicas: 1,
        ..Default::default()
    };
    let rvb_state = VectorState::from_trial(sector.clone(), &rvb).expect("state");
    assert!(sample_energy(&rvb_state, &sector, &two, &one_replica).is_err());
}

#[test]
fn synthetic_start_is_normalised_and_non_zero() {
    let sector = SpinSector::balanced(4).expect("sector");
    let rvb = RvbWavefunction::ring(4).expect("RVB ring");
    let start = start_vector(&sector, &rvb);
    assert!((norm(&start) - 1.0).abs() < 1e-12);
    assert!(start.iter().all(|value| value.is_finite()));
    assert!(start.iter().any(|value| *value != 0.0));
}

/// Nodeless trial with unit magnitude and the Marshall sign `(-1)^{n_A}`.
///
/// This is the crudest state that still satisfies the sign rule on a ring, so
/// it is a good stress test for the walker projection: it is far from any
/// eigenvector, yet every amplitude is non-zero and the signs are consistent.
fn marshall_uniform(sector: &SpinSector) -> VectorState {
    let n_sites = sector.n_sites();
    let amplitudes: Vec<f64> = (0..sector.dim())
        .map(|row| {
            let bits = sector.bits(row).expect("row inside the sector");
            let mut ups = 0usize;
            for site in (0..n_sites).step_by(2) {
                if (bits >> site) & 1 == 1 {
                    ups += 1;
                }
            }
            if ups.is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
        })
        .collect();
    VectorState::new(sector.clone(), amplitudes).expect("state")
}

/// Unwrap the error message of a constructor that must refuse its arguments.
fn expect_error<T>(result: Result<T, VariationalError>, what: &str) -> String {
    match result {
        Ok(_) => panic!("expected an error: {what}"),
        Err(error) => format!("{error}"),
    }
}

/// Ring graph with `n_sites` sites and unit coupling.
fn ring(n_sites: usize) -> HeisenbergGraph {
    HeisenbergGraph::ring(n_sites, 1.0).expect("ring graph")
}

/// Diagonal element `Sum_b J s_i s_j / 4` of the configuration `bits`.
fn diagonal_energy(graph: &HeisenbergGraph, bits: u64) -> f64 {
    let coupling = graph.coupling();
    graph
        .bonds()
        .iter()
        .map(|&(left, right)| {
            let same = ((bits >> left) & 1) == ((bits >> right) & 1);
            if same {
                0.25 * coupling
            } else {
                -0.25 * coupling
            }
        })
        .sum()
}

/// Dense Hamiltonian of the balanced sector together with its basis.
fn dense_hamiltonian(graph: &HeisenbergGraph) -> (DMatrix<f64>, SpinSector) {
    let sector = SpinSector::balanced(graph.n_sites()).expect("balanced sector");
    let dim = sector.dim();
    let mut matrix = DMatrix::zeros(dim, dim);
    for row in 0..dim {
        let bits = sector.bits(row).expect("row inside the sector");
        matrix[(row, row)] = diagonal_energy(graph, bits);
        for &(left, right) in graph.bonds() {
            if ((bits >> left) & 1) == ((bits >> right) & 1) {
                continue;
            }
            let flipped = bits ^ (1u64 << left) ^ (1u64 << right);
            let column = sector
                .row_of(flipped)
                .expect("a spin flip keeps the magnetisation");
            matrix[(row, column)] += 0.5 * graph.coupling();
        }
    }
    (matrix, sector)
}

/// Sorted eigenvalues of the balanced sector.
fn dense_spectrum(graph: &HeisenbergGraph) -> Vec<f64> {
    let (matrix, _sector) = dense_hamiltonian(graph);
    let eigen = SymmetricEigen::new(matrix);
    let mut values: Vec<f64> = eigen.eigenvalues.iter().copied().collect();
    values.sort_by(|left, right| left.partial_cmp(right).expect("finite eigenvalues"));
    values
}

/// Deterministic, symmetry-breaking unit vector in the Marshall gauge.
///
/// The signs come from the RVB trial (which follows `(-1)^{n_A}` on a ring);
/// the positive, row-dependent tilt breaks every lattice symmetry so the
/// vector has a non-zero overlap with the ground state *and* the first excited
/// state, which a symmetric start would not.
fn start_vector(sector: &SpinSector, trial: &RvbWavefunction) -> Vec<f64> {
    let mut vector: Vec<f64> = (0..sector.dim())
        .map(|row| {
            let config = sector.config(row).expect("row inside the sector");
            let amplitude = trial.amplitude(&config).unwrap_or(0.0);
            let tilt = 1.0 + 0.37 * ((row as f64) * 1.7 + 0.4).sin();
            amplitude * tilt
        })
        .collect();
    let length = norm(&vector);
    assert!(length > 0.0, "the start vector must not vanish");
    for value in vector.iter_mut() {
        *value /= length;
    }
    vector
}
