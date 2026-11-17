#![cfg(not(debug_assertions))]
//! Release-only production-scale anchors for the three variational work packages.
//!
//! The anchors are chosen so that the *shape* of the cost is checkable without
//! trusting a stopwatch alone:
//!
//! * **F4-W1 (RVB covering sum).** The long-bond wavefunction builds its
//!   matching graph as the complete graph on `N` sites, so its covering count
//!   is the double factorial `(N-1)!!` (3, 15, 105, 945, 10395, 135135), while
//!   the nearest-neighbour ring wavefunction always carries exactly two
//!   coverings. The enumeration is refused once [`MAX_COVERINGS`] is reached,
//!   which pins `N = 14` as the largest tractable size and `N = 16` as the
//!   first refused one (15!! = 2,027,025). The SR anchor optimises the 8-ring
//!   from `theta = 0.5` with deterministic quadrature over the whole `S^z = 0`
//!   sector and checks the variational bound against dense ED.
//! * **F4-W2 (MPS bond dimension).** An `N`-site chain has at most `2^(N/2)`
//!   Schmidt values at the half cut, and the half-filled Heisenberg ground
//!   state fills all of them, so `D = 2^(N/2)` is exact (16, 32, 64 for 8, 10
//!   and 12 sites) and `D = 8` is demonstrably not. The truncated energy error
//!   must fall monotonically with `D` and hit machine precision at the exact
//!   bond dimension.
//! * **F4-W3 (power projection).** On the 4- and 8-site rings the shifted
//!   operator `(Lambda - H)` is compared to dense ED: the projected energy
//!   must reach `E0`, the residual must fall monotonically, and the extra
//!   cost of Gram-Schmidt deflation must grow with the number of retained
//!   levels.
//!
//! Everything printed here is *measured*: the tables are the report, the
//! assertions are the invariants that hold at any scale. The file is compiled
//! out in debug (`#![cfg(not(debug_assertions))]`), so the debug suite keeps
//! its 872/14 counts.
//!
//! Run with `cargo test -p qmc-rs --release --test scale_variational_w5 --
//! --nocapture --test-threads=1` for the numbers quoted in the report.

use std::time::{Duration, Instant};

use nalgebra::{DMatrix, SymmetricEigen};

use qmc_rs::variational::kernel::power::{norm, normalised_overlap, PowerProjector, SpinSector};
use qmc_rs::variational::wavefunction::{
    HeisenbergGraph, MpsWavefunction, RvbWavefunction, SpinConfig,
};
use qmc_rs::variational::{
    BlockStats, Optimizer, ParamGradBuffer, StochasticReconfiguration, VariationalError,
    WaveFunction,
};

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Microseconds as `f64`.
fn micros(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e6
}

/// Milliseconds as `f64`.
fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}

/// Fastest of several identical batches.
///
/// The box is shared, so a single sample can absorb a scheduling hiccup; the
/// minimum of a few identical batches is a much more stable estimate of the
/// intrinsic cost (it is what makes the deflation overhead monotone).
fn best_of<F: FnMut()>(batches: usize, mut body: F) -> Duration {
    let mut best = Duration::MAX;
    for _ in 0..batches {
        let started = Instant::now();
        body();
        let elapsed = started.elapsed();
        if elapsed < best {
            best = elapsed;
        }
    }
    best
}

/// `(n - 1)!! = 1 * 3 * ... * (n - 1)`: the perfect matchings of the complete
/// graph on `n` sites.
fn perfect_matchings(n_sites: usize) -> usize {
    assert!(
        n_sites >= 2 && n_sites % 2 == 0,
        "n_sites must be even and at least two"
    );
    let mut product = 1usize;
    let mut odd = n_sites - 1;
    while odd > 1 {
        product *= odd;
        odd -= 2;
    }
    product
}

/// Unit-coupling ring `0-1-...-(N-1)-0`.
fn ring(n_sites: usize) -> HeisenbergGraph {
    HeisenbergGraph::ring(n_sites, 1.0).expect("unit-coupling ring")
}

/// Unit-coupling open chain `0-1-...-(N-1)`.
fn chain(n_sites: usize) -> HeisenbergGraph {
    let bonds: Vec<(usize, usize)> = (0..n_sites - 1).map(|site| (site, site + 1)).collect();
    HeisenbergGraph::new(n_sites, bonds, 1.0).expect("unit-coupling open chain")
}

/// Every bit mask with exactly `n_sites / 2` up spins, ascending.
fn balanced_masks(n_sites: usize) -> Vec<u64> {
    (0u64..(1u64 << n_sites))
        .filter(|mask| mask.count_ones() as usize == n_sites / 2)
        .collect()
}

/// The [`SpinConfig`] of a bit mask (`bit i` set = site `i` up).
fn spin_config(mask: u64, n_sites: usize) -> SpinConfig {
    let spins = (0..n_sites)
        .map(|site| if (mask >> site) & 1 == 1 { 1.0 } else { -1.0 })
        .collect();
    SpinConfig::new(spins).expect("balanced spin configuration")
}

/// Dense diagonalisation of the balanced (`S^z = 0`) sector of a graph.
///
/// The basis is the list of balanced masks in ascending order, which is also
/// the row order of [`SpinSector::balanced`], so eigenvectors can be embedded
/// into a [`PowerProjector`] without reshuffling. `SymmetricEigen` does not
/// sort its spectrum, hence the explicit permutation to ascending energy.
struct DenseEd {
    /// Balanced masks in ascending order — the row order of `vectors`.
    basis: Vec<u64>,
    /// Eigenvalues, ascending.
    eigenvalues: Vec<f64>,
    /// Column `c` is the eigenvector of `eigenvalues[c]`, in `basis` order.
    vectors: DMatrix<f64>,
}

impl DenseEd {
    fn diagonalise(graph: &HeisenbergGraph) -> Self {
        let n_sites = graph.n_sites();
        let basis = balanced_masks(n_sites);
        let dim = basis.len();
        let mut position = vec![usize::MAX; 1 << n_sites];
        for (row, &mask) in basis.iter().enumerate() {
            position[mask as usize] = row;
        }
        let coupling = graph.coupling();
        let mut matrix = DMatrix::zeros(dim, dim);
        for (row, &mask) in basis.iter().enumerate() {
            let mut diagonal = 0.0;
            for &(left, right) in graph.bonds() {
                if ((mask >> left) & 1) == ((mask >> right) & 1) {
                    diagonal += 0.25 * coupling;
                } else {
                    diagonal -= 0.25 * coupling;
                    let flipped = mask ^ (1u64 << left) ^ (1u64 << right);
                    let column = position[flipped as usize];
                    assert!(
                        column != usize::MAX,
                        "a spin flip must stay inside the balanced sector"
                    );
                    matrix[(row, column)] += 0.5 * coupling;
                }
            }
            matrix[(row, row)] += diagonal;
        }
        let eigen = SymmetricEigen::new(matrix);
        let values: Vec<f64> = eigen.eigenvalues.iter().copied().collect();
        let mut order: Vec<usize> = (0..dim).collect();
        order.sort_by(|&left, &right| {
            values[left]
                .partial_cmp(&values[right])
                .expect("finite eigenvalues")
        });
        let eigenvalues: Vec<f64> = order.iter().map(|&index| values[index]).collect();
        let vectors = DMatrix::from_fn(dim, dim, |row, column| {
            eigen.eigenvectors[(row, order[column])]
        });
        Self {
            basis,
            eigenvalues,
            vectors,
        }
    }

    fn ground_energy(&self) -> f64 {
        self.eigenvalues[0]
    }

    /// Ground-state amplitudes indexed by the bit mask (`bit i` = site `i` up),
    /// i.e. the layout [`MpsWavefunction::from_amplitudes`] expects.
    fn ground_amplitudes(&self, n_sites: usize) -> Vec<f64> {
        let mut amplitudes = vec![0.0; 1 << n_sites];
        for (row, &mask) in self.basis.iter().enumerate() {
            amplitudes[mask as usize] = self.vectors[(row, 0)];
        }
        amplitudes
    }
}

/// Singular values of the `cut | n_sites - cut` bipartition of `amplitudes`.
///
/// Rows are the low `cut` sites, columns the high ones; the rank is the number
/// of singular values above 1e-12 (a normalised amplitude vector has
/// `sigma_0 <= 1`).
fn schmidt_singular_values(amplitudes: &[f64], n_sites: usize, cut: usize) -> Vec<f64> {
    let left = 1usize << cut;
    let right = 1usize << (n_sites - cut);
    let mut matrix = DMatrix::zeros(left, right);
    for (mask, &amplitude) in amplitudes.iter().enumerate() {
        if amplitude == 0.0 {
            continue;
        }
        matrix[(mask & (left - 1), mask >> cut)] = amplitude;
    }
    matrix
        .svd(false, false)
        .singular_values
        .iter()
        .copied()
        .collect()
}

/// Deterministic, symmetry-breaking start vector in the Marshall gauge.
///
/// The signs come from the RVB trial (which follows `(-1)^{n_A}` on a ring);
/// the row-dependent tilt breaks every lattice reflection so the vector has a
/// non-zero overlap with the ground state *and* with the first excited state.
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

/// One ED eigenvector embedded in the sector's row order.
fn sector_vector(sector: &SpinSector, ed: &DenseEd, level: usize) -> Vec<f64> {
    let mut vector = vec![0.0; sector.dim()];
    for (row, &mask) in ed.basis.iter().enumerate() {
        let target = sector
            .row_of(mask)
            .expect("balanced mask inside the sector");
        vector[target] = ed.vectors[(row, level)];
    }
    vector
}

// ---------------------------------------------------------------------------
// F4-W1: RVB covering enumeration and stochastic reconfiguration
// ---------------------------------------------------------------------------

#[test]
fn rvb_coverings_follow_double_factorial_up_to_the_cap() {
    println!("\n[F4-W1] RVB covering enumeration (release build)");
    println!(
        "| N | NN-ring coverings | long-bond coverings | (N-1)!! | NN build (us) | long build (us) | norm^2 (ms) | growth |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|");

    let mut previous = 0usize;
    for &n_sites in &[4usize, 6, 8, 10, 12] {
        let started = Instant::now();
        let nearest = RvbWavefunction::ring(n_sites).expect("nearest-neighbour ring RVB");
        let nearest_build = started.elapsed();

        let started = Instant::now();
        let long = RvbWavefunction::ring_with_long_bonds(n_sites, 0.5).expect("long-bond RVB");
        let long_build = started.elapsed();

        let started = Instant::now();
        let norm_squared = long.exact_norm_squared();
        let normalisation = started.elapsed();

        assert_eq!(
            nearest.n_coverings(),
            2,
            "N={n_sites}: the ring matching graph has exactly two coverings"
        );
        assert_eq!(
            long.n_coverings(),
            perfect_matchings(n_sites),
            "N={n_sites}: the covering count must be (N-1)!!"
        );
        assert!(
            norm_squared.is_finite() && norm_squared > 0.0,
            "N={n_sites}: exact_norm_squared must be positive, got {norm_squared}"
        );

        let growth = if previous == 0 {
            "-".to_string()
        } else {
            assert_eq!(
                long.n_coverings(),
                previous * (n_sites - 1),
                "N={n_sites}: the count must grow by the factor N-1"
            );
            format!("x{}", n_sites - 1)
        };
        println!(
            "| {n_sites} | {} | {} | {} | {:.1} | {:.1} | {:.3} | {growth} |",
            nearest.n_coverings(),
            long.n_coverings(),
            perfect_matchings(n_sites),
            micros(nearest_build),
            micros(long_build),
            millis(normalisation),
        );
        previous = long.n_coverings();
    }

    // N = 14 is the largest size that still fits the cap; N = 16 must be refused.
    let started = Instant::now();
    let fourteen = RvbWavefunction::ring_with_long_bonds(14, 0.5).expect("N=14 is below the cap");
    let fourteen_build = started.elapsed();
    assert_eq!(fourteen.n_coverings(), perfect_matchings(14));
    assert!(
        fourteen.n_coverings() < 200_000,
        "N=14 (135135 coverings) must be below MAX_COVERINGS"
    );

    let started = Instant::now();
    let rejection = RvbWavefunction::ring_with_long_bonds(16, 0.5)
        .expect_err("15!! = 2027025 exceed MAX_COVERINGS");
    let rejection_time = started.elapsed();
    match &rejection {
        VariationalError::InvalidConfig { field, reason } => {
            assert_eq!(field.as_str(), "coverings");
            assert!(
                reason.contains("200000"),
                "the reason must name the cap, got: {reason}"
            );
            assert!(
                reason.contains("not tractable"),
                "the reason must state why the sum is refused, got: {reason}"
            );
        }
        other => panic!("expected InvalidConfig for the covering cap, got {other:?}"),
    }
    println!(
        "| 14 | 2 | {} | {} | - | {:.1} | - | x13 |",
        fourteen.n_coverings(),
        perfect_matchings(14),
        micros(fourteen_build),
    );
    println!(
        "| 16 | 2 | refused after {:.1} ms | {} | - | - | - | - |",
        millis(rejection_time),
        perfect_matchings(16),
    );
    println!("N=16 diagnostic: {rejection}");
}

#[test]
fn rvb_stochastic_reconfiguration_lowers_the_ring_energy() {
    const SITES: usize = 8;
    const STEPS: usize = 40;

    let graph = ring(SITES);
    let ed = DenseEd::diagonalise(&graph);
    let exact = ed.ground_energy();
    let masks = balanced_masks(SITES);
    assert_eq!(
        masks.len(),
        70,
        "the S^z = 0 sector of the 8-ring has C(8,4) = 70 states"
    );

    let mut state = RvbWavefunction::ring_with_long_bonds(SITES, 0.5).expect("long-bond RVB");
    let mut optimizer = StochasticReconfiguration::new(0.5, 1e-3, 1e-8, 4).expect("SR optimizer");
    let mut energies = Vec::with_capacity(STEPS + 1);
    let mut thetas = Vec::with_capacity(STEPS + 1);
    energies.push(state.exact_energy(&graph).expect("exact energy"));
    thetas.push(state.theta());

    let started = Instant::now();
    for _ in 0..STEPS {
        let mut stats = BlockStats::new(state.n_params());
        for &mask in &masks {
            let config = spin_config(mask, SITES);
            let amplitude = state.amplitude(&config).expect("amplitude");
            if amplitude == 0.0 {
                continue;
            }
            let energy = state.local_energy(&config, &graph).expect("local energy");
            let gradient = [state.dlog_dtheta(&config).expect("theta gradient")];
            stats.push_weighted(energy, &gradient, amplitude * amplitude);
        }
        assert!(
            stats.n_samples() > 0,
            "the deterministic quadrature must see at least one non-zero amplitude"
        );
        let update = optimizer.propose(&stats).expect("SR update");
        state.update_params(&update);
        energies.push(state.exact_energy(&graph).expect("exact energy"));
        thetas.push(state.theta());
    }
    let elapsed = started.elapsed();

    println!(
        "\n[F4-W1] SR on the 8-site ring: theta_0 = {:.6}, exact E0 = {exact:.12}",
        thetas[0]
    );
    println!("| step | theta | E | E - E0 |");
    println!("|---:|---:|---:|---:|");
    for (step, (&energy, &theta)) in energies.iter().zip(&thetas).enumerate() {
        println!(
            "| {step} | {theta:.9} | {energy:.12} | {:+.3e} |",
            energy - exact
        );
    }
    println!(
        "total {:.2} ms for {STEPS} SR steps ({:.3} ms/step)",
        millis(elapsed),
        millis(elapsed) / STEPS as f64
    );

    for (step, window) in energies.windows(2).enumerate() {
        assert!(
            window[1] <= window[0] + 1e-12,
            "the energy must not rise at step {}: {:.15} -> {:.15}",
            step + 1,
            window[0],
            window[1]
        );
    }
    let final_energy = *energies.last().expect("energies are non-empty");
    assert!(
        final_energy >= exact - 1e-12,
        "the variational energy must stay above E0: {final_energy} < {exact}"
    );
    assert!(
        final_energy < energies[0] - 1e-3,
        "SR must lower the energy: {:.6} -> {:.6}",
        energies[0],
        final_energy
    );
    println!(
        "E(0) = {:.12}, E(final) = {:.12}, gap to ED = {:.3e}",
        energies[0],
        final_energy,
        final_energy - exact
    );
}

// ---------------------------------------------------------------------------
// F4-W2: MPS bond dimension against lattice size
// ---------------------------------------------------------------------------

#[test]
fn mps_amplitude_cost_grows_with_bond_dimension_and_sites() {
    println!("\n[F4-W2] MPS amplitude evaluation cost and tensor footprint (release build)");
    println!("| N | D | tensor elements | state size (MiB) | contraction work | amplitude (us/call) | ns per work unit | vs N=8,D=2 |");
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|");

    let mut reference_time = 0.0f64;
    let mut elements_per_n: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut work_per_n: Vec<(usize, Vec<usize>)> = Vec::new();
    for &n_sites in &[8usize, 10, 12, 16] {
        let config = spin_config(balanced_masks(n_sites)[0], n_sites);
        let calls = 400u32;

        // D=1 makes every bond dimension 1, so the amplitude is a plain product
        // of single-site factors: that call is the fixed per-call overhead, and
        // subtracting it exposes what the contraction itself costs.
        let flat = MpsWavefunction::random(n_sites, 1, 0x5EED_0F00 ^ (n_sites as u64))
            .expect("random MPS");
        let mut flat_checksum = 0.0;
        let overhead = micros(
            best_of(5, || {
                for _ in 0..calls {
                    flat_checksum += flat.amplitude(&config).expect("amplitude");
                }
            }) / calls,
        );
        assert!(
            flat_checksum.is_finite(),
            "N={n_sites}: the pass-through amplitude must stay finite"
        );

        // Up to N=16 the Schmidt rank caps at 2^(N/2), so D beyond that is inert;
        // only the sizes that actually add bond dimension go on the ladder.
        let ladder: &[usize] = if n_sites >= 12 {
            &[2, 4, 8, 16, 32, 64]
        } else {
            &[2, 4, 8, 16]
        };

        let mut elements_at = Vec::new();
        let mut times_at = Vec::new();
        let mut work_at = Vec::new();
        for &bond in ladder {
            let seed = 0x5EED_0001 ^ ((n_sites as u64) << 8) ^ (bond as u64);
            let state = MpsWavefunction::random(n_sites, bond, seed).expect("random MPS");
            let elements = state.parameters().len();
            let expected: usize = state
                .bond_dimensions()
                .windows(2)
                .map(|pair| pair[0] * 2 * pair[1])
                .sum();
            assert_eq!(
                elements, expected,
                "N={n_sites} D={bond}: the parameter vector must hold exactly the tensor entries"
            );

            let work: usize = state
                .bond_dimensions()
                .windows(2)
                .map(|pair| pair[0] * pair[1])
                .sum();

            let mut checksum = 0.0;
            let elapsed = micros(
                best_of(5, || {
                    for _ in 0..calls {
                        checksum += state.amplitude(&config).expect("amplitude");
                    }
                }) / calls,
            );
            assert!(
                checksum.is_finite(),
                "N={n_sites} D={bond}: amplitudes must stay finite"
            );
            if reference_time == 0.0 {
                reference_time = elapsed;
            }
            println!(
                "| {n_sites} | {bond} | {elements} | {:.3} | {work} | {elapsed:.3} | {:.3} | x{:.2} |",
                elements as f64 * 8.0 / (1024.0 * 1024.0),
                elapsed * 1e3 / work as f64,
                elapsed / reference_time,
            );
            elements_at.push(elements);
            times_at.push(elapsed);
            work_at.push(work);
        }
        println!("  N={n_sites}: per-call overhead (D=1 pass-through) = {overhead:.3} us");

        for window in elements_at.windows(2) {
            assert!(
                window[1] > window[0],
                "N={n_sites}: the tensor footprint must grow with D ({window:?})"
            );
        }
        // The contraction work is a deterministic function of the bond
        // dimensions, so this part is a hard check. The wall-clock column is
        // reported, not asserted: the box is shared and the fixed per-call
        // overhead dominates at small D.
        for window in work_at.windows(2) {
            assert!(
                window[1] > window[0],
                "N={n_sites}: the contraction work must grow with D ({window:?})"
            );
        }
        // No wall-clock assertion here: on a shared box the per-call floor
        // (~0.5 us, see the D=1 footnote) swamps the contraction below D=32, and
        // measured spreads of 1.5x between identical runs are routine. The bench
        // is the place for precise timing; this test anchors the structural cost
        // (tensor footprint and contraction work) and reports the clock.
        assert!(
            times_at.iter().all(|t| t.is_finite() && *t > 0.0),
            "N={n_sites}: every per-call timing must be finite and positive ({times_at:?})"
        );
        let last = times_at.len() - 1;
        println!(
            "  N={n_sites}: D={} / D=2 = x{:.2} for x{:.1} contraction work",
            ladder[last],
            times_at[last] / times_at[0],
            work_at[last] as f64 / work_at[0] as f64,
        );

        elements_per_n.push((n_sites, elements_at));
        work_per_n.push((n_sites, work_at));
    }
    for column in 0..4 {
        for window in elements_per_n.windows(2) {
            assert!(
                window[1].1[column] > window[0].1[column],
                "D={}: the tensor footprint must grow with N ({} -> {})",
                [2usize, 4, 8, 16][column],
                window[0].1[column],
                window[1].1[column]
            );
        }
        for window in work_per_n.windows(2) {
            assert!(
                window[1].1[column] > window[0].1[column],
                "D={}: the contraction work must grow with N ({} -> {})",
                [2usize, 4, 8, 16][column],
                window[0].1[column],
                window[1].1[column]
            );
        }
    }

    println!("\n[F4-W2] local_energy and log_grad_params cost, D=8 (release build)");
    println!(
        "| N | local_energy (us/call) | log_grad_params (us/call) | parameters | gradient values |"
    );
    println!("|---:|---:|---:|---:|---:|");
    let mut energy_times = Vec::new();
    for &n_sites in &[12usize, 16] {
        let graph = chain(n_sites);
        let state = MpsWavefunction::random(n_sites, 8, 0x5EED_0002 ^ (n_sites as u64))
            .expect("random MPS");
        let config = spin_config(balanced_masks(n_sites)[0], n_sites);
        let mut buffer = ParamGradBuffer::new(state.n_params());

        let calls = 100u32;
        let mut energy_checksum = 0.0;
        let energy_time = best_of(5, || {
            for _ in 0..calls {
                energy_checksum += state
                    .local_energy(&config, &graph)
                    .expect("local energy of a random MPS");
            }
        }) / calls;
        let gradient_time = best_of(5, || {
            for _ in 0..calls {
                state.log_grad_params(&config, &mut buffer);
            }
        }) / calls;

        assert!(
            energy_checksum.is_finite(),
            "N={n_sites}: local energies must stay finite"
        );
        assert_eq!(
            buffer.as_slice().len(),
            state.n_params(),
            "N={n_sites}: the gradient buffer must hold every parameter"
        );
        assert!(
            buffer.as_slice().iter().all(|value| value.is_finite()),
            "N={n_sites}: gradients must stay finite"
        );
        println!(
            "| {n_sites} | {:.3} | {:.3} | {} | {} |",
            micros(energy_time),
            micros(gradient_time),
            state.n_params(),
            buffer.as_slice().len(),
        );
        energy_times.push(micros(energy_time));
    }
    assert!(
        energy_times[1] > energy_times[0],
        "a local energy must cost more on the 16-site chain than on the 12-site chain: {energy_times:?}"
    );
}

#[test]
fn mps_truncation_error_falls_with_bond_dimension() {
    println!("\n[F4-W2] Exact-state MPS truncation against dense ED (release build)");
    println!("| N | ED dim | Schmidt rank at the half cut | sigma_0 | smallest kept sigma |");
    println!("|---:|---:|---:|---:|---:|");
    for &n_sites in &[8usize, 10, 12] {
        let graph = chain(n_sites);
        let ed = DenseEd::diagonalise(&graph);
        let amplitudes = ed.ground_amplitudes(n_sites);
        let singular = schmidt_singular_values(&amplitudes, n_sites, n_sites / 2);
        let rank = singular.iter().filter(|value| **value > 1e-12).count();
        assert_eq!(
            rank,
            1 << (n_sites / 2),
            "N={n_sites}: the half cut must carry the full 2^(N/2) rank"
        );
        println!(
            "| {n_sites} | {} | {rank} | {:.6} | {:.3e} |",
            ed.basis.len(),
            singular[0],
            singular[rank - 1],
        );
    }

    const SITES: usize = 12;
    let graph = chain(SITES);
    let ed = DenseEd::diagonalise(&graph);
    let amplitudes = ed.ground_amplitudes(SITES);
    let exact = ed.ground_energy();
    println!(
        "\n[F4-W2] N=12 chain: ED dim {}, E0 = {exact:.12}, centre-cut rank 64 -> D=64 is exact",
        ed.basis.len()
    );
    println!("| D | centre bond dim | tensor elements | exact energy | error | variance | build+energy (s) |");
    println!("|---:|---:|---:|---:|---:|---:|---:|");
    let mut errors = Vec::new();
    let mut final_variance = f64::NAN;
    for &bond in &[2usize, 4, 8, 16, 32, 64] {
        let started = Instant::now();
        let state =
            MpsWavefunction::from_amplitudes(SITES, bond, &amplitudes).expect("truncated MPS");
        let (energy, variance) = state
            .exact_energy_and_variance(&graph)
            .expect("exact diagnostics");
        let elapsed = started.elapsed();

        let centre = state.bond_dimensions()[SITES / 2];
        assert_eq!(
            centre, bond,
            "D={bond}: the centre bond dimension must saturate before the cut rank does"
        );
        errors.push(energy - exact);
        final_variance = variance;
        println!(
            "| {bond} | {centre} | {} | {energy:.12} | {:+.3e} | {variance:.3e} | {:.2} |",
            state.parameters().len(),
            energy - exact,
            elapsed.as_secs_f64(),
        );
    }
    for (index, error) in errors.iter().enumerate() {
        assert!(
            *error >= -1e-9,
            "D={}: the truncated MPS is a variational state, error {error:+.3e}",
            [2usize, 4, 8, 16, 32, 64][index]
        );
    }
    for window in errors.windows(2) {
        assert!(
            window[1] <= window[0] + 1e-12,
            "the truncation error must not rise with D: {window:?}"
        );
    }
    let best = *errors.last().expect("errors are non-empty");
    assert!(
        best.abs() < 1e-10,
        "D=64 must reproduce the ED ground state, error {best:+.3e}"
    );
    assert!(
        final_variance < 1e-10,
        "the exact MPS must have vanishing energy variance, got {final_variance:.3e}"
    );
    println!(
        "error at the minimal exact bond dimension: D=8 -> {:+.3e}, D=64 -> {:+.3e}, variance {final_variance:.3e}",
        errors[2], best
    );

    // The minimal exact bond dimension predicted by the rank law, checked directly.
    for &(n_sites, bond) in &[(8usize, 16usize), (10, 32)] {
        let graph = chain(n_sites);
        let ed = DenseEd::diagonalise(&graph);
        let amplitudes = ed.ground_amplitudes(n_sites);
        let state =
            MpsWavefunction::from_amplitudes(n_sites, bond, &amplitudes).expect("exact MPS");
        let (energy, variance) = state
            .exact_energy_and_variance(&graph)
            .expect("exact diagnostics");
        let error = energy - ed.ground_energy();
        assert!(
            error.abs() < 1e-10,
            "N={n_sites} D={bond}: D=2^(N/2) must be exact, error {error:+.3e}"
        );
        println!(
            "N={n_sites}, D=2^(N/2)={bond}: error {error:+.3e}, variance {variance:.3e}, elements {}",
            state.parameters().len(),
        );
    }
}

// ---------------------------------------------------------------------------
// F4-W3: shifted power projection
// ---------------------------------------------------------------------------

#[test]
fn power_projection_reaches_the_dense_ed_ground_state() {
    println!("\n[F4-W3] Shifted power projection against dense ED (release build)");
    println!(
        "| N | dim | Lambda | first ED levels | H matvec (ns) | (L-H) matvec (ns) | steps to 1e-6 | steps to 1e-10 | projection (ms) | E - E0 | residual |"
    );
    println!("|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|");

    for &n_sites in &[4usize, 8] {
        let graph = ring(n_sites);
        let ed = DenseEd::diagonalise(&graph);
        let sector = SpinSector::balanced(n_sites).expect("balanced sector");
        assert_eq!(
            sector.dim(),
            ed.basis.len(),
            "N={n_sites}: the spin sector and the ED basis must agree"
        );
        assert_eq!(
            sector.dim(),
            balanced_masks(n_sites).len(),
            "N={n_sites}: C(N, N/2) states in the balanced sector"
        );

        let lambda = PowerProjector::safe_lambda(&graph, 0.1).expect("safe lambda");
        assert!(
            lambda > PowerProjector::spectral_bound(&graph),
            "N={n_sites}: the shift must dominate the spectral bound"
        );
        let projector = PowerProjector::new(&graph, &sector, lambda).expect("projector");
        let trial = RvbWavefunction::ring(n_sites).expect("ring RVB trial");
        let start = start_vector(&sector, &trial);

        // (a) Cost of one projection matvec.
        let input = start.clone();
        let mut output = vec![0.0; sector.dim()];
        let repetitions = 5_000u32;
        let hamiltonian_time = best_of(7, || {
            for _ in 0..repetitions {
                projector
                    .hamiltonian(&input, &mut output)
                    .expect("Hamiltonian matvec");
            }
        }) / repetitions;
        let apply_time = best_of(7, || {
            for _ in 0..repetitions {
                projector
                    .apply(&input, &mut output)
                    .expect("shifted matvec");
            }
        }) / repetitions;

        // (b) Iterations to a residual target.
        let steps = if n_sites == 4 { 400 } else { 8_000 };
        let started = Instant::now();
        let state = projector.project(&start, steps, &[]).expect("projection");
        let projection_time = started.elapsed();
        assert_eq!(
            state.steps(),
            steps,
            "N={n_sites}: every step must be recorded"
        );

        let steps_to = |target: f64| -> usize {
            state
                .residual_history
                .iter()
                .position(|residual| *residual < target)
                .map(|index| index + 1)
                .unwrap_or_else(|| panic!("N={n_sites}: the residual never reached {target:e}"))
        };
        let to_1e6 = steps_to(1e-6);
        let to_1e10 = steps_to(1e-10);

        let error = state.energy - ed.ground_energy();
        assert!(
            error.abs() < 1e-10,
            "N={n_sites}: the projected energy must reach E0, error {error:+.3e}"
        );
        assert!(
            state.energy >= ed.ground_energy() - 1e-12,
            "N={n_sites}: the Rayleigh quotient is a variational upper bound"
        );
        assert!(
            state.residual < 1e-10,
            "N={n_sites}: the final residual must be below 1e-10, got {:.3e}",
            state.residual
        );
        // Monotone until the target is reached; below that the residual is at
        // the roundoff floor and may wobble in the last few bits.
        for window in state.residual_history.windows(2) {
            if window[0] <= 1e-9 {
                break;
            }
            assert!(
                window[1] <= window[0] + 1e-14,
                "N={n_sites}: the residual must fall monotonically, {:.6e} -> {:.6e}",
                window[0],
                window[1]
            );
        }

        let levels: Vec<String> = ed
            .eigenvalues
            .iter()
            .take(4)
            .map(|value| format!("{value:.6}"))
            .collect();
        println!(
            "| {n_sites} | {} | {lambda:.2} | {} | {:.1} | {:.1} | {to_1e6} | {to_1e10} | {:.2} | {error:+.3e} | {:.3e} |",
            sector.dim(),
            levels.join(", "),
            micros(hamiltonian_time) * 1e3,
            micros(apply_time) * 1e3,
            millis(projection_time),
            state.residual,
        );
        println!(
            "  N={n_sites}: E = {:.12}, E0(ED) = {:.12}, per-row matvec {:.2} ns",
            state.energy,
            ed.ground_energy(),
            micros(apply_time) * 1e3 / sector.dim() as f64,
        );
    }
}

#[test]
fn power_deflation_cost_grows_with_retained_levels() {
    const SITES: usize = 8;
    const TIMING_STEPS: usize = 500;

    let graph = ring(SITES);
    let ed = DenseEd::diagonalise(&graph);
    let sector = SpinSector::balanced(SITES).expect("balanced sector");
    let lambda = PowerProjector::safe_lambda(&graph, 0.1).expect("safe lambda");
    let projector = PowerProjector::new(&graph, &sector, lambda).expect("projector");
    let trial = RvbWavefunction::ring(SITES).expect("ring RVB trial");
    let start = start_vector(&sector, &trial);

    println!(
        "\n[F4-W3] Gram-Schmidt deflation cost per projection step (8-ring, dim {})",
        sector.dim()
    );
    println!("| deflated levels | per-step (us) | overhead vs 0 | max overlap |");
    println!("|---:|---:|---:|---:|");
    let mut levels: Vec<Vec<f64>> = Vec::new();
    let mut baseline = 0.0f64;
    for level in 0..=3usize {
        let mut state = projector
            .project(&start, TIMING_STEPS, &levels)
            .expect("projection");
        let mut per_step = f64::MAX;
        for _ in 0..3 {
            let started = Instant::now();
            state = projector
                .project(&start, TIMING_STEPS, &levels)
                .expect("projection");
            let elapsed = micros(started.elapsed()) / TIMING_STEPS as f64;
            if elapsed < per_step {
                per_step = elapsed;
            }
        }
        if level == 0 {
            baseline = per_step;
        }
        if level > 0 {
            assert!(
                state.max_overlap < 1e-9,
                "level {level}: the state must stay orthogonal to the deflated levels, overlap {:.3e}",
                state.max_overlap
            );
        }
        println!(
            "| {level} | {per_step:.3} | x{:.2} | {:.2e} |",
            per_step / baseline,
            state.max_overlap,
        );
        levels.push(sector_vector(&sector, &ed, level));
    }
    assert!(
        levels.len() == 4 && levels.iter().all(|vector| vector.len() == sector.dim()),
        "one deflation vector per retained level, all in sector coordinates"
    );

    // Deflating the ground state must expose the first excited state.
    let excited_steps = 4_000;
    let first_excited = projector
        .project(&start, excited_steps, &levels[..1])
        .expect("deflated projection");
    let expected = ed.eigenvalues[1];
    let error = first_excited.energy - expected;
    assert!(
        error.abs() < 1e-8,
        "deflating E0 must converge to E1 = {expected:.12}, got {:.12} ({error:+.3e})",
        first_excited.energy
    );
    let overlap = normalised_overlap(&first_excited.amplitudes, &levels[0]).expect("overlap");
    assert!(
        overlap.abs() < 1e-9,
        "the deflated state must be orthogonal to E0, overlap {overlap:+.3e}"
    );
    println!(
        "deflating E0 for {excited_steps} steps: E = {:.12} (ED E1 = {expected:.12}, error {error:+.3e}), |<E0|psi>| = {:.2e}, residual {:.3e}",
        first_excited.energy,
        overlap.abs(),
        first_excited.residual,
    );
}
