//! Validation of the CDet determinant expansion for the Fermi polaron.
//!
//! The model is a single spin-up impurity hopping on a ring of `M` bath
//! sites with a contact interaction `U n^d_i n^c_i`; the bath is a
//! grand-canonical Fermi gas. Every check below is against an independent
//! reference:
//!
//! * *Analytic:* a one-site ring has the closed-form impurity Green's
//!   function `G(tau) = exp(-eps_d tau) [1 + f (exp(-U tau) - 1)]` with
//!   `f = 1/(1 + exp(beta xi))` and `xi = -mu`, and the closed-loop weight
//!   series `Z_1/(Z_c Z_d) = 1 + f (exp(-beta U) - 1)`. The temperature and
//!   order dependence of single diagrams is checked term by term.
//! * *Exact diagonalization:* the `N_d = 0` (`2^M`) and `N_d = 1`
//!   (`M 2^M`) sectors of the many-body Hamiltonian are diagonalized
//!   directly (`M = 4` gives a `16 + 64` block problem), which yields the
//!   partition function and the local Green's function without any diagram
//!   resummation.
//! * *Monte Carlo:* the Metropolis sampler runs on the same weights, and is
//!   checked for seed reproducibility, for agreement with the deterministic
//!   series, and for its average sign.
//!
//! The deterministic series is a midpoint rule on the ordered simplex, so it
//! carries an `O(spacing^2)` quadrature error; the exact-diagonalization
//! comparisons therefore also print the error at two resolutions.

#![allow(clippy::needless_range_loop)]

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::diagrammatic::cdet::{decay_energy, CdetChannel, CdetSampler, PolaronModel, Vertex};
use qmc_rs::diagrammatic::DiagrammaticError;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

// ---------------------------------------------------------------------------
// references
// ---------------------------------------------------------------------------

/// Fermi function of a bath level with energy `xi = eps_k - mu`.
fn fermi(beta: f64, xi: f64) -> f64 {
    1.0 / (1.0 + (beta * xi).exp())
}

/// Analytic impurity Green's function of the one-site ring.
fn single_level_green(beta: f64, mu: f64, impurity_offset: f64, interaction: f64, tau: f64) -> f64 {
    let xi = -mu;
    let occupation = fermi(beta, xi);
    (-impurity_offset * tau).exp() * (1.0 + occupation * ((-interaction * tau).exp() - 1.0))
}

/// Analytic `Z_1/(Z_c Z_d)` of the one-site ring.
fn single_level_partition(beta: f64, mu: f64, interaction: f64) -> f64 {
    let occupation = fermi(beta, -mu);
    1.0 + occupation * ((-interaction * beta).exp() - 1.0)
}

/// Jordan-Wigner sign of `c^dag_to c_from` acting on `mask`, for `from < to`.
fn jordan_wigner(mask: usize, from: usize, to: usize) -> f64 {
    let mut parity = 0usize;
    for site in (from + 1)..to {
        parity += (mask >> site) & 1;
    }
    if parity.is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

/// Exact diagonalization of the polaron on a finite bath.
///
/// It reads the one-body matrices from the model, so it works for any
/// symmetric bath and impurity hopping (the ring is just one case).
///
/// Sector `N_d = 0` has dimension `2^M` and is labelled by the bath occupancy
/// mask; sector `N_d = 1` has dimension `M 2^M` and is labelled by
/// `(impurity site, bath mask)`. Both blocks are diagonalized separately, so
/// nothing has to be said about degeneracies between them.
struct ExactPolaron {
    sites: usize,
    beta: f64,
    /// Impurity-sector eigenvalues, shifted by `ground`.
    energies: Vec<f64>,
    /// Impurity-sector eigenvectors; column `m`, row `site * 2^M + mask`.
    vectors: DMatrix<f64>,
    /// Bath-sector eigenvalues, shifted by `ground`.
    bath_energies: Vec<f64>,
    /// Bath-sector eigenvectors; column `n`, row `mask`.
    bath_vectors: DMatrix<f64>,
    /// Common energy shift of both sectors.
    ground: f64,
    /// `Z_1` shifted by `exp(beta * ground)`.
    partition: f64,
    /// `Z_c` shifted by `exp(beta * ground)`.
    bath_partition: f64,
    /// Bath particle number.
    bath_number: f64,
}

impl ExactPolaron {
    fn new(model: &PolaronModel) -> Self {
        let sites = model.sites();
        let interaction = model.interaction();
        let bath_one_body = model.bath_one_body();
        let impurity_one_body = model.impurity_one_body();
        let bath_dim = 1usize << sites;
        let impurity_dim = sites * bath_dim;
        let mut bath_block: DMatrix<f64> = DMatrix::zeros(bath_dim, bath_dim);
        let mut impurity_block: DMatrix<f64> = DMatrix::zeros(impurity_dim, impurity_dim);
        let impurity_index = |site: usize, mask: usize| site * bath_dim + mask;
        // One-body hopping, in both sectors.  A bath hop is independent of the
        // impurity position; an impurity hop leaves the bath mask untouched and
        // carries no Jordan-Wigner sign because only one impurity is present.
        for low in 0..sites {
            for high in low + 1..sites {
                let bath_amplitude = bath_one_body[(low, high)];
                let impurity_amplitude = impurity_one_body[(low, high)];
                for mask in 0..bath_dim {
                    if impurity_amplitude != 0.0 {
                        let row = impurity_index(low, mask);
                        let column = impurity_index(high, mask);
                        impurity_block[(row, column)] += impurity_amplitude;
                        impurity_block[(column, row)] += impurity_amplitude;
                    }
                    if bath_amplitude == 0.0 {
                        continue;
                    }
                    let low_occupied = (mask >> low) & 1 == 1;
                    let high_occupied = (mask >> high) & 1 == 1;
                    if !(low_occupied && !high_occupied) {
                        continue;
                    }
                    let target = mask ^ (1 << low) ^ (1 << high);
                    let amplitude = bath_amplitude * jordan_wigner(mask, low, high);
                    bath_block[(mask, target)] += amplitude;
                    bath_block[(target, mask)] += amplitude;
                    for site in 0..sites {
                        let row = impurity_index(site, mask);
                        let column = impurity_index(site, target);
                        impurity_block[(row, column)] += amplitude;
                        impurity_block[(column, row)] += amplitude;
                    }
                }
            }
        }
        for mask in 0..bath_dim {
            // Bath diagonal from the one-body matrix, identical in both
            // impurity sectors, plus the impurity onsite energy and the
            // pointwise interaction.
            let mut chemical = 0.0;
            for site in 0..sites {
                if (mask >> site) & 1 == 1 {
                    chemical += bath_one_body[(site, site)];
                }
            }
            bath_block[(mask, mask)] += chemical;
            for site in 0..sites {
                let index = impurity_index(site, mask);
                let mut diagonal = chemical + impurity_one_body[(site, site)];
                if (mask >> site) & 1 == 1 {
                    diagonal += interaction;
                }
                impurity_block[(index, index)] += diagonal;
            }
        }
        let bath = SymmetricEigen::new(bath_block);
        let impurity = SymmetricEigen::new(impurity_block);
        let ground = bath
            .eigenvalues
            .iter()
            .chain(impurity.eigenvalues.iter())
            .fold(f64::INFINITY, |lowest, energy| lowest.min(*energy));
        let bath_energies: Vec<f64> = bath
            .eigenvalues
            .iter()
            .map(|energy: &f64| energy - ground)
            .collect();
        let energies: Vec<f64> = impurity
            .eigenvalues
            .iter()
            .map(|energy: &f64| energy - ground)
            .collect();
        let mut partition = 0.0;
        for energy in &energies {
            partition += (-model.beta() * energy).exp();
        }
        let mut bath_partition = 0.0;
        for energy in &bath_energies {
            bath_partition += (-model.beta() * energy).exp();
        }
        let mut bath_number = 0.0;
        for mask in 0..bath_dim {
            let mut probability = 0.0;
            for level in 0..bath_dim {
                let amplitude = bath.eigenvectors[(mask, level)];
                probability += (-model.beta() * bath_energies[level]).exp() * amplitude * amplitude;
            }
            bath_number += probability * mask.count_ones() as f64;
        }
        Self {
            sites,
            beta: model.beta(),
            energies,
            vectors: impurity.eigenvectors,
            bath_energies,
            bath_vectors: bath.eigenvectors,
            ground,
            partition,
            bath_partition,
            bath_number: bath_number / bath_partition,
        }
    }

    /// `Z_1/(Z_c Z_d)`, the quantity the partition series approximates.
    fn partition_ratio(&self, model: &PolaronModel) -> f64 {
        self.partition / (model.impurity_partition() * self.bath_partition)
    }

    /// Local impurity Green's function
    /// `(1/M) sum_s <s,n| e^{-tau H} |s,n>` averaged over the bath ensemble:
    ///
    /// ```text
    /// G(tau) = (1/(M Z_c)) sum_{s,m,n}
    ///            exp(-tau (E_m - g)) exp(-(beta - tau)(E^c_n - g))
    ///            |<m|s,n>|^2 ,
    /// ```
    ///
    /// with `|<m|s,n>|^2 = |sum_mask psi_m[s,mask] phi_n[mask]|^2`.
    fn local_green(&self, tau: f64) -> f64 {
        let sites = self.sites;
        let bath_dim = 1usize << sites;
        let mut numerator = 0.0;
        let mut overlaps = vec![0.0; bath_dim];
        for site in 0..sites {
            for level in 0..self.energies.len() {
                let impurity_weight = (-tau * self.energies[level]).exp();
                if impurity_weight == 0.0 {
                    continue;
                }
                for overlap in overlaps.iter_mut() {
                    *overlap = 0.0;
                }
                for mask in 0..bath_dim {
                    let amplitude = self.vectors[(site * bath_dim + mask, level)];
                    if amplitude == 0.0 {
                        continue;
                    }
                    for bath_level in 0..bath_dim {
                        overlaps[bath_level] += amplitude * self.bath_vectors[(mask, bath_level)];
                    }
                }
                let mut projection = 0.0;
                for bath_level in 0..bath_dim {
                    projection += (-(self.beta - tau) * self.bath_energies[bath_level]).exp()
                        * overlaps[bath_level]
                        * overlaps[bath_level];
                }
                numerator += impurity_weight * projection;
            }
        }
        numerator / (sites as f64 * self.bath_partition)
    }
}

/// Model used for the small-ring comparisons: half-filled four-site bath.
fn ring_model(beta: f64, interaction: f64) -> PolaronModel {
    PolaronModel::new(4, 0.5, 0.0, 0.3, 0.2, interaction, beta).expect("valid ring model")
}
/// Euler gamma function at integer arguments, `Gamma(n) = (n-1)!`.
fn gamma(order: usize) -> f64 {
    (1..order).fold(1.0, |accumulator, value| accumulator * value as f64)
}

/// Richardson extrapolation of two `O(spacing^2)` estimates.
fn richardson(coarse: f64, fine: f64) -> f64 {
    (4.0 * fine - coarse) / 3.0
}

// ---------------------------------------------------------------------------
// analytic anchors
// ---------------------------------------------------------------------------

/// Free propagators, densities and 0/1/2-order weights of the one-site ring.
#[test]
fn single_level_weights_match_hand_calculation() {
    let beta = 2.0;
    let mu = 0.7;
    let interaction = 0.8;
    let offset = 0.0;
    let model = PolaronModel::new(1, 0.0, mu, 0.0, offset, interaction, beta).expect("model");
    let xi = -mu;
    let occupation = fermi(beta, xi);
    let (_, tau, _) = (0.0, 0.9, 0.0);

    // free propagators
    let forward = model.bath_propagator(0, tau, 0, 0.0);
    let analytic_forward = occupation * (xi * tau).exp();
    assert!(
        (forward - analytic_forward).abs() < 1e-13,
        "g(tau>0) = {forward}, hand value {analytic_forward}"
    );
    let backward = model.bath_propagator(0, 0.0, 0, tau);
    let analytic_backward = -(1.0 - occupation) * (-xi * tau).exp();
    assert!(
        (backward - analytic_backward).abs() < 1e-13,
        "g(tau<0) = {backward}, hand value {analytic_backward}"
    );
    // the finite-temperature propagator is not antisymmetric
    assert!(
        (backward + analytic_forward).abs() > 1e-3,
        "the hole and particle branches must differ, got {backward} vs {forward}"
    );
    // equal-time value is the density
    assert!((model.bath_propagator(0, tau, 0, tau) - occupation).abs() < 1e-13);
    assert!((model.bath_number() - occupation).abs() < 1e-13);
    assert!((model.bath_partition() - (1.0 + (-beta * xi).exp())).abs() < 1e-13);
    assert!((model.impurity_partition() - (-offset * beta).exp()).abs() < 1e-13);
    assert!((model.free_local_green(tau) - (-offset * tau).exp()).abs() < 1e-13);

    // zeroth order: the empty loop is the free impurity partition function
    let empty = model.closed_weight(&[]);
    assert!((empty - model.impurity_partition()).abs() < 1e-13);
    // first order: (-U) * det = (-U) f  times the loop exp(-eps_d beta)
    let vertex = Vertex::new(0, tau);
    let first = model.closed_weight(&[vertex]);
    let hand_first = -interaction * occupation * (-offset * beta).exp();
    assert!(
        (first - hand_first).abs() < 1e-13,
        "closed weight n=1 = {first}, hand value {hand_first}"
    );
    // second order: det = f^2 - g(dt) g(-dt) = f for one level, so the weight
    // is (+U^2) f exp(-eps_d beta) for *every* time separation
    let later = Vertex::new(0, tau + 0.35);
    let second = model.closed_weight(&[vertex, later]);
    let hand_second = interaction * interaction * occupation * (-offset * beta).exp();
    assert!(
        (second - hand_second).abs() < 1e-13,
        "closed weight n=2 = {second}, hand value {hand_second}"
    );
    let determinant = model.bath_determinant(&[vertex, later]);
    assert!((determinant - occupation).abs() < 1e-13);

    // open line: (-U) det K_d(tau) with the trace average over one site
    let open = model.open_weight(tau, &[Vertex::new(0, 0.4)]);
    let hand_open = -interaction * occupation * (-offset * tau).exp();
    assert!(
        (open - hand_open).abs() < 1e-13,
        "open weight n=1 = {open}, hand value {hand_open}"
    );
    assert!((model.open_weight(tau, &[]) - model.free_local_green(tau)).abs() < 1e-13);

    println!(
        "single level: f={occupation:.12}, det1={determinant:.12}, \
         w1={first:.12}, w2={second:.12}, open1={open:.12}"
    );
}

/// The deterministic series reproduces the closed-form one-site answer term by
/// term, and its integral reproduces `1 + f(exp(-beta U) - 1)`.
#[test]
fn single_level_series_matches_closed_form() {
    let beta = 2.0;
    let mu = 0.7;
    let interaction = 0.6;
    let model = PolaronModel::new(1, 0.0, mu, 0.0, 0.0, interaction, beta).expect("model");
    let occupation = fermi(beta, -mu);
    let estimate = model.series_partition(6, 24).expect("series");
    assert!((estimate.orders[0] - 1.0).abs() < 1e-15);
    let mut truncated = 1.0;
    for order in 1..=6 {
        let expected = (-interaction).powi(order as i32) * occupation * beta.powi(order as i32)
            / gamma(order + 1);
        assert!(
            (estimate.orders[order] - expected).abs() < 2e-8,
            "order {order}: {} vs {expected}",
            estimate.orders[order]
        );
        truncated += expected;
    }
    // the one-level series is the exponential family, so the sixth partial sum
    // is the truncated closed form to machine precision
    assert!(
        (estimate.total - truncated).abs() < 1e-12,
        "series {} vs truncated closed form {truncated}",
        estimate.total
    );

    // weak coupling: the truncated remainder is far below the tolerance, so
    // the series has to reproduce the closed form itself
    let weak = PolaronModel::new(1, 0.0, mu, 0.0, 0.0, 0.2, beta).expect("model");
    let closed = single_level_partition(beta, mu, 0.2);
    let weak_series = weak.series_partition(6, 24).expect("series");
    assert!(
        (weak_series.total - closed).abs() < 1e-6,
        "{} vs {closed}",
        weak_series.total
    );
    println!(
        "single-level partition: U=0.6 series={:.12} truncated={:.12}; U=0.2 series={:.12} closed={:.12}",
        estimate.total, truncated, weak_series.total, closed
    );

    // the Green's function is the unnormalised open-line series
    for &tau in &[0.25, 0.9, 1.5, 2.0] {
        let green = weak.series_green(tau, 6, 24).expect("green");
        let expected = single_level_green(beta, mu, 0.0, 0.2, tau);
        assert!(
            (green.local() - expected).abs() < 1e-6,
            "G({tau}) = {} vs {expected}",
            green.local()
        );
        println!(
            "tau={tau:.2} G(series)={:.9} G(closed)={expected:.9}",
            green.local()
        );
    }

    // strong coupling: every order is analytic, so the open line has to equal
    // the truncated exponential `(1-f) + f sum_n (-U tau)^n / n!`
    for &tau in &[0.25, 0.9, 1.5] {
        let green = model.series_green(tau, 5, 24).expect("green");
        let mut exponential = 0.0;
        for order in 0..=5 {
            exponential += (-interaction * tau).powi(order as i32) / gamma(order + 1);
        }
        let expected = (1.0 - occupation) + occupation * exponential;
        assert!(
            (green.local() - expected).abs() < 1e-12,
            "G({tau}) = {} vs truncated {expected}",
            green.local()
        );
    }
}

// ---------------------------------------------------------------------------
// diagram weights against their explicit expressions
// ---------------------------------------------------------------------------

/// The determinant and the impurity line agree with the explicit sums they
/// are meant to reproduce.
#[test]
fn ring_weights_match_explicit_determinants() {
    let model = ring_model(2.0, 0.4);
    let sites = model.sites();
    let interaction = model.interaction();
    let beta = model.beta();

    // order one: the determinant is the equal-time density matrix element and
    // the closed loop reduces to the single impurity propagator
    let single = Vertex::new(2, 0.37);
    let density = model.bath_propagator(2, 0.37, 2, 0.37);
    let closed_line = model.impurity_kernel(2, beta, 2, 0.0);
    assert!((model.bath_determinant(&[single]) - density).abs() < 1e-14);
    assert!((model.impurity_loop(&[single]) - closed_line).abs() < 1e-14);
    assert!((model.closed_weight(&[single]) + interaction * density * closed_line).abs() < 1e-13);

    // order two: det = g11 g22 - g12 g21 with the bare bath propagators
    let first = Vertex::new(1, 0.21);
    let second = Vertex::new(3, 1.13);
    let g11 = model.bath_propagator(1, 0.21, 1, 0.21);
    let g22 = model.bath_propagator(3, 1.13, 3, 1.13);
    let g12 = model.bath_propagator(1, 0.21, 3, 1.13);
    let g21 = model.bath_propagator(3, 1.13, 1, 0.21);
    let determinant = g11 * g22 - g12 * g21;
    assert!((model.bath_determinant(&[first, second]) - determinant).abs() < 1e-13);
    // the loop is the trace of the closed impurity world line
    let mut explicit_loop = 0.0;
    for site in 0..sites {
        explicit_loop += model.impurity_kernel(site, beta, 3, 1.13)
            * model.impurity_kernel(3, 1.13, 1, 0.21)
            * model.impurity_kernel(1, 0.21, site, 0.0);
    }
    assert!((model.impurity_loop(&[first, second]) - explicit_loop).abs() < 1e-13);
    let expected = interaction * interaction * determinant * explicit_loop;
    assert!((model.closed_weight(&[first, second]) - expected).abs() < 1e-13);
    // commuting bath operators: swapping the two vertices permutes rows and
    // columns together, so the determinant is unchanged
    assert!((model.bath_determinant(&[second, first]) - determinant).abs() < 1e-13);

    // order three: cofactor expansion of the 3 x 3 determinant
    let third = Vertex::new(0, 1.71);
    let vertices = [first, second, third];
    let entry = |row: usize, column: usize| {
        model.bath_propagator(
            vertices[row].site,
            vertices[row].tau,
            vertices[column].site,
            vertices[column].tau,
        )
    };
    let minor = |skip_row: usize, skip_column: usize| {
        let rows: Vec<usize> = (0..3).filter(|&row| row != skip_row).collect();
        let columns: Vec<usize> = (0..3).filter(|&column| column != skip_column).collect();
        entry(rows[0], columns[0]) * entry(rows[1], columns[1])
            - entry(rows[0], columns[1]) * entry(rows[1], columns[0])
    };
    let cofactor =
        entry(0, 0) * minor(0, 0) - entry(0, 1) * minor(0, 1) + entry(0, 2) * minor(0, 2);
    assert!((model.bath_determinant(&vertices) - cofactor).abs() < 1e-13);
    // the open line is the site-averaged kernel product between neighbours
    let tau = 1.9;
    let mut explicit_line = 0.0;
    for site in 0..sites {
        explicit_line += model.impurity_kernel(site, tau, 0, 1.71)
            * model.impurity_kernel(0, 1.71, 3, 1.13)
            * model.impurity_kernel(3, 1.13, 1, 0.21)
            * model.impurity_kernel(1, 0.21, site, 0.0);
    }
    let line = model.impurity_line(tau, &vertices);
    assert!((line - explicit_line / sites as f64).abs() < 1e-13);
    let weight = -interaction.powi(3) * cofactor * line;
    assert!((model.open_weight(tau, &vertices) - weight).abs() < 1e-13);

    // the empty configuration is the bare impurity partition function
    assert!((model.impurity_loop(&[]) - model.impurity_partition()).abs() < 1e-14);
    println!(
        "weights: det(1)={:.12} det(2)={:.12} det(3)={:.12}, line={:.12}",
        density, determinant, cofactor, line
    );
}

/// The closed and open series are two normalisations of the same expansion.
#[test]
fn partition_and_green_series_are_consistent() {
    let beta = 2.0;
    let model = ring_model(beta, 0.4);
    for &(order, slices) in &[(1usize, 8usize), (2, 12), (3, 12)] {
        let partition = model
            .series_partition(order, slices)
            .expect("partition series");
        let green = model
            .series_green(beta, order, slices)
            .expect("green series");
        assert!((partition.orders[0] - 1.0).abs() < 1e-15);
        let identity = model.sites() as f64 * green.local() / model.impurity_partition();
        assert!(
            (partition.total - identity).abs() < 1e-12,
            "order {order}, slices {slices}: partition {} vs identity {identity}",
            partition.total
        );
        println!(
            "order {order}: partition {:.12}, green local at beta {:.12}",
            partition.total,
            green.local()
        );
    }
}

// ---------------------------------------------------------------------------
// exact diagonalization
// ---------------------------------------------------------------------------

/// Free-bath bookkeeping of the ring agrees with the diagonalized bath.
#[test]
fn bath_sector_matches_free_spectrum() {
    let model = ring_model(2.0, 0.0);
    let exact = ExactPolaron::new(&model);
    let shift = (-model.beta() * exact.ground).exp();
    let relative = (exact.bath_partition * shift / model.bath_partition() - 1.0).abs();
    assert!(
        relative < 1e-12,
        "Z_c: {} vs {}",
        exact.bath_partition,
        model.bath_partition()
    );
    assert!((exact.bath_number - model.bath_number()).abs() < 1e-12);
    println!(
        "bath: Z_c={:.10} <N_c>={:.10} (model {:.10})",
        exact.bath_partition,
        exact.bath_number,
        model.bath_number()
    );
}

/// Deterministic series against the diagonalized many-body Hamiltonian.
///
/// The third-order truncation is exact for the diagrammatic content but drops
/// the `U^4` diagrams; the fourth-order run adds them and has to move the
/// answer *towards* the exact value.
#[test]
fn series_matches_exact_diagonalization() {
    let beta = 2.0;
    let interaction = 0.4;
    let model = ring_model(beta, interaction);
    let exact = ExactPolaron::new(&model);
    let expected_partition = exact.partition_ratio(&model);

    let coarse = model.series_partition(3, 12).expect("order 3");
    let fine = model.series_partition(3, 24).expect("order 3");
    let fourth = model.series_partition(4, 12).expect("order 4");
    let fourth_fine = model.series_partition(4, 24).expect("order 4");
    let extrapolated = richardson(fine.total, fourth_fine.total);
    println!(
        "Z_1/(Z_c Z_d): ed={expected_partition:.9} order3 s=12 {:.9} s=24 {:.9} order4 s=12 {:.9} s=24 {:.9} richardson {extrapolated:.9}",
        coarse.total, fine.total, fourth.total, fourth_fine.total
    );
    // the centroid quadrature has converged at 24 slices
    assert!((fine.total - coarse.total).abs() < 5e-3);
    assert!((fourth_fine.total - fourth.total).abs() < 2e-3);
    let third_gap = (fine.total - expected_partition).abs();
    let fourth_gap = (fourth_fine.total - expected_partition).abs();
    assert!(third_gap < 1.5e-2, "third order gap {third_gap:.3e}");
    assert!(fourth_gap < 5e-3, "fourth order gap {fourth_gap:.3e}");
    assert!(
        fourth_gap < 0.5 * third_gap,
        "order four did not improve: {fourth_gap:.3e} vs {third_gap:.3e}"
    );

    // impurity Green's function at several times
    let mut worst = 0.0f64;
    for &tau in &[0.4, 1.0, 2.0] {
        let expected = exact.local_green(tau);
        let third = model.series_green(tau, 3, 24).expect("order 3").local();
        let fourth = model.series_green(tau, 4, 24).expect("order 4").local();
        let error = (fourth - expected).abs();
        worst = worst.max(error);
        println!("G({tau:.2}): ed={expected:.9} order3 {third:.9} order4 {fourth:.9}");
        assert!(
            (third - expected).abs() < 1.5e-2,
            "tau {tau}: {third} vs {expected}"
        );
        assert!(
            (fourth - expected).abs() < 5e-3,
            "tau {tau}: {fourth} vs {expected}"
        );
    }
    println!("worst fourth-order Green error {worst:.3e}");
}

/// The truncation at third order is accurate where `U beta` is small; check
/// that the residual shrinks with the order.
#[test]
fn series_truncation_converges() {
    let beta = 3.0;
    let model = ring_model(beta, 0.35);
    let exact = ExactPolaron::new(&model);
    let expected = exact.partition_ratio(&model);
    let mut previous = f64::INFINITY;
    for order in 1..=4 {
        let estimate = model.series_partition(order, 24).expect("series");
        let error = (estimate.total - expected).abs();
        println!(
            "order {order}: total={:.9} error={error:.3e}",
            estimate.total
        );
        assert!(
            error < previous,
            "order {order} did not improve: {error} vs {previous}"
        );
        previous = error;
    }
    assert!(previous < 1e-2);
}

// ---------------------------------------------------------------------------
// Monte Carlo
// ---------------------------------------------------------------------------

/// The Metropolis sampler is reproducible and agrees with the exact answer.
#[test]
fn monte_carlo_matches_exact_diagonalization() {
    let beta = 2.0;
    let model = ring_model(beta, 0.4);
    let exact = ExactPolaron::new(&model);
    let expected = exact.partition_ratio(&model);

    let sampler = CdetSampler::new(&model, CdetChannel::Partition, beta, 8).expect("sampler");
    let mut first_rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_1234);
    let first = sampler.run(&mut first_rng, 2000, 40000, 20);
    let mut second_rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_1234);
    let second = sampler.run(&mut second_rng, 2000, 40000, 20);
    assert_eq!(
        first.estimate.to_bits(),
        second.estimate.to_bits(),
        "seed reproducibility"
    );
    println!(
        "partition MC: estimate={:.9} +/- {:.9} (ed {expected:.9}), sign={:.6} +/- {:.6}, \
         vacuum={:.4}, order={:.3}",
        first.estimate,
        first.estimate_error,
        first.average_sign,
        first.average_sign_error,
        first.vacuum_fraction,
        first.average_order
    );
    let deviation = (first.estimate - expected).abs();
    let tolerance = 4.0 * first.estimate_error + 2e-3;
    assert!(
        deviation < tolerance,
        "partition MC {:.9} vs ed {expected:.9}, deviation {deviation:.3e} tolerance {tolerance:.3e}",
        first.estimate
    );
    // a mild sign problem: the average sign is the ratio of the signed series
    // sum to the sum of the absolute weights, i.e. 0.708 / 1.552 = 0.456
    assert!(
        first.average_sign > 0.4,
        "average sign {}",
        first.average_sign
    );
    assert!(first.vacuum_fraction > 0.0 && first.vacuum_fraction < 1.0);

    // Green's function channel at one time slice
    let tau = 1.0;
    let green_sampler =
        CdetSampler::new(&model, CdetChannel::LocalGreen, tau, 8).expect("green sampler");
    let mut green_rng = Xoshiro256PlusPlus::seed_from_u64(0xabcd_0001);
    let green = green_sampler.run(&mut green_rng, 2000, 40000, 20);
    let expected_green = exact.local_green(tau);
    println!(
        "local Green MC: tau={tau} estimate={:.9} +/- {:.9} (ed {expected_green:.9}), sign={:.6}, \
         vacuum={:.4}, order={:.3}",
        green.estimate,
        green.estimate_error,
        green.average_sign,
        green.vacuum_fraction,
        green.average_order
    );
    let deviation = (green.estimate - expected_green).abs();
    let tolerance = 4.0 * green.estimate_error + 2e-3;
    assert!(
        deviation < tolerance,
        "green MC {:.9} vs ed {expected_green:.9}, deviation {deviation:.3e} tolerance {tolerance:.3e}",
        green.estimate
    );
    assert!(green.average_sign > 0.3);
}

/// The sampled diagram order tracks the available configuration volume: a
/// shorter imaginary-time window admits fewer vertices.
#[test]
fn monte_carlo_order_grows_with_window() {
    let mut orders = Vec::new();
    for &beta in &[0.5, 2.0] {
        let model = ring_model(beta, 0.4);
        let sampler = CdetSampler::new(&model, CdetChannel::Partition, beta, 8).expect("sampler");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x0dd_ba11);
        let run = sampler.run(&mut rng, 2000, 20000, 10);
        println!(
            "beta={beta}: mean order {:.4}, vacuum {:.4}, sign {:.4}",
            run.average_order, run.vacuum_fraction, run.average_sign
        );
        assert!(run.average_order.is_finite() && run.average_order >= 0.0);
        orders.push(run.average_order);
    }
    assert!(orders[1] > orders[0] + 0.2, "orders {orders:?}");
    assert!(orders[0] < 0.5 && orders[1] > 0.3, "orders {orders:?}");
}

// ---------------------------------------------------------------------------
// argument handling
// ---------------------------------------------------------------------------

/// Invalid parameters are rejected with a `DiagrammaticError`.
#[test]
fn invalid_parameters_are_rejected() {
    assert!(PolaronModel::new(0, 0.4, 0.0, 0.0, 0.0, 0.5, 2.0).is_err());
    assert!(PolaronModel::new(4, 0.4, 0.0, 0.0, 0.0, 0.5, 0.0).is_err());
    assert!(PolaronModel::new(4, 0.4, 0.0, 0.0, 0.0, 0.5, -1.0).is_err());
    assert!(PolaronModel::new(4, f64::NAN, 0.0, 0.0, 0.0, 0.5, 2.0).is_err());
    assert!(PolaronModel::new(4, -0.4, 0.0, 0.0, 0.0, 0.5, 2.0).is_err());
    let model = ring_model(2.0, 0.4);
    assert!(model.series_partition(0, 1).is_err());
    assert!(model.series_partition(9, 24).is_err());
    assert!(model.series_green(0.0, 2, 16).is_err());
    assert!(model.series_green(2.5, 2, 16).is_err());
    let beta = model.beta();
    assert!(CdetSampler::new(&model, CdetChannel::Partition, 0.5 * beta, 4).is_err());
    assert!(CdetSampler::new(&model, CdetChannel::LocalGreen, beta, 0).is_err());
    assert!(decay_energy(1.0, 1.0, 0.5, 0.5).is_nan());
}

// ---------------------------------------------------------------------------
// custom models
// ---------------------------------------------------------------------------

/// The ring one-body matrix written out from its definition, independently of
/// the constructor: `-hopping` on every ring bond, `diagonal` on the diagonal.
fn circulant(sites: usize, hopping: f64, diagonal: f64) -> DMatrix<f64> {
    let mut matrix = DMatrix::<f64>::zeros(sites, sites);
    for row in 0..sites {
        for column in 0..sites {
            let bonded = (row + 1) % sites == column || (column + 1) % sites == row;
            if sites >= 3 && bonded {
                matrix[(row, column)] = -hopping;
            }
        }
        matrix[(row, row)] = diagonal;
    }
    matrix
}

/// Largest entrywise difference of two equally sized matrices.
fn matrix_gap(first: &DMatrix<f64>, second: &DMatrix<f64>) -> f64 {
    let mut worst = 0.0f64;
    for row in 0..first.nrows() {
        for column in 0..first.ncols() {
            worst = worst.max((first[(row, column)] - second[(row, column)]).abs());
        }
    }
    worst
}

/// The parameter constructor and the matrix constructor describe the same
/// model: the ring is the circulant matrix, and both paths hand back the same
/// spectrum, occupations, propagators, diagrams and series.
#[test]
fn parameter_path_matches_explicit_matrix_path() {
    // (sites, bath hopping, mu, impurity hopping, eps_d, interaction, beta)
    let cases = [
        (1usize, 0.0, 0.3, 0.0, 0.1, 1.2, 1.7),
        (2, 0.5, -0.2, 0.4, 0.05, 0.6, 2.3),
        (4, 0.5, 0.0, 0.3, 0.0, 0.4, 2.0),
        (5, 1.1, -0.37, 0.45, 0.2, -0.9, 3.1),
    ];
    let tolerance = 1.0e-12;
    for &(
        sites,
        bath_hopping,
        chemical_potential,
        impurity_hopping,
        impurity_offset,
        interaction,
        beta,
    ) in &cases
    {
        let parameters = PolaronModel::new(
            sites,
            bath_hopping,
            chemical_potential,
            impurity_hopping,
            impurity_offset,
            interaction,
            beta,
        )
        .expect("parameter model");
        let bath = circulant(sites, bath_hopping, -chemical_potential);
        let impurity = circulant(sites, impurity_hopping, impurity_offset);
        let matrices =
            PolaronModel::from_matrices(bath.clone(), impurity.clone(), interaction, beta)
                .expect("matrix model");

        let matrix_error = matrix_gap(parameters.bath_one_body(), &bath)
            .max(matrix_gap(parameters.impurity_one_body(), &impurity));
        assert!(
            matrix_error <= tolerance,
            "sites {sites}: the constructor matrix differs by {matrix_error:.3e}"
        );

        let mut value_error = (parameters.bath_number() - matrices.bath_number()).abs();
        value_error =
            value_error.max((parameters.bath_partition() - matrices.bath_partition()).abs());
        value_error = value_error
            .max((parameters.impurity_partition() - matrices.impurity_partition()).abs());
        value_error = value_error
            .max((parameters.free_local_green(0.7) - matrices.free_local_green(0.7)).abs());
        for level in 0..sites {
            value_error = value_error
                .max((parameters.bath_energies()[level] - matrices.bath_energies()[level]).abs());
            value_error = value_error.max(
                (parameters.impurity_energies()[level] - matrices.impurity_energies()[level]).abs(),
            );
            value_error = value_error
                .max((parameters.bath_density()[level] - matrices.bath_density()[level]).abs());
            for other in 0..sites {
                value_error = value_error.max(
                    (parameters.bath_propagator(level, 0.3, other, 0.1)
                        - matrices.bath_propagator(level, 0.3, other, 0.1))
                    .abs(),
                );
                value_error = value_error.max(
                    (parameters.bath_propagator(level, 1.7, other, 0.2)
                        - matrices.bath_propagator(level, 1.7, other, 0.2))
                    .abs(),
                );
                value_error = value_error.max(
                    (parameters.impurity_kernel(level, 0.9, other, 0.2)
                        - matrices.impurity_kernel(level, 0.9, other, 0.2))
                    .abs(),
                );
            }
        }
        let vertices = [Vertex::new(0, 0.4), Vertex::new(sites - 1, 1.1)];
        value_error = value_error
            .max((parameters.closed_weight(&vertices) - matrices.closed_weight(&vertices)).abs());
        value_error = value_error.max(
            (parameters.open_weight(1.5, &vertices) - matrices.open_weight(1.5, &vertices)).abs(),
        );
        let series_error = (parameters.series_partition(3, 12).expect("series").total
            - matrices.series_partition(3, 12).expect("series").total)
            .abs();
        println!(
            "sites {sites}: matrix {matrix_error:.3e}, values {value_error:.3e}, series {series_error:.3e}"
        );
        assert!(
            value_error <= tolerance,
            "sites {sites}: the two paths differ by {value_error:.3e}"
        );
        assert!(
            series_error <= tolerance,
            "sites {sites}: the series differ by {series_error:.3e}"
        );
    }
}

/// A four-site ring with alternating hopping -- a geometry the parameter
/// constructor cannot express -- checked against exact diagonalization.
fn dimerized_ring(beta: f64) -> PolaronModel {
    let mut bath = DMatrix::<f64>::zeros(4, 4);
    for &(from, to, amplitude) in &[
        (0usize, 1usize, 0.7),
        (2, 3, 0.7),
        (1, 2, 0.25),
        (3, 0, 0.25),
    ] {
        bath[(from, to)] -= amplitude;
        bath[(to, from)] -= amplitude;
    }
    let mut impurity = DMatrix::<f64>::zeros(4, 4);
    for &(from, to, amplitude) in &[
        (0usize, 1usize, 0.4),
        (2, 3, 0.4),
        (1, 2, 0.15),
        (3, 0, 0.15),
    ] {
        impurity[(from, to)] -= amplitude;
        impurity[(to, from)] -= amplitude;
    }
    for site in 0..4 {
        impurity[(site, site)] = 0.1;
    }
    PolaronModel::from_matrices(bath, impurity, 0.6, beta).expect("dimerized ring")
}

/// Dimerized ring: the matrix path is not a relabelled chain, so the free
/// spectrum, the partition function and the Green's function are compared with
/// an independent diagonalization of the many-body Hamiltonian.
#[test]
fn dimerized_ring_matches_exact_diagonalization() {
    let beta = 1.8;
    let model = dimerized_ring(beta);
    let exact = ExactPolaron::new(&model);

    // the ordered free spectrum of the bath
    let mut expected: Vec<f64> = SymmetricEigen::new(model.bath_one_body().clone())
        .eigenvalues
        .iter()
        .copied()
        .collect();
    expected.sort_by(f64::total_cmp);
    for (level, energy) in expected.iter().enumerate() {
        let spectral_gap = (model.bath_energies()[level] - energy).abs();
        assert!(
            spectral_gap < 1e-12,
            "level {level}: {} vs {energy}",
            model.bath_energies()[level]
        );
    }
    let density_gap = (model.bath_number() - exact.bath_number).abs();
    assert!(
        density_gap < 1e-12,
        "bath number {} vs {}",
        model.bath_number(),
        exact.bath_number
    );

    let expected_partition = exact.partition_ratio(&model);
    let third = model.series_partition(3, 12).expect("order 3");
    let third_fine = model.series_partition(3, 16).expect("order 3");
    let fourth = model.series_partition(4, 12).expect("order 4");
    println!(
        "dimerized ring: ed={expected_partition:.9} order3 s12={:.9} s16={:.9} order4 s12={:.9}",
        third.total, third_fine.total, fourth.total
    );
    let third_gap = (third_fine.total - expected_partition).abs();
    let fourth_gap = (fourth.total - expected_partition).abs();
    assert!(third_gap < 2.5e-2, "third order gap {third_gap:.3e}");
    assert!(fourth_gap < 8e-3, "fourth order gap {fourth_gap:.3e}");
    assert!(
        fourth_gap < third_gap,
        "order four did not improve: {fourth_gap:.3e} vs {third_gap:.3e}"
    );

    // impurity Green's function at several times
    for &tau in &[0.4, 1.0] {
        let expected = exact.local_green(tau);
        let fourth = model.series_green(tau, 4, 12).expect("order 4").local();
        let error = (fourth - expected).abs();
        println!("dimerized G({tau:.2}): ed={expected:.9} order4={fourth:.9} gap={error:.3e}");
        assert!(error < 2e-3, "tau {tau}: {fourth} vs {expected}");
    }

    // closed and open series are the same expansion
    let green = model.series_green(beta, 2, 8).expect("green series");
    let identity = model.sites() as f64 * green.local() / model.impurity_partition();
    let partition = model.series_partition(2, 8).expect("partition series");
    assert!(
        (partition.total - identity).abs() < 1e-12,
        "partition {} vs identity {identity}",
        partition.total
    );
}

/// Malformed one-body matrices are reported as invalid parameters.
#[test]
fn invalid_matrices_are_rejected() {
    fn expect_invalid(result: Result<PolaronModel, DiagrammaticError>, field: &str, needle: &str) {
        match result {
            Err(DiagrammaticError::InvalidParameter {
                field: actual,
                reason,
            }) => {
                assert_eq!(actual, field, "reason: {reason}");
                assert!(
                    reason.contains(needle),
                    "reason {reason:?} does not mention {needle:?}"
                );
            }
            other => panic!("expected an invalid parameter, got {other:?}"),
        }
    }
    let bath = DMatrix::<f64>::zeros(3, 3);
    let impurity = DMatrix::<f64>::zeros(3, 3);
    // not square
    expect_invalid(
        PolaronModel::from_matrices(DMatrix::zeros(3, 4), impurity.clone(), 0.4, 2.0),
        "bath_one_body",
        "square",
    );
    // different dimensions
    expect_invalid(
        PolaronModel::from_matrices(bath.clone(), DMatrix::zeros(4, 4), 0.4, 2.0),
        "impurity_one_body",
        "same dimension",
    );
    // asymmetric
    let mut asymmetric = bath.clone();
    asymmetric[(0, 1)] = 0.3;
    expect_invalid(
        PolaronModel::from_matrices(asymmetric, impurity.clone(), 0.4, 2.0),
        "bath_one_body",
        "symmetric",
    );
    let mut asymmetric = impurity.clone();
    asymmetric[(2, 1)] = -0.25;
    expect_invalid(
        PolaronModel::from_matrices(bath.clone(), asymmetric, 0.4, 2.0),
        "impurity_one_body",
        "symmetric",
    );
    // non-finite
    let mut not_finite = bath.clone();
    not_finite[(1, 1)] = f64::NAN;
    expect_invalid(
        PolaronModel::from_matrices(not_finite, impurity.clone(), 0.4, 2.0),
        "bath_one_body",
        "not finite",
    );
    // empty
    expect_invalid(
        PolaronModel::from_matrices(DMatrix::zeros(0, 0), DMatrix::zeros(0, 0), 0.4, 2.0),
        "bath_one_body",
        "empty",
    );
    // scalar parameters
    expect_invalid(
        PolaronModel::from_matrices(bath.clone(), impurity.clone(), f64::INFINITY, 2.0),
        "interaction",
        "finite",
    );
    expect_invalid(
        PolaronModel::from_matrices(bath, impurity, 0.4, 0.0),
        "beta",
        "positive",
    );
}
