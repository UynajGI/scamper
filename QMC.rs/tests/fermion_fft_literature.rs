#![cfg(not(debug_assertions))]
//! Exact literature checks for the FFT-accelerated determinant-free
//! representation of Kong et al. (2025), "FFT-accelerated auxiliary variable
//! MCMC for fermionic lattice models: a determinant-free approach with
//! O(N log N) complexity".
//!
//! Two claims of the paper are pinned down quantitatively here:
//!
//! * the free limit. At `U = 0` the potential is the identity, so each
//!   transfer matrix (their Eq. 12) is diagonal in momentum space and the
//!   product over the imaginary-time slices (Eq. 15) has to reproduce the free
//!   propagator `exp(-beta eps_k)` exactly. The momentum occupation then
//!   follows the Fermi function and is a step at the non-interacting Fermi
//!   surface everywhere outside the thermal window `|eps| < 4 / beta` -- the
//!   sharp step the paper reports in its Fig. 1 for `U/t = 1`.
//! * the strong-coupling limit. At large `U/t` the half-filled Hubbard model
//!   maps onto the Heisenberg model with `J = 4 t^2 / U`, so the energy per
//!   site has to approach `-U/4 - J/2`, the double occupancy has to vanish and
//!   the local moment `<(S_i)^2> = (3/4)(1 - 2<n_up n_down>)` has to saturate
//!   at `3/4` -- the regime of the paper's Fig. 2. That line is checked
//!   against a dense exact diagonalisation of the four-site ring.
//!
//! Everything in this file is exact: the free propagator is cross-checked
//! against a real-space Green's function diagonalised independently of the FFT
//! kernel, and the interacting line against exact diagonalisation. The
//! repository's many-body samplers are deliberately *not* used to produce
//! two-dimensional interacting numbers: the coupled FFT sampler draws
//! worldlines from the modulus kernel without the fermionic determinant (see
//! `shipped_coupled_sampler_status_quo` in `fermion_fft_coupled.rs`), and the
//! DQMC sampler drifts at `4x4` beyond weak coupling (see the module
//! documentation of `qmc_rs::fermion::dqmc`). Both are documented defects
//! outside the FFT module, and neither can be trusted to reproduce the
//! paper's `32x32` data.

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::fermion::fft::{FourierKernel, MessageScratch, MomentumGrid};
use qmc_rs::fermion::hubbard::HubbardModel;
use qmc_rs::graph::CsrGraph;

/// Hopping amplitude used throughout, `t = 1`.
const HOPPING: f64 = 1.0;

/// Periodic ring used for the exact diagonalisation checks.
const RING_SITES: usize = 4;

/// Nearest-neighbour bonds of the four-site ring.
const RING_BONDS: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 3), (3, 0)];

// ---------------------------------------------------------------------------
// Lattice conventions
// ---------------------------------------------------------------------------

/// Site positions of a `width x width` periodic square lattice, site index
/// `x + width * y` (the convention of [`CsrGraph::square`]).
fn coordinates(width: usize) -> Vec<(f64, f64)> {
    (0..width * width)
        .map(|site| ((site % width) as f64, (site / width) as f64))
        .collect()
}

/// Momentum grid of a `width x width` periodic square lattice, momentum index
/// `nx + width * ny`.
fn momenta(width: usize) -> Vec<(f64, f64)> {
    let step = std::f64::consts::TAU / width as f64;
    let mut waves = Vec::with_capacity(width * width);
    for ny in 0..width {
        for nx in 0..width {
            waves.push((step * nx as f64, step * ny as f64));
        }
    }
    waves
}

/// Single-particle dispersion `eps_k = -2 t (cos kx + cos ky)`.
fn dispersion(wave: (f64, f64)) -> f64 {
    -2.0 * HOPPING * (wave.0.cos() + wave.1.cos())
}

fn square_model(width: usize, interaction: f64, beta: f64, slices: usize) -> HubbardModel {
    let graph = CsrGraph::square(width, width, true).expect("periodic square");
    HubbardModel::new(graph, HOPPING, interaction, 0.0, beta, slices).expect("square model")
}

/// Single-particle hopping matrix of the periodic square lattice, in the same
/// site convention as [`coordinates`].
fn real_space_hopping(width: usize) -> DMatrix<f64> {
    let sites = width * width;
    let mut hopping = DMatrix::<f64>::zeros(sites, sites);
    for y in 0..width {
        for x in 0..width {
            let site = x + width * y;
            let right = (x + 1) % width + width * y;
            let up = x + width * ((y + 1) % width);
            for neighbour in [right, up] {
                if neighbour == site {
                    continue;
                }
                hopping[(site, neighbour)] -= HOPPING;
                hopping[(neighbour, site)] -= HOPPING;
            }
        }
    }
    hopping
}

/// Equal-time single-particle Green's function `(1 + exp(beta K))^{-1}`, built
/// from a symmetric eigendecomposition and therefore independent of the FFT
/// kernel.
fn real_space_green(hopping: &DMatrix<f64>, beta: f64) -> DMatrix<f64> {
    let eigen = SymmetricEigen::new(hopping.clone());
    let sites = hopping.nrows();
    let mut green = DMatrix::<f64>::zeros(sites, sites);
    for (index, energy) in eigen.eigenvalues.iter().enumerate() {
        let occupation = 1.0 / (1.0 + (beta * energy).exp());
        let vector = eigen.eigenvectors.column(index);
        green += occupation * (vector * vector.transpose());
    }
    green
}

// ---------------------------------------------------------------------------
// Free limit
// ---------------------------------------------------------------------------

/// At `U = 0` the transfer matrix is diagonal in momentum space, so the
/// displaced worldline propagator of Eq. 12 composed over the slices (Eq. 15)
/// has to be `exp(-beta eps_k)` on the diagonal and zero elsewhere, and the
/// momentum occupation has to be the Fermi function with a step at the
/// non-interacting Fermi surface.
#[test]
fn free_kernel_reproduces_the_free_filling_and_its_fermi_step() {
    let beta = 4.0;
    let slices = 4;
    for width in [4usize, 8] {
        let sites = width * width;
        let model = square_model(width, 0.0, beta, slices);
        let grid = MomentumGrid::square(width, width).expect("momentum grid");
        let mut kernel = FourierKernel::from_hubbard(&model, grid).expect("kernel");
        kernel
            .set_fields(&vec![1i8; slices * sites])
            .expect("fields");
        let mut scratch = MessageScratch::new(sites, slices + 1);
        let propagator = kernel.propagator(0, &mut scratch).expect("propagator");

        let waves = momenta(width);
        let positions = coordinates(width);
        let green = real_space_green(&real_space_hopping(width), beta);

        let mut occupation = vec![0.0f64; waves.len()];
        let mut worst_off_diagonal: f64 = 0.0;
        let mut worst_diagonal: f64 = 0.0;
        for (row, wave) in waves.iter().enumerate() {
            let expected = (-beta * dispersion(*wave)).exp();
            let diagonal = propagator[row * sites + row];
            worst_diagonal = worst_diagonal.max((diagonal.re - expected).abs() / expected.max(1.0));
            assert!(
                diagonal.im.abs() <= 1e-10 * expected.max(1.0),
                "L {width}: momentum {row} carries an imaginary propagator {:.3e}",
                diagonal.im
            );
            for column in 0..waves.len() {
                if column != row {
                    worst_off_diagonal =
                        worst_off_diagonal.max(propagator[row * sites + column].abs());
                }
            }

            // Occupation from the real-space Green's function: no FFT, no
            // momentum-space propagator, only the plane-wave convention.
            let mut value = 0.0;
            for (a, position_a) in positions.iter().enumerate() {
                for (b, position_b) in positions.iter().enumerate() {
                    let phase = ((position_a.0 - position_b.0) * wave.0
                        + (position_a.1 - position_b.1) * wave.1)
                        .cos();
                    value += phase * green[(a, b)];
                }
            }
            occupation[row] = 2.0 * value / sites as f64;
            let analytic = 2.0 / (1.0 + (beta * dispersion(*wave)).exp());
            assert!(
                (occupation[row] - analytic).abs() <= 1e-9,
                "L {width}: filling at momentum {row} {:.12} vs Fermi function {analytic:.12}",
                occupation[row]
            );
        }

        assert!(
            worst_diagonal <= 1e-10,
            "L {width}: propagator differs from exp(-beta eps_k) by {worst_diagonal:.3e}"
        );
        assert!(
            worst_off_diagonal <= 1e-10,
            "L {width}: off-diagonal propagator {worst_off_diagonal:.3e}"
        );
        let total: f64 = occupation.iter().sum();
        assert!(
            (total / sites as f64 - 1.0).abs() <= 1e-9,
            "L {width}: filling {:.9} is not half filling",
            total / sites as f64
        );

        println!(
            "L = {width}: propagator deviation {:.2e}, off-diagonal {:.2e}",
            worst_diagonal, worst_off_diagonal
        );
        // The paper's Fig. 1: outside the thermal window the filling is a step
        // function at the non-interacting Fermi surface.
        let window = 4.0 / beta;
        let mut nearest: Vec<usize> = (0..waves.len()).collect();
        nearest.sort_by(|a, b| {
            dispersion(waves[*a])
                .abs()
                .total_cmp(&dispersion(waves[*b]).abs())
        });
        for index in nearest.iter().take(6) {
            let energy = dispersion(waves[*index]);
            println!(
                "  L = {width}: eps {energy:+.5}, |eps| {:.5}, n_k {:.6}",
                energy.abs(),
                occupation[*index]
            );
        }
        for (index, wave) in waves.iter().enumerate() {
            let energy = dispersion(*wave);
            if energy.abs() > window {
                let step = if energy < 0.0 { 2.0 } else { 0.0 };
                assert!(
                    (occupation[index] - step).abs() <= 0.05,
                    "L {width}: filling {:.6} at eps {energy:+.5} is not a step",
                    occupation[index]
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Strong-coupling limit
// ---------------------------------------------------------------------------

/// Bit patterns of `particles` fermions on `sites` sites.
fn half_filled(sites: usize, particles: usize) -> Vec<u64> {
    (0u64..(1u64 << sites))
        .filter(|state| state.count_ones() as usize == particles)
        .collect()
}

/// `c_site |state>`, with the Jordan-Wigner sign of the occupied sites below
/// `site`.
fn annihilate(state: u64, site: usize) -> Option<(u64, f64)> {
    if (state >> site) & 1 == 0 {
        return None;
    }
    let sign = if (state & ((1 << site) - 1)).count_ones() % 2 == 0 {
        1.0
    } else {
        -1.0
    };
    Some((state & !(1u64 << site), sign))
}

/// `c^dagger_site |state>`.
fn create(state: u64, site: usize) -> Option<(u64, f64)> {
    if (state >> site) & 1 == 1 {
        return None;
    }
    let sign = if (state & ((1 << site) - 1)).count_ones() % 2 == 0 {
        1.0
    } else {
        -1.0
    };
    Some((state | (1u64 << site), sign))
}

/// Exact finite-temperature observables of the half-filled four-site ring.
struct RingExact {
    /// Energy per site.
    energy: f64,
    /// Double occupancy per site.
    double_occupancy: f64,
    /// Momentum occupation on the momenta `2 pi k / N`.
    momentum_occupation: Vec<f64>,
    /// Staggered structure factor `3 <M^2> / N` with
    /// `M = (1/2) sum_i (-1)^i (n_up - n_down)`.
    staggered: f64,
}

/// Dense diagonalisation of the half-filled (`N_up = N_down = N/2`) Hubbard
/// ring. Both spin sectors carry the same particle number, exactly like the
/// canonical sampler in this crate.
fn ring_exact(interaction: f64, beta: f64) -> RingExact {
    let sites = RING_SITES;
    let particles = sites / 2;
    let basis = half_filled(sites, particles);
    let sector = basis.len();
    let lookup: std::collections::HashMap<u64, usize> = basis
        .iter()
        .enumerate()
        .map(|(index, state)| (*state, index))
        .collect();
    let dimension = sector * sector;
    let mut hamiltonian = DMatrix::<f64>::zeros(dimension, dimension);

    for (row_up, up_state) in basis.iter().enumerate() {
        for (row_down, down_state) in basis.iter().enumerate() {
            let column = row_up * sector + row_down;
            for site in 0..sites {
                let occupation_up = ((up_state >> site) & 1) as f64;
                let occupation_down = ((down_state >> site) & 1) as f64;
                hamiltonian[(column, column)] +=
                    interaction * (occupation_up - 0.5) * (occupation_down - 0.5);
            }
            for (left, right) in RING_BONDS {
                for spin in 0..2 {
                    let state = if spin == 0 { *up_state } else { *down_state };
                    for (from, to) in [(left, right), (right, left)] {
                        let Some((removed, first)) = annihilate(state, from) else {
                            continue;
                        };
                        let Some((created, second)) = create(removed, to) else {
                            continue;
                        };
                        let (target_up, target_down) = if spin == 0 {
                            (created, *down_state)
                        } else {
                            (*up_state, created)
                        };
                        let row = lookup[&target_up] * sector + lookup[&target_down];
                        hamiltonian[(row, column)] -= HOPPING * first * second;
                    }
                }
            }
        }
    }

    let eigen = SymmetricEigen::new(hamiltonian);
    let lowest = eigen
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let weights: Vec<f64> = eigen
        .eigenvalues
        .iter()
        .map(|energy| (-beta * (energy - lowest)).exp())
        .collect();
    let normalisation: f64 = weights.iter().sum();

    let mut energy = 0.0;
    let mut double_occupancy = 0.0;
    let mut staggered = 0.0;
    let mut momentum_occupation = vec![0.0f64; sites];
    for (index, weight) in weights.iter().enumerate() {
        let probability = weight / normalisation;
        energy += probability * eigen.eigenvalues[index];
        let vector = eigen.eigenvectors.column(index);

        // Diagonal observables: the double occupancy and the squared staggered
        // moment. Both are diagonal in the occupation basis.
        let mut local_double = 0.0;
        let mut local_square = 0.0;
        for (column, amplitude) in vector.iter().enumerate() {
            let square = amplitude * amplitude;
            if square == 0.0 {
                continue;
            }
            let up_state = basis[column / sector];
            let down_state = basis[column % sector];
            let mut imbalance = 0.0;
            for site in 0..sites {
                let occupation_up = ((up_state >> site) & 1) as f64;
                let occupation_down = ((down_state >> site) & 1) as f64;
                local_double += square * occupation_up * occupation_down;
                let sign = if site % 2 == 0 { 1.0 } else { -1.0 };
                imbalance += 0.5 * sign * (occupation_up - occupation_down);
            }
            local_square += square * imbalance * imbalance;
        }
        double_occupancy += probability * local_double / sites as f64;
        staggered += probability * 3.0 * local_square / sites as f64;

        // One-particle density matrix of this eigenvector, per spin.
        for spin in 0..2 {
            let mut density = vec![0.0f64; sites * sites];
            for column in 0..dimension {
                let amplitude = vector[column];
                if amplitude == 0.0 {
                    continue;
                }
                let up_state = basis[column / sector];
                let down_state = basis[column % sector];
                let state = if spin == 0 { up_state } else { down_state };
                for target in 0..sites {
                    for source in 0..sites {
                        let Some((removed, first)) = annihilate(state, source) else {
                            continue;
                        };
                        let Some((created, second)) = create(removed, target) else {
                            continue;
                        };
                        let row = if spin == 0 {
                            lookup[&created] * sector + (column % sector)
                        } else {
                            (column / sector) * sector + lookup[&created]
                        };
                        density[target * sites + source] +=
                            vector[row] * amplitude * first * second;
                    }
                }
            }
            for (momentum, occupation) in momentum_occupation.iter_mut().enumerate() {
                let mut value = 0.0;
                for target in 0..sites {
                    for source in 0..sites {
                        let phase = std::f64::consts::TAU
                            * momentum as f64
                            * (target as f64 - source as f64)
                            / sites as f64;
                        value += phase.cos() * density[target * sites + source];
                    }
                }
                *occupation += probability * value / sites as f64;
            }
        }
    }

    RingExact {
        energy: energy / sites as f64,
        double_occupancy,
        momentum_occupation,
        staggered,
    }
}

/// At large `U/t` the half-filled Hubbard model becomes the Heisenberg
/// antiferromagnet with `J = 4 t^2 / U`. On the four-site ring the Heisenberg
/// ground state has `E = -2 J`, i.e. `E/N = -J/2 = -2 t^2 / U`, so
/// `E/N + U/4` has to follow `-2 t^2 / U`; the double occupancy has to vanish
/// and the local moment has to saturate at `3/4` (the paper's Fig. 2).
#[test]
fn strong_coupling_limit_matches_the_heisenberg_scaling() {
    let beta = 4.0;
    let mut rows = Vec::new();
    for interaction in [4.0f64, 8.0, 20.0] {
        let exact = ring_exact(interaction, beta);
        let exchange = 4.0 * HOPPING * HOPPING / interaction;
        let residual = exact.energy + 0.25 * interaction;
        let moment = 0.75 * (1.0 - 2.0 * exact.double_occupancy);
        let total: f64 = exact.momentum_occupation.iter().sum();
        assert!(
            (total / RING_SITES as f64 - 1.0).abs() <= 1e-9,
            "U {interaction}: ring filling {:.9} is not half filling",
            total / RING_SITES as f64
        );
        println!(
            "U {interaction:5.1}: E/N {:+.6}, E/N + U/4 {:+.6} (Heisenberg -J/2 = {:+.6}), \
             D {:.6}, local moment {:.6}, S(pi,pi) {:.4}",
            exact.energy,
            residual,
            -0.5 * exchange,
            exact.double_occupancy,
            moment,
            exact.staggered
        );
        rows.push((
            interaction,
            residual,
            exact.double_occupancy,
            moment,
            exact.staggered,
        ));
    }

    // `E/N + U/4` tracks `-2 t^2 / U` up to the third-order correction.
    for (interaction, residual, _, _, _) in &rows {
        let target = -2.0 * HOPPING * HOPPING / interaction;
        let tolerance = 0.30 * target.abs() + 1e-3;
        assert!(
            (residual - target).abs() <= tolerance,
            "U {interaction}: E/N + U/4 {residual:+.6} vs Heisenberg {target:+.6}"
        );
    }

    // Same lattice and temperature without interactions: the staggered
    // structure factor of the free system, for contrast with the paper's
    // Fig. 1 (no AF peak) against its Fig. 2 (AF peak).
    let free = ring_exact(0.0, beta);
    println!(
        "free: S(pi,pi) {:.4}, D {:.6}, local moment {:.6}",
        free.staggered,
        free.double_occupancy,
        0.75 * (1.0 - 2.0 * free.double_occupancy)
    );
    for (interaction, _, _, _, staggered) in &rows {
        assert!(
            *staggered > free.staggered,
            "U {interaction}: S(pi,pi) {staggered:.4} is not enhanced over the free value {:.4}",
            free.staggered
        );
    }

    let (_, _, double_4, moment_4, staggered_4) = rows[0];
    let (_, _, double_8, moment_8, staggered_8) = rows[1];
    let (_, _, double_20, moment_20, staggered_20) = rows[2];
    assert!(
        double_20 < double_8 && double_8 < double_4 && double_4 < 0.1,
        "double occupancy does not vanish with U: {double_4:.5} {double_8:.5} {double_20:.5}"
    );
    assert!(
        moment_20 > moment_8 && moment_8 > moment_4 && moment_20 > 0.7,
        "local moment does not saturate: {moment_4:.5} {moment_8:.5} {moment_20:.5}"
    );
    assert!(
        staggered_4 > 1.0 && staggered_8 > 1.0 && staggered_20 > 1.0,
        "antiferromagnetic correlations stay weak: \
         {staggered_4:.4} {staggered_8:.4} {staggered_20:.4}"
    );
    assert!(
        staggered_20 > 1.0,
        "the strong-coupling ring is not antiferromagnetic: S(pi,pi) {staggered_20:.4}"
    );
}

/// Simpson quadrature of `f` on `[-limit, limit]` for a standard-normal
/// measure, i.e. `int f(sigma) e^{-sigma^2/2} dsigma / sqrt(2 pi)`.
fn integrate_standard_normal(limit: f64, panels: usize, mut f: impl FnMut(f64) -> f64) -> f64 {
    let step = 2.0 * limit / (2 * panels) as f64;
    let mut total = f(-limit) + f(limit);
    for index in 1..(2 * panels) {
        let point = -limit + step * index as f64;
        let weight = if index % 2 == 0 { 2.0 } else { 4.0 };
        total += weight * f(point);
    }
    total * step / 3.0 / (2.0 * std::f64::consts::PI).sqrt()
}

/// Kong 2025, Eqs. (19) and (20): the attractive channel `U < 0` uses a
/// continuous Gaussian field. The printed prefactor of Eq. (19) cannot be
/// right: at `n_up = n_down = 0` the left side is `1` while the right side is
/// `exp(+|U| dtau / 4)`. Flipping the exponent to `exp(-|U| dtau / 8)` makes the
/// identity exact for all four occupations, and that is the sign under which
/// Eq. (20) follows: the integrand is a Gaussian in `sigma` with mean
/// `sqrt(|U| dtau) (n - 1/2)` and unit variance.
#[test]
fn attractive_channel_gaussian_identity_holds_with_the_corrected_prefactor() {
    let occupations = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)];
    for coupling in [0.25f64, 1.0, 2.0] {
        let root = coupling.sqrt();
        for (up, down) in occupations {
            let density = up + down;
            let integral = integrate_standard_normal(9.0, 4000, |sigma| {
                (-0.5 * sigma * sigma + root * sigma * (density - 0.5)).exp()
            });
            let exact = (coupling * up * down).exp();
            let corrected = (-0.125 * coupling).exp() * integral;
            let printed = (0.125 * coupling).exp() * integral;
            assert!(
                (corrected - exact).abs() <= 1e-10 * exact.max(1.0),
                "corrected identity broke: |U|dtau {coupling}, n_up {up}, n_down {down}: \
                 {corrected} vs {exact}"
            );
            assert!(
                (printed - exact).abs() > 1e-3,
                "the prefactor printed in Eq. (19) should miss the identity: \
                 |U|dtau {coupling}, n_up {up}, n_down {down}: {printed} vs {exact}"
            );

            // Eq. (20): mean and variance of the normalized Gaussian weight.
            let norm = integrate_standard_normal(9.0, 4000, |sigma| {
                (-0.5 * sigma * sigma + root * sigma * (density - 0.5)).exp()
            });
            let first = integrate_standard_normal(9.0, 4000, |sigma| {
                sigma * (-0.5 * sigma * sigma + root * sigma * (density - 0.5)).exp()
            }) / norm;
            let second = integrate_standard_normal(9.0, 4000, |sigma| {
                sigma * sigma * (-0.5 * sigma * sigma + root * sigma * (density - 0.5)).exp()
            }) / norm;
            let mean = root * (density - 0.5);
            assert!(
                (first - mean).abs() <= 1e-9,
                "Eq. (20) mean: |U|dtau {coupling}, density {density}: {first} vs {mean}"
            );
            assert!(
                (second - first * first - 1.0).abs() <= 1e-8,
                "Eq. (20) variance: |U|dtau {coupling}, density {density}: {}",
                second - first * first
            );
        }
    }
}
