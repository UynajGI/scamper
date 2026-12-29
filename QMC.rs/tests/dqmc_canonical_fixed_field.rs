use nalgebra::DMatrix;
#[cfg(not(debug_assertions))]
use nalgebra::Matrix2;
use qmc_rs::fermion::dqmc_canonical::{canonical_configuration, CanonicalSpin};
use qmc_rs::fermion::fft::{
    canonical_sector_weight, FourierKernel, MessageScratch, MomentumGrid, C64,
};
use qmc_rs::fermion::HubbardModel;
use qmc_rs::graph::CsrGraph;
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn check_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() < tolerance,
        "{actual:.16e} vs {expected:.16e}"
    );
}

fn potential_origin_product(model: &HubbardModel, fields: &[i8], spin: f64) -> DMatrix<f64> {
    let sites = model.site_count();
    let symmetric = model.propagator(spin, fields);
    let symmetric = DMatrix::from_row_slice(sites, sites, symmetric.data());
    let columns: Vec<_> = (0..sites)
        .map(|site| nalgebra::DVector::from_vec(model.half_hop_column(site)))
        .collect();
    let half = DMatrix::from_columns(&columns);
    &half * symmetric * half.clone().try_inverse().unwrap()
}

fn dense_minor_projection(product: &DMatrix<f64>, count: usize) -> CanonicalSpin {
    let sites = product.nrows();
    let mut weight = 0.0;
    let mut density = DMatrix::zeros(sites, sites);
    let mut pairs = DMatrix::zeros(sites, sites);
    for mask in (0u32..1 << sites).filter(|mask| mask.count_ones() as usize == count) {
        let occupied: Vec<_> = (0..sites).filter(|site| mask & (1 << site) != 0).collect();
        let minor = DMatrix::from_fn(count, count, |i, j| product[(occupied[i], occupied[j])]);
        let minor_weight = if count == 0 { 1.0 } else { minor.determinant() };
        weight += minor_weight;
        for (row, &site) in occupied.iter().enumerate() {
            for &other in &occupied {
                pairs[(site, other)] += minor_weight;
            }
            // Differentiate the minors under (I + eps E_(site,i)) B.
            // It inserts c_site^dagger c_i into the projected trace.
            for i in 0..sites {
                let mut varied = minor.clone();
                for (column, &occupied_site) in occupied.iter().enumerate() {
                    varied[(row, column)] = product[(i, occupied_site)];
                }
                density[(i, site)] += varied.determinant();
            }
        }
    }
    CanonicalSpin {
        sign: weight.signum(),
        log_abs_weight: weight.abs().ln(),
        density: density / weight,
        density_pairs: pairs / weight,
    }
}

#[test]
fn nonsymmetric_product_matches_dense_fock_trace_and_fft_cycles() {
    let model =
        HubbardModel::new(CsrGraph::chain(4, true).unwrap(), 1.0, 3.0, 0.25, 1.5, 13).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(40513);
    let fields: Vec<i8> = (0..model.field_count())
        .map(|_| if rng.random::<bool>() { 1 } else { -1 })
        .collect();
    let grid = MomentumGrid::chain(4).unwrap();
    let mut fft = FourierKernel::from_hubbard(&model, grid.clone()).unwrap();
    fft.set_fields(&fields).unwrap();
    let mut scratch = MessageScratch::new(model.site_count(), model.slices() + 1);
    let products = [1.0, -1.0].map(|spin| potential_origin_product(&model, &fields, spin));
    let momentum_products = [0, 1].map(|spin| fft.propagator(spin, &mut scratch).unwrap());
    for product in &products {
        assert!((product - product.transpose()).amax() > 0.01);
    }
    let mut max_imaginary = 0.0_f64;
    for counts in [[2, 2], [1, 3], [0, 4]] {
        let actual = canonical_configuration(&model, &fields, counts).unwrap();
        let expected = [0, 1].map(|spin| dense_minor_projection(&products[spin], counts[spin]));
        for (spin, projected) in [&actual.up, &actual.down].into_iter().enumerate() {
            let reference = &expected[spin];
            assert_eq!(projected.sign, reference.sign);
            check_close(projected.log_abs_weight, reference.log_abs_weight, 1e-10);
            assert!((&projected.density - &reference.density).amax() < 1e-10);
            assert!((&projected.density_pairs - &reference.density_pairs).amax() < 1e-10);
            let occupation = projected.momentum_occupations(&grid).unwrap();
            check_close(
                (occupation.iter().copied().sum::<C64>() - C64::real(counts[spin] as f64)).abs(),
                0.0,
                1e-10,
            );
            if counts[spin] == 0 {
                continue;
            }
            let weight = canonical_sector_weight(&momentum_products[spin], 4, counts[spin])
                .unwrap()
                .signed;
            check_close(projected.log_abs_weight, weight.re.abs().ln(), 1e-8);
            assert_eq!(projected.sign, weight.re.signum());
            check_close(weight.im / weight.re, 0.0, 1e-10);
            for (k, exact) in occupation.into_iter().enumerate() {
                let mut excluded = momentum_products[spin].clone();
                excluded[k * 4..(k + 1) * 4].fill(C64::default());
                let without = canonical_sector_weight(&excluded, 4, counts[spin])
                    .unwrap()
                    .signed;
                check_close(
                    (exact - (C64::real(1.0) - without / weight)).abs(),
                    0.0,
                    1e-8,
                );
                max_imaginary = max_imaginary.max(exact.im.abs());
            }
        }
        let correlation = actual.longitudinal_spin_correlations();
        for i in 0..4 {
            for j in 0..4 {
                let [up, down] = &expected;
                let moment = (up.density_pairs[(i, j)] + down.density_pairs[(i, j)]
                    - up.density[(i, i)] * down.density[(j, j)]
                    - down.density[(i, i)] * up.density[(j, j)])
                    / 4.0;
                check_close(correlation[(i, j)], moment, 1e-10);
            }
        }
        let factors = actual.longitudinal_structure_factor(&grid).unwrap();
        for (k, factor) in factors.into_iter().enumerate() {
            let mut expected_factor = 0.0;
            for i in 0..4 {
                for j in 0..4 {
                    expected_factor +=
                        grid.plane_phase(k, grid.difference(i, j)).re * correlation[(i, j)] / 4.0;
                }
            }
            check_close(factor, expected_factor, 1e-10);
        }
        check_close(
            actual.longitudinal_structure_factor(&grid).unwrap()[0],
            (counts[0] as f64 - counts[1] as f64).powi(2) / 16.0,
            1e-10,
        );
    }
    assert!(max_imaginary > 1e-6);
}

#[cfg(not(debug_assertions))]
fn log_add(a: f64, b: f64) -> f64 {
    let largest = a.max(b);
    if largest == f64::NEG_INFINITY {
        largest
    } else {
        largest + (a.min(b) - largest).exp().ln_1p()
    }
}

#[cfg(not(debug_assertions))]
fn log_coefficient(scales: impl Iterator<Item = f64>, particles: usize) -> f64 {
    let mut coefficients = vec![f64::NEG_INFINITY; particles + 1];
    coefficients[0] = 0.0;
    for scale in scales {
        for n in (1..=particles).rev() {
            coefficients[n] = log_add(coefficients[n], scale + coefficients[n - 1]);
        }
    }
    coefficients[particles]
}

// Constant-in-time checkerboard fields couple only k and k+(pi,pi) in the FFT
// slice. Diagonalize each well-conditioned 2x2 block before raising it to 1024
// slices, then count occupied eigenmodes via an independent log-space recursion.
#[cfg(not(debug_assertions))]
fn fft_checkerboard_projection(
    fft: &FourierKernel,
    spin: usize,
    particles: usize,
) -> (f64, Vec<f64>) {
    let grid = fft.grid();
    let sites = grid.site_count();
    let staggered = grid.index(&[4, 4]);
    let mut scales = Vec::with_capacity(sites);
    let mut overlaps = Vec::with_capacity(sites);
    for k in 0..sites {
        let partner = grid.difference(k, staggered);
        if k >= partner {
            continue;
        }
        let basis = [k, partner];
        let slice = Matrix2::from_fn(|i, j| {
            let entry = fft.element(0, spin, basis[i], basis[j]);
            check_close(entry.im, 0.0, 1e-12);
            entry.re
        });
        let eig = slice.symmetric_eigen();
        for (mode, value) in eig.eigenvalues.into_iter().enumerate() {
            scales.push(fft.slices() as f64 * value.ln());
            overlaps.push([
                (k, eig.eigenvectors[(0, mode)].powi(2)),
                (partner, eig.eigenvectors[(1, mode)].powi(2)),
            ]);
        }
    }
    let log_weight = log_coefficient(scales.iter().copied(), particles);
    let mut occupation = vec![0.0; sites];
    for (occupied, &scale) in scales.iter().enumerate() {
        let other = scales
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(mode, value)| (occupied != mode).then_some(value));
        let probability = (scale + log_coefficient(other, particles - 1) - log_weight).exp();
        for (k, overlap) in overlaps[occupied] {
            occupation[k] += probability * overlap;
        }
    }
    (log_weight, occupation)
}

#[test]
#[cfg(not(debug_assertions))]
fn low_temperature_checkerboard_matches_fft_log_polynomial() {
    let grid = MomentumGrid::square(8, 8).unwrap();
    for interaction in [1.0, 20.0] {
        let model = HubbardModel::new(
            CsrGraph::square(8, 8, true).unwrap(),
            1.0,
            interaction,
            0.0,
            32.0,
            1024,
        )
        .unwrap();
        let fields: Vec<i8> = (0..model.field_count())
            .map(|i| {
                let site = i % 64;
                if (site / 8 + site % 8) % 2 == 0 {
                    1
                } else {
                    -1
                }
            })
            .collect();
        let mut fft = FourierKernel::from_hubbard(&model, grid.clone()).unwrap();
        fft.set_fields(&fields).unwrap();
        let start = std::time::Instant::now();
        let actual = canonical_configuration(&model, &fields, [32, 32]).unwrap();
        let elapsed = start.elapsed();
        for (spin, projected) in [&actual.up, &actual.down].into_iter().enumerate() {
            let (log_weight, occupation) = fft_checkerboard_projection(&fft, spin, 32);
            let log_error = (projected.log_abs_weight - log_weight).abs();
            let momentum = projected.momentum_occupations(&grid).unwrap();
            let momentum_error = momentum
                .iter()
                .zip(&occupation)
                .map(|(&a, &b)| (a - C64::real(b)).abs())
                .fold(0.0, f64::max);
            eprintln!("U={interaction} spin={spin} log_Z={log_weight:.12} log_Z_error={log_error:.2e} max_nk_error={momentum_error:.2e} projection={elapsed:?}");
            assert_eq!(projected.sign, 1.0);
            assert!(log_error < 1e-8);
            assert!(momentum_error < 1e-8);
        }
        check_close(
            actual.longitudinal_structure_factor(&grid).unwrap()[0],
            0.0,
            1e-9,
        );
    }
}

#[test]
#[cfg(not(debug_assertions))]
fn low_temperature_random_fields_preserve_canonical_particle_hole_identities() {
    let grid = MomentumGrid::square(8, 8).unwrap();
    let staggered = grid.index(&[4, 4]);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x2173);
    for interaction in [1.0, 20.0] {
        let model = HubbardModel::new(
            CsrGraph::square(8, 8, true).unwrap(),
            1.0,
            interaction,
            0.0,
            32.0,
            1024,
        )
        .unwrap();
        let fields: Vec<i8> = (0..model.field_count())
            .map(|_| if rng.random::<bool>() { 1 } else { -1 })
            .collect();
        let actual = canonical_configuration(&model, &fields, [32, 32]).unwrap();
        let (sign, log_abs_weight) = actual.sign_and_log_abs_weight();
        let [up, down] = [&actual.up, &actual.down];
        let expected_difference =
            model.lambda() * fields.iter().copied().map(f64::from).sum::<f64>();
        let log_error = (up.log_abs_weight - down.log_abs_weight - expected_difference).abs();
        let up_nk = up.momentum_occupations(&grid).unwrap();
        let down_nk = down.momentum_occupations(&grid).unwrap();
        let momentum_error = (0..64)
            .map(|k| (down_nk[k] + up_nk[grid.difference(staggered, k)] - C64::real(1.0)).abs())
            .fold(0.0, f64::max);
        let mut pair_error = 0.0_f64;
        for i in 0..64 {
            for j in 0..64 {
                let reference = if i == j {
                    1.0 - up.density[(i, i)]
                } else {
                    1.0 - up.density[(i, i)] - up.density[(j, j)] + up.density_pairs[(i, j)]
                };
                pair_error = pair_error.max((down.density_pairs[(i, j)] - reference).abs());
            }
        }
        eprintln!("random U={interaction} sign={sign} log_weight={log_abs_weight:.12} log_difference_error={log_error:.2e} max_nk_error={momentum_error:.2e} max_pair_error={pair_error:.2e}");
        assert_eq!(sign, 1.0);
        assert!(log_error < 1e-8);
        assert!(momentum_error < 1e-8);
        assert!(pair_error < 1e-8);
        for nk in [up_nk, down_nk] {
            check_close(
                (nk.into_iter().sum::<C64>() - C64::real(32.0)).abs(),
                0.0,
                1e-8,
            );
        }
        check_close(
            actual.longitudinal_structure_factor(&grid).unwrap()[0],
            0.0,
            1e-8,
        );
    }
}
