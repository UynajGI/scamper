//! Compare the FFT sign-reweighted momentum estimator and DQMC in the same
//! canonical sector at the weak-coupling value of Kong et al. (2025), Fig. 1.
#![cfg(not(debug_assertions))]

use nalgebra::DMatrix;
use qmc_rs::fermion::dqmc::DqmcSampler;
use qmc_rs::fermion::fft::{
    CoupledWorldlineSampler, FieldUpdate, FourierKernel, MomentumGrid, C64,
};
use qmc_rs::fermion::hubbard::HubbardModel;
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

const BLOCKS: usize = 20;

// The coefficient of z^p in det(I+zP) is e_p. The coefficient of z^p
// in det(I+zP) zP(I+zP)^-1 is P A_{p-1}, where
// A_j = e_j I - P A_{j-1}, e_j = tr(P A_{j-1})/j. These are the
// canonical trace and the unnormalized one-body density for one spin.
fn canonical_density(product: &DMatrix<f64>, particles: usize) -> (f64, DMatrix<f64>) {
    let identity = DMatrix::identity(product.nrows(), product.ncols());
    let mut adjugate = identity.clone();
    for order in 1..=particles {
        let density = product * adjugate;
        let trace = density.trace() / order as f64;
        if order == particles {
            return (trace, density);
        }
        adjugate = &identity * trace - density;
    }
    (1.0, DMatrix::zeros(product.nrows(), product.ncols()))
}

fn dqmc_blocks(model: &HubbardModel, seed: u64) -> Vec<(C64, C64)> {
    let sites = model.site_count();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut dqmc =
        DqmcSampler::with_stabilization(model.clone(), &mut rng, true).expect("weak-coupling DQMC");
    for _ in 0..100 {
        dqmc.sweep(&mut rng);
    }
    (0..BLOCKS)
        .map(|_| {
            let mut numerator = 0.0;
            let mut denominator = 0.0;
            for _ in 0..100 {
                dqmc.sweep(&mut rng);
                let fields = dqmc.fields();
                let (grand, sign) = model.weight_and_sign(fields).expect("DQMC weight");
                assert_eq!(sign, 1.0);
                let sector = |spin| {
                    let product = model.propagator(spin, fields);
                    let product = DMatrix::from_fn(sites, sites, |i, j| product[(i, j)]);
                    let (trace, density) = canonical_density(&product, sites / 2);
                    assert!(trace.is_finite() && trace > 0.0);
                    (trace, density.sum() / sites as f64)
                };
                let (up, n_up) = sector(1.0);
                let (down, n_down) = sector(-1.0);
                denominator += up * down / grand;
                numerator += (n_up * down + n_down * up) / grand;
            }
            (C64::new(numerator, 0.0), C64::new(denominator, 0.0))
        })
        .collect()
}

fn fft_blocks(model: &HubbardModel, grid: MomentumGrid, seed: u64) -> Vec<(C64, C64)> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let kernel = FourierKernel::from_hubbard(model, grid).expect("same Fourier model");
    let mut fft =
        CoupledWorldlineSampler::new(kernel, model.site_count() / 2, FieldUpdate::Gibbs, &mut rng)
            .expect("FFT canonical sector");
    for _ in 0..500 {
        fft.sweep(&mut rng);
    }
    (0..BLOCKS)
        .map(|_| {
            let mut numerator = C64::default();
            let mut denominator = C64::default();
            for _ in 0..1000 {
                fft.sweep(&mut rng);
                let phase = fft.configuration_weight().signed_phase();
                let n_zero = fft.momentum_histogram(0)[0] + fft.momentum_histogram(1)[0];
                numerator += phase.scale(n_zero);
                denominator += phase;
            }
            (numerator, denominator)
        })
        .collect()
}

// Use both real and imaginary contributions to the standard error. Compare
// the signed numerator to n_ref times the denominator before taking any ratio.
fn compare(blocks: &[(C64, C64)], reference: f64) -> (C64, f64) {
    let count = blocks.len() as f64;
    let residuals: Vec<_> = blocks
        .iter()
        .map(|&(numerator, denominator)| numerator - denominator.scale(reference))
        .collect();
    let mean = residuals
        .iter()
        .fold(C64::default(), |sum, &x| sum + x)
        .scale(1.0 / count);
    let error = (residuals
        .iter()
        .map(|&x| (x - mean).abs().powi(2))
        .sum::<f64>()
        / (count * (count - 1.0)))
        .sqrt();
    (mean, error)
}

#[test]
fn canonical_projection_matches_the_two_orbital_distribution() {
    let product = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 3.0]);
    let (trace, density) = canonical_density(&product, 1);
    assert_eq!(trace, 5.0);
    assert_eq!(density, product);
    let (trace, density) = canonical_density(&product, 2);
    assert_eq!(trace, 6.0);
    assert_eq!(density, DMatrix::identity(2, 2) * 6.0);
}

#[test]
fn same_sector_fft_and_dqmc_momentum_comparison() {
    for (label, graph, grid, slices, phase_resolved) in [
        (
            "4-site ring, beta=0.0625",
            CsrGraph::chain(4, true).expect("periodic ring"),
            MomentumGrid::chain(4).expect("ring momenta"),
            2,
            true,
        ),
        (
            "4-site ring, beta=0.5",
            CsrGraph::chain(4, true).expect("periodic ring"),
            MomentumGrid::chain(4).expect("ring momenta"),
            16,
            false,
        ),
        (
            "4x4 torus, beta=0.5",
            CsrGraph::square(4, 4, true).expect("periodic square"),
            MomentumGrid::square(4, 4).expect("square momenta"),
            16,
            false,
        ),
    ] {
        let model = HubbardModel::new(graph, 1.0, 1.0, 0.0, slices as f64 / 32.0, slices)
            .expect("same delta tau as Fig. 1");
        let dqmc = dqmc_blocks(&model, 0x1142);
        let ratio = |samples: &[(C64, C64)]| {
            let (num, den) = samples
                .iter()
                .fold((C64::default(), C64::default()), |s, &(n, d)| {
                    (s.0 + n, s.1 + d)
                });
            (num, den)
        };
        let (num, den) = ratio(&dqmc);
        let reference = num.re / den.re;
        let (_, reference_error) = compare(&dqmc, reference);
        let dqmc_error = reference_error * BLOCKS as f64 / den.re;
        assert!((0.0..=2.0).contains(&reference));
        let fft = fft_blocks(&model, grid, 0x2173);
        let (fft_num, fft_den) = ratio(&fft);
        // Swap numerator and denominator to measure the phase uncertainty.
        let phases: Vec<_> = fft.iter().map(|&(n, d)| (d, n)).collect();
        let (_, phase_error) = compare(&phases, 0.0);
        let phase_z = fft_den.abs() / (BLOCKS as f64 * phase_error);
        let (residual, error) = compare(&fft, reference);
        let delta_z = residual.abs() / error.hypot(dqmc_error * fft_den.abs() / BLOCKS as f64);
        println!("{label}: DQMC n(0) {reference:.6} +- {dqmc_error:.6}, phase ({:+.6},{:+.6}) +- {:.6} (z={phase_z:.2}), numerator residual z={delta_z:.2}", fft_den.re / 20_000.0, fft_den.im / 20_000.0, phase_error / 1000.0);
        assert_eq!(
            phase_z >= 3.0,
            phase_resolved,
            "{label}: phase z={phase_z:.2}"
        );
        if phase_resolved {
            let norm = fft_den.abs().powi(2);
            let estimate = (fft_num.re * fft_den.re + fft_num.im * fft_den.im) / norm;
            println!(
                "  FFT n(0) {estimate:.6}, delta {:+.6}",
                estimate - reference
            );
            assert!(
                delta_z < 4.0,
                "{label}: incompatible FFT and DQMC estimates"
            );
        }
    }
}
