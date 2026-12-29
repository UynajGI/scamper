#![cfg(not(debug_assertions))]
//! F3-W1 phase amplification on post-warmup samples. N = 9 / |<s>|² assumes
//! independent draws. QMC_FFT_STRICT_TIMING=1 checks the original cost limits.

use qmc_rs::fermion::fft::{
    phase_amplification, samples_for_three_sigma, CoupledWorldlineSampler, FieldUpdate,
    FourierKernel, MomentumGrid,
};
use qmc_rs::fermion::hubbard::HubbardModel;
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Block standard error of a series, used for the phase's own error bar.
fn block_error(series: &[f64], blocks: usize) -> f64 {
    let blocks = blocks.clamp(2, series.len().max(2));
    let per = (series.len() / blocks).max(1);
    let mut means = Vec::new();
    let mut start = 0;
    while start + per <= series.len() {
        let chunk = &series[start..start + per];
        means.push(chunk.iter().sum::<f64>() / per as f64);
        start += per;
    }
    let count = means.len() as f64;
    let mean = means.iter().sum::<f64>() / count;
    let variance = means
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (count - 1.0);
    (variance / count).sqrt()
}

/// One phase measurement: mean modulus and its block error, plus wall clock.
fn measure(
    sites: usize,
    interaction: f64,
    beta: f64,
    thermalisation: usize,
    sweeps: usize,
    seed: u64,
) -> (f64, f64, f64) {
    let model = HubbardModel::new(
        CsrGraph::chain(sites, true).expect("ring graph"),
        1.0,
        interaction,
        0.0,
        beta,
        4,
    )
    .expect("valid model");
    let grid = MomentumGrid::chain(sites).expect("momentum grid");
    let kernel = FourierKernel::from_hubbard(&model, grid).expect("kernel");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut sampler = CoupledWorldlineSampler::new(kernel, 2, FieldUpdate::Metropolis, &mut rng)
        .expect("sampler");
    let start = std::time::Instant::now();
    for _ in 0..thermalisation {
        sampler.sweep(&mut rng);
    }
    let warmup = sampler.average_phase();
    assert_eq!(sampler.phase_samples(), thermalisation as u64);
    let mut real = Vec::with_capacity(sweeps);
    let mut imaginary = Vec::with_capacity(sweeps);
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
        let phase = sampler.configuration_weight().signed_phase();
        real.push(phase.re);
        imaginary.push(phase.im);
    }
    let elapsed = start.elapsed().as_secs_f64();
    let error = block_error(&real, 20) + block_error(&imaginary, 20);
    let all = sampler.average_phase();
    let total = thermalisation + sweeps;
    assert_eq!(sampler.phase_samples(), total as u64);
    let mean = |samples: &[f64], initial: f64, combined: f64| {
        let measured = samples.iter().sum::<f64>() / sweeps as f64;
        let reconstructed =
            (combined * total as f64 - initial * thermalisation as f64) / sweeps as f64;
        assert!((measured - reconstructed).abs() < 1e-12);
        measured
    };
    let modulus = mean(&real, warmup.re, all.re).hypot(mean(&imaginary, warmup.im, all.im));
    (modulus, error, elapsed)
}

#[test]
fn production_scale_cost_of_the_sign_problem() {
    let thermalisation = 500;
    let sweeps = 20_000;
    let strict = std::env::var("QMC_FFT_STRICT_TIMING").as_deref() == Ok("1");
    let mut worst_cost = 0.0_f64;
    let mut worst_sweep = 0.0_f64;
    let mut previous = [0.0_f64; 4];
    for (row, &sites) in [6usize, 8].iter().enumerate() {
        for (column, &beta) in [0.5_f64, 1.0].iter().enumerate() {
            for &interaction in &[1.0_f64, 2.0] {
                let (modulus, error, elapsed) =
                    measure(sites, interaction, beta, thermalisation, sweeps, 0x9A17);
                let amplification = phase_amplification(modulus);
                let three_sigma = samples_for_three_sigma(modulus);
                let per_sweep = 1000.0 * elapsed / (thermalisation + sweeps) as f64;
                // A three-sigma answer at this point, in seconds of wall clock.
                let cost = three_sigma * per_sweep * 1e-3;
                worst_cost = worst_cost.max(cost);
                println!(
                    "sites {sites} beta {beta} U {interaction}: |<s>| {modulus:.4e} +- {error:.1e}, \
                     amplification {amplification:.2e}, N_3sigma {three_sigma:.2e}, \
                     {per_sweep:.3} ms/sweep, 3-sigma cost {cost:.1} s"
                );
                // The modulus is a phase average, so it cannot exceed one.
                assert!(modulus <= 1.0 + 1e-12);
                // The cost formula is internal: amplification is exactly the
                // inverse squared modulus and N_3sigma exactly nine times it.
                assert!((amplification - modulus.powi(-2)).abs() <= 1e-9 * amplification);
                assert!((three_sigma - 9.0 * amplification).abs() <= 1e-9 * three_sigma);
                assert!(modulus > 0.0, "sites {sites} beta {beta} U {interaction}");
                assert!(error.is_finite() && error >= 0.0 && cost.is_finite());
                println!("phase_above_three_block_errors={}", modulus > 3.0 * error);
                worst_sweep = worst_sweep.max(per_sweep);
                // Cost grows with the interaction at fixed size and temperature.
                let slot = row * 2 + column;
                if interaction == 2.0 {
                    assert!(
                        amplification > previous[slot],
                        "amplification must grow with U at sites {sites} beta {beta}"
                    );
                } else {
                    previous[slot] = amplification;
                }
            }
        }
    }
    println!("worst three-sigma cost {worst_cost:.1} s");
    if !strict {
        return;
    }
    assert!(worst_sweep < 5.0, "worst sweep {worst_sweep:.3} ms");
    assert!(
        worst_cost < 600.0,
        "production-size three-sigma answers must stay under ten minutes: {worst_cost:.1} s"
    );
}
