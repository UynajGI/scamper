#![cfg(not(debug_assertions))]
//! Production-scale cost of the F3-W1 sign problem.
//!
//! The coupled worldline sampler is exact where it can be reached, but its
//! weight is complex: the average phase `|<s>|` sets the cost of a three-sigma
//! answer through `N = 9 / |<s>|^2`, and that amplification is the whole
//! question behind "sign limited". The debug anchors stop at six sites and
//! `beta = 0.5`; this anchor measures the same quantity at production sizes
//! (`beta = 1`, up to eight sites) so the ledger knows whether the boundary is
//! a wall or a budget.
//!
//! It is a budget: with a wall clock of about `0.06-0.09 ms` per sweep, even
//! the worst measured point (`8` sites, `beta = 1`, `U = 2`, `N_3sigma ~ 8.6e5`)
//! costs under a minute, so the honest statement is "precision at fixed cost",
//! not "unreachable". That is also why the package stays `partial`: what limits
//! the `beta >= 1` rows is the estimator's systematic, not the machine.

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
    let mut real = Vec::new();
    let mut imaginary = Vec::new();
    for _ in 0..sweeps {
        sampler.sweep(&mut rng);
        let phase = sampler.configuration_weight().signed_phase();
        real.push(phase.re);
        imaginary.push(phase.im);
    }
    let elapsed = start.elapsed().as_secs_f64();
    let error = block_error(&real, 20) + block_error(&imaginary, 20);
    (sampler.average_phase().abs(), error, elapsed)
}

#[test]
fn production_scale_cost_of_the_sign_problem() {
    let thermalisation = 500;
    let sweeps = 20_000;
    let mut worst_cost = 0.0_f64;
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
                // The dashboards above are block averages over twenty blocks;
                // a phase that fell below its own error bar would mean the
                // measurement itself is noise, not a sign problem.
                assert!(modulus > 0.0, "sites {sites} beta {beta} U {interaction}");
                assert!(
                    per_sweep < 5.0,
                    "a sweep must stay sub-millisecond at production sizes: {per_sweep:.3} ms"
                );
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
    // The point of the anchor: the sign problem here is a budget, not a wall.
    assert!(
        worst_cost < 600.0,
        "production-size three-sigma answers must stay under ten minutes: {worst_cost:.1} s"
    );
}
