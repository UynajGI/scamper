//! Space-time Binder scan of periodic TFIM chains and squares (J = 1).
//! Run without arguments for the full grid. `--smoke` samples one point per
//! dimension with short chains, preserving the grid indices used for seeding.
//! Results go to stdout in grid order. Smoke errors are for diagnostics only.

use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::pimc::observables::measure_observables;
use qmc_rs::lattice::pimc::{PimcState, WolffUpdater};
use qmc_rs::lattice::PimcTfimModel;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;

const BIN: usize = 10;
const STRIDE: usize = 4;
const CLUSTERS_PER_SWEEP: usize = 2;

// The two moments must be resampled together. Each pair contains the means
// from one contiguous, equally sized bin of space-time measurements.
fn binder_jackknife(bins: &[(f64, f64)]) -> (f64, f64) {
    assert!(bins.len() >= 2);
    let n = bins.len() as f64;
    let sum2 = bins.iter().map(|b| b.0).sum::<f64>();
    let sum4 = bins.iter().map(|b| b.1).sum::<f64>();
    let binder = |m2: f64, m4: f64| {
        if m2 > 0.0 {
            1.0 - m4 / (3.0 * m2 * m2)
        } else {
            f64::NAN
        }
    };
    let u4 = binder(sum2 / n, sum4 / n);
    let deleted: Vec<_> = bins
        .iter()
        .map(|&(x, y)| binder((sum2 - x) / (n - 1.0), (sum4 - y) / (n - 1.0)))
        .collect();
    let center = deleted.iter().sum::<f64>() / n;
    let ss = deleted.iter().map(|u| (u - center).powi(2)).sum::<f64>();
    (u4, ((n - 1.0) / n * ss).sqrt())
}

fn measure(model: &PimcTfimModel, seed: u64, smoke: bool) -> (f64, f64) {
    let (warmup, samples) = if smoke { (20, 100) } else { (1_000, 24_000) };
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut state = PimcState::random(model, &mut rng);
    let mut wolff = WolffUpdater::new(model);
    for _ in 0..warmup * CLUSTERS_PER_SWEEP {
        wolff.update(model, &mut state, &mut rng);
    }
    let mut bins = Vec::with_capacity(samples / BIN);
    for _ in 0..samples / BIN {
        let (mut sum2, mut sum4) = (0.0, 0.0);
        for _ in 0..BIN {
            for _ in 0..STRIDE * CLUSTERS_PER_SWEEP {
                wolff.update(model, &mut state, &mut rng);
            }
            let obs = measure_observables(model, &state, wolff.cluster_size());
            sum2 += obs.magnetization_z_squared;
            sum4 += obs.magnetization_z_fourth;
        }
        bins.push((sum2 / BIN as f64, sum4 / BIN as f64));
    }
    binder_jackknife(&bins)
}

fn main() {
    let smoke = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => false,
        [arg] if arg == "--smoke" => true,
        _ => {
            eprintln!("Usage: pimc_critical [--smoke]");
            std::process::exit(2);
        }
    };
    let mut jobs = Vec::new();
    let mut index = 0;
    for (dim, sizes, start, step, fields) in [
        (2, &[4_usize, 6, 8, 10, 12][..], 2.92, 0.02, 12),
        (1, &[4_usize, 6, 8, 10, 12, 16][..], 0.96, 0.01, 9),
    ] {
        let first = index;
        for &l in sizes {
            for dt in [0.1_f64, 0.05, 0.025] {
                for hi in 0..fields {
                    if !smoke || index == first {
                        jobs.push((index, dim, l, dt, start + step * f64::from(hi)));
                    }
                    index += 1;
                }
            }
        }
    }
    let rows: Vec<_> = jobs
        .into_par_iter()
        .map(|(i, dim, l, dt, h)| {
            let graph = if dim == 1 {
                CsrGraph::chain(l, true).expect("chain")
            } else {
                CsrGraph::square(l, l, true).expect("square")
            };
            // Match the physical time length M tanh(dt h) to L up to rounding.
            let slices = (l as f64 / (dt * h).tanh()).round().max(2.0) as usize;
            let beta = slices as f64 * dt;
            let model = PimcTfimModel::new(graph, 1.0, h, beta, slices).expect("model");
            let mut x = 0x243f_6a88_85a3_08d3_u64 ^ ((i as u64 + 1) << 19);
            x ^= (l as u64) << 43;
            let seed = x.rotate_left(29) ^ 0x94d0_49bb_1331_11eb_u64;
            let (u4, err) = measure(&model, seed, smoke);
            format!("GRID dim={dim} L={l} dt={dt:.4} h={h:.3} u4={u4:.6} err={err:.6} M={slices}")
        })
        .collect();
    for row in rows {
        println!("{row}");
    }
}

#[test]
fn jackknife_recomputes_the_ratio_after_deleting_each_bin() {
    // Deleted estimates are 1/3, 1/3, 2/3, centered at 4/9.
    let (u4, err) = binder_jackknife(&[(1.0, 1.0), (1.0, 1.0), (0.0, 0.0)]);
    assert!((u4 - 0.5).abs() < 1e-14);
    assert!((err - 2.0 / 9.0).abs() < 1e-14);
    let (_, undefined) = binder_jackknife(&[(1.0, 1.0), (0.0, 0.0)]);
    assert!(undefined.is_nan());
}
