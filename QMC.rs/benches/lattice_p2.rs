//! Production-size throughput for the two worm solvers of the lattice family:
//! the grand-canonical Bose–Hubbard continuous-time worldline worm (F1-W1) and
//! the Trotterized TFIM bond-expansion worm (F1-W8).
//!
//! The sibling benches measure one size each at validation scale
//! (`worm_heisenberg_sweep`, `su_n_loop_sweep`) or the other two lattice
//! solvers (`lattice_prod`). This bench sweeps exactly the sizes and
//! temperatures that `tests/scale_lattice_boson_prod.rs` asserts, so the cost
//! reported by a release test run and the cost reported here can be compared
//! directly — the test prints `ms/sweep` and `us/site/sweep`, and this bench
//! reports the same sweeps as throughput in sites per second.
//!
//! What drives the two costs:
//!
//! * the **boson worm** sweep is `N` base shifts + `8 + 2N` kink moves +
//!   `4 + 2N` circulation moves + `16N + 64` worm steps, so it is linear in the
//!   site count with a large constant; the `16N` worm steps dominate and are
//!   why the cost per site is nearly flat from 4x4 to 8x8 while the cost per
//!   sweep roughly quadruples;
//! * the **TFIM worm** sweep is `16 * slices * sites` bond-toggle attempts, so
//!   its cost is linear in the *space-time* volume — eight times the spatial
//!   volume at the production `slices = 32` — which is why it is an order of
//!   magnitude more expensive per site than the boson worm at equal `beta`.
//!
//! `beta` is held at the production values (1 and 2 for the boson worm, 2 for
//! the TFIM worm), not at equal expansion order, so the sizes are compared at
//! equal temperature.
//!
//! Throughput is reported in lattice sites per second. Both samplers are warmed
//! up before timing: the boson worm starts from uniform worldlines (no kinks,
//! `W = 0`) and the TFIM worm from the empty bond graph (`G = 1` reference
//! sector), so a cold sweep is not the sweep the tests measure.

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::boson::{BoseWormModel, BoseWormSampler};
use qmc_rs::lattice::pimc::PimcTfimModel;
use qmc_rs::lattice::worm::WormTfimSampler;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Warm-up sweeps before timing. The boson worm at `beta = 2, U = 3` reaches a
/// mean order of `~100` kinks on 4x4 from zero in a few dozen sweeps; two
/// hundred leaves the transient without dominating the bench runtime.
const WARMUP: usize = 200;

/// Production boson parameters, matching `tests/scale_lattice_boson_prod.rs`.
const HOPPING: f64 = 1.0;
const INTERACTION: f64 = 3.0;
const CHEMICAL_POTENTIAL: f64 = 0.5;
const MAX_OCCUPATION: usize = 2;

/// Production TFIM parameters, matching the test file.
const TFIM_COUPLING: f64 = 1.0;
const TFIM_FIELD: f64 = 1.0;
const TFIM_SLICES: usize = 32;
const TFIM_BETA: f64 = 2.0;

/// `4x4`, `6x6`, `8x8` periodic — the three production sizes.
const SIZES: [(usize, usize); 3] = [(4, 4), (6, 6), (8, 8)];

fn boson_group(c: &mut Criterion) {
    let mut group = c.benchmark_group("lattice_p2/boson_worm");
    for (width, height) in SIZES {
        let sites = (width * height) as u64;
        for beta in [1.0f64, 2.0] {
            let graph = CsrGraph::square(width, height, true).expect("periodic square");
            let model = BoseWormModel::new(
                graph,
                HOPPING,
                INTERACTION,
                CHEMICAL_POTENTIAL,
                MAX_OCCUPATION,
                beta,
            )
            .expect("boson worm model");
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_2000 ^ sites ^ beta.to_bits());
            let mut sampler = BoseWormSampler::new(model, &mut rng).expect("sampler");
            for _ in 0..WARMUP {
                sampler.sweep(&mut rng);
                // The winding estimators are only defined on a closed
                // configuration, and a sweep ends mid-worm, so close it exactly
                // as the production test does; otherwise the bench times a
                // configuration the tests never measure.
                if !sampler.is_closed() {
                    sampler.close_worm(&mut rng);
                }
            }
            group.throughput(Throughput::Elements(sites));
            group.bench_function(format!("{width}x{height}_beta_{beta}"), |b| {
                b.iter(|| {
                    sampler.sweep(black_box(&mut rng));
                    if !sampler.is_closed() {
                        sampler.close_worm(black_box(&mut rng));
                    }
                });
            });
        }
    }
    group.finish();
}

fn tfim_group(c: &mut Criterion) {
    let mut group = c.benchmark_group("lattice_p2/tfim_worm");
    for (width, height) in SIZES {
        let sites = (width * height) as u64;
        let graph = CsrGraph::square(width, height, true).expect("periodic square");
        let model = PimcTfimModel::new(graph, TFIM_COUPLING, TFIM_FIELD, TFIM_BETA, TFIM_SLICES)
            .expect("pimc tfim model");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_3000 ^ sites);
        let mut sampler = WormTfimSampler::new(model, 0, 0).expect("tfim worm sampler");
        for _ in 0..WARMUP {
            sampler.sweep(&mut rng);
        }
        group.throughput(Throughput::Elements(sites));
        group.bench_function(format!("{width}x{height}_beta_{TFIM_BETA}"), |b| {
            b.iter(|| sampler.sweep(black_box(&mut rng)));
        });
    }
    group.finish();
}

criterion_group!(benches, boson_group, tfim_group);
criterion_main!(benches);
