//! The parallel deterministic-loop builder must reproduce the serial loop
//! decomposition exactly: the loop flip draws one random bit per loop in
//! first-appearance order, so any difference in the partition would change the
//! sampled chain for the same seed.
//!
//! The tests compare canonical labels (the smallest node index of each loop)
//! rather than raw union-find roots, because the two builders are only
//! required to agree on the partition, not on which node represents a loop.

use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::sse_heisenberg::{SseHeisenbergModel, SseHeisenbergSampler};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Canonical loop labels of the current configuration.
fn labels(sampler: &SseHeisenbergSampler) -> Vec<usize> {
    sampler.loop_labels()
}

/// Every spin of every time slice, row-major.
fn spins(sampler: &SseHeisenbergSampler) -> Vec<i8> {
    let slices = sampler.model().slices();
    let sites = sampler.model().sites();
    let mut all = Vec::with_capacity(slices * sites);
    for slice in 0..slices {
        for site in 0..sites {
            all.push(sampler.spin_at(slice, site));
        }
    }
    all
}

/// First mismatch between two configurations, or `None` when they match.
///
/// Comparing through this helper keeps a failure readable: the label and spin
/// vectors have thousands of entries, so a raw `assert_eq!` would print all of
/// them.
fn differing(serial: &SseHeisenbergSampler, parallel: &SseHeisenbergSampler) -> Option<String> {
    let serial_labels = labels(serial);
    let parallel_labels = labels(parallel);
    if serial_labels != parallel_labels {
        let first = serial_labels
            .iter()
            .zip(&parallel_labels)
            .position(|(a, b)| a != b)
            .expect("vectors of equal length differ somewhere");
        return Some(format!(
            "loop labels differ at node {first}: serial {}, parallel {}",
            serial_labels[first], parallel_labels[first]
        ));
    }
    let serial_spins = spins(serial);
    let parallel_spins = spins(parallel);
    if serial_spins != parallel_spins {
        let first = serial_spins
            .iter()
            .zip(&parallel_spins)
            .position(|(a, b)| a != b)
            .expect("vectors of equal length differ somewhere");
        return Some(format!(
            "spins differ at flat index {first}: serial {}, parallel {}",
            serial_spins[first], parallel_spins[first]
        ));
    }
    None
}

fn square_sampler(length: usize, beta: f64, slices: usize, seed: u64) -> SseHeisenbergSampler {
    let graph = CsrGraph::square(length, length, true).expect("square lattice");
    let model = SseHeisenbergModel::new(graph, 1.0, beta, slices).expect("model");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    SseHeisenbergSampler::new(model, &mut rng).expect("sampler")
}

/// Two chains from the same seed stay bit-identical for 200 sweeps.
///
/// This is the strongest statement available: not only the partition but the
/// full sampled configuration, the expansion order and the energy agree after
/// every single sweep, so the parallel builder consumes the random-number
/// stream exactly like the serial one.
#[test]
fn parallel_and_serial_loops_agree() {
    let seed = 0x5eed_7531_u64;
    let mut serial = square_sampler(4, 2.0, 256, seed).with_parallel_loops(false);
    let mut parallel = square_sampler(4, 2.0, 256, seed).with_parallel_loops(true);
    assert!(
        !serial.parallel_loops(),
        "the serial builder is the default"
    );
    assert!(parallel.parallel_loops());

    let mut serial_rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x1111);
    let mut parallel_rng = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x1111);
    let nodes = serial.model().slices() * serial.model().sites();
    let sweeps = 200;
    for sweep in 0..sweeps {
        serial.sweep(&mut serial_rng);
        parallel.sweep(&mut parallel_rng);
        assert_eq!(
            differing(&serial, &parallel),
            None,
            "configuration differs after sweep {sweep}"
        );
        assert_eq!(
            serial.order(),
            parallel.order(),
            "expansion order differs after sweep {sweep}"
        );
        assert_eq!(
            serial.energy(),
            parallel.energy(),
            "energy differs after sweep {sweep}"
        );
    }
    assert_eq!(nodes, 4096, "4x4 lattice with 256 time slices");
}

/// The two builders agree on many random configurations, including tiny and
/// odd time-slice counts where the chunking is degenerate.
#[test]
fn parallel_and_serial_labels_agree_on_random_configurations() {
    let slice_counts = [2_usize, 3, 4, 7, 32, 64];
    let mut comparisons = 0_usize;
    for configuration in 0..200_usize {
        let slices = slice_counts[configuration % slice_counts.len()];
        let seed = 0xa5a5_0000_u64 ^ (configuration as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let graph = CsrGraph::square(4, 4, true).expect("square lattice");
        let model = SseHeisenbergModel::new(graph, 1.0, 1.0 + configuration as f64 * 0.01, slices)
            .expect("model");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let base = SseHeisenbergSampler::new(model, &mut rng).expect("sampler");
        let mut serial = base.clone().with_parallel_loops(false);
        let mut parallel = base.with_parallel_loops(true);
        // Two independent streams from the same seed: the two chains only stay
        // in step if the parallel builder consumes the random numbers like the
        // serial one.
        let mut serial_rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        let mut parallel_rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        // A handful of sweeps per configuration exercises several operator
        // strings, so the compared partitions are not all from one state.
        for sweep in 0..5 {
            serial.sweep(&mut serial_rng);
            parallel.sweep(&mut parallel_rng);
            assert_eq!(
                differing(&serial, &parallel),
                None,
                "configuration {configuration} (slices {slices}) after sweep {sweep}"
            );
            comparisons += 1;
        }
    }
    assert_eq!(comparisons, 1000);
}

/// The chunking must not influence the result: the same configuration gives
/// the same labels for any thread count.
#[test]
fn parallel_labels_independent_of_chunking() {
    let mut base = square_sampler(4, 2.0, 64, 0xc0ff_ee01);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xc0ff_ee02);
    for _ in 0..20 {
        base.sweep(&mut rng);
    }
    let serial = labels(&base);
    for threads in [1_usize, 2, 3, 4, 8, 16] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool");
        let parallel = pool.install(|| labels(&base.clone().with_parallel_loops(true)));
        assert_eq!(
            serial, parallel,
            "labels differ with {threads} worker thread(s)"
        );
    }
}

/// Wall-clock characterisation of the two loop builders (release only).
///
/// The parallel builder is *not* faster at this size: an 8x8 lattice with
/// `M = 256` has only ~16k space-time nodes, the loop construction is about
/// half of a sweep, and rayon's fork-join cost exceeds the work per chunk.
/// The test therefore records the numbers instead of asserting a speed-up;
/// the builder only starts to pay off on much larger space-time volumes.
/// Correctness is asserted here as well so the measurements cannot drift away
/// from a working implementation.
#[cfg(not(debug_assertions))]
#[test]
fn parallel_loops_characterisation() {
    use std::time::Instant;

    fn measure(
        length: usize,
        slices: usize,
        threads: usize,
        sweeps: usize,
    ) -> (f64, f64, f64, f64) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool");
        let graph = CsrGraph::square(length, length, true).expect("square lattice");
        let model = SseHeisenbergModel::new(graph, 1.0, 2.0, slices).expect("model");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x9e37_79b9);
        let base = SseHeisenbergSampler::new(model, &mut rng).expect("sampler");
        let mut serial = base.clone().with_parallel_loops(false);
        let mut parallel = base.clone().with_parallel_loops(true);
        let mut serial_rng = Xoshiro256PlusPlus::seed_from_u64(0x9e37_79b9);
        let mut parallel_rng = Xoshiro256PlusPlus::seed_from_u64(0x9e37_79b9);

        // Alternate between the two builders in batches, so cache warmth and
        // CPU frequency drift hit both of them equally.
        const BATCHES: usize = 8;
        let batch = sweeps / BATCHES;
        let mut serial_seconds = 0.0;
        let mut parallel_seconds = 0.0;
        for _ in 0..BATCHES {
            let started = Instant::now();
            pool.install(|| {
                for _ in 0..batch {
                    serial.sweep(&mut serial_rng);
                }
            });
            serial_seconds += started.elapsed().as_secs_f64();

            let started = Instant::now();
            pool.install(|| {
                for _ in 0..batch {
                    parallel.sweep(&mut parallel_rng);
                }
            });
            parallel_seconds += started.elapsed().as_secs_f64();
        }
        assert_eq!(
            differing(&serial, &parallel),
            None,
            "the two chains drifted apart during the timed run"
        );

        // Builder-only cost, isolated from the diagonal update.
        let n = 40;
        // `loop_labels` only reads, so no `mut` here.
        let serial = base.clone().with_parallel_loops(false);
        let parallel = base.with_parallel_loops(true);
        pool.install(|| {
            std::hint::black_box(serial.loop_labels());
            std::hint::black_box(parallel.loop_labels());
        });
        let mut serial_build = 0.0;
        let mut parallel_build = 0.0;
        for _ in 0..BATCHES {
            let started = Instant::now();
            pool.install(|| {
                for _ in 0..n {
                    std::hint::black_box(serial.loop_labels());
                }
            });
            serial_build += started.elapsed().as_secs_f64() / n as f64;

            let started = Instant::now();
            pool.install(|| {
                for _ in 0..n {
                    std::hint::black_box(parallel.loop_labels());
                }
            });
            parallel_build += started.elapsed().as_secs_f64() / n as f64;
        }
        serial_build /= BATCHES as f64;
        parallel_build /= BATCHES as f64;
        (
            serial_seconds,
            parallel_seconds,
            serial_build,
            parallel_build,
        )
    }

    // The configuration the work package asks about.
    let (serial, parallel, serial_build, parallel_build) = measure(8, 256, 8, 1000);
    println!(
        "8x8 beta=2 M=256, 8 threads, 1000 sweeps: serial {:.4} s, parallel {:.4} s, \
         sweep speed-up {:.3}x",
        serial,
        parallel,
        serial / parallel
    );
    println!(
        "  loop builder only: serial {:.1} us, parallel {:.1} us, builder speed-up {:.3}x",
        serial_build * 1e6,
        parallel_build * 1e6,
        serial_build / parallel_build
    );
    // The builder must at least not fall off a cliff; a large slowdown means
    // the chunking regressed into something pathological.
    assert!(
        parallel < serial * 5.0,
        "the parallel builder is more than 5x slower than the serial one"
    );

    // Where the parallel builder does pay off: a much larger space-time volume.
    let (serial, parallel, serial_build, parallel_build) = measure(16, 512, 8, 60);
    println!(
        "16x16 beta=2 M=512, 8 threads, 60 sweeps: serial {:.4} s, parallel {:.4} s, \
         sweep speed-up {:.3}x",
        serial,
        parallel,
        serial / parallel
    );
    println!(
        "  loop builder only: serial {:.1} us, parallel {:.1} us, builder speed-up {:.3}x",
        serial_build * 1e6,
        parallel_build * 1e6,
        serial_build / parallel_build
    );
}
