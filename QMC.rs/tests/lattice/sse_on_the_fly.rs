//! Compact (on-the-fly) operator-string storage for the SSE Heisenberg
//! sampler.
//!
//! The compact encoding packs each time slot into one `u32` (0 = null,
//! `2*bond+1` = diagonal, `2*bond+2` = off-diagonal) instead of a 16-byte
//! `Operator`. These tests pin down the two claims that make the switch safe
//! to use:
//!
//! 1. **Identical sampling.** For one seed the two storage modes traverse the
//!    same configurations: every `spin_at(slice, site)`, every `order()`, the
//!    final `energy()` and the update counters agree exactly, sweep by sweep.
//!    This holds because the encoding draws no random numbers and no branch
//!    that draws a random number depends on the storage mode.
//! 2. **Identical physics.** The compact sampler reproduces the analytic
//!    thermal energy of the two-site dimer, i.e. the storage change does not
//!    perturb the Monte Carlo.
//!
//! It also records the memory ratio (4x at `M = 1024`) and prints a wall-clock
//! comparison of 2000 sweeps in both modes.

use std::mem::size_of;
use std::time::Instant;

use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::sse_heisenberg::{
    Operator, SseHeisenbergModel, SseHeisenbergSampler, VertexKind,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// Exact thermal energy of the two-site Heisenberg dimer
/// `H = J S_0 . S_1`: the singlet lies at `-3J/4` (one state) and the triplet
/// at `+J/4` (three states), so with `Z = e^{+3 beta J/4} + 3 e^{-beta J/4}`
/// the energy is `J(-3 e^{+3 beta J/4} + 3 e^{-beta J/4}) / (4 Z)`.
fn dimer_thermal_energy(coupling: f64, beta: f64) -> f64 {
    let singlet = (0.75 * coupling * beta).exp();
    let triplet = (-0.25 * coupling * beta).exp();
    coupling * (-0.75 * singlet + 0.75 * triplet) / (singlet + 3.0 * triplet)
}

fn compact_sampler(model: SseHeisenbergModel, seed: u64) -> SseHeisenbergSampler {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    SseHeisenbergSampler::new(model, &mut rng)
        .expect("sampler")
        .with_compact_storage()
}

fn wide_sampler(model: SseHeisenbergModel, seed: u64) -> SseHeisenbergSampler {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    SseHeisenbergSampler::new(model, &mut rng).expect("sampler")
}

#[test]
fn compact_and_operator_storage_agree_bit_for_bit() {
    let graph = CsrGraph::square(4, 4, true).expect("4x4 periodic square");
    let sites = graph.site_count();
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 256).expect("model");

    let mut wide_rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_0f1a);
    let mut wide = SseHeisenbergSampler::new(model.clone(), &mut wide_rng).expect("wide sampler");
    let mut compact_rng = Xoshiro256PlusPlus::seed_from_u64(0x5eed_0f1a);
    let mut compact = SseHeisenbergSampler::new(model, &mut compact_rng)
        .expect("compact sampler")
        .with_compact_storage();
    assert!(compact.is_compact_storage());
    assert!(!wide.is_compact_storage());
    assert_eq!(compact.operator_slots(), 256);

    let sweeps = 300;
    for sweep in 0..sweeps {
        wide.sweep(&mut wide_rng);
        compact.sweep(&mut compact_rng);
        assert_eq!(
            wide.order(),
            compact.order(),
            "expansion order diverged at sweep {sweep}"
        );
        for slice in 0..256 {
            for site in 0..sites {
                assert_eq!(
                    wide.spin_at(slice, site),
                    compact.spin_at(slice, site),
                    "spin ({slice}, {site}) diverged at sweep {sweep}"
                );
            }
        }
        assert_eq!(
            wide.energy().to_bits(),
            compact.energy().to_bits(),
            "energy diverged at sweep {sweep}"
        );
        assert_eq!(
            wide.operator_kinds(),
            compact.operator_kinds(),
            "operator string diverged at sweep {sweep}"
        );
    }

    assert_eq!(wide.energy(), compact.energy());
    assert_eq!(wide.acceptance(), compact.acceptance());
    assert_eq!(wide.loop_acceptance(), compact.loop_acceptance());
    assert_eq!(wide.loop_flip_rate(), compact.loop_flip_rate());
    assert_eq!(
        wide.nearest_neighbor_z().to_bits(),
        compact.nearest_neighbor_z().to_bits()
    );
    println!(
        "4x4 beta=2 M=256, {sweeps} sweeps: order {}, energy {:.12}, diagonal acceptance {:.6}, \
         loop acceptance {:.6} -- identical in both storage modes",
        wide.order(),
        wide.energy(),
        wide.acceptance(),
        wide.loop_acceptance(),
    );
}

#[test]
fn compact_storage_uses_less_memory() {
    let graph = CsrGraph::square(8, 8, true).expect("8x8 periodic square");
    assert_eq!(graph.site_count(), 64);
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 1024).expect("model");

    let wide = wide_sampler(model.clone(), 11);
    let compact = compact_sampler(model, 11);

    let wide_bytes = wide.operator_storage_bytes();
    let compact_bytes = compact.operator_storage_bytes();
    assert_eq!(wide_bytes, 1024 * size_of::<Operator>());
    assert_eq!(compact_bytes, 1024 * size_of::<u32>());

    let ratio = wide_bytes as f64 / compact_bytes as f64;
    assert!(
        ratio >= 3.5,
        "compact storage must shrink the operator string by at least 3.5x, got {ratio}"
    );
    assert_eq!(size_of::<Operator>(), 16);
    println!(
        "M=1024, 64 sites: Vec<Operator> {wide_bytes} B ({:?} per slot), Vec<u32> {compact_bytes} B \
         ({:?} per slot), ratio {ratio:.2}x",
        size_of::<Operator>(),
        size_of::<u32>(),
    );
}

#[test]
fn compact_storage_matches_ed_on_a_dimer() {
    let coupling = 1.0;
    let beta = 2.0;
    let graph = CsrGraph::chain(2, false).expect("chain");
    let model = SseHeisenbergModel::new(graph, coupling, beta, 64).expect("model");
    let exact = dimer_thermal_energy(coupling, beta);

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x1234_5678);
    let mut sampler = SseHeisenbergSampler::new(model, &mut rng)
        .expect("sampler")
        .with_compact_storage();
    for _ in 0..2_000 {
        sampler.sweep(&mut rng);
    }
    let mut sum = 0.0;
    let mut sum_squared = 0.0;
    let samples = 40_000;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        let energy = sampler.energy();
        sum += energy;
        sum_squared += energy * energy;
    }
    let mean = sum / samples as f64;
    let variance = (sum_squared / samples as f64 - mean * mean).max(0.0);
    let error = (variance / samples as f64).sqrt();
    println!("dimer beta=2: compact <E> = {mean:.6} +/- {error:.6}, exact {exact:.6}");
    assert!(
        (mean - exact).abs() < 5.0 * error.max(1e-4),
        "compact dimer energy {mean} +/- {error} vs exact {exact}"
    );
    assert!(
        (mean - exact).abs() < 0.02,
        "compact dimer energy {mean} vs exact {exact}"
    );

    // The analytic ground-state limit quoted in the work package: the thermal
    // energy at beta = 2 already sits above it, so pin the limit separately.
    let ground_state = dimer_thermal_energy(coupling, 40.0);
    assert!(
        (ground_state + 0.75 * coupling).abs() < 1e-8,
        "the beta -> infinity limit must be -3J/4, got {ground_state}"
    );
}

#[test]
fn on_the_fly_vertices_are_decoded_consistently() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
    let model = SseHeisenbergModel::new(CsrGraph::chain(4, true).expect("ring"), 1.0, 2.0, 64)
        .expect("model");
    let mut sampler = SseHeisenbergSampler::new(model, &mut rng)
        .expect("sampler")
        .with_compact_storage();
    for _ in 0..64 {
        sampler.sweep(&mut rng);
    }

    // `operator_kinds` walks the wide decoding path; rebuild the same string
    // through the packed `u32` slots and through `vertices()`, and require all
    // three views to agree.
    let kinds = sampler.operator_kinds();
    let mut packed = qmc_rs::lattice::sse_heisenberg::OnTheFlyOperators::new(4, 64);
    for (slot, &(kind, bond)) in kinds.iter().enumerate() {
        let operator = match kind {
            0 => Operator::Null,
            1 => Operator::Diagonal { bond },
            2 => Operator::OffDiagonal { bond },
            other => panic!("unexpected operator kind {other}"),
        };
        packed.set(slot, operator);
    }
    let decoded: Vec<(u8, usize)> = packed
        .iter()
        .map(|operator| match operator {
            Operator::Null => (0, 0),
            Operator::Diagonal { bond } => (1, bond),
            Operator::OffDiagonal { bond } => (2, bond),
        })
        .collect();
    assert_eq!(decoded, kinds);
    assert_eq!(packed.order(), sampler.order());

    let vertices: Vec<(usize, VertexKind, usize)> = packed
        .vertices()
        .map(|vertex| (vertex.slot, vertex.kind, vertex.bond))
        .collect();
    assert_eq!(vertices.len(), sampler.order());
    for &(slot, kind, bond) in &vertices {
        let expected = match kind {
            VertexKind::Diagonal => Operator::Diagonal { bond },
            VertexKind::OffDiagonal => Operator::OffDiagonal { bond },
        };
        assert_eq!(packed.get(slot), expected);
        assert_ne!(packed.get(slot), Operator::Null);
    }
    println!(
        "4-site ring M=64: {} vertices decoded identically through Operator, u32 slots and \
         on-the-fly Vertex views",
        vertices.len()
    );
}

#[test]
fn compact_storage_wall_clock() {
    let graph = CsrGraph::square(4, 4, true).expect("4x4 periodic square");
    let model = SseHeisenbergModel::new(graph, 1.0, 2.0, 256).expect("model");
    let sweeps = 2_000;

    let mut wide_rng = Xoshiro256PlusPlus::seed_from_u64(0xabc);
    let mut wide = SseHeisenbergSampler::new(model.clone(), &mut wide_rng).expect("wide sampler");
    let mut compact_rng = Xoshiro256PlusPlus::seed_from_u64(0xabc);
    let mut compact = SseHeisenbergSampler::new(model, &mut compact_rng)
        .expect("compact sampler")
        .with_compact_storage();
    // Warm both up so the timing is not dominated by first-touch allocation.
    for _ in 0..64 {
        wide.sweep(&mut wide_rng);
        compact.sweep(&mut compact_rng);
    }

    let start = Instant::now();
    for _ in 0..sweeps {
        wide.sweep(&mut wide_rng);
    }
    let wide_time = start.elapsed();

    let start = Instant::now();
    for _ in 0..sweeps {
        compact.sweep(&mut compact_rng);
    }
    let compact_time = start.elapsed();

    let ratio = compact_time.as_secs_f64() / wide_time.as_secs_f64();
    println!(
        "4x4 beta=2 M=256, {sweeps} sweeps: Vec<Operator> {wide_time:?} ({:.3} us/sweep), \
         Vec<u32> {compact_time:?} ({:.3} us/sweep), compact/wide = {ratio:.3}",
        wide_time.as_secs_f64() * 1e6 / sweeps as f64,
        compact_time.as_secs_f64() * 1e6 / sweeps as f64,
    );
    assert_eq!(wide.order(), compact.order());
    if !cfg!(debug_assertions) {
        assert!(
            ratio <= 1.3,
            "compact storage must not be slower than 1.3x the wide path, got {ratio:.3}"
        );
    }
}
