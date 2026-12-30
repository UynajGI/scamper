//! CMC CPU integrations use actual lattices, potentials and independent streams.
use carlo_rs::compute::{ComputeContext, ComputeError};
use cmc_rs::multi_spin::sweep_independent;
use cmc_rs::observables::{compute_correlation_1d, compute_correlation_1d_with_context};
use cmc_rs::percolation::analyze_configurations_parallel;
use cmc_rs::{
    build_chain, BoundaryQuery, CutoffTreatment, GraphView, IsingModel, LennardJones,
    MultiSpinIsing, OrthorhombicCell, ParticleBatchMove, ParticleBatchPatch, ParticleConfiguration,
    ParticleEnergyPatch, ParticleSystem, ParticleTranslation, StaticConfiguration, System,
    UndirectedGraphView,
};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn pool() -> ComputeContext {
    ComputeContext::cpu(3, 1 << 20).unwrap()
}

#[test]
fn vector_correlation_matches_periodic_pairs_including_antipodes() {
    let cpu = pool();
    for n in [1, 2, 5, 64, 65, 66] {
        let spins: Vec<_> = (0..3 * n)
            .map(|i| ((i * 19 + 5) % 31) as f64 - 15.)
            .collect();
        let parallel = compute_correlation_1d_with_context(&cpu, &spins, 3, n).unwrap();
        let legacy = compute_correlation_1d(&spins, 3, n);
        assert_eq!(parallel.len(), n / 2 + 1);
        for lag in 0..=n / 2 {
            let expected = (0..n * 3)
                .map(|i| spins[i] * spins[(i + 3 * lag) % spins.len()])
                .sum::<f64>()
                / n as f64;
            assert!((parallel[lag] - expected).abs() < 1e-10, "n={n}, lag={lag}");
            assert!((legacy[lag] - expected).abs() < 1e-10);
        }
    }
    assert!(compute_correlation_1d_with_context(&cpu, &[1.], 2, 1).is_err());
    let tiny = ComputeContext::cpu(1, 1).unwrap();
    assert!(matches!(
        compute_correlation_1d_with_context(&tiny, &[1.; 64], 1, 64),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert_eq!(cpu.reserved_bytes(), 0);
}

#[test]
fn packed_sweeps_preserve_every_replica_and_next_random_draw() {
    let cpu = pool();
    let make = || {
        (0..5)
            .map(|_| {
                MultiSpinIsing::new(
                    System::new(build_chain(12, true), 1, 0.3, 1.),
                    IsingModel::new(1.),
                )
            })
            .collect::<Vec<_>>()
    };
    let mut reference = make();
    let mut parallel = make();
    let mut rng: Vec<_> = (17..22).map(Xoshiro256PlusPlus::seed_from_u64).collect();
    let mut control = rng.clone();
    assert!(sweep_independent(&cpu, &mut parallel, &mut rng[..4]).is_err());
    for _ in 0..7 {
        sweep_independent(&cpu, &mut parallel, &mut rng).unwrap();
        for (system, stream) in reference.iter_mut().zip(&mut control) {
            system.sweep(stream);
        }
    }
    for (a, b) in reference.iter().zip(&parallel) {
        for k in 0..a.n_replicas() {
            assert_eq!(a.extract_replica(k), b.extract_replica(k));
        }
    }
    for (a, b) in rng.iter_mut().zip(&mut control) {
        assert_eq!(a.random::<u64>(), b.random::<u64>());
    }
}

#[test]
fn percolation_keeps_invalid_items_in_place() {
    let graph = build_chain(4, false);
    let queries = [BoundaryQuery::new(&graph, &[0], &[3]).unwrap()];
    let mut open = StaticConfiguration::new(graph.vertex_count(), graph.edge_count());
    for i in 0..4 {
        open.set_vertex_active(graph.vertex_id(i).unwrap(), true);
    }
    for i in 0..3 {
        open.set_edge_active(graph.edge_id(i).unwrap(), true);
    }
    let mut split = open.clone();
    split.set_vertex_active(graph.vertex_id(1).unwrap(), false);
    let answers = analyze_configurations_parallel(
        &pool(),
        &graph,
        &[split, StaticConfiguration::new(1, 0), open],
        &queries,
    );
    assert_eq!(answers[0].as_ref().unwrap().1, [false]);
    assert!(answers[1].is_err());
    assert_eq!(answers[2].as_ref().unwrap().1, [true]);
}

#[test]
fn independent_particle_trials_match_full_recalculation_without_committing() {
    let cpu = pool();
    let lj = LennardJones::with_treatment(1., 1., 2.5, CutoffTreatment::ShiftedForce).unwrap();
    let build = |x, y| {
        let cell = OrthorhombicCell::new([8., 8.]).unwrap();
        let config =
            ParticleConfiguration::new(vec![[x, 1.], [y, 1.], [4., 2.]], vec![0; 3], cell).unwrap();
        ParticleSystem::new(config, &lj, 1.).unwrap()
    };
    let system = build(1., 2.5);
    let initial = system.energy;
    let xs = [1.2, 0.9, 0.5];
    let translations = xs.map(|x| ParticleTranslation::new(0, [x, 1.]));
    let groups = xs.map(|x| ParticleBatchMove::new(vec![0, 1], vec![[x, 1.], [2.7, 1.]]).unwrap());
    let mut singles = vec![ParticleEnergyPatch::default(); 3];
    let mut batches = vec![ParticleBatchPatch::default(); 3];
    assert!(system
        .evaluate_translations_parallel(&cpu, &lj, &translations, &mut singles[..2])
        .is_err());
    assert!(system
        .evaluate_batches_parallel(&cpu, &lj, &groups, &mut batches[..2])
        .is_err());
    system
        .evaluate_translations_parallel(&cpu, &lj, &translations, &mut singles)
        .unwrap();
    system
        .evaluate_batches_parallel(&cpu, &lj, &groups, &mut batches)
        .unwrap();
    for (i, x) in xs.into_iter().enumerate() {
        assert!((singles[i].delta_energy + initial - build(x, 2.5).energy).abs() < 1e-12);
        assert!((batches[i].delta_energy + initial - build(x, 2.7).energy).abs() < 1e-12);
    }
    assert_eq!(system.energy, initial);
    system.validate(&lj).unwrap();
}
