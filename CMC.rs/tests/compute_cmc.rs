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

fn replica_overlaps(backend: carlo_rs::compute::resident::ResidentBackend) {
    use cmc_rs::observables::correlation::spin_overlap_matrix_with_backend as overlap;
    let spins = [1., 0., 0., 1., 1., 0., 0., -1., -1., 0., 0., -1.];
    let ctx = pool();
    // Three two-site vector replicas: the third reverses the first.
    assert_eq!(
        overlap(&ctx, backend, &spins, 2, 2).unwrap(),
        [1., 0., -1., 0., 1., 0., -1., 0., 1.]
    );
    assert_eq!(
        overlap(&ctx, backend, &[1., 1., -1., -1., 1., 1.], 1, 3).unwrap(),
        [1., -1. / 3., -1. / 3., 1.]
    );
    assert_eq!(ctx.reserved_bytes(), 0);
}

#[test]
fn spin_overlaps_normalize_by_sites_and_reject_invalid_batches() {
    use carlo_rs::compute::resident::ResidentBackend::Cpu;
    use cmc_rs::observables::correlation::spin_overlap_matrix_with_backend as overlap;
    replica_overlaps(Cpu);
    let ctx = pool();
    for (dim, sites) in [(0, 1), (1, 0), (2, 2), (usize::MAX, 2)] {
        assert!(overlap(&ctx, Cpu, &[1.], dim, sites).is_err());
    }
    assert!(overlap(&ctx, Cpu, &[], 1, 1).is_err());
    for x in [f64::NAN, f64::MAX] {
        assert!(matches!(
            overlap(&ctx, Cpu, &[x], 1, 1),
            Err(ComputeError::NonFinite(_))
        ));
    }
    let tiny = ComputeContext::cpu(1, 47).unwrap();
    assert!(matches!(
        overlap(&tiny, Cpu, &[1., -1.], 1, 1),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert_eq!(tiny.reserved_bytes(), 0);
    assert_eq!(ctx.reserved_bytes(), 0);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CARLO_CUDA_WORKER built with CARLO_RESIDENT and one idle CUDA device"]
fn overlap_single_device() {
    let selector = std::env::var("CUDA_VISIBLE_DEVICES").unwrap();
    assert!(!selector.is_empty() && !selector.contains(','));
    replica_overlaps(carlo_rs::compute::resident::ResidentBackend::CudaNative);
}

fn pool() -> ComputeContext {
    ComputeContext::cpu(3, 1 << 20).unwrap()
}

#[test]
fn canonical_batch_preserves_beta_order_and_reports_first_bad_index() {
    use cmc_rs::generalized::canonical_reweight_many_with_context as batch;
    use cmc_rs::{canonical_reweight, DiscreteAxis, LogDensityOfStates};
    let axis = DiscreteAxis::new(vec![0., 2.]).unwrap();
    let dos = LogDensityOfStates::from_values(vec![0., 3f64.ln()], vec![true; 2]).unwrap();
    let betas = [1., 0., 0.3, 1.];
    let cpu = pool();
    let results = batch(&cpu, &axis, &dos, &betas).unwrap();
    assert_eq!(results.len(), betas.len());
    for (result, beta) in results.iter().zip(betas) {
        assert_eq!(*result, canonical_reweight(&axis, &dos, beta).unwrap());
        let p = 3. / (3. + (2. * beta).exp());
        assert!((result.mean_energy() - 2. * p).abs() < 1e-14);
        assert!((result.heat_capacity() - 4. * beta * beta * p * (1. - p)).abs() < 1e-14);
    }
    assert!(batch(&cpu, &axis, &dos, &[]).unwrap().is_empty());
    let err = batch(&cpu, &axis, &dos, &[0., f64::NAN, 1., f64::INFINITY]).unwrap_err();
    assert!(err.to_string().contains("beta[1]"));
    assert_eq!(cpu.reserved_bytes(), 0);
    assert!(batch(&ComputeContext::cpu(2, 1).unwrap(), &axis, &dos, &betas).is_err());
}

#[test]
fn cubic_slabs_and_disorder_batches_preserve_ladders_and_individual_errors() {
    use cmc_rs::lattice::spin_glass::{
        run_cubic_disorder_samples_with_context, run_disorder_samples_with_context, CubicModes,
        EdwardsAnderson, TemperingConfig,
    };
    use cmc_rs::{build_hypercubic, BondType};
    let l = 5;
    let graph = build_hypercubic(
        &[l; 3],
        &[BondType::CubicX, BondType::CubicY, BondType::CubicZ],
        true,
    );
    let mut modes = CubicModes::new(&graph, l).unwrap();
    let a = vec![1.; l.pow(3)];
    // Uniform spins have zero k_min amplitude. One flipped overlap adds -2 on each axis.
    let mut b = a.clone();
    b[38] = -1.;
    let cpu = pool();
    let actual = modes.structure_factor_with_context(&cpu, &a, &b).unwrap();
    assert!((actual - 4. / a.len() as f64).abs() < 1e-14);
    assert_eq!(actual, modes.structure_factor(&a, &b).unwrap());
    assert!(modes
        .structure_factor_with_context(&cpu, &a, &b[1..])
        .is_err());
    assert!(modes
        .structure_factor_with_context(&ComputeContext::cpu(2, 1).unwrap(), &a, &b)
        .is_err());
    let x = EdwardsAnderson::random(graph.clone(), 1., 101).unwrap();
    let y = EdwardsAnderson::random(graph, 1., 102).unwrap();
    let cfg = TemperingConfig {
        betas: vec![0., 0.4, 0.9],
        warmup: 3,
        blocks: 4,
        block_size: 3,
        seed: 218,
    };
    let alt = TemperingConfig {
        seed: 219,
        ..cfg.clone()
    };
    let invalid = TemperingConfig {
        blocks: 0,
        ..cfg.clone()
    };
    let jobs = [(&x, &cfg), (&y, &invalid), (&y, &alt)];
    let plain = run_disorder_samples_with_context(&cpu, &jobs);
    let cubic = run_cubic_disorder_samples_with_context(&cpu, &jobs, l);
    assert_eq!(plain.len(), jobs.len());
    assert_eq!(cubic.len(), jobs.len());
    assert!(cubic[0].is_ok() && cubic[1].is_err() && cubic[2].is_ok());
    for (i, (model, config)) in jobs.into_iter().enumerate() {
        assert_eq!(plain[i], model.run(config));
        assert_eq!(cubic[i], model.run_cubic(config, l));
        assert_eq!(cubic[i], model.run_cubic_with_context(&cpu, config, l));
    }
    assert_eq!(cpu.reserved_bytes(), 0);
}

#[test]
fn gibbs_replays_slot_and_ladder_streams_without_crossing_exchange_barriers() {
    use cmc_rs::particle::gibbs::{GibbsEnsemble, GibbsTempering};
    let cell = OrthorhombicCell::new([8.]).unwrap();
    let config = ParticleConfiguration::new(vec![[1.], [2.4], [4.]], vec![0; 3], cell).unwrap();
    let pair = GibbsEnsemble::new(
        [config.clone(), config],
        LennardJones::new(1., 1., 2.5).unwrap(),
        1.,
        0.2,
        0.25,
    )
    .unwrap();
    let template = GibbsTempering::new(pair, &[1.5, 0.7, 0.1]).unwrap();
    let check = |x: &GibbsTempering<1, LennardJones>, y: &GibbsTempering<1, LennardJones>| {
        assert_eq!(x.exchanges(), y.exchanges());
        assert_eq!(x.walker_ids(), y.walker_ids());
        assert_eq!(x.round_trips(), y.round_trips());
        for (left, right) in x.replicas().iter().zip(y.replicas()) {
            for (a, b) in left.boxes().iter().zip(right.boxes()) {
                assert_eq!(a.configuration().positions(), b.configuration().positions());
                assert_eq!(a.configuration().cell(), b.configuration().cell());
                a.validate(left.potential()).unwrap();
            }
        }
    };
    let trials = std::num::NonZeroUsize::new(2).unwrap();
    let cpu = pool();
    let mut slots = [101, 102, 103].map(Xoshiro256PlusPlus::seed_from_u64);
    let mut exchange = Xoshiro256PlusPlus::seed_from_u64(99);
    let mut serial = template.clone();
    let mut parallel = template.clone();
    let (mut control, mut control_exchange) = (slots.clone(), exchange.clone());
    assert!(parallel
        .sweep_with_context(&cpu, 2, trials, &mut slots[..2], &mut exchange)
        .is_err());
    check(&serial, &parallel);
    let mut ladders = [template.clone(), template];
    let mut rngs = [301, 302].map(Xoshiro256PlusPlus::seed_from_u64);
    let (mut legacy, mut streams) = (ladders.clone(), rngs.clone());
    assert!(
        GibbsTempering::sweep_independent(&cpu, &mut ladders, 2, trials, &mut rngs[..1]).is_err()
    );
    for _ in 0..12 {
        serial
            .sweep_with_context(
                &ComputeContext::serial(),
                2,
                trials,
                &mut control,
                &mut control_exchange,
            )
            .unwrap();
        parallel
            .sweep_with_context(&cpu, 2, trials, &mut slots, &mut exchange)
            .unwrap();
        check(&serial, &parallel);
        GibbsTempering::sweep_independent(&cpu, &mut ladders, 2, trials, &mut rngs).unwrap();
        for i in 0..2 {
            legacy[i].sweep(2, trials, &mut streams[i]);
            check(&legacy[i], &ladders[i]);
        }
    }
    assert_eq!(slots, control);
    assert_eq!(exchange, control_exchange);
    assert_eq!(rngs, streams);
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
fn batched_correlations_keep_chains_and_components_separate() {
    use carlo_rs::compute::device_fft::FftBackend;
    use cmc_rs::observables::correlation::compute_correlation_1d_batch_with_plan as correlate;

    let ctx = pool();
    for n in [1, 5, 6, 65] {
        let mut plan = ctx.prepare_fft(FftBackend::Cpu, &[n], 6).unwrap();
        let mut spins: Vec<_> = (0..6 * n).map(|i| (i % 13) as f64 - 4.).collect();
        assert!(correlate(&mut plan, &spins, 4, n).is_err());
        assert!(correlate(&mut plan, &spins[1..], 3, n).is_err());
        for dim in [3, 2, 1] {
            spins.rotate_right(1);
            let values = correlate(&mut plan, &spins, dim, n).unwrap();
            assert_eq!(values.len(), (6 / dim) * (n / 2 + 1));
            for (row, chain) in values
                .chunks_exact(n / 2 + 1)
                .zip(spins.chunks_exact(n * dim))
            {
                for (lag, &actual) in row.iter().enumerate() {
                    let expected = chain
                        .iter()
                        .enumerate()
                        .map(|(i, x)| x * chain[(i + dim * lag) % chain.len()])
                        .sum::<f64>()
                        / n as f64;
                    assert!((actual - expected).abs() < 1e-10);
                }
            }
        }
        spins[0] = f64::INFINITY;
        assert!(matches!(
            correlate(&mut plan, &spins, 3, n),
            Err(ComputeError::NonFinite(_))
        ));
    }
    assert_eq!(ctx.reserved_bytes(), 0);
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
