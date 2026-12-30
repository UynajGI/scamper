//! Compare bounded execution with independent physical sums and serial chains.
use carlo_rs::{ComputeContext, ComputeError};
use cmc_rs::{
    build_chain, Algorithm, CutoffTreatment, EnergyPatch, IsingModel, LennardJones, MetropolisCore,
    OrthorhombicCell, ParticleConfiguration, ParticleSystem, SimulationPhase, SiteSpinMove, Spin,
    System,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn check_packed_energy(target: carlo_rs::compute::words::WordBackend) {
    let ctx = ComputeContext::cpu(3, 2048).unwrap();
    let engine = ctx.words(target).unwrap();
    let mut packed = cmc_rs::MultiSpinIsing::new(
        System::new(build_chain(193, true), 1, 1., 0.4),
        IsingModel::new(0.75),
    );
    for (i, word) in packed.packed_spins.iter_mut().enumerate() {
        *word = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    let mut expected = 0.;
    for k in 0..64 {
        let mut single = packed.system.clone();
        single.spins = packed.extract_replica(k);
        expected += single.recompute_energy(&packed.model);
    }
    assert_eq!(
        packed.packed_total_energy_with_executor(&engine).unwrap(),
        expected
    );
    assert_eq!(ctx.reserved_bytes(), 0);
    let hold = ctx.reserve_bytes(2047).unwrap();
    assert!(matches!(
        packed.packed_total_energy_with_executor(&engine),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    drop(hold);
    packed.packed_spins.pop();
    assert!(packed.packed_total_energy_with_executor(&engine).is_err());
}

#[test]
fn cpu_packed_bonds_match_all_unpacked_replicas() {
    check_packed_energy(carlo_rs::compute::words::WordBackend::Cpu);
}

#[cfg(feature = "gpu-wgpu")]
#[test]
#[ignore = "requires VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json"]
fn lavapipe_packed_bonds_match_all_unpacked_replicas() {
    check_packed_energy(carlo_rs::compute::words::WordBackend::VulkanSoftware);
}

#[test]
fn ising_trials_are_independent_and_preserve_repeated_sites() {
    let model = IsingModel::new(1.25);
    let ctx = ComputeContext::cpu(3, 1024).unwrap();
    let mut state = System::new(build_chain(6, false), 1, 1., 0.25);
    state.spins[2] = -1.;
    let energy = state.recompute_energy(&model);
    let trial = |i, x| SiteSpinMove::new(i, Spin::from_slice(&[x]));
    let moves = [trial(2, 1.), trial(0, -1.), trial(1, -1.), trial(2, -1.)];
    let mut patches = [EnergyPatch::default(); 4];
    state
        .evaluate_site_moves_parallel(&ctx, &model, &moves, &mut patches)
        .unwrap();
    assert_eq!(patches.map(|p| p.delta_energy), [-5., 2.5, 0., 0.]);
    assert_eq!(state.energy, energy);
    assert_eq!(state.energy_error(&model), 0.);
    for bad in [
        trial(6, 1.),
        trial(2, f64::NAN),
        SiteSpinMove::new(0, Spin::new()),
    ] {
        assert!(state
            .evaluate_site_moves_parallel(&ctx, &model, &[trial(0, -1.), bad], &mut patches[..2])
            .is_err());
        assert_eq!(patches[0].delta_energy, -5.);
    }
    assert!(state
        .evaluate_site_moves_parallel(&ctx, &model, &moves, &mut patches[..3])
        .is_err());
}

#[test]
fn persistent_ising_drivers_replay_both_phases_and_validate_before_draws() {
    use SimulationPhase::{Measurement, Thermalization};
    let model = IsingModel::new(1.);
    let mut systems = [0., 0.1, 0.4, 0.8, 1.].map(|beta| {
        let mut s = System::new(build_chain(17, true), 1, 1., beta);
        s.recompute_energy(&model);
        s
    });
    let mut drivers = [17, 18, 19, 20, 21].map(|seed| {
        (
            MetropolisCore::new(),
            Xoshiro256PlusPlus::seed_from_u64(seed),
        )
    });
    let mut serial = systems.clone();
    let mut reference = drivers.clone();
    let ctx = ComputeContext::cpu(4, 4096).unwrap();
    systems[4].spins[1] = f64::NAN;
    assert!(
        System::sweep_independent(&ctx, &mut systems, &model, &mut drivers, Thermalization)
            .is_err()
    );
    systems[4].spins[1] = 1.;
    assert!(System::sweep_independent(
        &ctx,
        &mut systems,
        &model,
        &mut drivers[..4],
        Thermalization
    )
    .is_err());
    for (threads, phase) in [
        (4, Thermalization),
        (1, Thermalization),
        (2, Measurement),
        (4, Measurement),
    ] {
        let pool = ComputeContext::cpu(threads, 4096).unwrap();
        System::sweep_independent(&pool, &mut systems, &model, &mut drivers, phase).unwrap();
        for i in 0..systems.len() {
            let (algorithm, rng) = &mut reference[i];
            algorithm.sweep_with_phase(&mut serial[i], &model, rng, phase);
            assert_eq!(drivers[i].1, *rng);
            assert_eq!(systems[i].spins, serial[i].spins);
            assert_eq!(systems[i].energy, serial[i].energy);
            assert_eq!(systems[i].energy_error(&model), 0.);
        }
    }
}

#[test]
fn particle_pairs_sum_in_order_across_windows_without_partial_cache_updates() {
    let lj = LennardJones::with_treatment(1., 1., 2.5, CutoffTreatment::Truncated).unwrap();
    let make = |xs: &[f64]| {
        let cell = OrthorhombicCell::new([12., 12.]).unwrap();
        let cfg = ParticleConfiguration::new(
            xs.iter().map(|&x| [x, 1.]).collect(),
            vec![0; xs.len()],
            cell,
        )
        .unwrap();
        ParticleSystem::new(cfg, &lj, 1.).unwrap()
    };
    let mut s = make(&[0., 1.1, 2.4, 4., 6.1, 10.8]);
    let expected = s.energy;
    for (threads, bytes) in [(1, 24), (4, 100), (2, 8192)] {
        let ctx = ComputeContext::cpu(threads, bytes).unwrap();
        s.energy = 7.;
        assert_eq!(
            s.recompute_energy_parallel(&ctx, &lj).unwrap().to_bits(),
            expected.to_bits()
        );
        assert_eq!(s.energy, expected);
        assert_eq!(ctx.reserved_bytes(), 0);
        let pair = make(&[0., 10.])
            .recompute_energy_parallel(&ctx, &lj)
            .unwrap();
        assert_eq!(pair, 4. * (2f64.powi(-12) - 2f64.powi(-6)));
    }
    let tiny = ComputeContext::cpu(2, 1).unwrap();
    s.energy = 7.;
    assert!(matches!(
        s.recompute_energy_parallel(&tiny, &lj),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert!(s
        .recompute_energy_parallel(&tiny, &LennardJones::new(1., 1., 2.).unwrap())
        .is_err());
    assert_eq!(s.energy, 7.);
    assert_eq!(
        make(&[0.]).recompute_energy_parallel(&tiny, &lj).unwrap(),
        0.
    );
}
