//! Prepared color partitions must not cache the state or the temperature.
use carlo_rs::compute::{resident::ResidentBackend, ComputeContext, ComputeError};
use cmc_rs::{algorithms::IsingColoredPlan, build_chain, IsingModel, System};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn replay(ctx: &ComputeContext, backend: ResidentBackend) {
    let model = IsingModel::new(1.);
    let groups = [vec![6, 4, 0, 2], vec![1, 5, 3, 7]];
    let mut state = System::new(build_chain(8, true), 1, 1., 1e6);
    state.recompute_energy(&model);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1903);
    let mut plan = IsingColoredPlan::new(ctx, backend, &state, &model, &groups).unwrap();
    let initial = plan.stats();
    // Two offset arrays and two columns per site. No weights or spins yet.
    assert_eq!(initial.upload_bytes, 8 * (2 * 5 + 16));
    for _ in 0..3 {
        assert!(plan
            .sweep(&mut state, &model, &mut rng)
            .unwrap()
            .iter()
            .all(|t| !t.accepted));
    }
    let settled = plan.stats();
    assert_eq!(settled.upload_bytes - initial.upload_bytes, 8 * 8);
    assert_eq!(settled.operations, 6);
    assert_eq!(settled.readback_bytes, 8 * 8 * 3);
    let snapshot = state.clone();
    let mut serial = rng.clone();
    for i in 0..6 {
        let mut stale = state.clone();
        let mut coupling = model.clone();
        match i {
            0 => stale.energy += 1.,
            1 => stale.spins[2] = 0.,
            2 => stale.lattice.edges[0].weight = 2.,
            3 => stale.beta = -1.,
            4 => coupling = IsingModel::new(-1.),
            _ => stale.lattice.neighbors.swap(0, 1),
        }
        let before = stale.clone();
        assert!(plan.sweep(&mut stale, &coupling, &mut rng).is_err());
        assert_eq!((stale.spins, stale.energy), (before.spins, before.energy));
    }
    let hold = ctx
        .reserve_bytes(ctx.memory_limit_bytes() - ctx.reserved_bytes())
        .unwrap();
    assert!(matches!(
        plan.sweep(&mut state, &model, &mut rng),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    drop(hold);
    assert_eq!(plan.stats().operations, 6);
    assert_eq!(rng.clone().random::<u64>(), serial.clone().random::<u64>());
    assert_eq!(state.spins, snapshot.spins);
    // Externally changed spins with a valid energy must refresh both mirrors.
    state.spins[0] = -1.;
    state.spins[3] = -1.;
    state.recompute_energy(&model);
    let mut reference = state.clone();
    for beta in [0., 0.125, 0.47, 0.47, 0.8, 1.25] {
        state.beta = beta;
        let trials = plan.sweep(&mut state, &model, &mut rng).unwrap();
        assert_eq!(trials.len(), 8);
        for (&site, t) in groups.iter().flatten().zip(trials) {
            let mut flipped = reference.clone();
            flipped.spins[site] *= -1.;
            let delta = flipped.recompute_energy(&model) - reference.energy;
            let accepted = beta * delta <= 0. || serial.random::<f64>().ln() < -beta * delta;
            assert_eq!((t.delta.energy, t.accepted), (delta, accepted));
            if accepted {
                reference = flipped;
            }
        }
        assert_eq!(state.spins, reference.spins);
        assert_eq!(state.energy, reference.energy);
        assert_eq!(rng.clone().random::<u64>(), serial.clone().random::<u64>());
    }
    let after = plan.stats();
    assert_eq!(after.used, initial.used);
    assert!(
        after.upload_bytes > settled.upload_bytes
            && after.upload_bytes <= settled.upload_bytes + 6 * 8 * 8
    );
    assert_eq!(after.readback_bytes, 9 * 8 * 8);
    assert_eq!(after.operations, 18);
}

fn isolation(ctx: &ComputeContext, backend: ResidentBackend) {
    let model = IsingModel::new(1.);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(9);
    let mut lone = System::new(build_chain(1, false), 1, -1., 1.);
    let mut plan = IsingColoredPlan::new(ctx, backend, &lone, &model, &[[0]]).unwrap();
    for spin in [1., -1.] {
        plan.sweep(&mut lone, &model, &mut rng).unwrap();
        assert_eq!(lone.spins, [spin]);
    }
    drop(plan);
    let model = IsingModel::new(f64::MAX * 0.3);
    let mut state = System::new(build_chain(3, false), 1, 1., 1e-315);
    let energy = state.recompute_energy(&model);
    let groups = [vec![0, 2], vec![1]];
    let mut plan = IsingColoredPlan::new(ctx, backend, &state, &model, &groups).unwrap();
    let mut control = rng.clone();
    for _ in 0..2 {
        assert!(matches!(
            plan.sweep(&mut state, &model, &mut rng),
            Err(ComputeError::NonFinite(_))
        ));
        assert_eq!(state.energy, energy);
        assert_eq!(state.spins, [1.; 3]);
    }
    assert_eq!(rng.random::<u64>(), control.random::<u64>());
}

#[test]
fn prepared_colors_replay_and_reject_stale_inputs() {
    let ctx = ComputeContext::cpu(3, 1 << 20).unwrap();
    replay(&ctx, ResidentBackend::Cpu);
    isolation(&ctx, ResidentBackend::Cpu);
    assert_eq!(ctx.reserved_bytes(), 0);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires one visible GPU and the CR01 worker"]
fn colors_single_device() {
    let ctx = ComputeContext::serial()
        .with_cuda_device(0, 1 << 20)
        .unwrap();
    replay(&ctx, ResidentBackend::CudaNative);
    isolation(&ctx, ResidentBackend::CudaNative);
    assert_eq!(ctx.reserved_bytes(), 0);
}
