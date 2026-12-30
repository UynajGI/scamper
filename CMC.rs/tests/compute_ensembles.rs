//! Direct energy differences and Fourier sums do not share device implementations.
use carlo_rs::compute::{
    adaptive::RetryPolicy::{FailFast, Reassign},
    fleet::{DevicePool, DeviceSpec},
    ComputeContext, ComputeError,
};
use cmc_rs::{
    algorithms::ising_colored_sweeps_with_pool, build_chain,
    observables::spin_structure_factor_with_pool, IsingModel, System,
};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn chains(pool: &DevicePool) {
    let groups = [[6, 2, 4, 0], [3, 5, 1, 7]];
    let models: Vec<_> = (0..7)
        .map(|i| IsingModel::new(if i == 5 { -0.5 } else { 1. }))
        .collect();
    let mut systems: Vec<_> = models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let mut graph = build_chain(8, true);
            if i >= 3 {
                graph.edges[i].weight = -0.5;
            }
            let mut s = System::new(graph, 1, 1., i as f64 / 8.);
            s.spins[i] = -1.;
            s.recompute_energy(m);
            s
        })
        .collect();
    let mut rngs: Vec<_> = (0..7)
        .map(|i| Xoshiro256PlusPlus::seed_from_u64(506 + i))
        .collect();
    let mut serial = rngs.clone();
    let mut expected = systems.clone();
    // A late invalid chain must not publish any previously staged updates or random draws.
    systems[6].energy += 1.;
    assert!(matches!(
        ising_colored_sweeps_with_pool(
            pool,
            Reassign,
            &mut systems,
            &models,
            &groups,
            &mut rngs,
            4
        ),
        Err(ComputeError::InvalidInput(_))
    ));
    systems[6].energy -= 1.;
    assert_eq!(rngs, serial);
    for (s, e) in systems.iter().zip(&expected) {
        assert_eq!(s.spins, e.spins);
        assert_eq!(s.energy, e.energy);
    }
    let (reports, schedule) = ising_colored_sweeps_with_pool(
        pool,
        FailFast,
        &mut systems,
        &models,
        &groups,
        &mut rngs,
        4,
    )
    .unwrap();
    assert_eq!(schedule.committed, 7);
    assert!(schedule.slots.iter().all(|s| s.committed > 0));
    assert_eq!(reports.len(), 7);
    assert!(!reports[0].reused_plan);
    assert!(reports[1].reused_plan);
    for (i, s) in expected.iter_mut().enumerate() {
        let mut accepted = 0;
        for _ in 0..4 {
            for &site in groups.iter().flatten() {
                let mut flipped = s.clone();
                flipped.spins[site] *= -1.;
                let d = flipped.recompute_energy(&models[i]) - s.energy;
                if s.beta * d <= 0. || serial[i].random::<f64>().ln() < -s.beta * d {
                    *s = flipped;
                    accepted += 1;
                }
            }
        }
        assert_eq!(s.spins, systems[i].spins);
        assert_eq!(s.energy, systems[i].energy);
        let r = &reports[i];
        assert_eq!((r.attempted, r.accepted), (32, accepted));
        assert_eq!((r.resident.operations, r.resident.readback_bytes), (8, 256));
        if i >= 3 {
            assert!(!r.reused_plan);
        }
    }
    assert_eq!(rngs, serial);
}
fn spectra(pool: &DevicePool) {
    let spins: Vec<_> = (0..7 * 12)
        .map(|i| ((i * i + 3 * i + 1) % 17) as f64 - 8.)
        .collect();
    let (values, report) =
        spin_structure_factor_with_pool(pool, FailFast, &spins, 2, &[3, 2]).unwrap();
    assert_eq!((values.len(), report.committed), (7, 7));
    assert!(report.slots.iter().all(|s| s.committed > 0));
    for (s, row) in spins.as_chunks::<12>().0.iter().zip(values) {
        assert_eq!(row.len(), 6);
        for (k, got) in row.into_iter().enumerate() {
            let mut total = 0.;
            for c in 0..2 {
                let (mut x, mut y) = (0., 0.);
                for i in 0..6 {
                    let phase = std::f64::consts::TAU
                        * (((i % 3) * (k % 3)) as f64 / 3. + ((i / 3) * (k / 3)) as f64 / 2.);
                    x += s[2 * i + c] * phase.cos();
                    y += s[2 * i + c] * phase.sin();
                }
                total += x * x + y * y;
            }
            assert!(
                (got - total / 6.).abs() < 1e-10,
                "mode {k}: {got} vs {}",
                total / 6.
            );
        }
    }
    for bad in [&spins[..0], &spins[1..], &[f64::NAN; 12]] {
        assert!(spin_structure_factor_with_pool(pool, Reassign, bad, 2, &[3, 2]).is_err());
    }
}
fn check(devices: &[DeviceSpec]) {
    let ctx = ComputeContext::cpu(3, 192 << 20).unwrap();
    let pool = DevicePool::new(&ctx, devices).unwrap();
    chains(&pool);
    spectra(&pool);
    assert_eq!(ctx.reserved_bytes(), 0);
}
const CPU: DeviceSpec = DeviceSpec::Cpu {
    capacity: 2,
    memory_limit_bytes: 32 << 20,
};
#[test]
fn independent_chains_and_periodic_modes_match_direct_sums() {
    check(&[CPU, CPU, CPU]);
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires two explicitly selected idle GPUs"]
fn ensembles_dual_device() {
    let gpu = |ordinal| DeviceSpec::CudaNative {
        ordinal,
        capacity: 2,
        memory_limit_bytes: 64 << 20,
    };
    check(&[gpu(0), CPU, gpu(1)]);
}
