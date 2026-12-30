//! Serial evolution provides the oracle for every population, irrespective of placement.
use carlo_rs::compute::{
    adaptive::RetryPolicy::{FailFast, Reassign},
    fleet::{DevicePool, DeviceSpec},
    ComputeContext, ComputeError,
};
use qmc_rs::fermion::afqmc::{Constraint, PopulationControl};
use qmc_rs::fermion::dqmc::{stabilized_configuration, stabilized_configuration_batch_with_pool};
use qmc_rs::fermion::{AfqmcSampler, HubbardModel};
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn close(x: f64, y: f64) {
    assert!((x - y).abs() <= 1e-9 * (1. + y.abs()), "{x} vs {y}");
}
fn check(specs: &[DeviceSpec]) {
    let host = ComputeContext::cpu(3, 192 << 20).unwrap();
    let pool = DevicePool::new(&host, specs).unwrap();
    let model =
        HubbardModel::new(CsrGraph::chain(3, true).unwrap(), 1., 4., 0.25, 2.25, 9).unwrap();
    let field: Vec<i8> = b"+--++--++-+++-++-+++---+++-"
        .iter()
        .map(|&v| if v == b'+' { 1 } else { -1 })
        .collect();
    let mut configs: Vec<_> = (0..9)
        .map(|shift| {
            let mut v = field.clone();
            v.rotate_left(shift);
            v
        })
        .collect();
    configs[3].pop();
    let (out, report) =
        stabilized_configuration_batch_with_pool(&pool, FailFast, &model, &configs).unwrap();
    assert_eq!((report.committed, out.len()), (9, 9));
    assert!(report.slots.iter().all(|s| s.committed > 0));
    assert_eq!(out[0].as_ref().unwrap().sign_and_log_abs_weight().0, -1.);
    for (i, result) in out.into_iter().enumerate() {
        if i == 3 {
            assert!(result.is_err());
            continue;
        }
        let actual = result.unwrap();
        let expected = stabilized_configuration(&model, &configs[i]).unwrap();
        for (x, y) in [(actual.up, expected.up), (actual.down, expected.down)] {
            assert_eq!(x.sign, y.sign);
            close(x.log_abs_det, y.log_abs_det);
            assert_eq!(x.green.data().len(), 9);
            for (&a, &b) in x.green.data().iter().zip(y.green.data()) {
                close(a, b);
            }
        }
    }
    let model = HubbardModel::new(CsrGraph::chain(4, false).unwrap(), 1., 2., 0., 0.8, 10).unwrap();
    let tiny = DevicePool::new(
        &host,
        &[
            specs[0],
            DeviceSpec::Cpu {
                capacity: 2,
                memory_limit_bytes: 1,
            },
        ],
    )
    .unwrap();
    for mut serial in [
        AfqmcSampler::with_filling(model.clone(), 7, Constraint::Path, 2, 1)
            .unwrap()
            .with_population_control(PopulationControl::Comb),
        AfqmcSampler::with_released_phase(model.clone(), 7, 2, 1).unwrap(),
        AfqmcSampler::with_phase_norm_guide(model, 7, 2, 1).unwrap(),
    ] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2718);
        let mut reference = rng.clone();
        let mut parallel = serial.clone();
        let before = format!("{parallel:?}");
        assert!(matches!(
            parallel.sweep_with_pool(&tiny, Reassign, &mut rng),
            Err(ComputeError::BudgetExceeded { .. })
        ));
        assert_eq!(before, format!("{parallel:?}"));
        assert_eq!(rng, reference);
        for _ in 0..4 {
            // Comb resampling can change the population after the propagation.
            let inputs = serial.population() as u64;
            serial.sweep(&mut reference);
            let report = parallel.sweep_with_pool(&pool, FailFast, &mut rng).unwrap();
            assert_eq!(rng, reference);
            assert_eq!((report.committed, report.retries), (inputs, 0));
            assert!(report.slots.iter().all(|s| s.committed > 0));
            assert_eq!(parallel.population(), serial.population());
            assert_eq!(parallel.phase_totals().1, serial.phase_totals().1);
            if serial.phase_totals().1 == 0 {
                assert_eq!(parallel.path_acceptance(), serial.path_acceptance());
            } else {
                close(parallel.mean_cos_phase(), serial.mean_cos_phase());
            }
            close(
                parallel.mean_effective_samples(),
                serial.mean_effective_samples(),
            );
            let pairs = [(0, 1), (0, 3)];
            let a = parallel.current_observables(&pairs);
            let b = serial.current_observables(&pairs);
            close(a.energy, b.energy);
            close(a.density, b.density);
            close(a.double_occupancy, b.double_occupancy);
            for (x, y) in a.correlations.into_iter().zip(b.correlations) {
                close(x, y);
            }
            assert_eq!(host.reserved_bytes(), 0);
        }
    }
}
const CPU: DeviceSpec = DeviceSpec::Cpu {
    capacity: 2,
    memory_limit_bytes: 32 << 20,
};
#[test]
fn quantum_pool_preserves_fields_signs_population_and_rng() {
    check(&[CPU, CPU, CPU]);
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires two explicitly selected idle GPUs"]
fn walkers_dual_device() {
    let gpu = |ordinal| DeviceSpec::CudaNative {
        ordinal,
        capacity: 2,
        memory_limit_bytes: 64 << 20,
    };
    check(&[gpu(1), CPU, gpu(0)]);
}
