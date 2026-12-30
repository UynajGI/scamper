//! Public CPU runtime contract, exercised from outside the library.
use carlo_rs::compute::{
    Capabilities, ComputeConfig, ComputeContext, ComputeError, Device, Operator, OperatorRegistry,
};
use carlo_rs::Context;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use serde_json::json;

#[test]
fn planning_never_silently_substitutes_a_device() {
    let caps = Capabilities::cpu();
    assert_eq!(caps.device, Device::Cpu);
    assert!(caps.f64 && caps.complex64 && caps.available_parallelism > 0);
    let parse = serde_json::from_value::<ComputeConfig>;
    assert_eq!(
        parse(json!({})).unwrap().plan().unwrap(),
        ComputeContext::serial().plan()
    );
    let auto = parse(json!({"device":"auto","threads":2,"memory_limit_bytes":96})).unwrap();
    let plan = auto.plan().unwrap();
    assert_eq!(plan, auto.build().unwrap().plan());
    assert_eq!((plan.requested, plan.device), (Device::Auto, Device::Cpu));
    assert_eq!((plan.threads, plan.memory_limit_bytes), (2, 96));
    assert!(!plan.reason.is_empty());
    assert!(matches!(
        parse(json!({"device":"gpu"})).unwrap().build(),
        Err(ComputeError::Unsupported(_))
    ));
    assert!(parse(json!({"thread":1})).is_err());
    for (n, bytes) in [(0, 16), (caps.max_threads + 1, 16), (1, 0)] {
        assert!(matches!(
            ComputeContext::cpu(n, bytes),
            Err(ComputeError::InvalidInput(_))
        ));
    }
}

#[test]
fn cpu_events_retain_the_outcome_and_release_resources_on_failure() {
    let mut ready = ComputeContext::serial().submit(|ctx| ctx.sum(&[2., 5.]));
    assert!(ready.is_ready() && ready.is_ready());
    assert_eq!(ready.wait().unwrap(), 7.);

    let cpu = ComputeContext::cpu(2, 4096).unwrap();
    let (send, receive) = std::sync::mpsc::channel();
    let mut pending = cpu.submit(move |ctx| {
        receive
            .recv_timeout(std::time::Duration::from_secs(10))
            .unwrap();
        ctx.submit(|pool| pool.sum(&[1., 2., 3.])).wait()
    });
    assert!(!pending.is_ready());
    send.send(()).unwrap();
    assert_eq!(pending.wait().unwrap(), 6.);
    let failed = cpu.submit::<()>(|ctx| {
        let _hold = ctx.reserve_bytes(4096)?;
        panic!("intentional operator failure")
    });
    assert!(matches!(failed.wait(), Err(ComputeError::Execution(_))));
    assert_eq!(cpu.reserved_bytes(), 0);
    assert_eq!(cpu.submit(|ctx| Ok(ctx.threads())).wait().unwrap(), 2);
}

#[test]
fn slurm_preview_requires_a_finite_budget_and_rounds_up_to_mib() {
    use carlo_rs::job::slurm::Resources;
    let config = ComputeConfig {
        device: Device::Auto,
        threads: 3,
        memory_limit_bytes: (2 << 20) + 1,
    };
    let plan = Resources::for_compute(config, 64, 90, 4).unwrap();
    assert_eq!(
        (plan.cpus, plan.memory_mib, plan.minutes, plan.parallelism),
        (3, 67, 90, 4)
    );
    assert!(Resources::for_compute(ComputeConfig::default(), 64, 90, 4).is_err());
    assert!(Resources::for_compute(config, u64::MAX, 90, 4).is_err());
    assert!(Resources::for_compute(config, 64, 0, 4).is_err());
    assert!(Resources::for_compute(config, 64, 90, 0).is_err());
    assert!(Resources::for_compute(
        ComputeConfig {
            device: Device::Gpu,
            ..config
        },
        64,
        90,
        4
    )
    .is_err());
}

#[test]
fn shared_budget_cannot_be_overcommitted_by_parallel_allocations() {
    let ctx = ComputeContext::cpu(3, 64).unwrap();
    let clone = ctx.clone();
    assert_eq!(ctx.install(rayon::current_num_threads), 3);
    let requests = ctx.map_indexed(32, |i| {
        assert_eq!(rayon::current_num_threads(), 3);
        (i, clone.reserve::<f64>(2))
    });
    assert_eq!(requests.iter().filter(|(_, r)| r.is_ok()).count(), 4);
    for (expected, (actual, result)) in requests.iter().enumerate() {
        assert_eq!(expected, *actual);
        match result {
            Ok(r) => assert_eq!(r.bytes(), 16),
            Err(e) => assert_eq!(
                *e,
                ComputeError::BudgetExceeded {
                    requested: 16,
                    available: 0
                }
            ),
        }
    }
    assert_eq!(ctx.reserved_bytes(), 64);
    drop(requests);
    assert_eq!(clone.reserved_bytes(), 0);
    assert_eq!(clone.peak_reserved_bytes(), 64);
    assert_eq!(
        ctx.reserve::<u64>(usize::MAX).unwrap_err(),
        ComputeError::ShapeOverflow
    );
    assert_eq!(
        ctx.reserve_bytes(usize::MAX).unwrap_err(),
        ComputeError::ShapeOverflow
    );
}

#[test]
fn views_check_physical_span_and_release_capacity_on_export() {
    let ctx = ComputeContext::cpu(1, 8).unwrap();
    let mut bytes = Vec::with_capacity(8);
    bytes.extend(0u8..6);
    let mut buf = ctx.buffer(bytes, &[2, 3]).unwrap();
    assert_eq!(ctx.reserved_bytes(), 8);
    assert!(matches!(
        ctx.filled_buffer(&[], 1u8),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    let transposed = buf.strided_view(&[3, 2], &[1, 3], 0).unwrap();
    assert_eq!(
        transposed.iter().copied().collect::<Vec<_>>(),
        [0, 3, 1, 4, 2, 5]
    );
    assert_eq!(transposed.get(&[1, 1]), Some(&4));
    assert_eq!(transposed.get(&[1, 2]), None);
    assert!(buf.strided_view(&[3], &[2], 2).is_err());
    assert!(buf.strided_view(&[2], &[usize::MAX], 1).is_err());
    assert!(buf
        .strided_view(&[0], &[1], 6)
        .unwrap()
        .iter()
        .next()
        .is_none());
    assert!(buf.contiguous_view_mut(&[2], 5).is_err());
    *buf.contiguous_view_mut(&[2, 2], 1)
        .unwrap()
        .get_mut(&[1, 1])
        .unwrap() = 99;
    assert_eq!(buf.into_vec(), [0, 1, 2, 3, 99, 5]);
    assert_eq!(ctx.reserved_bytes(), 0);
    assert_eq!(
        ctx.filled_buffer(&[], 17u8).unwrap().view().get(&[]),
        Some(&17)
    );
    assert!(ctx
        .filled_buffer(&[usize::MAX, 0, 2], 1u8)
        .unwrap()
        .is_empty());
    assert_eq!(
        ctx.filled_buffer(&[usize::MAX, 2], 1u8).unwrap_err(),
        ComputeError::ShapeOverflow
    );
}

struct DifferenceEnergy;

impl Operator for DifferenceEnergy {
    type Input = [f64];
    type Output = f64;
    type Scratch = f64;

    fn scratch_len(&self, input: &[f64]) -> Result<usize, ComputeError> {
        input
            .len()
            .checked_sub(1)
            .ok_or(ComputeError::InvalidInput("empty signal"))
    }

    fn execute(
        &self,
        ctx: &ComputeContext,
        input: &[f64],
        scratch: &mut [f64],
    ) -> Result<f64, ComputeError> {
        assert_eq!(ctx.reserved_bytes(), std::mem::size_of_val(scratch));
        for (out, pair) in scratch.iter_mut().zip(input.windows(2)) {
            *out = pair[1] - pair[0];
            if !out.is_finite() {
                return Err(ComputeError::NonFinite("difference"));
            }
        }
        Ok(ctx
            .map_indexed(scratch.len(), |i| scratch[i].powi(2))
            .into_iter()
            .sum())
    }
}

#[test]
fn downstream_operator_reports_workspace_and_cleans_up_after_errors() {
    let mut registry = OperatorRegistry::default();
    registry.register("energy", DifferenceEnergy).unwrap();
    assert!(registry.register("energy", DifferenceEnergy).is_err());
    assert!(registry.register(" ", DifferenceEnergy).is_err());
    assert_eq!(registry.names().collect::<Vec<_>>(), ["energy"]);
    for threads in [1, 3] {
        let ctx = ComputeContext::cpu(threads, 16).unwrap();
        let x = &[1., 4., 0.];
        let plan = registry.plan("energy", &ctx, x).unwrap();
        assert_eq!(plan.execution, ctx.plan());
        assert_eq!((plan.scratch_elements, plan.scratch_bytes), (2, 16));
        assert_eq!(ctx.peak_reserved_bytes(), 0);
        let held = ctx.reserve_bytes(1).unwrap();
        assert_eq!(
            registry.execute("energy", &ctx, x),
            Err(ComputeError::BudgetExceeded {
                requested: 16,
                available: 15
            })
        );
        drop(held);
        assert!(matches!(
            registry.execute("unknown", &ctx, x),
            Err(ComputeError::Unsupported(_))
        ));
        assert!(matches!(
            ctx.execute(&DifferenceEnergy, &[]),
            Err(ComputeError::InvalidInput(_))
        ));
        assert_eq!(
            registry.execute("energy", &ctx, &[0., f64::NAN]),
            Err(ComputeError::NonFinite("difference"))
        );
        assert_eq!(ctx.reserved_bytes(), 0);
        assert_eq!(registry.execute("energy", &ctx, x).unwrap(), 25.);
        assert_eq!(ctx.reserved_bytes(), 0);
    }
}

#[test]
fn checkpoints_preserve_progress_but_not_runtime_resources() {
    let rng = Xoshiro256PlusPlus::seed_from_u64(117);
    let cpu = ComputeContext::cpu(2, 1024).unwrap();
    let mut active = Context::new_with_compute(rng.clone(), 3, 4, cpu.clone());
    active.advance_sweep();
    assert_eq!(active.compute_context().threads(), 2);
    let state = serde_json::to_value(active.checkpoint_state()).unwrap();
    let mut legacy = Context::new_with_binsize(rng.clone(), 3, 4);
    legacy.advance_sweep();
    assert_eq!(
        state,
        serde_json::to_value(legacy.checkpoint_state()).unwrap()
    );
    let mut restored =
        Context::restore_from_checkpoint(serde_json::from_value(state).unwrap(), rng, 4);
    assert_eq!(restored.compute_context().threads(), 1);
    restored.set_compute_context(cpu);
    assert_eq!(restored.compute_context().threads(), 2);
    assert_eq!(restored.sweep_count(), 1);
}
