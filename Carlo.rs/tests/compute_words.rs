//! Exact integer programs: scalar oracle, CPU and opt-in Lavapipe execution.
use carlo_rs::compute::words::{word_devices, WordBackend, WordExecutor, WordOp, MAX_WORD_OPS};
use carlo_rs::{ComputeContext, ComputeError};
use WordBackend::{Cpu, VulkanGpu, VulkanSoftware};
use WordOp::{And, HammingDistance, Or, WrappingAdd, WrappingSub, Xor};

fn exercise(ctx: &ComputeContext, engine: &WordExecutor) {
    let left: Vec<u32> = (0..517u32).map(|i| i.wrapping_mul(0x9e37_79b9)).collect();
    let right: Vec<_> = left.iter().map(|x| !x.rotate_left(7)).collect();
    for (program, oracle) in [
        (vec![And], (|x, y| x & y) as fn(u32, u32) -> u32),
        (vec![Or], |x, y| x | y),
        (vec![Xor], |x, y| x ^ y),
        (vec![WrappingAdd], |x, y| {
            (u64::from(x) + u64::from(y)) as u32
        }),
        (vec![WrappingSub], |x, y| {
            (i64::from(x) - i64::from(y)) as u32
        }),
        (vec![HammingDistance], |x, y| 32 - (!(x ^ y)).count_ones()),
        (vec![WrappingAdd; 64], |x, y| x.wrapping_add(y << 6)),
        (
            vec![WrappingSub, Xor, Or, WrappingAdd, And, HammingDistance],
            |x, y| {
                let z = (x.wrapping_sub(y) | y).wrapping_add(y);
                (y & !z).count_ones()
            },
        ),
    ] {
        let expected: Vec<_> = left
            .iter()
            .zip(&right)
            .map(|(&x, &y)| oracle(x, y))
            .collect();
        let run = engine.run_profiled(&left, &right, &program).unwrap();
        assert_eq!(run.values, expected, "{program:?}");
        assert_eq!(run.plan, engine.plan(left.len(), &program).unwrap());
        assert_eq!(run.plan.backend, engine.info().backend);
        assert_eq!(run.plan.operations, program.len());
        assert_eq!(run.plan.output_bytes, 4 * left.len());
        assert_eq!(ctx.reserved_bytes(), 0);
    }
    // Include bits in both halves and force several complete and partial chunks.
    let pair = |i: usize| ((i as u64).rotate_left(33), u64::MAX >> (i % 64));
    let visited = engine
        .fold_hamming_u64(257, pair, 0, |next, i, distance| {
            assert_eq!(i, next);
            let (x, y) = pair(i);
            assert_eq!(distance, (x ^ y).count_ones());
            next + 1
        })
        .unwrap();
    assert_eq!(visited, 257);
    assert_eq!(engine.run(&[], &[], &[Or]).unwrap(), Vec::<u32>::new());
    for ops in [vec![], vec![Xor; 65]] {
        assert!(matches!(
            engine.run(&[1], &[2], &ops),
            Err(ComputeError::InvalidInput(_))
        ));
    }
    assert!(matches!(
        engine.run(&[1], &[], &[Or]),
        Err(ComputeError::InvalidInput(_))
    ));
    assert_eq!(
        engine.plan(usize::MAX, &[And]),
        Err(ComputeError::ShapeOverflow)
    );
    let hold = ctx.reserve_bytes(ctx.memory_limit_bytes() - 3).unwrap();
    assert!(matches!(
        engine.run(&[1], &[2], &[Or]),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    drop(hold);
    assert_eq!(engine.run(&[0], &[1], &[WrappingSub]).unwrap(), [u32::MAX]);
    assert_eq!(ctx.reserved_bytes(), 0);
}

#[test]
fn cpu_words_are_exact_and_do_not_require_a_driver() {
    assert_eq!(MAX_WORD_OPS, 64);
    for threads in [1, 4] {
        let ctx = ComputeContext::cpu(threads, 517 * 4).unwrap();
        let engine = ctx.words(Cpu).unwrap();
        assert_eq!(engine.info().backend, Cpu);
        exercise(&ctx, &engine);
        assert_eq!(ctx.peak_reserved_bytes(), 517 * 4);
    }
}

#[cfg(not(feature = "gpu-wgpu"))]
#[test]
fn cpu_only_build_rejects_both_vulkan_targets() {
    let ctx = ComputeContext::serial();
    assert_eq!(
        word_devices().unwrap(),
        [ctx.words(Cpu).unwrap().info().clone()]
    );
    for target in [VulkanGpu, VulkanSoftware] {
        assert!(matches!(
            ctx.words(target),
            Err(ComputeError::Unsupported(_))
        ));
    }
}

#[cfg(feature = "gpu-wgpu")]
#[test]
#[ignore = "requires VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json"]
fn lavapipe_runs_wgsl_in_chunks_and_never_claims_hardware() {
    let ctx = ComputeContext::cpu(2, 8192).unwrap();
    let devices = word_devices().unwrap();
    eprintln!("{devices:?}");
    assert!(!devices.iter().any(|d| d.backend == VulkanGpu));
    assert!(matches!(
        ctx.words(VulkanGpu),
        Err(ComputeError::Unsupported(_))
    ));
    let engine = ctx.words(VulkanSoftware).unwrap();
    assert_eq!(engine.info().backend, VulkanSoftware);
    assert!(devices.contains(engine.info()));
    let plan = engine.plan(517, &[WrappingSub]).unwrap();
    assert!(plan.chunks > 1 && !517usize.is_multiple_of(plan.chunk_elements));
    assert!(plan.workspace_bytes > 0);
    exercise(&ctx, &engine);
    let hold = ctx.reserve_bytes(8192 - 4).unwrap();
    assert!(matches!(
        engine.run(&[1], &[2], &[Xor]),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    drop(hold);
    assert_eq!(ctx.reserved_bytes(), 0);
}
