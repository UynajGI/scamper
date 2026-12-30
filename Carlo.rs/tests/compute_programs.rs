//! Reusable scalar programs, stream hazards and page-sized logical transfers.
use carlo_rs::compute::{
    device::{cuda_memory, devices},
    resident::{
        kernel::{KernelOp::*, KernelProgram, KernelRegistry, MAX_OPS, MAX_STACK},
        streams::{StreamGraph, MAX_COMMANDS, MAX_STREAMS},
        ResidentBackend,
    },
    ComputeContext, ComputeError, Device,
};

#[test]
fn cpu_inventory_and_explicit_binding_errors() {
    let list = devices().unwrap();
    let cpu = &list[0];
    assert_eq!((cpu.device, cpu.ordinal), (Device::Cpu, None));
    assert!(cpu.cuda.is_none() && cpu.f64 && cpu.complex64);
    let ctx = ComputeContext::serial();
    assert!(matches!(
        ctx.with_cuda_device(0, 0),
        Err(ComputeError::InvalidInput(_))
    ));
    if !cfg!(feature = "cuda") || std::env::var_os("CARLO_CUDA_WORKER").is_none() {
        assert_eq!(list.len(), 1);
        assert!(ctx.with_cuda_device(0, 1024).is_err());
        assert!(cuda_memory(0).is_err());
    }
    assert_eq!(ctx.cuda_ordinal(), None);
}

#[test]
fn registration_checks_limits_before_allocation() {
    for bad in [
        &[][..],
        &[Add],
        &[X, Y],
        &[X, Sub],
        &[Const(f64::NAN)],
        &[Const(f64::INFINITY)],
        &[Neg, X],
    ] {
        assert!(KernelProgram::new(bad).is_err());
    }
    let mut code = vec![X; MAX_STACK];
    code.extend(vec![Add; MAX_STACK - 1]);
    code.resize(MAX_OPS, Neg);
    assert_eq!(
        KernelProgram::new(&code).unwrap().storage_len(),
        2 * MAX_OPS
    );
    code.push(Abs);
    assert!(KernelProgram::new(&code).is_err());
    let mut deep = vec![X; MAX_STACK + 1];
    deep.extend(vec![Add; MAX_STACK]);
    assert!(KernelProgram::new(&deep).is_err());
    assert!(StreamGraph::new(0).is_err());
    assert!(StreamGraph::new(MAX_STREAMS + 1).is_err());
    assert!(StreamGraph::new(1).unwrap().finish().is_err());
    let mut s = ComputeContext::serial()
        .resident(ResidentBackend::Cpu, 2)
        .unwrap();
    let a = s.allocate(1).unwrap();
    let b = s.allocate(1).unwrap();
    let mut g = StreamGraph::new(MAX_STREAMS).unwrap();
    for i in 0..MAX_COMMANDS {
        assert_eq!(g.copy(i % MAX_STREAMS, b, a).unwrap(), i);
    }
    assert!(g.copy(0, b, a).is_err());
}

fn kernels(ctx: &ComputeContext, backend: ResidentBackend) {
    let mut reg = KernelRegistry::default();
    let ops = [
        X,
        Neg,
        Abs,
        Square,
        Sqrt,
        Exp,
        Ln,
        Sin,
        Y,
        Cos,
        Sub,
        Tanh,
        ExpM1,
        Ln1p,
        Const(2.),
        Mul,
        Y,
        Const(2.),
        Pow,
        Div,
        X,
        Add,
        Const(1.),
        Min,
        Const(-1.),
        Max,
    ];
    assert!(reg.register(" bad", &ops).is_err());
    reg.register("f", &ops).unwrap();
    assert!(reg.register("f", &[Y]).is_err());
    assert!(reg.get("F").is_err());
    assert_eq!(reg.names().collect::<Vec<_>>(), ["f"]);
    let n = 1027;
    let len = reg.get("f").unwrap().storage_len();
    let mut s = ctx.resident(backend, 3 * n + len).unwrap();
    let x = s.allocate(n).unwrap();
    let dst = s.allocate(n).unwrap();
    let y = s.allocate(n).unwrap();
    let k = reg.prepare("f", &mut s).unwrap();
    assert!(reg.prepare("f", &mut s).is_err());
    let a: Vec<_> = (0..n).map(|i| i as f64 / 256. - 2.).collect();
    s.upload(x, &a).unwrap();
    assert!(s.run_kernel(&k, dst, x, y).is_err());
    assert!(s.download(dst).is_err());
    for t in [0.25, 1.5, 3.] {
        let b: Vec<_> = (0..n).map(|i| t + (i % 7) as f64 / 16.).collect();
        s.upload(y, &b).unwrap();
        assert!(s.run_kernel(&k, x, x, y).is_err());
        s.run_kernel(&k, dst, x, y).unwrap();
        for ((v, &x), y) in s.download(dst).unwrap().into_iter().zip(&a).zip(b) {
            let expected = (x + 2. * (x.abs().sin() - y.cos()).tanh() / (y * y)).clamp(-1., 1.);
            assert!((v - expected).abs() < 1e-13, "{v} != {expected}");
        }
    }
    let stats = s.stats();
    assert_eq!(stats.operations, 3);
    assert_eq!(stats.upload_bytes, ((len + 4 * n) * 8) as u64);
    assert_eq!(stats.readback_bytes, (3 * n * 8) as u64);
    let mut other = ctx.resident(ResidentBackend::Cpu, len).unwrap();
    let foreign = reg.prepare("f", &mut other).unwrap();
    assert!(s.run_kernel(&foreign, dst, x, y).is_err());
    s.release_kernel(k).unwrap();
    let next = s
        .upload_kernel(&KernelProgram::new(&[X, Sqrt]).unwrap())
        .unwrap();
    assert!(s.release_kernel(k).is_err());
    assert!(s.run_kernel(&k, dst, x, y).is_err());
    s.run_kernel(&next, dst, x, x).unwrap();
    assert!(s.download(dst).is_err());
    s.run_kernel(&next, dst, y, y).unwrap();
    assert_eq!(s.download(dst).unwrap()[0], 3f64.sqrt());
}

fn streams(ctx: &ComputeContext, backend: ResidentBackend) {
    let n = 16387;
    let mut s = ctx.resident(backend, 5 * n + 1).unwrap();
    let [x, y, p, q, r] = std::array::from_fn(|_| s.allocate(n).unwrap());
    let sum = s.allocate(1).unwrap();
    let mut g = StreamGraph::new(4).unwrap();
    assert!(g.copy(4, p, x).is_err());
    assert!(g.multiply(0, p, p, x).is_err());
    assert!(g.dot(0, p, x, y).is_err());
    assert!(g.axpy(1, q, x, y, f64::INFINITY).is_err());
    let a = g.multiply(0, p, x, y).unwrap();
    let b = g.axpy(1, q, x, y, -2.).unwrap();
    let c = g.multiply(2, r, p, q).unwrap(); // RAW on both branches
    g.copy(3, p, y).unwrap(); // WAR
    g.copy(1, p, x).unwrap(); // WAW
    g.dot(0, sum, r, p).unwrap();
    assert!(g.depends_on(a, b).is_err());
    assert!(g.depends_on(c, c).is_err());
    assert!(g.depends_on(9, a).is_err());
    g.depends_on(c, a).unwrap();
    let plan = g.finish().unwrap();
    let failed = plan.submit(s).wait().unwrap();
    assert!(failed.result.is_err());
    s = failed.session;
    assert_eq!(s.stats().operations, 0);
    let mut other = ctx.resident(ResidentBackend::Cpu, 5 * n + 1).unwrap();
    for _ in 0..5 {
        let z = other.allocate(n).unwrap();
        other.upload(z, &vec![1.; n]).unwrap();
    }
    let _sum = other.allocate(1).unwrap();
    assert!(plan.execute(&mut other).is_err());
    for round in 0..6 {
        let xs: Vec<_> = (0..n).map(|i| ((i + round) % 7) as f64 - 3.).collect();
        let ys: Vec<_> = (0..n).map(|i| ((i * 3 + round) % 5) as f64).collect();
        s.upload(x, &xs).unwrap();
        s.upload(y, &ys).unwrap();
        if round % 2 == 0 {
            plan.execute(&mut s).unwrap();
        } else {
            let done = plan.submit(s).wait().unwrap();
            done.result.unwrap();
            s = done.session;
        }
        let expected: f64 = xs
            .iter()
            .zip(&ys)
            .map(|(&a, &b)| a * a * b * (b - 2. * a))
            .sum();
        assert_eq!(s.download(sum).unwrap(), [expected]);
    }
    assert_eq!(s.stats().operations, 36);
    assert_eq!(s.stats().readback_bytes, 48);
    assert_eq!(s.stats().upload_bytes, (12 * n * 8) as u64);
    s.release(p).unwrap();
    let fresh = s.allocate(n).unwrap();
    assert!(plan.execute(&mut s).is_err());
    assert!(s.download(fresh).is_err());
    assert_eq!(s.stats().operations, 36);
}

fn pages(ctx: &ComputeContext, backend: ResidentBackend) {
    let capacity = 65539;
    let bytes = (capacity
        + if backend == ResidentBackend::Cpu {
            0
        } else {
            8192
        })
        * 8;
    let hold = ctx
        .reserve_bytes(ctx.memory_limit_bytes() - bytes + 1)
        .unwrap();
    assert!(matches!(
        ctx.resident(backend, capacity),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    drop(hold);
    let mut s = ctx.resident(backend, capacity).unwrap();
    assert_eq!(ctx.reserved_bytes(), bytes);
    let guard = s.allocate(1).unwrap();
    s.upload(guard, &[-1.]).unwrap();
    let mut total = 1;
    for n in [1, 4095, 4096, 4097, 8191, 8192, 8193, 16384, 65537] {
        let slot = s.allocate(n).unwrap();
        for sign in [-1., 1.] {
            let values: Vec<_> = (0..n).map(|i| sign * i as f64 / 128.).collect();
            s.upload(slot, &values).unwrap();
            let got = s.download(slot).unwrap();
            assert!(values
                .iter()
                .zip(&got)
                .all(|(x, y)| x.to_bits() == y.to_bits()));
            assert_eq!(got.len(), n);
            total += n;
        }
        s.release(slot).unwrap();
    }
    assert_eq!(s.download(guard).unwrap(), [-1.]);
    assert_eq!(s.stats().upload_bytes, (8 * total) as u64);
    assert_eq!(s.stats().readback_bytes, s.stats().upload_bytes);
}

#[test]
fn reusable_scalar_programs() {
    kernels(
        &ComputeContext::cpu(3, 1 << 20).unwrap(),
        ResidentBackend::Cpu,
    );
}
#[test]
fn asynchronous_graph_replays_slot_dependencies() {
    streams(
        &ComputeContext::cpu(3, 4 << 20).unwrap(),
        ResidentBackend::Cpu,
    );
}
#[test]
fn transfers_match_exact_budget() {
    pages(
        &ComputeContext::cpu(1, 1 << 20).unwrap(),
        ResidentBackend::Cpu,
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a single visible CUDA device and the CI01/CR01 worker"]
fn programs_single_device() {
    let list = devices().unwrap();
    assert_eq!(list.len(), 2);
    let gpu = &list[1];
    assert_eq!((gpu.device, gpu.ordinal), (Device::Gpu, Some(0)));
    let caps = gpu.cuda.as_ref().unwrap();
    assert!(gpu.f64 && gpu.complex64 && caps.resident && caps.solver);
    let mem = cuda_memory(0).unwrap();
    assert!(mem.free_memory_bytes > 0 && mem.total_memory_bytes >= mem.free_memory_bytes);
    assert!(cuda_memory(1).is_err());
    let host = ComputeContext::cpu(2, 8 << 20).unwrap();
    assert!(host.with_cuda_device(1, 1 << 20).is_err());
    let ctx = host.with_cuda_device(0, 4 << 20).unwrap();
    assert_eq!(ctx.cuda_ordinal(), Some(0));
    assert_eq!(host.cuda_ordinal(), None);
    assert_eq!(ctx.threads(), 2);
    assert_eq!(
        ctx.with_cuda_device(0, usize::MAX)
            .unwrap()
            .memory_limit_bytes(),
        4 << 20
    );
    let held = host.reserve_bytes(5 << 20).unwrap();
    assert_eq!(ctx.reserved_bytes(), 4 << 20);
    assert!(matches!(
        ctx.reserve_bytes(1),
        Err(ComputeError::BudgetExceeded { available: 0, .. })
    ));
    drop(held);
    pages(&ctx, ResidentBackend::CudaNative);
    kernels(&ctx, ResidentBackend::CudaNative);
    streams(&ctx, ResidentBackend::CudaNative);
    assert_eq!(host.reserved_bytes(), 0);
}
