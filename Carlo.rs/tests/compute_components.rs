//! Independent connected-component traversal and unnormalized resident powers.
use carlo_rs::compute::{resident::ResidentBackend, Complex64, ComputeContext, ComputeError};

fn dfs(sites: &[bool], edges: &[(usize, usize)], bonds: &[bool]) -> Vec<usize> {
    let n = sites.len();
    let mut adjacent = vec![Vec::new(); n];
    for (&(u, v), &open) in edges.iter().zip(bonds) {
        if open && sites[u] && sites[v] {
            adjacent[u].push(v);
            adjacent[v].push(u);
        }
    }
    let mut labels = vec![n; n];
    for i in 0..n {
        if sites[i] && labels[i] == n {
            labels[i] = i;
            let mut stack = vec![i];
            while let Some(v) = stack.pop() {
                for &u in &adjacent[v] {
                    if labels[u] == n {
                        labels[u] = i;
                        stack.push(u);
                    }
                }
            }
        }
    }
    labels
}

fn graphs(ctx: &ComputeContext, backend: ResidentBackend) {
    let run = |n, e: &[(usize, usize)], s: &[bool], b: &[bool]| {
        ctx.connected_components(backend, n, e, s, b)
    };
    assert_eq!(
        run(3, &[], &[true, false, true, false, false, false], &[]).unwrap(),
        [0, 3, 2, 3, 3, 3]
    );
    assert!(run(1, &[(0, 0)], &[], &[]).unwrap().is_empty());
    assert!(run(0, &[], &[], &[]).is_err());
    assert!(run(3, &[], &[true; 4], &[]).is_err());
    assert!(run(2, &[(1, 2)], &[false; 2], &[false]).is_err());
    assert!(run(2, &[(0, 1)], &[true; 4], &[true]).is_err());
    assert!(run(2, &[], &[true; 2], &[true]).is_err());
    let n = 4099;
    let perm = |i| i * 513usize % n;
    let mut edges: Vec<_> = (1..n).rev().map(|i| (perm(i), perm(i - 1))).collect();
    for i in 0..n {
        edges.extend([(i, i), (i, n - 1), (n - 1, i)]);
    }
    let mut sites = Vec::new();
    let mut bonds = Vec::new();
    let mut expected = Vec::new();
    for k in 0..8 {
        let s: Vec<_> = (0..n)
            .map(|i| k < 2 || (k != 2 && (i * 37 + k) % 13 > 1))
            .collect();
        let b: Vec<_> = (0..edges.len())
            .map(|i| match k {
                0 => i < n - 1,
                1 | 2 => true,
                3 => false,
                _ => (i * 23 + k) % 17 < 9,
            })
            .collect();
        expected.extend(dfs(&s, &edges, &b));
        sites.extend(s);
        bonds.extend(b);
    }
    for _ in 0..3 {
        assert_eq!(run(n, &edges, &sites, &bonds).unwrap(), expected);
    }
    assert_eq!(ctx.reserved_bytes(), 0);
    let tiny = ComputeContext::cpu(1, 7).unwrap();
    assert!(matches!(
        tiny.connected_components(backend, 1, &[], &[true], &[]),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert_eq!(tiny.reserved_bytes(), 0);
}

fn powers(ctx: &ComputeContext, backend: ResidentBackend) {
    let n = 4099;
    // One real word and one alignment word precede the complex slots.
    let mut session = ctx.resident(backend, 4 * n + 4).unwrap();
    let _pad = session.allocate(1).unwrap();
    let src = session.allocate_complex(n).unwrap();
    let dst = session.allocate_complex(n).unwrap();
    let short = session.allocate_complex(1).unwrap();
    assert!(session.power_spectrum(dst, src).is_err());
    let z: Vec<_> = (0..n)
        .map(|i| Complex64::new((i % 11) as f64 - 7., (i % 13) as f64 / 4.))
        .collect();
    session.upload_complex(src, &z).unwrap();
    assert!(session.power_spectrum(short, src).is_err());
    assert!(session.power_spectrum(src, src).is_err());
    let mut bad = z.clone();
    bad[n - 1].im = f64::NAN;
    assert!(matches!(
        session.upload_complex(src, &bad),
        Err(ComputeError::NonFinite(_))
    ));
    session.power_spectrum(dst, src).unwrap();
    let stats = session.stats();
    assert_eq!(
        (stats.upload_bytes, stats.readback_bytes, stats.operations),
        (16 * n as u64, 0, 1)
    );
    assert_eq!(session.download_complex(src).unwrap(), z);
    for (v, w) in session.download_complex(dst).unwrap().iter().zip(z) {
        assert_eq!(*v, Complex64::new(w.norm_sqr(), 0.));
    }
    bad[n - 1] = Complex64::new(f64::MAX, 0.);
    session.upload_complex(dst, &bad).unwrap();
    session.power_spectrum(src, dst).unwrap();
    assert!(matches!(
        session.download_complex(src),
        Err(ComputeError::NonFinite(_))
    ));
    session.release_complex(dst).unwrap();
    assert!(session.power_spectrum(dst, src).is_err());
}

#[test]
fn masked_components_match_dfs() {
    for threads in [1, 4] {
        graphs(
            &ComputeContext::cpu(threads, 32 << 20).unwrap(),
            ResidentBackend::Cpu,
        );
    }
}
#[test]
fn powers_preserve_input_and_reject_invalid_slots() {
    powers(
        &ComputeContext::cpu(3, 1 << 20).unwrap(),
        ResidentBackend::Cpu,
    );
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a single idle CUDA device and the CR01 worker"]
fn components_single_device() {
    let ctx = ComputeContext::cpu(2, 32 << 20).unwrap();
    graphs(&ctx, ResidentBackend::CudaNative);
    powers(&ctx, ResidentBackend::CudaNative);
    assert_eq!(ctx.reserved_bytes(), 0);
}
