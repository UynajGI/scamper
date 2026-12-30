//! End-to-end CPU graph ordering and context-owned allocation reuse.
use carlo_rs::compute::{
    graph::{ComputeGraph, NodeStatus},
    pool::BufferPool,
};
use carlo_rs::{ComputeContext, ComputeError};
use std::sync::Arc;

#[test]
fn graph_preserves_submission_and_input_order_across_failures() {
    for threads in [1, 4] {
        let ctx = ComputeContext::cpu(threads, 64).unwrap();
        assert!(ComputeGraph::<usize>::new().execute(&ctx).is_err());
        let pool = BufferPool::new(&ctx, 64);
        let mut g = ComputeGraph::new();
        for name in ["", " a", "a "] {
            assert!(g.add_node(name, &[], |_, _| Ok(0)).is_err());
        }
        assert!(g.add_node("a", &[0], |_, _| Ok(0)).is_err());
        let a = g.add_node("a", &[], |_, _| Ok(2)).unwrap();
        assert_eq!(a, 0);
        assert!(g.add_node("a", &[], |_, _| Ok(0)).is_err());
        assert!(g.add_node("twice", &[a, a], |_, _| Ok(0)).is_err());
        let twice = g.add_node("twice", &[a], |_, xs| Ok(*xs[0] * 2)).unwrap();
        let b = g.add_node("b", &[], |_, _| Ok(7)).unwrap();
        let panic = g
            .add_node("panic", &[], |_, _| {
                let _lease = pool.acquire(&[2], 1u32)?;
                panic!("unwind while holding a lease");
            })
            .unwrap();
        let err = g
            .add_node("oversize", &[], |ctx, _| {
                let _guard = ctx.reserve_bytes(65)?;
                Ok(0)
            })
            .unwrap();
        let blocked = g
            .add_node("blocked", &[b, err, panic], |_, _| unreachable!())
            .unwrap();
        let child = g
            .add_node("child", &[blocked], |_, _| unreachable!())
            .unwrap();
        let ok = g
            .add_node("ordered", &[b, a, twice], |ctx, xs| {
                let mut lease = pool.acquire(&[2], 0)?;
                assert_eq!(lease.as_slice(), [0, 0]);
                lease.as_mut_slice()[0] = ctx
                    .map_indexed(xs.len(), |i| *xs[i] * 10u32.pow(i as u32))
                    .iter()
                    .sum();
                Ok(lease.as_slice()[0])
            })
            .unwrap();
        let report = g.execute(&ctx).unwrap();
        let stats = report.stats;
        assert_eq!(stats.execution, ctx.plan());
        assert_eq!((stats.succeeded, stats.failed, stats.blocked), (4, 2, 2));
        assert_eq!(report.results[ok], Ok(427));
        assert!(matches!(
            report.results[panic],
            Err(ComputeError::Execution(_))
        ));
        assert!(matches!(
            report.results[err],
            Err(ComputeError::BudgetExceeded { .. })
        ));
        for (id, dependency) in [(blocked, err), (child, blocked)] {
            assert!(report.results[id].is_err());
            assert_eq!(stats.nodes[id].status, NodeStatus::Blocked { dependency });
            assert_eq!(stats.nodes[id].wall_ns, 0);
        }
        for (i, node) in stats.nodes.iter().enumerate() {
            assert_eq!(node.id, i);
        }
        assert_eq!(stats.nodes[ok].dependencies, [b, a, twice]);
        assert_eq!(pool.stats().hits, 1);
        assert_eq!(pool.trim(), 8);
        assert_eq!(ctx.reserved_bytes(), 0);
    }
}

#[test]
fn pool_reclaims_idle_shapes_but_never_charges_another_context() {
    let ctx = ComputeContext::cpu(3, 32).unwrap();
    let pool = BufferPool::new(&ctx, 32);
    let sibling = pool.clone();
    let mut lease = pool.acquire(&[2, 2], 7u32).unwrap();
    *lease.view_mut().get_mut(&[0, 1]).unwrap() = 99;
    let ptr = lease.as_slice().as_ptr();
    drop(lease);
    let live = sibling.acquire(&[2, 2], 9).unwrap();
    assert_eq!(ptr, live.as_slice().as_ptr());
    assert_eq!(live.as_slice(), [9; 4]);
    drop(pool.acquire(&[4], 0).unwrap());
    assert_eq!((pool.stats().hits, pool.stats().misses), (1, 2));
    assert_eq!(ctx.reserved_bytes(), 32);
    assert!(matches!(
        pool.acquire(&[9], 0),
        Err(ComputeError::BudgetExceeded { .. })
    ));
    assert_eq!(pool.stats().cached_bytes, 16);
    let other = pool.acquire(&[3], 3).unwrap();
    assert_eq!(pool.stats().cached_bytes, 0);
    assert_eq!(pool.stats().in_use_bytes, 28);
    drop(other);
    drop(pool);
    assert_eq!(ctx.reserved_bytes(), 28);
    drop(sibling);
    assert_eq!(ctx.reserved_bytes(), 16);
    assert_eq!(live.as_slice(), [9; 4]);
    drop(live);
    assert_eq!(ctx.reserved_bytes(), 0);
}

#[test]
fn pooled_values_do_not_pin_owners_or_cache_empty_allocations() {
    let ctx = ComputeContext::cpu(4, 4096).unwrap();
    let owner = Arc::new(5);
    let pool = BufferPool::new(&ctx, 4096);
    ctx.map_indexed(127, |i| {
        let lease = pool.acquire(&[i % 8], owner.clone()).unwrap();
        assert_eq!(lease.len(), i % 8);
    });
    assert_eq!(Arc::strong_count(&owner), 1);
    assert_eq!(pool.stats().cached_buffers, 0);
    let numbers = BufferPool::new(&ctx, 4096);
    drop(numbers.acquire(&[0], 0u8).unwrap());
    assert_eq!(numbers.stats().cached_buffers, 0);
    assert_eq!(ctx.reserved_bytes(), 0);
}
