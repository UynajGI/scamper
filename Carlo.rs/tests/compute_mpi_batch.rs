//! Run under mpirun, with one MPI initialization per process.
#![cfg(feature = "mpi")]
use carlo_rs::{
    compute::{Batch, ComputeError},
    job::slurm::{MpiResources, RankBinding},
    ComputeContext, MpiBackend,
};
use std::{
    ops::ControlFlow::{Break, Continue},
    path::PathBuf,
};

fn coordinated_errors(mpi: &MpiBackend, host: &ComputeContext) {
    let rank = mpi.rank();
    let size = mpi.size();
    if size > 1 {
        let name = format!("{}{}", "x".repeat(4100), if rank == 0 { 'a' } else { 'b' });
        assert!(mpi
            .prepare_logical_batch(&name, 0..31, || Ok(None))
            .is_err());
        let request = MpiResources {
            nodes: 1,
            ranks_per_node: size as u32,
            binding: RankBinding::Cpu,
        };
        let result = if rank == 0 {
            mpi.bind_slurm_context(host, request, 0)
        } else {
            mpi.bind_compute_context(host, RankBinding::Cpu, 0)
        };
        assert!(result.is_err());
    }
    let mut b = Batch::new("failures", 7..38).unwrap();
    for n in [0, usize::MAX] {
        assert!(mpi
            .run_logical_batch(
                host,
                &mut b,
                n,
                |_, _, r| Ok(r.collect()),
                |_, _: u64| Ok(Continue(()))
            )
            .is_err());
    }
    let poor = ComputeContext::cpu(1, if rank == 0 { 1 } else { 4096 }).unwrap();
    assert!(mpi
        .run_logical_batch(
            &poor,
            &mut b,
            7,
            |_, _, r| Ok(r.collect()),
            |_, _: u64| Ok(Continue(()))
        )
        .is_err());
    let mut accepted = vec![];
    // A shard error discards the entire second window, including the root's own work.
    assert!(mpi
        .run_logical_batch(
            host,
            &mut b,
            7,
            |_, _, r| {
                if r.contains(&20) {
                    return Err(ComputeError::Execution("rejected sample".into()));
                }
                Ok(r.collect())
            },
            |id, x: u64| {
                assert_eq!(id, x);
                accepted.push(x);
                Ok(Continue(()))
            }
        )
        .is_err());
    assert_eq!(b.checkpoint().next, 14);
    // In contrast a publication failure keeps the committed prefix of its window.
    assert!(mpi
        .run_logical_batch(
            host,
            &mut b,
            6,
            |_, _, r| Ok(r.collect()),
            |id, x: u64| {
                if id == 17 {
                    return Err(ComputeError::InvalidInput("publication"));
                }
                accepted.push(x);
                Ok(Continue(()))
            }
        )
        .is_err());
    assert_eq!(b.checkpoint().next, 17);
    assert!(mpi
        .run_logical_batch(
            host,
            &mut b,
            2,
            |_, _, r| Ok(r.collect()),
            |_, x: u64| {
                accepted.push(x);
                Ok(Continue(()))
            }
        )
        .unwrap()
        .is_continue());
    assert_eq!(b.checkpoint().next, 38);
    assert_eq!(
        accepted,
        if rank == 0 {
            (7..38).collect::<Vec<_>>()
        } else {
            vec![]
        }
    );
    assert_eq!(host.reserved_bytes(), 0);
}

#[test]
#[ignore = "mpirun with CARLO_BATCH_CHECKPOINT set to a fresh path, then rerun with a different rank count"]
fn ordered_windows_restart() {
    let mpi = MpiBackend::new().unwrap();
    let host = ComputeContext::cpu(1, 64 << 20).unwrap();
    coordinated_errors(&mpi, &host);
    let (rank, size) = mpi.local_rank_size();
    assert_eq!((rank, size), (mpi.rank(), mpi.size()));
    let gpu = std::env::var_os("CARLO_BATCH_DUAL").is_some();
    let binding = if gpu {
        assert!(size >= 2);
        RankBinding::SharedGpus { gpus_per_node: 2 }
    } else {
        RankBinding::Cpu
    };
    let layout = MpiResources {
        nodes: 1,
        ranks_per_node: size as u32,
        binding,
    };
    let ctx = mpi.bind_slurm_context(&host, layout, 32 << 20).unwrap();
    assert_eq!(
        ctx.cuda_ordinal(),
        (gpu && rank < 2).then_some(rank as usize)
    );
    let file = PathBuf::from(std::env::var_os("CARLO_BATCH_CHECKPOINT").unwrap());
    use carlo_rs::compute::CheckpointMode::{Auto, New};
    if size > 1 {
        let mode = if rank == 0 { New } else { Auto };
        assert!(mpi
            .open_logical_batch::<()>(&file, "dot-v1", 3..36, 1, mode)
            .is_err());
        assert!(mpi
            .open_logical_batch::<()>(&file, "dot-v1", 3..36, rank as u64, Auto)
            .is_err());
    }
    let (mut batch, saved) = mpi
        .open_logical_batch::<Vec<(u64, f64)>>(&file, "dot-v1", 3..36, 1, Auto)
        .unwrap();
    let start = batch.checkpoint().next;
    assert_eq!(saved.is_some(), start == 16 && rank == 0);
    let mut prefix = saved.unwrap_or_default();
    if start == 16 {
        assert!(mpi
            .load_logical_batch::<Vec<(u64, f64)>>(&file, "dot-v1", 3..36, 2)
            .is_err());
        assert!(mpi
            .open_logical_batch::<Vec<(u64, f64)>>(&file, "dot-v1", 3..36, 1, New)
            .is_err());
    }
    assert!([3, 16].contains(&start));
    let window = if start == 3 { 9 } else { 11 };
    let states = || {
        (start..36)
            .rev()
            .map(|id| (id, [id as f64, 1.]))
            .collect::<Vec<_>>()
    };
    for bad in 0..5 {
        let error = mpi
            .restore_shards(
                &batch,
                1,
                window,
                || {
                    assert_eq!(rank, 0);
                    let mut rows = states();
                    match bad {
                        0 => rows.push(rows[0]),
                        1 => {
                            rows.pop();
                        }
                        2 => rows[0].0 = 36,
                        _ => (),
                    }
                    Ok((if bad == 3 { 2 } else { 1 }, rows))
                },
                |id, values| {
                    if bad == 4 && id == start + 8 {
                        return Err(ComputeError::InvalidInput("invalid state"));
                    }
                    Ok(values)
                },
            )
            .unwrap_err();
        assert!(error.to_string().contains("logical ID"));
        assert_eq!(batch.checkpoint().next, start);
    }
    let mut restored = mpi
        .restore_shards(
            &batch,
            1,
            window,
            || Ok((1, states())),
            |_, state| Ok(state),
        )
        .unwrap()
        .into_iter();
    let mut evaluated = 0;
    let outcome = mpi
        .run_logical_batch(
            &ctx,
            &mut batch,
            window,
            |c, backend, r| {
                assert!(r.start >= start);
                let mut session = c.resident(backend, 8)?;
                let a = session.allocate(2)?;
                let b = session.allocate(2)?;
                let v = session.allocate(1)?;
                session.upload(b, &[3., -2.])?;
                evaluated += r.end - r.start;
                r.map(|i| {
                    let (id, state) = restored.next().unwrap();
                    assert_eq!(id, i);
                    session.upload(a, &state)?;
                    session.dot(v, a, b)?;
                    Ok(session.download(v)?[0])
                })
                .collect()
            },
            |id, x| {
                assert_eq!(rank, 0);
                prefix.push((id, x));
                Ok(if id == 15 { Break(()) } else { Continue(()) })
            },
        )
        .unwrap();
    assert_eq!(outcome.is_break(), start == 3);
    let end = if start == 3 { 16 } else { 36 };
    assert_eq!(batch.checkpoint().next, end);
    if rank == 0 {
        assert_eq!(
            prefix,
            (3..end)
                .map(|i| (i, (3 * i - 2) as f64))
                .collect::<Vec<_>>()
        );
    }
    if start == 3 {
        assert!(mpi
            .save_logical_batch::<()>(&file, &batch, 1, None)
            .is_err());
        mpi.save_logical_batch(&file, &batch, 1, (rank == 0).then_some(&prefix))
            .unwrap();
    }
    assert!(evaluated > 0);
    assert_eq!(ctx.reserved_bytes(), 0);
    println!(
        "ordered rank {rank}/{size} cuda={:?} evaluated={evaluated} start={start} next={end}",
        ctx.cuda_ordinal()
    );
}
