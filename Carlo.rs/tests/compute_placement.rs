//! Launch MPI collectives once per process. The Slurm renderer never submits a job.
use carlo_rs::job::{
    grid::{Budget, TaskGrid},
    slurm::{preview_mpi, MpiResources, RankBinding, Resources},
};

fn render(binding: RankBinding, partition: &str) -> Result<String, carlo_rs::CarloError> {
    let grid = TaskGrid::new(
        "layout",
        17,
        1,
        1,
        Budget {
            sweeps: 8,
            thermalization: 2,
            binsize: 1,
        },
    );
    let tasks: Vec<_> = grid.plan()?.iter().collect();
    let layout = MpiResources {
        nodes: 1,
        ranks_per_node: 2,
        binding,
    };
    let result = preview_mpi(
        &tasks,
        None,
        Resources {
            cpus: 1,
            memory_mib: 256,
            minutes: 1,
            parallelism: 4,
        },
        1,
        layout,
        Some(partition),
        |_, _, _| {
            vec!["/bin/sh".into(),"-ec".into(),"test \"$SLURM_ARRAY_TASK_ID\" = 0 && test \"$SLURM_NTASKS\" = 2 && echo rank:$SLURM_PROCID:$SLURM_LOCALID:$SLURM_NTASKS".into()]
        },
    )?;
    Ok(result.script.unwrap())
}

#[test]
fn slurm_serializes_worlds_and_charges_memory_per_node() {
    let shared = RankBinding::SharedGpus { gpus_per_node: 2 };
    let layout = MpiResources {
        nodes: 3,
        ranks_per_node: 4,
        binding: shared,
    };
    assert_eq!(layout.world_size().unwrap(), 12);
    for i in 0..4 {
        assert_eq!(
            layout.rank_binding(i, 4).unwrap(),
            if i < 2 { shared } else { RankBinding::Cpu }
        );
    }
    for (rank, size) in [(0, 3), (-1, 4), (4, 4)] {
        assert!(layout.rank_binding(rank, size).is_err());
    }
    for gpus_per_node in [0, 3] {
        assert!(render(RankBinding::SharedGpus { gpus_per_node }, "gpu_a40").is_err());
    }
    assert!(render(shared, "gpu\ninvalid").is_err());
    for (binding, flag, bind) in [
        (shared, "--gpus-per-node=2", "--gpu-bind=none"),
        (
            RankBinding::PerTaskGpu,
            "--gpus-per-task=1",
            "--gpu-bind=single:1",
        ),
    ] {
        let script = render(binding, "gpu_a40").unwrap();
        assert_eq!(script.matches(flag).count(), 2);
        for s in [
            "--array=0%1",
            "--ntasks-per-node=2",
            "--mem=512M",
            "exec srun --kill-on-bad-exit=1",
            bind,
        ] {
            assert!(script.contains(s), "{script}");
        }
    }
    let script = render(RankBinding::Cpu, "cpu_amd").unwrap();
    assert!(!script.contains("gpu"));
    println!("BEGIN-SLURM\n{script}\nEND-SLURM");
}

#[cfg(feature = "mpi")]
#[test]
#[ignore = "mpirun on one CPU node, without a visible CUDA worker"]
fn logical_shards_collectively_reject_bad_layouts_and_recover() {
    use carlo_rs::{ComputeContext, MpiBackend};
    let mpi = MpiBackend::new().unwrap();
    let host = ComputeContext::cpu(1, 4096).unwrap();
    let (rank, size) = mpi.local_rank_size();
    assert_eq!((rank, size), (mpi.rank(), mpi.size()));
    let layout = MpiResources {
        nodes: 1,
        ranks_per_node: size as u32,
        binding: RankBinding::Cpu,
    };
    assert!(mpi
        .bind_slurm_context(&host, MpiResources { nodes: 2, ..layout }, 0)
        .is_err());
    let mixed = MpiResources {
        binding: RankBinding::SharedGpus { gpus_per_node: 1 },
        ..layout
    };
    assert!(mpi.bind_slurm_context(&host, mixed, 1024).is_err());
    if size > 1 {
        assert!(mpi
            .bind_slurm_context(&host, if rank == 0 { layout } else { mixed }, 1024)
            .is_err());
        assert!(mpi
            .map_logical_range(rank as u64..10, |r| Ok(r.collect()))
            .is_err());
    }
    let ctx = mpi.bind_slurm_context(&host, layout, 0).unwrap();
    assert_eq!(ctx.cuda_ordinal(), None);
    assert_eq!(ctx.memory_limit_bytes(), 4096);
    assert!(mpi
        .map_logical_range(3..3 + size as u64, |r| Ok(if rank == size - 1 {
            vec![]
        } else {
            r.collect()
        }))
        .is_err());
    for count in [0, 1, 11, 29] {
        let ids = u64::MAX - count..u64::MAX;
        let actual = mpi
            .map_logical_range(ids.clone(), |r| {
                assert!(!r.is_empty());
                Ok(r.map(|x| x.rotate_right(7)).collect())
            })
            .unwrap();
        assert_eq!(
            actual,
            (rank == 0).then(|| ids.map(|x| x.rotate_right(7)).collect())
        );
    }
    println!("logical shard rank {rank}/{size} verified");
}
