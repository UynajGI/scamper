#![cfg(feature = "mpi")]

#[test]
fn mpi_backend_reports_world() {
    let backend = carlo_rs::MpiBackend::new().unwrap();
    assert!((0..backend.size()).contains(&backend.rank()));
    assert_eq!(backend.is_controller(), backend.rank() == 0);
    assert_eq!(backend.ranks_per_run(), 1);
    if let Ok(size) = std::env::var("QMC_EXPECT_MPI_SIZE") {
        assert_eq!(backend.size().to_string(), size);
    }
    if let Ok(rank) = std::env::var("OMPI_COMM_WORLD_RANK") {
        assert_eq!(backend.rank().to_string(), rank);
    }
}
