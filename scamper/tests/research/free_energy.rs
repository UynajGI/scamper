use scamper::carlo_rs::evaluable::multistate::{bar, mbar, Sample};
use scamper::cmc_rs::generalized::{canonical_reweight, transition::multi_histogram, BinnedAxis};

pub fn run() -> crate::Fallible<()> {
    // Energies 0, 1, 2 with degeneracies 1, 2, 1. Integer histograms
    // represent the exact canonical distributions at all three temperatures.
    let axis = BinnedAxis::new(-0.5, 2.5, 3)?;
    let b = std::f64::consts::LN_2;
    let runs: [(f64, &[u64]); 3] = [(0., &[1, 2, 1]), (b, &[4, 4, 1]), (2. * b, &[16, 8, 1])];
    let dos = multi_histogram(&axis, &runs, 1e-13, 10000)?;
    let mut rows = Vec::new();
    let mut log_z = Vec::new();
    for (origin, &(beta, counts)) in runs.iter().enumerate() {
        log_z.push(canonical_reweight(&axis, &dos, beta)?.log_partition_function());
        for (energy, &count) in counts.iter().enumerate() {
            rows.push(Sample {
                origin,
                weight: count as f64,
                reduced: runs.iter().map(|(b, _)| b * energy as f64).collect(),
            });
        }
    }
    let fit = mbar(&rows)?;
    for (i, z) in [4., 2.25, 1.5625_f64].into_iter().enumerate() {
        let delta = fit.difference(0, i).unwrap();
        assert!((delta - (4. / z).ln()).abs() < 1e-10);
        assert!((delta - (log_z[0] - log_z[i])).abs() < 1e-10);
    }
    rows.retain(|row| row.origin < 2);
    for row in &mut rows {
        row.reduced.truncate(2);
    }
    let delta = bar(&rows)?.difference(0, 1).unwrap();
    assert!((delta - (log_z[0] - log_z[1])).abs() < 1e-10);
    println!(
        "free_energy bar={delta} mbar={} wham={} overlap={:?} ess={:?} residual={}",
        fit.difference(0, 2).unwrap(),
        log_z[0] - log_z[2],
        fit.overlap,
        fit.ess,
        fit.residual
    );
    Ok(())
}
