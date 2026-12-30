use scamper::qmc_rs::analysis::extrapolation::{ring_comparison, trotter_energy, TauGrid};

pub fn run() -> crate::Fallible<()> {
    // Independent classical enumeration in the spin basis.
    let beta = 0.5;
    let mut z = 0.0;
    let mut energy = 0.0;
    for state in 0_u32..16 {
        let spin = |i: u32| if state & (1 << i) == 0 { -1.0 } else { 1.0 };
        let e = (0..4).map(|i| -spin(i) * spin((i + 1) % 4)).sum::<f64>();
        let weight = (-beta * e).exp();
        z += weight;
        energy += weight * e;
    }
    energy /= z;
    let classical = ring_comparison(0.0, beta)?;
    assert!((classical.partition - z).abs() < 1e-12);
    assert!((classical.reweighted.energy - energy).abs() < 1e-12);
    let field = 0.75;
    let one_slice = energy - 4.0 * field * (beta * field).tanh();
    assert!((trotter_energy(field, beta, 1)? - one_slice).abs() < 1e-12);

    let target = 0.55;
    let ring = ring_comparison(field, target)?;
    let sse = ring.reweighted;
    assert!((sse.mean_order - target * (4.0 + 4.0 * field - ring.ed)).abs() < 1e-11);
    assert!((sse.energy - ring.direct.energy).abs() < 1e-12);
    assert!((sse.energy - ring.ed).abs() < 1e-11);
    assert!(ring_comparison(field, 1.0).is_err());
    println!(
        "quantum_analysis SSE beta={beta}->{target} h={field} n={} E={} direct={} ED={} ESS_fraction={} beta_1_rejected=true",
        sse.mean_order, sse.energy, ring.direct.energy, ring.ed, sse.ess_fraction
    );
    for fit in &ring.fits {
        assert!((fit.intercept - ring.ed).abs() < 2e-5);
        println!(
            "quantum_analysis Trotter (M,E)={:?} limit={} slope={}",
            fit.points, fit.intercept, fit.slope
        );
    }

    // A single line at omega=1 with paired noise across imaginary times.
    let k = (-beta).exp();
    let blocks = [vec![0.9, k], vec![1.0, k + 0.1], vec![1.1, k - 0.1]];
    let grid = TauGrid::from_blocks(beta, &[0.0, beta], &blocks)?;
    let fit = grid.continue_spectrum(&[1.0], &[1.0, k], &[0.8], &[1.0])?;
    let a = fit.solution.spectral[0];
    let r = &fit.residuals;
    assert!((r[0] - (1.0 - a)).abs() < 1e-12);
    assert!((r[1] - k * (1.0 - a)).abs() < 1e-12);
    let chi2 = 400.0 * (r[0] * r[0] + r[0] * r[1] + r[1] * r[1]);
    assert!((fit.solution.chi_squared - chi2).abs() < 1e-10);
    println!(
        "quantum_analysis MaxEnt tau={:?} mean={:?} covariance={:?} residuals={r:?} chi2={chi2}",
        grid.tau, grid.mean, grid.covariance
    );
    Ok(())
}
