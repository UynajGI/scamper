use qmc_rs::analysis::extrapolation::*;

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} vs {expected} (tol {tolerance})"
    );
}

#[test]
fn paired_blocks_and_original_tau_residuals() {
    let blocks = [vec![1., 2.], vec![2., 4.], vec![3., 3.]];
    let grid = TauGrid::from_blocks(1., &[0., 0.5], &blocks).unwrap();
    assert_eq!(grid.mean, [2., 3.]);
    for (c, n) in grid.covariance.iter().zip([2., 1., 1., 2.]) {
        close(*c, n / 6., 1e-14);
    }
    let fit = grid
        .continue_spectrum(&[1.], &[1., 1.], &[1.], &[1.])
        .unwrap();
    let a = fit.solution.spectral[0];
    let r = fit.residuals;
    close(r[0], 2. - a, 1e-12);
    close(r[1], 3. - a, 1e-12);
    let chi2 = 4. * (r[0] * r[0] - r[0] * r[1] + r[1] * r[1]);
    close(fit.solution.chi_squared, chi2, 1e-10);
    assert!(TauGrid::from_blocks(1., &[0., 0.], &blocks).is_err());
    assert!(TauGrid::from_blocks(1., &[0., 2.], &blocks).is_err());
    assert!(TauGrid::from_blocks(1., &[0.], &blocks).is_err());
    let flat = TauGrid::from_blocks(1., &[0.], &[vec![1.], vec![1.]]).unwrap();
    assert!(flat.continue_spectrum(&[1.], &[1.], &[1.], &[1.]).is_err());
}

#[test]
fn orders_are_integer_counts_and_shift_enters_once() {
    // Two observations at n=1 and one at n=3. Doubling beta gives masses 4 and 8.
    let result = reweight_sse(&[0., 2., 0., 1.], 0.5, 1., 7., 0.6).unwrap();
    close(result.mean_order, 7. / 3., 1e-14);
    close(result.energy, 7. - 7. / 3., 1e-14);
    close(result.ess_fraction, 2. / 3., 1e-14);
    assert!(reweight_sse(&[0., 2., 0., 1.], 0.5, 1., 7., 0.7).is_err());
    assert!(reweight_sse(&[1., -1.], 0.5, 1., 7., 0.6).is_err());
    assert!(reweight_sse(&[0., 0.], 0.5, 1., 7., 0.6).is_err());
    assert!(reweight_sse(&[1., 1.], 0., 1., 7., 0.6).is_err());
}

#[test]
fn ring_trace_matches_plan_and_noncommuting_ed() {
    let zero = ring_comparison(0., 0.5).unwrap();
    close(zero.partition, 27.048782764334526, 1e-12);
    close(zero.reweighted.energy, -2.145374415963298, 1e-12);
    close(zero.reweighted.mean_order, 3.072687207981649, 1e-12);
    let ring = ring_comparison(0.75, 0.55).unwrap();
    close(ring.reweighted.mean_order, 0.55 * (7. - ring.ed), 1e-11);
    close(ring.reweighted.energy, ring.direct.energy, 1e-12);
    close(ring.direct.energy, ring.ed, 1e-11);
    assert!(ring_comparison(0.75, 1.).is_err());
    assert_eq!(ring.fits.len(), 2);
    for (fit, range) in ring.fits.iter().zip([(8, 32), (16, 64)]) {
        assert_eq!((fit.points[0].0, fit.points[2].0), range);
        assert!(fit
            .points
            .windows(2)
            .all(|w| { (w[1].1 - ring.ed).abs() < (w[0].1 - ring.ed).abs() }));
        close(fit.intercept, ring.ed, 2e-5);
        assert!((fit.intercept - ring.ed).abs() < (fit.points[2].1 - ring.ed).abs());
    }
}

#[test]
fn one_slice_trace_and_exact_quadratic_limit() {
    // At M=1 only diagonal transverse propagators contribute to the trace.
    let expected = -2.145374415963298 - 3. * (0.375_f64).tanh();
    close(trotter_energy(0.75, 0.5, 1).unwrap(), expected, 1e-12);
    let fit = fit_slices(0.5, &[(1, 3.), (2, 2.25), (4, 2.0625)]).unwrap();
    close(fit.intercept, 2., 1e-13);
    close(fit.slope, 4., 1e-13);
    assert!(fit_slices(0.5, &[(2, 1.), (2, 2.)]).is_err());
    assert!(fit_slices(0.5, &[(0, 1.), (2, 2.)]).is_err());
}
