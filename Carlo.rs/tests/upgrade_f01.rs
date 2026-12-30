use carlo_rs::evaluable::multistate::{bar, mbar, Sample};

const INF: f64 = f64::INFINITY;

fn sample(origin: usize, weight: f64, u: &[f64]) -> Sample {
    Sample {
        origin,
        weight,
        reduced: u.to_vec(),
    }
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-9, "{actual} vs {expected}");
}

#[test]
fn exact_partition_ratios_survive_permutation_and_offsets() {
    // Each row enumerates unnormalized probabilities on three microstates.
    let mass: [[f64; 3]; 3] = [[1., 2., 3.], [4., 1., 2.], [2., 6., 3.]];
    for order in [[0, 1, 2], [2, 0, 1], [1, 0, 2]] {
        for shift in [[0., 0., 0.], [9000., 9000., 9000.], [700., -900., 1300.]] {
            let mut rows = Vec::new();
            for (i, &state) in order.iter().enumerate() {
                for x in 0..3 {
                    let u = order.map(|s| shift[s] - mass[s][x].ln());
                    rows.push(sample(i, mass[state][x], &u));
                }
            }
            let fit = mbar(&rows).unwrap();
            let f = order.map(|s| shift[s] - mass[s].iter().sum::<f64>().ln());
            for i in 0..3 {
                close(fit.overlap[i].iter().sum(), 1.);
                assert!(fit.ess[i] > 1. && fit.ess[i] <= 24.);
                for j in 0..3 {
                    close(fit.difference(i, j).unwrap(), f[j] - f[i]);
                }
            }
            assert!(fit.residual <= 1e-11);
        }
    }
}

#[test]
fn bennett_and_two_state_mbar_agree_on_non_equilibrium_counts() {
    let rows = [
        sample(0, 3., &[0., -1.]),
        sample(0, 1., &[0., 2.]),
        sample(1, 2., &[0., 0.5]),
    ];
    let d = bar(&rows).unwrap().difference(0, 1).unwrap();
    let p = |u: f64| 1. / (1. + 2. * (u - d).exp());
    close(3. * p(-1.) + p(2.) + 2. * p(0.5), 2.);
    close(mbar(&rows).unwrap().difference(0, 1).unwrap(), d);
}

#[test]
fn degenerate_states_and_extreme_offsets_have_known_diagnostics() {
    for delta in [0., 2000., -2000.] {
        let rows = [sample(0, 3., &[0., delta]), sample(1, 1., &[0., delta])];
        for fit in [bar(&rows).unwrap(), mbar(&rows).unwrap()] {
            close(fit.difference(0, 1).unwrap(), delta);
            for i in 0..2 {
                close(fit.ess[i], 4.);
                close(fit.overlap[i][0], 0.75);
                close(fit.overlap[i][1], 0.25);
            }
        }
    }
}

#[test]
fn disconnected_windows_do_not_share_a_gauge() {
    let rows = [
        sample(0, 1., &[0., INF, 2., INF]),
        sample(2, 2., &[0., INF, 2., INF]),
        sample(1, 3., &[INF, 3., INF, 0.]),
        sample(3, 1., &[INF, 3., INF, 0.]),
    ];
    let fit = mbar(&rows).unwrap();
    close(fit.difference(0, 2).unwrap(), 2.);
    close(fit.difference(1, 3).unwrap(), -3.);
    assert_eq!(fit.difference(0, 1), None);
    close(fit.overlap[2][3], 0.);
    close(fit.ess[0], 3.);
    for gap in [INF, 2000.] {
        let split = [sample(0, 1., &[0., gap]), sample(1, 1., &[gap, 0.])];
        for result in [bar(&split), mbar(&split)] {
            assert_eq!(result.unwrap().difference(0, 1), None);
        }
    }
}

#[test]
fn weak_overlap_preserves_offsets_and_one_way_support_is_insufficient() {
    let rows = [sample(0, 1., &[0., 110.]), sample(1, 1., &[90., 0.])];
    for fit in [bar(&rows).unwrap(), mbar(&rows).unwrap()] {
        close(fit.difference(0, 1).unwrap(), 10.);
        assert!(fit.overlap[0][1] > 0.);
    }
    let rows = [sample(0, 1., &[0., 0.]), sample(1, 1., &[INF, 0.])];
    for fit in [bar(&rows).unwrap(), mbar(&rows).unwrap()] {
        assert_eq!(fit.difference(0, 1), None);
    }
}

#[test]
fn invalid_inputs_fail_before_iteration() {
    for w in [-1., 0., f64::NAN, INF] {
        let rows = [sample(0, w, &[0., 1.]), sample(1, 2., &[1., 0.])];
        assert!(bar(&rows).is_err() && mbar(&rows).is_err());
    }
    assert!(mbar(&[]).is_err());
    assert!(mbar(&[sample(0, 1., &[0., 1.])]).is_err());
    for u in [&[0.][..], &[0., INF], &[f64::NAN, 0.], &[-INF, 0.]] {
        assert!(mbar(&[sample(0, 1., &[0., 1.]), sample(1, 1., u)]).is_err());
    }
}
