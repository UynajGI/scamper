use cmc_rs::observables::scaling::*;
use cmc_rs::{build_square, Algorithm, HeatBathCore, IsingModel, System};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= 1e-12, "{actual} vs {expected}");
}

#[test]
fn square_heat_bath_table_replays_from_total_magnetizations() {
    // Ordered start, periodic J=1, h=0. One sample per sweep, no retries.
    let model = IsingModel::new(1.0);
    let mut table = Vec::new();
    for l in [3, 4] {
        for (i, beta) in [0.3, 0.44, 0.55].into_iter().enumerate() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(122950 + (3 * l + i) as u64);
            let mut system = System::new(build_square(l, l, true), 1, 1.0, beta);
            system.recompute_energy(&model);
            let mut core = HeatBathCore::new();
            let mut samples = Vec::new();
            for sweep in 0..576 {
                core.sweep(&mut system, &model, &mut rng);
                if sweep >= 64 {
                    samples.push(system.spins.iter().sum::<f64>() as i64);
                }
            }
            let row = ising_row(l, beta, &samples).unwrap();
            let n = (l * l) as f64;
            let moment = |k: u32| {
                samples.iter().map(|m| m.pow(k)).sum::<i64>() as f64 / (512.0 * n.powi(k as i32))
            };
            assert_eq!((row.l, row.beta, row.count), (l, beta, 512));
            close(row.mean, moment(1));
            close(
                row.abs_mean,
                samples.iter().map(|m| m.abs()).sum::<i64>() as f64 / (512.0 * n),
            );
            close(row.m2, moment(2));
            close(row.m4, moment(4));
            close(row.binder, 1.0 - moment(4) / (3.0 * moment(2).powi(2)));
            table.push(row.binder_point());
        }
    }
    let (a, b) = table.split_at(3);
    let roots = crossings(a, b).unwrap();
    for root in &roots {
        if let Some(beta) = root.beta {
            let interpolate = |curve: &[Point]| {
                let pair = curve
                    .windows(2)
                    .find(|p| p[0].beta <= beta && beta <= p[1].beta)
                    .unwrap();
                let t = (beta - pair[0].beta) / (pair[1].beta - pair[0].beta);
                (1.0 - t) * pair[0].value + t * pair[1].value
            };
            close(interpolate(a), interpolate(b));
        }
    }
    eprintln!("scaling table={table:?} crossings={roots:?}");
}

fn curve(l: usize, values: &[f64]) -> Vec<Point> {
    values
        .iter()
        .enumerate()
        .map(|(i, &value)| Point {
            l,
            beta: i as f64,
            value,
        })
        .collect()
}

#[test]
fn brackets_preserve_all_roots_and_coincident_intervals() {
    let compare = |ys: &[f64]| crossings(&curve(3, ys), &curve(4, &vec![0.0; ys.len()])).unwrap();
    assert!(compare(&[1.0, 2.0]).is_empty());
    let single = compare(&[-1.0, 3.0]);
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].bracket, [0.0, 1.0]);
    assert_eq!(single[0].beta, Some(0.25));
    let many = compare(&[1.0, -1.0, 0.0, -1.0, 1.0]);
    assert_eq!(
        many.iter().map(|r| r.beta).collect::<Vec<_>>(),
        [Some(0.5), Some(2.0), Some(3.5)]
    );
    assert_eq!(many[1].bracket, [2.0, 2.0]);
    let flat = compare(&[0.0, 0.0, 0.0, 1.0]);
    assert_eq!(flat.len(), 1);
    assert_eq!(flat[0].bracket, [0.0, 2.0]);
    assert_eq!(flat[0].beta, None);
    assert!(crossings(&curve(3, &[1.0, 2.0]), &curve(4, &[1.0])).is_err());
    assert!(ising_row(2, 0.4, &[1]).is_err());
    assert!(ising_row(2, 0.4, &[0]).is_err());
}

fn spec() -> FitSpec {
    FitSpec {
        beta_window: [0.0, 2.0],
        beta_c: 1.0,
        nu: 1.0,
        power: 0.0,
        model: Model::Constant,
        correction: Correction::None,
    }
}

#[test]
fn correlated_mean_and_principal_submatrix_follow_window() {
    let data = curve(4, &[1.0, 2.0, 5.0]);
    let cov = vec![
        vec![1.0, 0.5, 0.0],
        vec![0.5, 1.0, 0.0],
        vec![0.0, 0.0, 1.0],
    ];
    // Inverse covariance row sums are (2/3, 2/3, 1).
    let full = fit(&data, &cov, spec()).unwrap();
    close(full.coefficients[0], 3.0);
    close(full.covariance[0][0], 3.0 / 7.0);
    close(full.chi2, 8.0);
    assert_eq!(full.dof, 2);
    let narrow = FitSpec {
        beta_window: [1.0, 2.0],
        ..spec()
    };
    let changed = fit(&data, &cov, narrow).unwrap();
    assert_eq!(changed.indices, [1, 2]);
    assert_eq!(changed.spec, narrow);
    close(changed.coefficients[0], 3.5);
    close(changed.chi2, 4.5);
    let singular = vec![vec![1.0; 3]; 3];
    assert_eq!(
        fit(&data, &singular, spec()).unwrap_err(),
        ScalingError::InvalidCovariance
    );
    let degenerate = FitSpec {
        correction: Correction::Additive { omega: 1.0 },
        ..spec()
    };
    assert_eq!(
        fit(&data, &cov, degenerate).unwrap_err(),
        ScalingError::RankDeficient
    );
}

#[test]
fn raw_covariance_weights_different_sizes_before_collapse() {
    let data = [curve(2, &[1.0])[0], curve(4, &[3.0])[0]];
    let cov = [vec![1.0, 0.0], vec![0.0, 1.0]];
    let options = FitSpec {
        power: 1.0,
        ..spec()
    };
    // Minimize (1-a/2)^2 + (3-a/4)^2.
    let result = fit(&data, &cov, options).unwrap();
    close(result.coefficients[0], 4.0);
    close(result.covariance[0][0], 3.2);
    close(result.chi2, 5.0);
    assert_eq!(result.collapsed, [[-2.0, 2.0], [-4.0, 12.0]]);
    assert!(fit(&data, &[vec![1.0, 0.5], vec![0.0, 1.0]], options).is_err());
    assert!(fit(
        &data,
        &cov,
        FitSpec {
            beta_window: [1.0, 0.0],
            ..options
        }
    )
    .is_err());
}

#[test]
fn scaled_line_and_size_correction_recover_common_curve() {
    // Raw y = (2 + 3x + 4/L)/L, x = (beta - 1)L.
    let data = [
        Point {
            l: 2,
            beta: 1.0,
            value: 2.0,
        },
        Point {
            l: 2,
            beta: 1.5,
            value: 3.5,
        },
        Point {
            l: 4,
            beta: 1.0,
            value: 0.75,
        },
        Point {
            l: 4,
            beta: 1.25,
            value: 1.5,
        },
    ];
    let mut cov = vec![vec![0.0; 4]; 4];
    for (i, row) in cov.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let options = FitSpec {
        model: Model::Linear,
        power: 1.0,
        correction: Correction::Additive { omega: 1.0 },
        ..spec()
    };
    let result = fit(&data, &cov, options).unwrap();
    for (&actual, expected) in result.coefficients.iter().zip([2.0, 3.0, 4.0]) {
        close(actual, expected);
    }
    close(result.chi2, 0.0);
    for (i, &[x, y]) in result.collapsed.iter().enumerate() {
        close(x, (i % 2) as f64);
        close(y, 2.0 + 3.0 * x);
    }
}
