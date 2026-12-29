use crate::CarloError;

/// Complex ratio of means with joint delete-one-bin uncertainty.
#[derive(Debug, Clone, Copy)]
pub struct PairedRatio {
    /// Full-sample ratio in real, imaginary order.
    pub mean: [f64; 2],
    /// Covariance of the two components of the ratio estimator.
    pub covariance: [[f64; 2]; 2],
    /// Complex mean denominator, in real, imaginary order.
    pub denominator: [f64; 2],
    /// Root sum of component variances of the denominator mean.
    pub denominator_error: f64,
}

/// Each row is one complete, equal-weight bin `[Re N, Im N, Re D, Im D]`.
/// Concatenate aligned bins from independent chains before calling. The floor
/// applies to the magnitude of every denominator mean, including deletions.
/// Compare denominator magnitude with its error separately for significance.
pub fn paired_ratio(bins: &[[f64; 4]], floor: f64) -> Result<PairedRatio, CarloError> {
    let error = |reason: &str| CarloError::InvalidConfig {
        field: "paired_ratio".into(),
        reason: reason.into(),
    };
    if bins.len() < 2
        || !floor.is_finite()
        || floor < 0.
        || !bins.iter().flatten().all(|x| x.is_finite())
    {
        return Err(error(
            "need at least two finite paired bins and a nonnegative finite floor",
        ));
    }
    let n = bins.len() as f64;
    let sum: [f64; 4] = std::array::from_fn(|i| bins.iter().map(|b| b[i]).sum());
    let divide = |[a, b, c, d]: [f64; 4], count: f64| {
        let scale = c.hypot(d);
        if !scale.is_finite() || scale / count <= floor {
            return Err(error("unresolved full or leave-one-out denominator"));
        }
        let (u, v) = (c / scale, d / scale);
        Ok([(a * u + b * v) / scale, (b * u - a * v) / scale])
    };
    let mean = divide(sum, n)?;
    let denominator = [sum[2] / n, sum[3] / n];
    let mut variance = 0.;
    let mut center = [0.; 2];
    let mut covariance = [[0.; 2]; 2];
    for (k, bin) in bins.iter().enumerate() {
        variance += (bin[2] - denominator[0]).powi(2) + (bin[3] - denominator[1]).powi(2);
        let q = divide(std::array::from_fn(|i| sum[i] - bin[i]), n - 1.)?;
        let delta = [q[0] - center[0], q[1] - center[1]];
        let count = (k + 1) as f64;
        for i in 0..2 {
            center[i] += delta[i] / count;
            for j in 0..2 {
                covariance[i][j] += delta[i] * delta[j] * (count - 1.) / count;
            }
        }
    }
    for x in covariance.iter_mut().flatten() {
        *x *= (n - 1.) / n;
    }
    let denominator_error = (variance / (n * (n - 1.))).sqrt();
    if !denominator_error.is_finite()
        || !mean
            .iter()
            .chain(covariance.iter().flatten())
            .all(|v| v.is_finite())
    {
        return Err(error("nonfinite ratio statistics"));
    }
    Ok(PairedRatio {
        mean,
        covariance,
        denominator,
        denominator_error,
    })
}

#[test]
fn correlated_components_and_singular_deletions() {
    // N = (2+i)D even though the phase fluctuates.
    let rows = [[2., 1., 1., 0.], [-1., 2., 0., 1.], [1., 3., 1., 1.]];
    let r = paired_ratio(&rows, 1e-12).unwrap();
    assert!(r.covariance.iter().flatten().all(|v| v.abs() < 1e-28));
    assert!(r.denominator_error > 0.);
    let r = paired_ratio(&[[1., 2., 1., 0.], [3., 6., 1., 0.], [5., 10., 1., 0.]], 0.).unwrap();
    assert_eq!(r.mean, [3., 6.]);
    assert!((r.covariance[0][1] - 8. / 3.).abs() < 1e-14);
    assert!(paired_ratio(&[[1., 0., 1., 0.], [1., 0., -1., 0.]], 0.).is_err());
    assert!(paired_ratio(&[[1., 0., 1., 0.], [1., 0., 1e-15, 0.]], 1e-12).is_err());
}
