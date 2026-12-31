//! Joint resampling of synchronized scalar Carlo output bins.
use super::{particle_hole, C};
#[path = "mc.rs"]
mod sampling;
use carlo_rs::{evaluable::JackknifeResult, jackknife, CarloError, ResultObservable};
pub use sampling::{G4Sampler, VertexEstimate};

// Carlo checks the absolute floor on the full mean and every deletion.
// Apply the QMC five-standard-error criterion to the full complex mean.
fn require_resolved(values: impl Iterator<Item = C>) -> Result<(), CarloError> {
    let rows: Vec<_> = values.map(|d| [1., 0., d.re, d.im]).collect();
    let ratio = carlo_rs::evaluable::paired_ratio(&rows, f64::EPSILON)?;
    let [re, im] = ratio.denominator;
    if re.hypot(im) <= 5. * ratio.denominator_error {
        return Err(CarloError::InvalidConfig {
            field: "denominator".into(),
            reason: "mean magnitude must exceed five standard errors".into(),
        });
    }
    Ok(())
}

fn invalid_density() -> CarloError {
    CarloError::InvalidConfig {
        field: "MatrixOccupations".into(),
        reason: "need aligned independent chain results and a resolved partition denominator"
            .into(),
    }
}

fn validate_chain_width(result: &carlo_rs::Results, n_bins: usize) -> Result<(), CarloError> {
    let width = result
        .attribute("binsize")
        .and_then(|v| v.as_u64())
        .ok_or_else(invalid_density)?;
    if width == 0 || width.checked_mul(n_bins as u64) != Some(result.metadata().measurement_sweeps)
    {
        return Err(invalid_density());
    }
    Ok(())
}

/// Equal-time connected up/down density of one orbital. Supply independent
/// equal-length MatrixCthyb runs at the same parameters. Treat each whole
/// chain as one bin, retaining correlations with the signed partition sector.
/// Carlo Run records `binsize` for uniform per-sweep measurements. Older
/// results require the actual common width as a `binsize` attribute.
pub fn connected_density(
    chains: &[carlo_rs::Results],
    orbital: usize,
) -> Result<carlo_rs::Estimate, CarloError> {
    if chains.len() < 2 {
        return Err(invalid_density());
    }
    let mut bins = std::array::from_fn::<_, 4, _>(|_| carlo_rs::Accumulator::new(1));
    let mut shape = None;
    for result in chains {
        let values = &result
            .get_array("MatrixOccupations")
            .ok_or_else(invalid_density)?
            .elements;
        let denominator = result
            .get("MatrixDenominator")
            .ok_or_else(invalid_density)?;
        validate_chain_width(result, denominator.n_bins)?;
        let count = values.len() / 3;
        let layout = (
            values.len(),
            denominator.n_bins,
            result.metadata().measurement_sweeps,
        );
        if values.len() != 3 * count
            || orbital >= count
            || denominator.n_bins == 0
            || shape
                .replace(layout)
                .is_some_and(|previous| previous != layout)
        {
            return Err(invalid_density());
        }
        for (bin, estimate) in bins.iter_mut().zip([
            &values[2 * orbital],
            &values[2 * orbital + 1],
            &values[2 * count + orbital],
            denominator,
        ]) {
            if !estimate.mean.is_finite() || estimate.n_bins != denominator.n_bins {
                return Err(invalid_density());
            }
            bin.add(estimate.mean);
        }
    }
    let samples = bins.map(|b| b.bin_matrix());
    require_resolved(samples[3].iter().map(|&d| C::new(d, 0.)))?;
    let (value, error, _) = jackknife(
        |args| {
            let [up, down, double, d] = std::array::from_fn(|i| args[i][[0, 0]]);
            let connected = if d.abs() <= f64::EPSILON {
                f64::NAN
            } else {
                double / d - (up / d) * (down / d)
            };
            args[0]
                .slice_each_axis(|_| (0..1).into())
                .mapv(|_| connected)
        },
        &samples,
        false,
    )?;
    let mean = value[[0, 0]];
    let stderr = error[[0, 0]];
    if !mean.is_finite() || !stderr.is_finite() {
        return Err(invalid_density());
    }
    Ok(carlo_rs::Estimate {
        mean,
        stderr,
        n_bins: chains.len(),
        autocorr_time: 1.,
    })
}

/// Real and imaginary parts measured in the same bins.
pub type ComplexBins<'a> = [&'a ResultObservable<f64>; 2];

fn invalid_vertex(reason: &str) -> CarloError {
    CarloError::InvalidConfig {
        field: "vertex".into(),
        reason: reason.into(),
    }
}

fn validate_vertex_bins(
    first: &ResultObservable<f64>,
    inputs: &[&ResultObservable<f64>],
) -> Result<(), CarloError> {
    let count = first.rebin_means.len();
    if first.internal_bin_length == 0
        || first.rebin_length == 0
        || count < 2
        || inputs.iter().any(|obs| {
            obs.mean.len() != 1
                || obs.rebin_means.shape().last() != Some(&count)
                || obs.rebin_means.len() != count
                || obs.internal_bin_length != first.internal_bin_length
                || obs.rebin_length != first.rebin_length
                || obs.rebin_means.iter().any(|x| !x.is_finite())
        })
    {
        return Err(invalid_vertex(
            "need aligned finite scalar bins of equal length",
        ));
    }
    Ok(())
}

/// Bias-corrected vertex and standard errors in real, imaginary order.
/// Supply sign-weighted G4/beta and G when `sign` is present. Each deletion
/// reweights and amputates the joint means. The caller must preserve bin
/// alignment across observables. Carlo's scalar jackknife returns no covariance.
pub fn vertex_jackknife<'a>(
    beta: f64,
    left: (usize, i32),
    right: (usize, i32),
    transfer: i32,
    g4: ComplexBins<'a>,
    lines: impl Fn(usize, i32) -> Option<ComplexBins<'a>>,
    sign: Option<&'a ResultObservable<f64>>,
) -> Result<[JackknifeResult; 2], CarloError> {
    let mut inputs = g4.to_vec();
    let mut keys = Vec::new();
    for (f, n) in [left, right] {
        for k in [
            n,
            n.checked_add(transfer)
                .ok_or_else(|| invalid_vertex("frequency overflow"))?,
        ] {
            if !keys.contains(&(f, k)) {
                keys.push((f, k));
                inputs.extend(lines(f, k).ok_or_else(|| invalid_vertex("missing Green function"))?);
            }
        }
    }
    inputs.extend(sign);
    let first = g4[0];
    validate_vertex_bins(first, &inputs)?;
    if let Some(s) = sign {
        require_resolved(s.rebin_means.iter().map(|&d| C::new(d, 0.)))?;
    }
    for pair in inputs[2..2 + 2 * keys.len()].as_chunks::<2>().0 {
        require_resolved(
            pair[0]
                .rebin_means
                .iter()
                .zip(&pair[1].rebin_means)
                .map(|(&re, &im)| C::new(re, im)),
        )?;
    }
    let samples: Vec<_> = inputs.iter().map(|o| o.rebin_means.clone()).collect();
    let evaluate = |imaginary: bool| {
        let result = jackknife(
            |args| {
                let mean = |i: usize| args[i].iter().copied().next().unwrap_or(f64::NAN);
                let s = if sign.is_some() {
                    mean(args.len() - 1)
                } else {
                    1.
                };
                let pair = |i: usize| C::new(mean(2 * i), mean(2 * i + 1)) / s;
                let value = if s.abs() <= f64::EPSILON {
                    f64::NAN
                } else {
                    particle_hole(beta, left, right, transfer, pair(0), |f, n| {
                        keys.iter()
                            .position(|&key| key == (f, n))
                            .map(|i| pair(i + 1))
                    })
                    .map_or(f64::NAN, |r| {
                        if imaginary {
                            r.vertex.im
                        } else {
                            r.vertex.re
                        }
                    })
                };
                first.mean.mapv(|_| value)
            },
            &samples,
            false,
        )?;
        if result
            .0
            .iter()
            .chain(result.1.iter())
            .any(|x| !x.is_finite())
        {
            return Err(invalid_vertex(
                "unresolved sign or singular full/deleted vertex",
            ));
        }
        Ok(result)
    };
    Ok([evaluate(false)?, evaluate(true)?])
}
