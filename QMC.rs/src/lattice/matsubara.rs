use std::f64::consts::TAU;

use carlo_rs::compute::dense::DenseShape;
use carlo_rs::compute::linalg::MatrixOp;
use carlo_rs::compute::resident::{ComplexProduct, ResidentBackend};
use carlo_rs::compute::{Complex64, ComputeContext, ComputeError};

use super::{
    site_time_averaged_magnetizations, LatticeConfiguration, PositiveOperatorModel, WorldlineIndex,
};

/// Raw longitudinal Matsubara correlations, ordered as `[mode][site i][site j]`.
/// With `a_i = integral Sz_i(t) exp(-2 pi i n t / beta) dt / beta`, each entry
/// is `beta * mean(conj(a_i) * a_j)` over equally weighted configurations.
/// Signed mode indices retain their input order. All samples must share one model and beta.
pub fn matsubara_z_with_backend(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    model: &impl PositiveOperatorModel,
    configurations: &[LatticeConfiguration],
    modes: &[i32],
) -> Result<Vec<Complex64>, ComputeError> {
    let sites = model.graph().site_count();
    let samples = configurations.len();
    let BatchLayout {
        beta,
        width,
        input,
        output,
        capacity,
    } = batch_layout(sites, configurations, modes)?;
    let mut session = ctx.resident(backend, capacity)?;
    let src = session.allocate_complex(input)?;
    let dst = session.allocate_complex(output)?;
    {
        let _host = ctx.reserve::<Complex64>(
            input
                .checked_add(width)
                .ok_or(ComputeError::ShapeOverflow)?,
        )?;
        let mut amplitudes = vec![Complex64::default(); input];
        let mut row = vec![Complex64::default(); width];
        for (sample, config) in configurations.iter().enumerate() {
            let index = config.validated_index(model).map_err(|e| {
                ComputeError::Execution(format!("Matsubara configuration {sample}: {e}"))
            })?;
            let dc = modes
                .contains(&0)
                .then(|| site_time_averaged_magnetizations(config, model, &index));
            ctx.for_each_mut(&mut row, |i, value| {
                let site = i % sites;
                let mode = modes[i / sites];
                *value = match (&dc, mode) {
                    (Some(mean), 0) => Complex64::new(mean[site], 0.0),
                    _ => amplitude(config, model, &index, site, mode),
                };
            });
            for (block, values) in amplitudes
                .chunks_exact_mut(sites * samples)
                .zip(row.chunks_exact(sites))
            {
                block[sample * sites..(sample + 1) * sites].copy_from_slice(values);
            }
        }
        session.upload_complex(src, &amplitudes)?;
    }
    session.complex_gemm_batch(
        dst,
        src,
        src,
        ComplexProduct {
            shape: DenseShape {
                rows: sites,
                inner: samples,
                cols: sites,
            },
            left: MatrixOp::Adjoint,
            right: MatrixOp::Normal,
            batch: modes.len(),
        },
    )?;
    let _host = ctx.reserve::<Complex64>(output)?;
    let mut values = session.download_complex(dst)?;
    let scale = beta / samples as f64;
    for z in &mut values {
        *z *= scale;
        if !z.re.is_finite() || !z.im.is_finite() {
            return Err(ComputeError::NonFinite("Matsubara correlation"));
        }
    }
    Ok(values)
}

struct BatchLayout {
    beta: f64,
    width: usize,
    input: usize,
    output: usize,
    capacity: usize,
}

fn batch_layout(
    sites: usize,
    configurations: &[LatticeConfiguration],
    modes: &[i32],
) -> Result<BatchLayout, ComputeError> {
    let samples = configurations.len();
    if sites == 0 || samples == 0 || modes.is_empty() {
        return Err(ComputeError::InvalidInput("empty Matsubara batch"));
    }
    let beta = configurations[0].beta();
    if !beta.is_finite() || beta <= 0.0 || configurations.iter().any(|c| c.beta() != beta) {
        return Err(ComputeError::InvalidInput("inconsistent Matsubara beta"));
    }
    let mul = |a: usize, b| a.checked_mul(b).ok_or(ComputeError::ShapeOverflow);
    let width = mul(modes.len(), sites)?;
    let input = mul(width, samples)?;
    let output = mul(width, sites)?;
    let total = input
        .checked_add(output)
        .ok_or(ComputeError::ShapeOverflow)?;
    Ok(BatchLayout {
        beta,
        width,
        input,
        output,
        capacity: mul(total, 2)?,
    })
}

fn amplitude(
    config: &LatticeConfiguration,
    model: &impl PositiveOperatorModel,
    index: &WorldlineIndex,
    site: usize,
    mode: i32,
) -> Complex64 {
    let cycles = f64::from(mode);
    let mut last = model.site_magnetization(site, config.initial_states()[site]);
    let mut sum = Complex64::default();
    let mut correction = Complex64::default();
    for event in index.events(site) {
        let state = index.state_on_leg(config, model, event.outgoing_leg);
        let next = model.site_magnetization(site, state);
        let jump = next - last;
        last = next;
        if jump == 0.0 {
            continue;
        }
        // Periodicity cancels the constant term; half angles retain small 1 - cos(t).
        let turns = cycles * (event.tau / config.beta());
        let (s, c) = (0.5 * TAU * (turns - turns.round())).sin_cos();
        let term = Complex64::new(-c, s) * (2.0 * jump * s) - correction;
        let updated = sum + term;
        correction = (updated - sum) - term;
        sum = updated;
    }
    sum / (TAU * cycles)
}
