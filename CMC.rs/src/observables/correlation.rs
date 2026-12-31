//! Post-hoc correlation functions.

pub use super::periodic::{
    spin_correlation_with_backend, spin_structure_factor_with_backend,
    spin_structure_factor_with_pool, PeriodicSpinPlan, PeriodicSpinSpectrum,
};

use carlo_rs::compute::dense::DenseShape;
use carlo_rs::compute::device_fft::BatchedFft;
use carlo_rs::compute::fft::{summed_autocorrelation, FftDirection, FftNormalization};
use carlo_rs::compute::resident::ResidentBackend;
use carlo_rs::compute::{Complex64, ComputeContext, ComputeError};

/// Site-averaged spin dot products for every pair of replicas.
///
/// `spins` is row-major `[replicas, n_sites, spin_dim]`. The result is
/// row-major `[replicas, replicas]`; components are summed, not averaged.
pub fn spin_overlap_matrix_with_backend(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    spins: &[f64],
    spin_dim: usize,
    n_sites: usize,
) -> Result<Vec<f64>, ComputeError> {
    if spins.is_empty() || spin_dim == 0 || n_sites == 0 {
        return Err(ComputeError::InvalidInput("empty spin batch or dimension"));
    }
    let inner = n_sites
        .checked_mul(spin_dim)
        .ok_or(ComputeError::ShapeOverflow)?;
    if !spins.len().is_multiple_of(inner) {
        return Err(ComputeError::InvalidInput("spin buffer length mismatch"));
    }
    let replicas = spins.len() / inner;
    let output_len = replicas
        .checked_mul(replicas)
        .ok_or(ComputeError::ShapeOverflow)?;
    let capacity = spins
        .len()
        .checked_add(output_len)
        .ok_or(ComputeError::ShapeOverflow)?;
    if spins.iter().any(|value| !value.is_finite()) {
        return Err(ComputeError::NonFinite("spins"));
    }

    let shape = DenseShape {
        rows: replicas,
        inner,
        cols: replicas,
    };
    let _readback = ctx.reserve::<f64>(output_len)?;
    let mut session = ctx.resident(backend, capacity)?;
    let input = session.allocate(spins.len())?;
    let output = session.allocate(output_len)?;
    session.upload(input, spins)?;
    session.gemm(output, input, input, shape, false, true)?;
    let mut overlaps = session.download(output)?;
    for value in &mut overlaps {
        if !value.is_finite() {
            return Err(ComputeError::NonFinite("spin overlap"));
        }
        *value /= n_sites as f64;
    }
    Ok(overlaps)
}

/// Compute 1D equal-time correlation function G(r) = ⟨s_i · s_{i+r}⟩.
///
/// `spins` is a flat slice with `spin_dim` components per site.
/// For a chain of `n_sites` with PBC, returns G(r) for r = 0..=n_sites/2.
pub fn compute_correlation_1d(spins: &[f64], spin_dim: usize, n_sites: usize) -> Vec<f64> {
    if spin_dim == 0 || n_sites == 0 {
        return Vec::new();
    }
    assert_eq!(
        Some(spins.len()),
        spin_dim.checked_mul(n_sites),
        "spin buffer length does not match spin_dim * n_sites"
    );
    // Avoid planning on short chains. Keep the pairwise IEEE behaviour if
    // non-finite inputs or overflow preclude a finite power spectrum.
    if n_sites >= 64 {
        if let Ok(g) =
            compute_correlation_1d_with_context(&ComputeContext::serial(), spins, spin_dim, n_sites)
        {
            return g;
        }
    }
    let max_r = n_sites / 2;
    let mut g = vec![0.0; max_r + 1];
    let mut counts = vec![0usize; max_r + 1];

    for i in 0..n_sites {
        for j in 0..n_sites {
            let dist = i.abs_diff(j);
            let r = dist.min(n_sites - dist);
            if r > max_r {
                continue;
            }

            let dot: f64 = (0..spin_dim)
                .map(|k| spins[i * spin_dim + k] * spins[j * spin_dim + k])
                .sum();
            g[r] += dot;
            counts[r] += 1;
        }
    }

    for r in 0..=max_r {
        g[r] /= counts[r] as f64;
    }
    g
}

/// Periodic spatial correlation using a caller's FFT budget and workers.
/// Components contribute independent power spectra, not extra sites.
pub fn compute_correlation_1d_with_context(
    context: &ComputeContext,
    spins: &[f64],
    spin_dim: usize,
    n_sites: usize,
) -> Result<Vec<f64>, ComputeError> {
    if spin_dim == 0 || n_sites == 0 {
        return Ok(Vec::new());
    }
    let expected = spin_dim
        .checked_mul(n_sites)
        .ok_or(ComputeError::ShapeOverflow)?;
    if expected != spins.len() {
        return Err(ComputeError::InvalidInput("spin buffer length mismatch"));
    }
    // For a non-radix circumference, zero padding and folding complementary
    // lags use one radix-2 transform pair without a Bluestein workspace.
    let periodic = n_sites.is_power_of_two();
    let fft_len = if periodic {
        n_sites
    } else {
        (2 * n_sites - 1)
            .checked_next_power_of_two()
            .ok_or(ComputeError::ShapeOverflow)?
    };
    let mut g = summed_autocorrelation(context, spin_dim, n_sites, fft_len, |k, i| {
        spins[i * spin_dim + k]
    })?;
    let n = n_sites as f64;
    g[0] /= n;
    for r in 1..=n_sites / 2 {
        let opposite = n_sites - r;
        g[r] = if !periodic {
            // At the antipode both halves have the same sum, each over N/2 origins.
            g[r] / n + g[opposite] / n
        } else if opposite == r {
            g[r] / n
        } else {
            (0.5 * g[r] + 0.5 * g[opposite]) / n
        };
    }
    g.truncate(n_sites / 2 + 1);
    Ok(g)
}

/// Periodic correlations for independent chains, using one batched FFT pair.
///
/// `spins` is row-major `[chains, n_sites, spin_dim]`. Prepare `plan` with
/// shape `[n_sites]` and batch `chains * spin_dim`, all positive. The result
/// is row-major `[chains, n_sites / 2 + 1]`, with the same spatial average
/// as [`compute_correlation_1d`] for each chain (no average over components).
pub fn compute_correlation_1d_batch_with_plan(
    plan: &mut BatchedFft,
    spins: &[f64],
    spin_dim: usize,
    n_sites: usize,
) -> Result<Vec<f64>, ComputeError> {
    if spin_dim == 0 || n_sites == 0 || plan.batch() == 0 {
        return Err(ComputeError::InvalidInput("empty spin batch or dimension"));
    }
    let chain_len = spin_dim
        .checked_mul(n_sites)
        .ok_or(ComputeError::ShapeOverflow)?;
    if plan.shape() != [n_sites] || !plan.batch().is_multiple_of(spin_dim) {
        return Err(ComputeError::InvalidInput(
            "spin batch does not match FFT plan",
        ));
    }
    let chains = plan.batch() / spin_dim;
    let expected = chains
        .checked_mul(chain_len)
        .ok_or(ComputeError::ShapeOverflow)?;
    if spins.len() != expected {
        return Err(ComputeError::InvalidInput("spin buffer length mismatch"));
    }

    // Only the site axis is periodic. Pack each component into its own row.
    let mut rows = Vec::with_capacity(expected);
    for chain in spins.chunks_exact(chain_len) {
        for k in 0..spin_dim {
            rows.extend(
                chain
                    .chunks_exact(spin_dim)
                    .map(|site| Complex64::new(site[k], 0.0)),
            );
        }
    }
    let mut power = plan.transform(&rows, FftDirection::Forward, FftNormalization::None)?;
    drop(rows);
    for z in &mut power {
        let p = z.norm_sqr();
        if !p.is_finite() {
            return Err(ComputeError::NonFinite("spin power spectrum"));
        }
        *z = Complex64::new(p, 0.0);
    }
    // The exact circumference gives circular sums even for non-radix lengths.
    let sums = plan.transform(&power, FftDirection::Inverse, FftNormalization::Inverse)?;
    drop(power);
    fold_chain_correlations(&sums, chains, chain_len, n_sites)
}

fn fold_chain_correlations(
    sums: &[Complex64],
    chains: usize,
    chain_len: usize,
    n_sites: usize,
) -> Result<Vec<f64>, ComputeError> {
    let lags = n_sites / 2 + 1;
    let mut result = vec![0.0_f64; chains * lags];
    for (chain, g) in sums
        .chunks_exact(chain_len)
        .zip(result.chunks_exact_mut(lags))
    {
        for row in chain.chunks_exact(n_sites) {
            for (r, value) in g.iter_mut().enumerate() {
                let opposite = n_sites - r;
                *value += if r == 0 || r == opposite {
                    row[r].re
                } else {
                    0.5 * row[r].re + 0.5 * row[opposite].re
                };
            }
        }
        for value in g {
            if !value.is_finite() {
                return Err(ComputeError::NonFinite("spin correlation"));
            }
            *value /= n_sites as f64;
        }
    }
    Ok(result)
}
