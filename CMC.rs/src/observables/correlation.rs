//! Post-hoc correlation functions.

use carlo_rs::compute::{fft::summed_autocorrelation, ComputeContext, ComputeError};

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
    // Avoid a quadratic non-radix DFT: split a circular lag into its two
    // complementary linear sums when the circumference is not a power of two.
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
