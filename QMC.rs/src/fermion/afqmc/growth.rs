use super::{PairedEstimate, PhaseProjection};

/// Whole-replica jackknife in per-site energy, density and double occupancy order.
#[derive(Clone, Copy, Debug)]
pub struct GrowthEstimate {
    pub mean: [f64; 3],
    pub stderr: [f64; 3],
    pub min_effective_replicas: f64,
    pub max_share: f64,
}

impl PhaseProjection {
    /// Aligned, unbinned `(projection, log_growth)` windows, one row per
    /// independent chain. Only strictly positive overlaps and phases are supported.
    /// Each window is normalized separately before averaging over projection times.
    pub fn growth_replicas(rows: &[impl AsRef<[(Self, f64)]>]) -> Option<GrowthEstimate> {
        growth_replicas(rows, |pair| pair).ok()
    }

    fn observables(self) -> [f64; 3] {
        [self.energy, self.density, self.double_occupancy]
    }
}

impl PairedEstimate {
    /// One unbinned row per independent run at the same ket times. Weights
    /// are mean overlap times both growth factors. Density is fixed at one.
    /// Reject the entire estimate if any window fails the three-SE test.
    pub fn growth_replicas(
        rows: &[impl AsRef<[(Self, [f64; 2])]>],
    ) -> Result<GrowthEstimate, String> {
        growth_replicas(rows, |(x, [ket, bra])| {
            (
                PhaseProjection {
                    energy: x.energy,
                    density: 1.,
                    double_occupancy: x.double_occupancy,
                    phase_signal: 1.,
                    mean_overlap: x.mean_overlap,
                },
                ket + bra,
            )
        })
    }
}

fn growth_replicas<T: Copy>(
    rows: &[impl AsRef<[T]>],
    project: impl Fn(T) -> (PhaseProjection, f64),
) -> Result<GrowthEstimate, String> {
    let windows = rows.first().map_or(0, |r| r.as_ref().len());
    if rows.len() < 2 || windows == 0 || rows.iter().any(|r| r.as_ref().len() != windows) {
        return Err("expected at least two aligned nonempty replicas".into());
    }
    let n = rows.len() as f64;
    let mut pseudo = vec![[0.; 3]; rows.len()];
    let mut weights = vec![0.; rows.len()];
    let mut min_effective_replicas = n;
    let mut max_share = 0_f64;
    for t in 0..windows {
        let mut peak = f64::NEG_INFINITY;
        let mut signal = 0.;
        let mut signal_sq = 0.;
        for (row, weight) in rows.iter().zip(&mut weights) {
            let (x, log_growth) = project(row.as_ref()[t]);
            if !(x.mean_overlap > 0. && x.phase_signal > 0. && x.phase_signal <= 1. + 1e-12) {
                return Err(format!("invalid overlap or phase at window {}", t + 1));
            }
            *weight = x.mean_overlap.ln() + log_growth;
            if !weight.is_finite() {
                return Err(format!("nonfinite log weight at window {}", t + 1));
            }
            peak = peak.max(*weight);
            signal += x.phase_signal;
            signal_sq += x.phase_signal.powi(2);
        }
        let mut total = 0.;
        let mut square = 0.;
        let mut sums = [0.; 3];
        for (row, weight) in rows.iter().zip(&mut weights) {
            *weight = (*weight - peak).exp();
            total += *weight;
            square += weight.powi(2);
            for (sum, v) in sums
                .iter_mut()
                .zip(project(row.as_ref()[t]).0.observables())
            {
                *sum += *weight * v;
            }
        }
        let resolved = |s: f64, ss: f64| (n - 1.) * s * s >= 9. * (n * ss - s * s);
        if !resolved(total, square) || !resolved(signal, signal_sq) || total <= 1. {
            return Err(format!("unresolved growth denominator at window {}", t + 1));
        }
        min_effective_replicas = min_effective_replicas.min(total * total / square);
        max_share = max_share.max(total.recip());
        let means = sums.map(|v| v / total);
        // The same chain is removed at every time, preserving shared ancestry.
        for ((row, &weight), out) in rows.iter().zip(&weights).zip(&mut pseudo) {
            let factor = (n - 1.) * weight / (total - weight);
            for ((value, mean), x) in out
                .iter_mut()
                .zip(means)
                .zip(project(row.as_ref()[t]).0.observables())
            {
                *value += (mean + factor * (x - mean)) / windows as f64;
            }
        }
    }
    let mean = std::array::from_fn(|i| pseudo.iter().map(|x| x[i]).sum::<f64>() / n);
    let stderr = std::array::from_fn(|i| {
        let ss = pseudo.iter().map(|x| (x[i] - mean[i]).powi(2)).sum::<f64>();
        (ss / (n * (n - 1.))).sqrt()
    });
    mean.iter()
        .chain(&stderr)
        .all(|v| v.is_finite())
        .then_some(GrowthEstimate {
            mean,
            stderr,
            min_effective_replicas,
            max_share,
        })
        .ok_or_else(|| "nonfinite growth jackknife".into())
}
