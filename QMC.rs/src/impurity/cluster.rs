//! Single-band DCA on caller-supplied momentum patches. No lattice symmetry
//! reduction is assumed. A cluster solver sees all frequencies simultaneously.
use super::ImpurityError;
use nalgebra::Complex;

type C = Complex<f64>;

/// Weighted quadrature inside each patch. `z` includes chemical potential.
#[derive(Debug)]
pub struct Dca<'a> {
    /// (dispersion, weight) pairs grouped by momentum. Signed quadrature
    /// weights are normalized independently on each patch.
    pub patches: &'a [Vec<(f64, f64)>],
    /// Positive Matsubara arguments mu + i omega_n.
    pub z: &'a [C],
    /// Fraction of the new self-energy retained per step, in (0,1].
    pub mixing: f64,
    /// Absolute infinity norm of the unmixed self-energy update.
    pub tolerance: f64,
    /// Maximum number of cluster solver calls.
    pub max_steps: usize,
}

/// Last evaluated iterate in frequency-major, momentum-minor order.
#[derive(Debug)]
pub struct ClusterResult {
    /// Self-energy used for coarse graining.
    pub sigma: Vec<C>,
    /// Mixed update for continuing an exhausted budget on the identical grid
    /// and model. Pass as `initial` to avoid repeating the last solver call.
    pub next_sigma: Vec<C>,
    /// Patch averages of (z - dispersion - sigma)^(-1).
    pub coarse: Vec<C>,
    /// Bath Green functions supplied to the solver.
    pub weiss: Vec<C>,
    /// Unmixed maximum residual at every solver call.
    pub residuals: Vec<f64>,
    /// False when the iteration budget ran out before convergence.
    pub converged: bool,
}

fn inverse(x: C) -> Result<C, ImpurityError> {
    if !x.is_finite() || x.norm() <= f64::EPSILON || !x.norm_sqr().is_finite() {
        return Err(ImpurityError::InvalidConfiguration(
            "singular cluster Dyson denominator".into(),
        ));
    }
    Ok(x.inv())
}

/// Annealed spinless Falicov-Kimball dimer with U(n_i-1/2)(w_i-1/2).
#[derive(Debug)]
pub struct FalicovKimballResult {
    /// DCA iteration history and restart state.
    pub cluster: ClusterResult,
    /// Thermal weights of the last Weiss field, indexed by static bit mask.
    pub probabilities: [f64; 4],
}

impl Dca<'_> {
    /// Enumerate both static sites in the K=0,pi Weiss field. Use consecutive
    /// positive frequencies starting at pi/beta. The symmetric Matsubara
    /// determinant cutoff affects relative weights, so refine the grid.
    pub fn falicov_kimball(
        &self,
        initial: &[C],
        beta: f64,
        u: f64,
    ) -> Result<FalicovKimballResult, ImpurityError> {
        if self.patches.len() != 2
            || !beta.is_finite()
            || beta <= 0.
            || !u.is_finite()
            || self.z.iter().enumerate().any(|(n, z)| {
                let omega = (2 * n + 1) as f64 * std::f64::consts::PI / beta;
                !omega.is_finite() || z.re != self.z[0].re || (z.im - omega).abs() > 1e-12 * omega
            })
        {
            return Err(ImpurityError::parameter("Falicov-Kimball","expected two patches, finite U, positive beta and consecutive Matsubara frequencies"));
        }
        let mut probabilities = [0.; 4];
        let cluster = self.solve(initial, |weiss| {
            let mut sectors = Vec::with_capacity(4);
            let mut logs = [0.; 4];
            for (mask, log) in logs.iter_mut().enumerate() {
                let x = u * ((mask & 1) as f64 - 0.5);
                let y = u * ((mask >> 1) as f64 - 0.5);
                let mut sector = Vec::with_capacity(weiss.len());
                for &[a, b] in weiss.as_chunks::<2>().0 {
                    // I-G0 V determinant. Symmetric product supplies cosh;
                    // exp(-beta Tr V/2) cancels the centered interaction constant.
                    let v = (x + y) * 0.5;
                    let det = C::new(1., 0.) - (a + b) * v + a * b * x * y;
                    let inv = inverse(det)?;
                    *log += 2. * det.norm().ln();
                    // Translation partners cancel off-diagonal momentum terms.
                    sector.extend([a * (1. - b * v) * inv, b * (1. - a * v) * inv]);
                }
                sectors.push(sector);
            }
            let shift = logs.into_iter().fold(f64::NEG_INFINITY, f64::max);
            let weights = logs.map(|v| (v - shift).exp());
            let total = weights.iter().sum::<f64>();
            probabilities = weights.map(|w| w / total);
            let mut g = vec![C::default(); weiss.len()];
            for (sector, weight) in sectors.into_iter().zip(probabilities) {
                for (value, s) in g.iter_mut().zip(sector) {
                    *value += s * weight;
                }
            }
            Ok(g)
        })?;
        Ok(FalicovKimballResult {
            cluster,
            probabilities,
        })
    }

    fn validate_grid(&self, initial: &[C]) -> Result<usize, ImpurityError> {
        let nk = self.patches.len();
        if nk == 0
            || self.z.is_empty()
            || self.z.len().checked_mul(nk) != Some(initial.len())
            || self
                .patches
                .iter()
                .any(|p| p.is_empty() || p.iter().any(|(e, w)| !e.is_finite() || !w.is_finite()))
            || self.z.iter().any(|v| !v.is_finite() || v.im <= 0.0)
            || !(self.mixing > 0.0 && self.mixing <= 1.0)
            || !self.tolerance.is_finite()
            || self.tolerance < 0.0
            || self.max_steps == 0
        {
            return Err(ImpurityError::parameter(
                "Dca",
                "invalid patches, frequency grid, self-energy shape or iteration controls",
            ));
        }
        Ok(nk)
    }

    /// Iterate G0^-1 = Gbar^-1 + Sigma and Sigma_new = G0^-1 - Gc^-1.
    /// The callback maps the Weiss field to the interacting cluster Green
    /// function in the same layout. Solver failures propagate to the caller.
    pub fn solve(
        &self,
        initial: &[C],
        mut solver: impl FnMut(&[C]) -> Result<Vec<C>, ImpurityError>,
    ) -> Result<ClusterResult, ImpurityError> {
        let nk = self.validate_grid(initial)?;
        let mut sigma = initial.to_vec();
        let mut residuals = Vec::new();
        loop {
            let mut coarse = Vec::with_capacity(sigma.len());
            let mut weiss = Vec::with_capacity(sigma.len());
            for (i, &s) in sigma.iter().enumerate() {
                let patch = &self.patches[i % nk];
                let mut g = C::default();
                let (mut total, mut magnitude) = (0.0, 0.0);
                for &(e, w) in patch {
                    g += inverse(self.z[i / nk] - s - e)? * w;
                    total += w;
                    magnitude += w.abs();
                }
                if !total.is_finite() || total.abs() <= f64::EPSILON * magnitude {
                    return Err(ImpurityError::parameter(
                        "weights",
                        "singular patch normalization",
                    ));
                }
                g /= total;
                coarse.push(g);
                weiss.push(inverse(inverse(g)? + s)?);
            }
            let cluster = solver(&weiss)?;
            if cluster.len() != sigma.len() {
                return Err(ImpurityError::InvalidConfiguration(
                    "cluster solver returned the wrong grid".into(),
                ));
            }
            let mut residual: f64 = 0.0;
            let mut next = Vec::with_capacity(sigma.len());
            for ((&g0, g), &s) in weiss.iter().zip(cluster).zip(&sigma) {
                let delta = inverse(g0)? - inverse(g)? - s;
                if !delta.norm().is_finite() {
                    return Err(ImpurityError::InvalidConfiguration(
                        "nonfinite DCA residual".into(),
                    ));
                }
                residual = residual.max(delta.norm());
                next.push(s + delta * self.mixing);
            }
            residuals.push(residual);
            let converged = residual <= self.tolerance;
            if converged || residuals.len() == self.max_steps {
                return Ok(ClusterResult {
                    sigma,
                    next_sigma: next,
                    coarse,
                    weiss,
                    residuals,
                    converged,
                });
            }
            sigma = next;
        }
    }
}
