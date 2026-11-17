//! Restricted-Boltzmann neural quantum state with analytic backpropagation.
//!
//! The ansatz is the standard Carleo–Troyer RBM for `N` lattice spins,
//!
//! ```text
//! ψ(s) = exp(Σ_i a_i s_i) ∏_{j=1}^{M} 2 cosh θ_j,     θ_j = b_j + Σ_i W_{ji} s_i,
//! ```
//!
//! with `s_i ∈ {−1, +1}` and real parameters `a_i`, `b_j`, `W_{ji}`. The
//! module targets the antiferromagnetic Heisenberg model on a lattice,
//!
//! ```text
//! H = J Σ_{⟨ij⟩} S_i·S_j,        S_i = σ_i / 2,
//! ```
//!
//! in the Marshall-transformed basis. The transformation is the unitary
//! `U = Π_{i∈B} σ^z_i` on one sublattice `B`; it leaves the spectrum unchanged
//! but makes the ground-state amplitudes positive, so the RBM can represent
//! it without a sign network. On a configuration the local energy is
//!
//! ```text
//! E_L(s) = Σ_{⟨ij⟩} (J/4) s_i s_j − Σ_{⟨ij⟩: s_i ≠ s_j} (J/2) ψ(s^{ij})/ψ(s),
//! ```
//!
//! where `s^{ij}` flips both spins of an antiparallel bond; parallel bonds have
//! no exchange contribution.
//!
//! # Backpropagation
//!
//! [`RbmNqs::log_amplitude_and_gradient`] is a hand-written reverse pass
//! through the two layers, not a finite difference. Forward:
//!
//! ```text
//! θ_j = b_j + Σ_i W_{ji} s_i
//! c_j = ln(2 cosh θ_j)
//! ln ψ = Σ_i a_i s_i + Σ_j c_j
//! ```
//!
//! Backward (adjoint) with `δ_j = ∂ln ψ/∂θ_j = tanh θ_j`:
//!
//! ```text
//! ∂ln ψ/∂a_i = s_i
//! ∂ln ψ/∂b_j = δ_j
//! ∂ln ψ/∂W_{ji} = s_i δ_j
//! ```
//!
//! Because the graph is a sum of one visible bias and one hidden layer of
//! `tanh` units, the reverse pass is exactly these three lines; the
//! module-level test in the release anchors compares them to central finite
//! differences of `ln ψ` and of the exact energy (relative error < 1e-6).
//! The energy gradient follows from the same `O_k = ∂_k ln ψ`:
//!
//! ```text
//! ∂E/∂p_k = 2 ⟨(O_k − ⟨O_k⟩)(E_L − E)⟩_{|ψ|²}.
//! ```
//!
//! [`RbmNqs::exact_statistics`] evaluates `E`, `∇E` and the Fisher metric
//! `G_kl = ⟨(O_k−⟨O_k⟩)(O_l−⟨O_l⟩)⟩` by enumerating one `S^z` sector, so the
//! 8–12 site anchors need no Monte Carlo noise. [`RbmNqs::train_sr`] is the
//! matching full-batch stochastic-reconfiguration loop.

use nalgebra::{DMatrix, DVector};
use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;

use carlo_rs::RngStreamKey;

use crate::variational::error::VariationalError;
use crate::variational::kernel::power::SpinSector;

use super::valence_bond::SpinConfig;

/// Exact energy, gradient and Fisher metric of an [`RbmNqs`] on a sector.
#[derive(Clone, Debug)]
pub struct NqsExactStatistics {
    /// Variational energy `⟨ψ|H|ψ⟩/⟨ψ|ψ⟩`.
    pub energy: f64,
    /// Energy variance `⟨E_L²⟩ − E²`.
    pub variance: f64,
    /// Energy gradient `∂E/∂p` (twice the covariant force).
    pub gradient: Vec<f64>,
    /// Fisher metric `G_kl` in parameter order `[a, b, W]`.
    pub metric: DMatrix<f64>,
}

/// Real-parameter RBM wavefunction.
#[derive(Clone, Debug)]
pub struct RbmNqs {
    n_sites: usize,
    n_hidden: usize,
    a: Vec<f64>,
    b: Vec<f64>,
    w: Vec<f64>,
}

impl RbmNqs {
    /// Small deterministic initialisation (`a = b = 0`, `W` uniform in
    /// `[−0.05, 0.05]`) from `seed`.
    pub fn random(n_sites: usize, n_hidden: usize, seed: u64) -> Result<Self, VariationalError> {
        if n_sites < 2 {
            return Err(VariationalError::invalid(
                "n_sites",
                format!("need at least 2 sites, got {n_sites}"),
            ));
        }
        if n_hidden == 0 {
            return Err(VariationalError::invalid(
                "n_hidden",
                "need at least one hidden unit",
            ));
        }
        let mut rng: Xoshiro256PlusPlus = RngStreamKey::new(seed).seeded();
        let mut w = Vec::with_capacity(n_hidden * n_sites);
        for _ in 0..n_hidden * n_sites {
            w.push(rng.random_range(-0.05..0.05));
        }
        Ok(Self {
            n_sites,
            n_hidden,
            a: vec![0.0; n_sites],
            b: vec![0.0; n_hidden],
            w,
        })
    }

    /// Build from the flat parameter vector `[a (N), b (M), W (M·N)]`.
    pub fn from_params(
        n_sites: usize,
        n_hidden: usize,
        params: &[f64],
    ) -> Result<Self, VariationalError> {
        let expected = n_sites + n_hidden + n_hidden * n_sites;
        if params.len() != expected {
            return Err(VariationalError::invalid(
                "params",
                format!("expected {expected} parameters, got {}", params.len()),
            ));
        }
        if n_sites < 2 || n_hidden == 0 {
            return Err(VariationalError::invalid(
                "shape",
                "need n_sites >= 2 and n_hidden >= 1",
            ));
        }
        Ok(Self {
            n_sites,
            n_hidden,
            a: params[..n_sites].to_vec(),
            b: params[n_sites..n_sites + n_hidden].to_vec(),
            w: params[n_sites + n_hidden..].to_vec(),
        })
    }

    /// Number of visible spins.
    pub fn n_sites(&self) -> usize {
        self.n_sites
    }

    /// Number of hidden units.
    pub fn n_hidden(&self) -> usize {
        self.n_hidden
    }

    /// Total parameter count `N + M + M·N`.
    pub fn n_params(&self) -> usize {
        self.n_sites + self.n_hidden + self.n_hidden * self.n_sites
    }

    /// Flat parameters in order `[a, b, W]`.
    pub fn parameters(&self) -> Vec<f64> {
        let mut params = Vec::with_capacity(self.n_params());
        params.extend_from_slice(&self.a);
        params.extend_from_slice(&self.b);
        params.extend_from_slice(&self.w);
        params
    }

    /// Replace all parameters from `[a, b, W]`.
    pub fn set_parameters(&mut self, params: &[f64]) -> Result<(), VariationalError> {
        let replaced = Self::from_params(self.n_sites, self.n_hidden, params)?;
        *self = replaced;
        Ok(())
    }

    /// Add a parameter update `[Δa, Δb, ΔW]`.
    pub fn update_params(&mut self, delta: &[f64]) -> Result<(), VariationalError> {
        if delta.len() != self.n_params() {
            return Err(VariationalError::invalid(
                "delta",
                format!(
                    "expected {} parameter updates, got {}",
                    self.n_params(),
                    delta.len()
                ),
            ));
        }
        for (value, update) in self.a.iter_mut().zip(&delta[..self.n_sites]) {
            *value += update;
        }
        let offset = self.n_sites;
        for (value, update) in self
            .b
            .iter_mut()
            .zip(&delta[offset..offset + self.n_hidden])
        {
            *value += update;
        }
        let offset = offset + self.n_hidden;
        for (value, update) in self.w.iter_mut().zip(&delta[offset..]) {
            *value += update;
        }
        Ok(())
    }

    /// `θ_j` of hidden unit `j` for the visible spins `s`.
    fn hidden_angle(&self, hidden: usize, spins: &[f64]) -> f64 {
        let mut angle = self.b[hidden];
        let row = &self.w[hidden * self.n_sites..(hidden + 1) * self.n_sites];
        for (weight, spin) in row.iter().zip(spins.iter()) {
            angle += weight * spin;
        }
        angle
    }

    /// `ln ψ(s)` (the sign is positive for this ansatz).
    pub fn log_amplitude(&self, spins: &[f64]) -> Result<f64, VariationalError> {
        self.check_spins(spins)?;
        let mut total: f64 = self.a.iter().zip(spins.iter()).map(|(a, s)| a * s).sum();
        for hidden in 0..self.n_hidden {
            total += log_two_cosh(self.hidden_angle(hidden, spins));
        }
        Ok(total)
    }

    /// `ψ(s)`.
    pub fn amplitude(&self, spins: &[f64]) -> Result<f64, VariationalError> {
        Ok(self.log_amplitude(spins)?.exp())
    }

    /// `ψ(s)` of a [`SpinConfig`].
    pub fn amplitude_of(&self, config: &SpinConfig) -> Result<f64, VariationalError> {
        self.amplitude(config.spins())
    }

    /// `ln ψ` and its reverse-mode gradient in parameter order `[a, b, W]`.
    pub fn log_amplitude_and_gradient(
        &self,
        spins: &[f64],
    ) -> Result<(f64, Vec<f64>), VariationalError> {
        self.check_spins(spins)?;
        let mut gradient = vec![0.0; self.n_params()];
        let mut log_amplitude: f64 = 0.0;
        for (site, spin) in spins.iter().enumerate() {
            log_amplitude += self.a[site] * spin;
            gradient[site] = *spin;
        }
        let hidden_offset = self.n_sites;
        let weight_offset = self.n_sites + self.n_hidden;
        for hidden in 0..self.n_hidden {
            let angle = self.hidden_angle(hidden, spins);
            log_amplitude += log_two_cosh(angle);
            let delta = angle.tanh();
            gradient[hidden_offset + hidden] = delta;
            for (site, spin) in spins.iter().enumerate() {
                gradient[weight_offset + hidden * self.n_sites + site] = spin * delta;
            }
        }
        Ok((log_amplitude, gradient))
    }

    /// Local energy of `spins` in the Marshall-transformed Heisenberg model.
    ///
    /// `bonds` is a list of `(i, j)` site pairs and every bond carries the
    /// same coupling `coupling`. The diagonal `(J/4) s_i s_j` is summed over
    /// all bonds; an antiparallel bond also contributes the exchange term
    /// `−(J/2) ψ(s^{ij})/ψ(s)` that moves both spins to the other
    /// configuration. Parallel bonds have zero exchange matrix element.
    pub fn local_energy(
        &self,
        spins: &[f64],
        bonds: &[(usize, usize)],
        coupling: f64,
    ) -> Result<f64, VariationalError> {
        self.check_spins(spins)?;
        let mut energy = 0.0;
        let mut flipped = spins.to_vec();
        let log_psi = self.log_amplitude(spins)?;
        for &(left, right) in bonds {
            if left >= self.n_sites || right >= self.n_sites {
                return Err(VariationalError::invalid(
                    "bonds",
                    format!("bond ({left}, {right}) is outside the lattice"),
                ));
            }
            energy += 0.25 * coupling * spins[left] * spins[right];
            if spins[left] != spins[right] {
                flipped[left] = -spins[left];
                flipped[right] = -spins[right];
                let log_ratio = self.log_amplitude(&flipped)? - log_psi;
                energy -= 0.5 * coupling * log_ratio.exp();
                flipped[left] = spins[left];
                flipped[right] = spins[right];
            }
        }
        Ok(energy)
    }

    /// Exact `E`, `∇E` and Fisher metric on one `S^z` sector.
    ///
    /// The sector is enumerated (its dimension is `C(N, N/2)`), which makes
    /// these statistics deterministic and noise-free; the gradient formula
    /// is `∂E/∂p_k = 2⟨(O_k−⟨O_k⟩)(E_L−E)⟩` with `O = ∂ln ψ`.
    pub fn exact_statistics(
        &self,
        sector: &SpinSector,
        bonds: &[(usize, usize)],
        coupling: f64,
    ) -> Result<NqsExactStatistics, VariationalError> {
        if sector.n_sites() != self.n_sites {
            return Err(VariationalError::invalid(
                "sector",
                format!(
                    "sector has {} sites, ansatz has {}",
                    sector.n_sites(),
                    self.n_sites
                ),
            ));
        }
        let dim = sector.dim();
        let mut configs = Vec::with_capacity(dim);
        let mut log_psis = Vec::with_capacity(dim);
        let mut gradients = Vec::with_capacity(dim);
        let mut max_log = f64::NEG_INFINITY;
        for row in 0..dim {
            let bits = sector
                .bits(row)
                .ok_or_else(|| VariationalError::invalid("row", format!("{row} outside sector")))?;
            let spins: Vec<f64> = (0..self.n_sites)
                .map(|site| if (bits >> site) & 1 == 1 { 1.0 } else { -1.0 })
                .collect();
            let (log_psi, gradient) = self.log_amplitude_and_gradient(&spins)?;
            max_log = max_log.max(log_psi);
            configs.push(spins);
            log_psis.push(log_psi);
            gradients.push(gradient);
        }
        let mut weights = Vec::with_capacity(dim);
        let mut normalisation = 0.0;
        for log_psi in &log_psis {
            let weight = (2.0 * (log_psi - max_log)).exp();
            normalisation += weight;
            weights.push(weight);
        }
        let n_params = self.n_params();
        let mut energy = 0.0;
        let mut energy_squared = 0.0;
        let mut mean_gradient = vec![0.0; n_params];
        let mut mean_gradient_energy = vec![0.0; n_params];
        for row in 0..dim {
            let probability = weights[row] / normalisation;
            let local = self.local_energy(&configs[row], bonds, coupling)?;
            energy += probability * local;
            energy_squared += probability * local * local;
            for k in 0..n_params {
                let value = gradients[row][k];
                mean_gradient[k] += probability * value;
                mean_gradient_energy[k] += probability * value * local;
            }
        }
        let mut gradient = vec![0.0; n_params];
        for k in 0..n_params {
            gradient[k] = 2.0 * (mean_gradient_energy[k] - mean_gradient[k] * energy);
        }
        let mut metric = DMatrix::zeros(n_params, n_params);
        for row in 0..dim {
            let probability = weights[row] / normalisation;
            let centered: Vec<f64> = (0..n_params)
                .map(|k| gradients[row][k] - mean_gradient[k])
                .collect();
            for k in 0..n_params {
                for l in k..n_params {
                    metric[(k, l)] += probability * centered[k] * centered[l];
                }
            }
        }
        for k in 0..n_params {
            for l in 0..k {
                metric[(k, l)] = metric[(l, k)];
            }
        }
        Ok(NqsExactStatistics {
            energy,
            variance: (energy_squared - energy * energy).max(0.0),
            gradient,
            metric,
        })
    }

    /// Full-batch stochastic reconfiguration on one sector.
    ///
    /// Returns the energy after every step (including the initial point).
    /// `shift` is the relative diagonal regularisation of the Fisher metric.
    pub fn train_sr(
        &mut self,
        sector: &SpinSector,
        bonds: &[(usize, usize)],
        coupling: f64,
        steps: usize,
        learning_rate: f64,
        shift: f64,
    ) -> Result<Vec<f64>, VariationalError> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(VariationalError::invalid(
                "learning_rate",
                "must be finite and positive",
            ));
        }
        if !shift.is_finite() || shift <= 0.0 {
            return Err(VariationalError::invalid(
                "shift",
                "must be finite and positive",
            ));
        }
        let mut history = Vec::with_capacity(steps + 1);
        for step in 0..=steps {
            let stats = self.exact_statistics(sector, bonds, coupling)?;
            history.push(stats.energy);
            if step == steps {
                break;
            }
            let n = stats.metric.nrows();
            let mut regularized = stats.metric.clone();
            for k in 0..n {
                regularized[(k, k)] += shift * stats.metric[(k, k)].max(1e-12);
            }
            let rhs =
                DVector::from_vec(stats.gradient.iter().map(|g| -learning_rate * g).collect());
            let update = match regularized.clone().cholesky() {
                Some(cholesky) => cholesky.solve(&rhs),
                None => regularized.lu().solve(&rhs).ok_or_else(|| {
                    VariationalError::invalid("metric", "the regularized Fisher metric is singular")
                })?,
            };
            self.update_params(update.as_slice())?;
        }
        Ok(history)
    }

    fn check_spins(&self, spins: &[f64]) -> Result<(), VariationalError> {
        if spins.len() != self.n_sites {
            return Err(VariationalError::invalid(
                "spins",
                format!("expected {} spins, got {}", self.n_sites, spins.len()),
            ));
        }
        if let Some(bad) = spins.iter().find(|spin| **spin != 1.0 && **spin != -1.0) {
            return Err(VariationalError::invalid(
                "spins",
                format!("every spin must be +1 or -1, got {bad}"),
            ));
        }
        Ok(())
    }
}

/// `ln(2 cosh x)` without overflow.
fn log_two_cosh(x: f64) -> f64 {
    let magnitude = x.abs();
    magnitude + (1.0 + (-2.0 * magnitude).exp()).ln()
}
