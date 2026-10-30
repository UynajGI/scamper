//! Path-integral ground state (PIGS) kernel.
//!
//! A path of `M + 1` beads with imaginary-time spacing `tau = beta / M` is
//! sampled with the weight
//!
//! `Psi_T(R_0) Psi_T(R_M) exp(-sum_k |R_{k+1}-R_k|^2 / (2 tau)
//!                          - tau sum_k w_k V(R_k))`,
//!
//! with `w_k = 1/2` at the two ends and `1` inside (trapezoid rule). The
//! trial state pins both ends; for a nodeless `Psi_T` the path is
//! sign-positive and the center-bead local energy converges to the
//! ground-state energy as `beta` grows. Moves are single-bead uniform
//! displacements accepted by the exact weight ratio, followed by a
//! collective half-path translation (a reptation-style slithering move
//! that samples the slow center-of-path mode); moves that change the
//! trial-state sign at an end are rejected (fixed-node PIGS).

use rand::{Rng, RngExt};

use super::super::error::VariationalError;
use super::super::estimators::local_energy;
use super::super::hamiltonian::ContinuumHamiltonian;
use super::super::wavefunction::{GradBuffer, Positions, WaveFunctionParams};

/// PIGS acceptance statistics.
#[derive(Debug, Clone, Copy, Default)]
pub struct PigsStats {
    pub sweeps: u64,
    pub attempted: u64,
    pub accepted: u64,
    /// Collective half-path translations (slithering block move).
    pub block_attempted: u64,
    pub block_accepted: u64,
    /// True end-regrowth reptation moves (drop one end, add at the other).
    pub reptation_attempted: u64,
    pub reptation_accepted: u64,
}

/// Path-integral ground-state kernel.
pub struct PigsKernel<W: WaveFunctionParams<Config = Positions>> {
    wave_function: W,
    hamiltonian: ContinuumHamiltonian,
    beads: Vec<Positions>,
    time_step: f64,
    proposal_width: f64,
    stats: PigsStats,
    grad_scratch: GradBuffer,
}

impl<W: WaveFunctionParams<Config = Positions>> PigsKernel<W> {
    /// Build a path with `n_beads` beads (odd, at least 3) over imaginary
    /// time `beta`. The initial beads are uniform in `[-initial_spread,
    /// initial_spread]`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        wave_function: W,
        hamiltonian: ContinuumHamiltonian,
        n_particles: usize,
        n_beads: usize,
        beta: f64,
        proposal_width: f64,
        initial_spread: f64,
        rng: &mut impl Rng,
    ) -> Result<Self, VariationalError> {
        if n_particles == 0 {
            return Err(VariationalError::invalid(
                "n_particles",
                "must be at least 1",
            ));
        }
        if n_beads < 3 || n_beads.is_multiple_of(2) {
            return Err(VariationalError::invalid(
                "n_beads",
                "must be odd and at least 3 (a center bead is required)",
            ));
        }
        VariationalError::require_positive("beta", beta)?;
        VariationalError::require_positive("proposal_width", proposal_width)?;
        VariationalError::require_positive("initial_spread", initial_spread)?;
        if !wave_function
            .param_values()
            .iter()
            .all(|value| value.is_finite())
        {
            return Err(VariationalError::invalid(
                "params",
                "wave-function parameters must be finite",
            ));
        }

        let flat_len = n_particles * super::super::wavefunction::DIM;
        let mut beads = Vec::with_capacity(n_beads);
        for _ in 0..n_beads {
            let coords = (0..flat_len)
                .map(|_| rng.random_range(-initial_spread..initial_spread))
                .collect::<Vec<_>>();
            let bead = Positions::from_flat(coords)?;
            if !wave_function.log_psi(&bead).is_finite() {
                return Err(VariationalError::invalid(
                    "initial_spread",
                    "the trial state is singular on the initial path",
                ));
            }
            beads.push(bead);
        }
        Ok(Self {
            wave_function,
            hamiltonian,
            beads,
            time_step: beta / (n_beads - 1) as f64,
            proposal_width,
            stats: PigsStats::default(),
            grad_scratch: GradBuffer::new(n_particles),
        })
    }

    /// Number of beads.
    #[inline]
    pub fn n_beads(&self) -> usize {
        self.beads.len()
    }

    /// Imaginary-time spacing.
    #[inline]
    pub const fn time_step(&self) -> f64 {
        self.time_step
    }

    /// Acceptance statistics.
    #[inline]
    pub const fn stats(&self) -> &PigsStats {
        &self.stats
    }

    /// Center-bead configuration (the projected ground-state sample).
    pub fn center_bead(&self) -> &Positions {
        &self.beads[self.beads.len() / 2]
    }

    /// One sweep: one displaced-bead proposal per bead, followed by a
    /// collective half-path translation.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        let last = self.beads.len() - 1;
        for bead_index in 0..=last {
            self.stats.attempted += 1;
            let old_bead = self.beads[bead_index].clone();
            let mut coords = old_bead.as_slice().to_vec();
            for coordinate in &mut coords {
                *coordinate += rng.random_range(-self.proposal_width..self.proposal_width);
            }
            let proposal = match Positions::from_flat(coords) {
                Ok(proposal) => proposal,
                Err(_) => continue,
            };
            if (bead_index == 0 || bead_index == last)
                && self.wave_function.sign(&proposal) * self.wave_function.sign(&old_bead) < 0.0
            {
                continue;
            }
            let next = self.beads.get(bead_index + 1);
            let old_log = self.contribution(bead_index, &old_bead, next)
                + if bead_index > 0 {
                    self.contribution(bead_index - 1, &self.beads[bead_index - 1], Some(&old_bead))
                } else {
                    0.0
                };
            let new_log = self.contribution(bead_index, &proposal, next)
                + if bead_index > 0 {
                    self.contribution(bead_index - 1, &self.beads[bead_index - 1], Some(&proposal))
                } else {
                    0.0
                };
            if !new_log.is_finite() {
                continue;
            }
            let log_alpha = new_log - old_log;
            if log_alpha >= 0.0 || rng.random::<f64>() < log_alpha.exp() {
                self.beads[bead_index] = proposal;
                self.stats.accepted += 1;
            }
        }
        self.block_move(rng);
        self.reptation_move(rng);
        self.stats.sweeps += 1;
    }

    /// True reptation: drop one end bead and regrow a bead at the opposite
    /// end from the kinetic Gaussian around the old end. The proposal is the
    /// kinetic propagator, so its density cancels the new link; the
    /// acceptance is the exact trial/potential ratio.
    fn reptation_move(&mut self, rng: &mut impl Rng) {
        let n = self.beads.len();
        if n < 3 {
            return;
        }
        let tau = self.time_step;
        let width = tau.sqrt();
        let left = rng.random::<bool>();
        let (old_end, inner, dropped) = if left {
            (0, n - 2, n - 1)
        } else {
            (n - 1, 1, 0)
        };
        let old_end_bead = self.beads[old_end].clone();
        let old_inner = self.beads[inner].clone();
        let dropped_bead = self.beads[dropped].clone();
        if self.wave_function.sign(&old_inner) * self.wave_function.sign(&dropped_bead) < 0.0 {
            return;
        }
        let mut coords = old_end_bead.as_slice().to_vec();
        for coordinate in &mut coords {
            let u1 = rng.random::<f64>().max(f64::MIN_POSITIVE);
            let u2 = rng.random::<f64>();
            let radius = (-2.0 * u1.ln()).sqrt();
            let angle = std::f64::consts::TAU * u2;
            *coordinate += width * radius * angle.cos();
        }
        let new_end = match Positions::from_flat(coords) {
            Ok(bead) => bead,
            Err(_) => return,
        };
        if self.wave_function.sign(&new_end) * self.wave_function.sign(&old_end_bead) < 0.0 {
            return;
        }
        let log_new_end = self.wave_function.log_psi(&new_end)
            - 0.5 * tau * self.hamiltonian.potential_energy(&new_end);
        let log_old_end = self.wave_function.log_psi(&old_end_bead)
            - 0.5 * tau * self.hamiltonian.potential_energy(&old_end_bead);
        let log_inner = self.wave_function.log_psi(&old_inner)
            + 0.5 * tau * self.hamiltonian.potential_energy(&old_inner);
        let log_dropped = self.wave_function.log_psi(&dropped_bead)
            - 0.5 * tau * self.hamiltonian.potential_energy(&dropped_bead);
        let log_alpha = log_new_end + log_inner - log_old_end - log_dropped;
        if !log_alpha.is_finite() {
            return;
        }
        self.stats.reptation_attempted += 1;
        if log_alpha >= 0.0 || rng.random::<f64>() < log_alpha.exp() {
            let mut proposed = Vec::with_capacity(n);
            if left {
                proposed.push(new_end);
                for index in 0..n - 1 {
                    proposed.push(self.beads[index].clone());
                }
            } else {
                for index in 1..n {
                    proposed.push(self.beads[index].clone());
                }
                proposed.push(new_end);
            }
            self.beads = proposed;
            self.stats.reptation_accepted += 1;
        }
    }

    /// Collective translation of a contiguous half of the path by one
    /// common displacement. Interior kinetic links are invariant; the
    /// potential, the two boundary links and (if included) the trial ends
    /// carry the weight change. This is the slithering block move.
    fn block_move(&mut self, rng: &mut impl Rng) {
        let beads_len = self.beads.len();
        let length = (beads_len / 2).max(1);
        let start = rng.random_range(0..beads_len);
        let flat = self.beads[0].as_slice().len();
        let displacement: Vec<f64> = (0..flat)
            .map(|_| rng.random_range(-self.proposal_width..self.proposal_width))
            .collect();
        let mut proposal = self.beads.clone();
        for offset in 0..length {
            let index = (start + offset) % beads_len;
            let mut coords = proposal[index].as_slice().to_vec();
            for (coordinate, delta) in coords.iter_mut().zip(&displacement) {
                *coordinate += delta;
            }
            match Positions::from_flat(coords) {
                Ok(bead) => proposal[index] = bead,
                Err(_) => return,
            }
        }
        let last = beads_len - 1;
        for &index in &[0, last] {
            if self.wave_function.sign(&proposal[index])
                * self.wave_function.sign(&self.beads[index])
                < 0.0
            {
                return;
            }
        }
        self.stats.block_attempted += 1;
        let old_log = self.path_log_weight(&self.beads);
        let new_log = self.path_log_weight(&proposal);
        if new_log.is_finite() {
            let log_alpha = new_log - old_log;
            if log_alpha >= 0.0 || rng.random::<f64>() < log_alpha.exp() {
                self.beads = proposal;
                self.stats.block_accepted += 1;
            }
        }
    }

    /// Local energy of the center bead (the ground-state estimator).
    pub fn measure_energy(&mut self) -> f64 {
        let center = self.beads.len() / 2;
        let mut grad = std::mem::replace(
            &mut self.grad_scratch,
            GradBuffer::new(self.beads[center].n_particles()),
        );
        let sample = local_energy(
            &self.wave_function,
            &self.hamiltonian,
            &self.beads[center],
            &mut grad,
        );
        self.grad_scratch = grad;
        sample.value
    }

    fn path_log_weight(&self, beads: &[Positions]) -> f64 {
        (0..beads.len())
            .map(|index| self.contribution(index, &beads[index], beads.get(index + 1)))
            .sum()
    }

    fn contribution(&self, index: usize, bead: &Positions, next: Option<&Positions>) -> f64 {
        let last = self.beads.len() - 1;
        let tau = self.time_step;
        let mut value = 0.0;
        if index == 0 || index == last {
            value += self.wave_function.log_psi(bead);
        }
        let potential_weight = if index == 0 || index == last {
            0.5
        } else {
            1.0
        };
        value -= tau * potential_weight * self.hamiltonian.potential_energy(bead);
        if let Some(next) = next {
            let distance_squared: f64 = bead
                .as_slice()
                .iter()
                .zip(next.as_slice())
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            value -= distance_squared / (2.0 * tau);
        }
        value
    }
}
