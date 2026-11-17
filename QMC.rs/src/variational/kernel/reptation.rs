//! Reptation (directed-update) sampling on a spin lattice.
//!
//! Single-site Metropolis moves one spin at a time and pays an
//! `O(N)` autocorrelation time. Reptation (Carleo 2010, arXiv:1003.3696)
//! keeps a *snake* of configurations `x_0, …, x_{L-1}` instead, updates its
//! head, and lets the tail fall off. The physical sample is the head; the
//! intermediate configurations are a memory of where the walker came from.
//!
//! # Algorithm and detailed balance
//!
//! The extended target over snakes is
//!
//! ```text
//! π(x_0, …, x_{L-1}) ∝ ∏_{i=0}^{L-1} |ψ(x_i)|² ∏_{i=0}^{L-2} q(x_i → x_{i+1}),
//! ```
//!
//! with `q` the symmetric single-bond-flip proposal. A move first chooses one
//! end uniformly, proposes a new configuration there, and drops the
//! configuration at the opposite end: with probability one half it proposes
//! `y ~ q(x_{L-1} → ·)` and shifts to `(x_1, …, x_{L-1}, y)` (forward), and
//! with probability one half it proposes `y ~ q(x_0 → ·)` and shifts to
//! `(y, x_0, …, x_{L-2})` (backward). The reverse of every such move is the
//! opposite-end move from the new snake, and both are chosen with the same
//! probability one half. Together with the symmetry of `q`, the link factors
//! cancel in the Metropolis–Hastings ratio and
//!
//! ```text
//! A = min(1, |ψ(y)|² / |ψ(x_0)|²).
//! ```
//!
//! The local variant above constrains consecutive snake configurations to be
//! lattice neighbours. Its invariant measure is `∏|ψ(x_i)|²` restricted to
//! walks on the flip graph, and the head marginal of that measure is **not**
//! `|ψ|²`: for the four-site ring at `L = 2` the head distribution is
//! `1/3 · |ψ|² + 2/3 · uniform`, converging to `|ψ|²` only as `L → ∞`. The
//! bias is a property of the constrained path space, not of the Metropolis
//! test (detailed balance holds), and it is quantified in
//! `tests/variational_phase_e3.rs`.
//!
//! To obtain an exact `|ψ|²` head one needs proposals that can cross the whole
//! sector, so that the snake ranges over the full product space. The
//! [`ReptationSampler::new_uniform`] constructor does that: it proposes the
//! new head uniformly from a supplied basis of the sector. The proposal is
//! symmetric and independent of the anchor, so the Metropolis ratio remains
//! `|ψ(y)|²/|ψ(x_tail)|²`, the stationary path measure is the unrestricted
//! product `∏|ψ(x_i)|²`, and every coordinate — in particular the head — is
//! marginally `|ψ|²`. This is the variant validated against exact
//! enumeration; the local variant keeps the directed-update cost advantage
//! but is only asymptotically exact in `L`.
//!
//! `q` flips one up spin and one down spin, so `S^z` is conserved and the
//! proposal stays inside the sector. The number of choices
//! `n_up · n_down` is the same for every configuration in the sector, hence
//! `q` is symmetric.
//!
//! [`ReptationSampler`] is generic over [`ReptationTarget`], implemented for
//! the valence-bond and MPS states. It is deterministic given its seed.

use std::collections::VecDeque;

use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;

use carlo_rs::RngStreamKey;

use crate::variational::error::VariationalError;
use crate::variational::wavefunction::{MpsWavefunction, RvbWavefunction, SpinConfig};

/// A normalised-wavefunction oracle for reptation sampling.
pub trait ReptationTarget {
    /// Number of lattice sites.
    fn n_sites(&self) -> usize;

    /// Amplitude `⟨σ|ψ⟩` of one configuration.
    fn amplitude(&self, config: &SpinConfig) -> Result<f64, VariationalError>;
}

impl ReptationTarget for RvbWavefunction {
    fn n_sites(&self) -> usize {
        RvbWavefunction::n_sites(self)
    }

    fn amplitude(&self, config: &SpinConfig) -> Result<f64, VariationalError> {
        RvbWavefunction::amplitude(self, config)
    }
}

impl ReptationTarget for MpsWavefunction {
    fn n_sites(&self) -> usize {
        MpsWavefunction::n_sites(self)
    }

    fn amplitude(&self, config: &SpinConfig) -> Result<f64, VariationalError> {
        MpsWavefunction::amplitude(self, config)
    }
}

/// Reptation sampler over the `S^z = 0` sector.
pub struct ReptationSampler<T: ReptationTarget> {
    target: T,
    chain: VecDeque<SpinConfig>,
    amplitudes: VecDeque<f64>,
    uniform_basis: Option<Vec<SpinConfig>>,
    rng: Xoshiro256PlusPlus,
    sweeps: u64,
    attempted: u64,
    accepted: u64,
}

impl<T: ReptationTarget> ReptationSampler<T> {
    /// Build a snake of `path_length` configurations from a deterministic
    /// alternating start.
    ///
    /// The chain is grown with the same symmetric proposals used by the
    /// update, but without Metropolis acceptance: it is only a starting
    /// path, and the burn-in sweeps make its distribution stationary.
    /// Zero-amplitude candidates are skipped (they have no weight and would
    /// make the acceptance ratio undefined).
    pub fn new(target: T, path_length: usize, seed: u64) -> Result<Self, VariationalError> {
        if path_length < 2 {
            return Err(VariationalError::invalid(
                "path_length",
                "reptation needs at least 2 configurations",
            ));
        }
        let n_sites = target.n_sites();
        if n_sites < 2 || !n_sites.is_multiple_of(2) {
            return Err(VariationalError::invalid(
                "n_sites",
                format!("need an even site count >= 2 for S^z = 0, got {n_sites}"),
            ));
        }
        let start = SpinConfig::from_up_downs(
            &(0..n_sites)
                .map(|site| site.is_multiple_of(2))
                .collect::<Vec<_>>(),
        );
        let start_amplitude = target.amplitude(&start)?;
        if start_amplitude == 0.0 {
            return Err(VariationalError::invalid(
                "start",
                "the alternating start configuration has zero amplitude",
            ));
        }
        let mut rng: Xoshiro256PlusPlus = RngStreamKey::new(seed).seeded();
        let mut chain = VecDeque::with_capacity(path_length);
        let mut amplitudes = VecDeque::with_capacity(path_length);
        chain.push_back(start);
        amplitudes.push_back(start_amplitude);
        while chain.len() < path_length {
            let head = chain.back().expect("chain has a head");
            let candidate = propose_pair_flip(head, n_sites, &mut rng);
            let amplitude = target.amplitude(&candidate)?;
            if amplitude != 0.0 {
                chain.push_back(candidate);
                amplitudes.push_back(amplitude);
            }
        }
        Ok(Self {
            target,
            chain,
            amplitudes,
            uniform_basis: None,
            rng,
            sweeps: 0,
            attempted: 0,
            accepted: 0,
        })
    }

    /// Build a sampler whose head proposals are uniform over `basis`.
    ///
    /// `basis` must list distinct configurations of the sampled sector. This
    /// constructor gives the exact `|ψ|²` head marginal; see the module docs
    /// for why the local [`ReptationSampler::new`] variant does not.
    pub fn new_uniform(
        target: T,
        path_length: usize,
        basis: Vec<SpinConfig>,
        seed: u64,
    ) -> Result<Self, VariationalError> {
        if basis.is_empty() {
            return Err(VariationalError::invalid(
                "basis",
                "uniform reptation needs at least one configuration",
            ));
        }
        let n_sites = target.n_sites();
        if basis.iter().any(|config| config.n_sites() != n_sites) {
            return Err(VariationalError::invalid(
                "basis",
                "every basis configuration must match the target site count",
            ));
        }
        let mut sampler = Self::new(target, path_length, seed)?;
        sampler.uniform_basis = Some(basis);
        Ok(sampler)
    }

    /// Whether head proposals span the whole sector (`true`) or only lattice
    /// neighbours (`false`).
    pub fn proposals_are_global(&self) -> bool {
        self.uniform_basis.is_some()
    }

    /// The trial state being sampled.
    pub fn target(&self) -> &T {
        &self.target
    }

    /// Current head (the physical configuration).
    pub fn head(&self) -> &SpinConfig {
        self.chain.back().expect("the snake never becomes empty")
    }

    /// The whole snake, tail first, head last.
    pub fn chain(&self) -> &VecDeque<SpinConfig> {
        &self.chain
    }

    /// Number of configurations in the snake.
    pub fn path_length(&self) -> usize {
        self.chain.len()
    }

    /// Number of sweeps performed.
    pub fn sweeps(&self) -> u64 {
        self.sweeps
    }

    /// Number of head proposals.
    pub fn attempted(&self) -> u64 {
        self.attempted
    }

    /// Number of accepted head proposals.
    pub fn accepted(&self) -> u64 {
        self.accepted
    }

    /// Acceptance ratio (`0` before the first proposal).
    pub fn acceptance_ratio(&self) -> f64 {
        if self.attempted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.attempted as f64
        }
    }

    /// Propose one new head and slide the snake if it is accepted.
    ///
    /// Returns whether the proposal was accepted.
    pub fn step(&mut self) -> Result<bool, VariationalError> {
        self.attempted += 1;
        let n_sites = self.target.n_sites();
        let forward = self.rng.random::<bool>();
        let (anchor, removed) = if forward {
            (
                self.chain.back().expect("snake has a head"),
                *self.amplitudes.front().expect("snake has a tail"),
            )
        } else {
            (
                self.chain.front().expect("snake has a tail"),
                *self.amplitudes.back().expect("snake has a head"),
            )
        };
        let candidate = match &self.uniform_basis {
            Some(basis) => basis[self.rng.random_range(0..basis.len())].clone(),
            None => propose_pair_flip(anchor, n_sites, &mut self.rng),
        };
        let candidate_amplitude = self.target.amplitude(&candidate)?;
        if candidate_amplitude == 0.0 {
            return Ok(false);
        }
        if removed == 0.0 {
            return Err(VariationalError::invalid(
                "chain",
                "the configuration leaving the snake has zero amplitude",
            ));
        }
        let ratio = (candidate_amplitude / removed).powi(2);
        let accept = ratio >= 1.0 || self.rng.random::<f64>() < ratio;
        if accept {
            if forward {
                self.chain.pop_front();
                self.chain.push_back(candidate);
                self.amplitudes.pop_front();
                self.amplitudes.push_back(candidate_amplitude);
            } else {
                self.chain.pop_back();
                self.chain.push_front(candidate);
                self.amplitudes.pop_back();
                self.amplitudes.push_front(candidate_amplitude);
            }
            self.accepted += 1;
        }
        Ok(accept)
    }

    /// One sweep: `n_sites` head proposals.
    pub fn sweep(&mut self) -> Result<(), VariationalError> {
        let n_sites = self.target.n_sites();
        for _ in 0..n_sites {
            self.step()?;
        }
        self.sweeps += 1;
        Ok(())
    }

    /// Advance the snake for `sweeps` sweeps without recording samples.
    pub fn thermalize(&mut self, sweeps: usize) -> Result<(), VariationalError> {
        for _ in 0..sweeps {
            self.sweep()?;
        }
        Ok(())
    }
}

/// Flip one random up spin and one random down spin.
fn propose_pair_flip(
    config: &SpinConfig,
    n_sites: usize,
    rng: &mut Xoshiro256PlusPlus,
) -> SpinConfig {
    let mut candidate = config.clone();
    let up = random_up(config, n_sites, rng);
    let down = random_down(config, n_sites, rng);
    candidate.flip_pair(up, down);
    candidate
}

fn random_up(config: &SpinConfig, n_sites: usize, rng: &mut Xoshiro256PlusPlus) -> usize {
    loop {
        let site = rng.random_range(0..n_sites);
        if config.is_up(site) {
            return site;
        }
    }
}

fn random_down(config: &SpinConfig, n_sites: usize, rng: &mut Xoshiro256PlusPlus) -> usize {
    loop {
        let site = rng.random_range(0..n_sites);
        if !config.is_up(site) {
            return site;
        }
    }
}
