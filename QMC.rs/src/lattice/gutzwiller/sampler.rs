//! Metropolis sampler for the Gutzwiller-projected Hubbard trial state.
//!
//! Configurations are spin-resolved occupations with fixed `n_up` and
//! `n_down`; a move hops one electron between two sites of the same spin.
//! The acceptance ratio is `|psi(x') / psi(x)|^2` and the local energy is
//!
//! `E_L = U N_double - mu (n_up + n_down) - t sum_{i->j,sigma} psi(x')/psi(x)`,
//!
//! where the sum runs over occupied-to-empty single-particle hops. The
//! determinant ratio carries the fermionic sign.

use nalgebra::DMatrix;
use rand::{Rng, RngExt};

use crate::lattice::error::LatticeQmcError;

use super::model::GutzwillerHubbardModel;

/// Gutzwiller variational Monte Carlo sampler.
#[derive(Debug, Clone)]
pub struct GutzwillerHubbardSampler {
    model: GutzwillerHubbardModel,
    up: Vec<bool>,
    down: Vec<bool>,
    moves_per_sweep: usize,
    proposed: u64,
    accepted: u64,
}

impl GutzwillerHubbardSampler {
    /// Start from a random double-free half-filled configuration.
    pub fn new(
        model: GutzwillerHubbardModel,
        moves_per_sweep: usize,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        if moves_per_sweep == 0 {
            return Err(LatticeQmcError::parameter(
                "moves_per_sweep",
                "must be at least 1",
            ));
        }
        let sites = model.sites();
        let mut sampler = Self {
            up: vec![false; sites],
            down: vec![false; sites],
            model,
            moves_per_sweep,
            proposed: 0,
            accepted: 0,
        };
        for _ in 0..100 {
            let mut order: Vec<usize> = (0..sites).collect();
            for index in (1..sites).rev() {
                let other = rng.random_range(0..=index);
                order.swap(index, other);
            }
            sampler.up.fill(false);
            sampler.down.fill(false);
            for &site in &order[..sampler.model.n_up()] {
                sampler.up[site] = true;
            }
            for &site in &order[sampler.model.n_up()..sampler.model.n_up() + sampler.model.n_down()]
            {
                sampler.down[site] = true;
            }
            if sampler.amplitude() != 0.0 {
                return Ok(sampler);
            }
        }
        Err(LatticeQmcError::parameter(
            "initial_state",
            "could not find a non-zero trial amplitude",
        ))
    }

    /// Model parameters.
    pub const fn model(&self) -> &GutzwillerHubbardModel {
        &self.model
    }

    /// Current up-spin occupations.
    pub fn up_occupation(&self) -> &[bool] {
        &self.up
    }

    /// Current down-spin occupations.
    pub fn down_occupation(&self) -> &[bool] {
        &self.down
    }

    /// Acceptance rate of the hop moves.
    pub fn acceptance(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    /// One sweep of single-electron hops.
    ///
    /// The length is randomized by one move: a fixed even length would alias
    /// the double-occupancy parity on bipartite dimers, where every hop
    /// toggles between zero and one double occupancy.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        let moves = self.moves_per_sweep + rng.random_range(0..=1);
        for _ in 0..moves {
            self.hop(rng);
        }
    }

    /// Double occupancy per site.
    pub fn double_occupancy(&self) -> f64 {
        let doubles = (0..self.model.sites())
            .filter(|&site| self.up[site] && self.down[site])
            .count();
        doubles as f64 / self.model.sites() as f64
    }

    /// Total density per site.
    pub fn density(&self) -> f64 {
        (self.model.n_up() + self.model.n_down()) as f64 / self.model.sites() as f64
    }

    /// Local energy of the current configuration.
    pub fn local_energy(&self) -> f64 {
        let amplitude = self.amplitude();
        if amplitude == 0.0 {
            return f64::NAN;
        }
        let mut energy = 0.0;
        for site in 0..self.model.sites() {
            if self.up[site] && self.down[site] {
                energy += self.model.interaction();
            }
        }
        energy -=
            self.model.chemical_potential() * (self.model.n_up() + self.model.n_down()) as f64;
        for spin in 0..2 {
            let occupation = if spin == 0 { &self.up } else { &self.down };
            for edge in self.model.graph().edges() {
                for (from, to) in [(edge.source, edge.target), (edge.target, edge.source)] {
                    if !occupation[from] || occupation[to] {
                        continue;
                    }
                    let mut trial_up = self.up.clone();
                    let mut trial_down = self.down.clone();
                    if spin == 0 {
                        trial_up[from] = false;
                        trial_up[to] = true;
                    } else {
                        trial_down[from] = false;
                        trial_down[to] = true;
                    }
                    let transition = self.amplitude_for(&trial_up, &trial_down) / amplitude;
                    energy -= self.model.hopping() * edge.weight * transition;
                }
            }
        }
        energy
    }

    fn hop(&mut self, rng: &mut impl Rng) -> bool {
        let spin = rng.random_range(0..2);
        let occupation = if spin == 0 { &self.up } else { &self.down };
        let occupied: Vec<usize> = (0..self.model.sites())
            .filter(|&site| occupation[site])
            .collect();
        let empty: Vec<usize> = (0..self.model.sites())
            .filter(|&site| !occupation[site])
            .collect();
        if occupied.is_empty() || empty.is_empty() {
            return false;
        }
        let from = occupied[rng.random_range(0..occupied.len())];
        let to = empty[rng.random_range(0..empty.len())];
        let old_amplitude = self.amplitude();
        let mut trial_up = self.up.clone();
        let mut trial_down = self.down.clone();
        if spin == 0 {
            trial_up[from] = false;
            trial_up[to] = true;
        } else {
            trial_down[from] = false;
            trial_down[to] = true;
        }
        let new_amplitude = self.amplitude_for(&trial_up, &trial_down);
        self.proposed += 1;
        if new_amplitude == 0.0 {
            return false;
        }
        let ratio = (new_amplitude / old_amplitude).powi(2);
        if ratio >= 1.0 || rng.random::<f64>() < ratio {
            self.up = trial_up;
            self.down = trial_down;
            self.accepted += 1;
            true
        } else {
            false
        }
    }

    fn amplitude(&self) -> f64 {
        self.amplitude_for(&self.up, &self.down)
    }

    fn amplitude_for(&self, up: &[bool], down: &[bool]) -> f64 {
        let doubles = (0..self.model.sites())
            .filter(|&site| up[site] && down[site])
            .count();
        let projection = if doubles == 0 {
            1.0
        } else {
            self.model.gutzwiller().powi(doubles as i32)
        };
        if projection == 0.0 {
            return 0.0;
        }
        projection * self.determinant(up) * self.determinant(down)
    }

    fn determinant(&self, occupation: &[bool]) -> f64 {
        let occupied: Vec<usize> = occupation
            .iter()
            .enumerate()
            .filter_map(|(site, &filled)| filled.then_some(site))
            .collect();
        let rank = occupied.len();
        if rank == 0 {
            return 1.0;
        }
        let mut matrix = DMatrix::<f64>::zeros(rank, rank);
        for (row, &site) in occupied.iter().enumerate() {
            for column in 0..rank {
                matrix[(row, column)] = self.model.orbital(column, site);
            }
        }
        matrix.determinant()
    }
}
