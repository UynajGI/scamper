//! Continuous-time worldline QMC for the ferromagnetic TFIM.
//!
//! `H = -J sum_b sigma_z sigma_z - h sum_i sigma_x`. Expanding the
//! transverse field gives worldlines with continuous flip times: a
//! configuration is the initial spin plus an even set of field flips per
//! site, and its weight is `h^n exp(J integral sum_b s_i s_j dtau)`.
//! Updates are pair insertion/removal/move of field flips and single-site
//! initial-spin flips (the even flip count keeps the trace). There is no
//! Trotter discretization.

use rand::{Rng, RngExt};

use crate::graph::CsrGraph;
use crate::lattice::error::LatticeQmcError;

/// Continuous-time worldline sampler.
#[derive(Debug, Clone)]
pub struct CtTfimSampler {
    graph: CsrGraph,
    coupling: f64,
    field: f64,
    beta: f64,
    initial: Vec<i8>,
    /// Sorted field-flip times per site; each list has even length.
    flips: Vec<Vec<f64>>,
    proposed: u64,
    accepted: u64,
}

impl CtTfimSampler {
    /// Build a sampler with a random initial spin and no flips.
    pub fn new(
        graph: CsrGraph,
        coupling: f64,
        field: f64,
        beta: f64,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        if !coupling.is_finite() || coupling < 0.0 {
            return Err(LatticeQmcError::parameter(
                "J",
                "must be finite and non-negative",
            ));
        }
        if !field.is_finite() || field < 0.0 {
            return Err(LatticeQmcError::parameter(
                "h",
                "must be finite and non-negative",
            ));
        }
        if coupling == 0.0 && field == 0.0 {
            return Err(LatticeQmcError::parameter(
                "J/h",
                "at least one of J and h must be positive",
            ));
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(LatticeQmcError::parameter("beta", "must be positive"));
        }
        if graph.site_count() == 0 {
            return Err(LatticeQmcError::parameter("topology", "no sites"));
        }
        let initial = (0..graph.site_count())
            .map(|_| if rng.random::<bool>() { 1 } else { -1 })
            .collect();
        Ok(Self {
            flips: vec![Vec::new(); graph.site_count()],
            graph,
            coupling,
            field,
            beta,
            initial,
            proposed: 0,
            accepted: 0,
        })
    }

    /// Lattice graph.
    pub const fn graph(&self) -> &CsrGraph {
        &self.graph
    }

    /// Bond coupling `J`.
    pub const fn coupling(&self) -> f64 {
        self.coupling
    }

    /// Transverse field `h`.
    pub const fn field(&self) -> f64 {
        self.field
    }

    /// Inverse temperature.
    pub const fn beta(&self) -> f64 {
        self.beta
    }

    /// Total number of field flips.
    pub fn order(&self) -> usize {
        self.flips.iter().map(Vec::len).sum()
    }

    /// Acceptance rate.
    pub fn acceptance(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    /// One sweep: insert/remove/move flip pairs and flip an initial spin.
    pub fn sweep(&mut self, rng: &mut impl Rng) {
        for _ in 0..6 {
            self.proposed += 1;
            let accepted = match rng.random_range(0..4) {
                0 => self.insert_pair(rng),
                1 => self.remove_pair(rng),
                2 => self.move_pair(rng),
                _ => self.flip_initial(rng),
            };
            if accepted {
                self.accepted += 1;
            }
        }
    }

    /// Energy `-J/ beta int <s_i s_j> - <n>/beta`.
    pub fn energy(&self) -> f64 {
        -(self.interaction_integral() + self.order() as f64) / self.beta
    }

    /// Bond-averaged `<sigma_z sigma_z>`.
    pub fn nearest_neighbor_z(&self) -> f64 {
        let bonds = self.graph.edge_count();
        if bonds == 0 || self.coupling == 0.0 {
            0.0
        } else {
            self.interaction_integral() / (self.coupling * self.beta * bonds as f64)
        }
    }

    /// Absolute magnetization at the trace time.
    pub fn abs_magnetization_z(&self) -> f64 {
        let total: i32 = self.initial.iter().map(|&spin| spin as i32).sum();
        (total as f64 / self.initial.len() as f64).abs()
    }

    fn insert_pair(&mut self, rng: &mut impl Rng) -> bool {
        if self.field <= 0.0 {
            return false;
        }
        let site = rng.random_range(0..self.initial.len());
        let mut first = rng.random::<f64>() * self.beta;
        let mut second = rng.random::<f64>() * self.beta;
        if first > second {
            std::mem::swap(&mut first, &mut second);
        }
        if second - first < 1e-12 {
            return false;
        }
        let old = self.interaction_integral();
        self.flips[site].push(first);
        self.flips[site].push(second);
        self.flips[site].sort_by(|a, b| a.partial_cmp(b).expect("finite times"));
        let new = self.interaction_integral();
        let count = self.flips[site].len();
        let pairs = pair_count(count);
        let log_alpha = 2.0 * self.field.ln()
            + (new - old)
            + (self.beta * self.beta / (2.0 * pairs as f64)).ln();
        if self.accept(log_alpha, rng) {
            true
        } else {
            self.remove_time(site, second);
            self.remove_time(site, first);
            false
        }
    }

    fn remove_pair(&mut self, rng: &mut impl Rng) -> bool {
        let site = rng.random_range(0..self.initial.len());
        let count = self.flips[site].len();
        if count < 2 {
            return false;
        }
        let pairs = pair_count(count);
        let first_index = rng.random_range(0..count);
        let mut second_index = rng.random_range(0..count - 1);
        if second_index >= first_index {
            second_index += 1;
        }
        let first_time = self.flips[site][first_index];
        let second_time = self.flips[site][second_index];
        let old = self.interaction_integral();
        self.remove_time(site, first_time);
        self.remove_time(site, second_time);
        let new = self.interaction_integral();
        let log_alpha = -2.0 * self.field.ln()
            + (new - old)
            + (2.0 * pairs as f64 / (self.beta * self.beta)).ln();
        if self.accept(log_alpha, rng) {
            true
        } else {
            self.flips[site].push(first_time);
            self.flips[site].push(second_time);
            self.flips[site].sort_by(|a, b| a.partial_cmp(b).expect("finite times"));
            false
        }
    }

    fn move_pair(&mut self, rng: &mut impl Rng) -> bool {
        let site = rng.random_range(0..self.initial.len());
        let count = self.flips[site].len();
        if count < 2 {
            return false;
        }
        let first_index = rng.random_range(0..count);
        let mut second_index = rng.random_range(0..count - 1);
        if second_index >= first_index {
            second_index += 1;
        }
        let first_time = self.flips[site][first_index];
        let second_time = self.flips[site][second_index];
        let old = self.interaction_integral();
        self.remove_time(site, first_time);
        self.remove_time(site, second_time);
        let mut new_first = rng.random::<f64>() * self.beta;
        let mut new_second = rng.random::<f64>() * self.beta;
        if new_first > new_second {
            std::mem::swap(&mut new_first, &mut new_second);
        }
        self.flips[site].push(new_first);
        self.flips[site].push(new_second);
        self.flips[site].sort_by(|a, b| a.partial_cmp(b).expect("finite times"));
        let new = self.interaction_integral();
        if self.accept(new - old, rng) {
            true
        } else {
            self.remove_time(site, new_first);
            self.remove_time(site, new_second);
            self.flips[site].push(first_time);
            self.flips[site].push(second_time);
            self.flips[site].sort_by(|a, b| a.partial_cmp(b).expect("finite times"));
            false
        }
    }

    fn flip_initial(&mut self, rng: &mut impl Rng) -> bool {
        let site = rng.random_range(0..self.initial.len());
        let old = self.interaction_integral();
        self.initial[site] = -self.initial[site];
        let new = self.interaction_integral();
        if self.accept(new - old, rng) {
            true
        } else {
            self.initial[site] = -self.initial[site];
            false
        }
    }

    fn accept(&self, log_alpha: f64, rng: &mut impl Rng) -> bool {
        log_alpha >= 0.0 || rng.random::<f64>() < log_alpha.exp()
    }

    fn remove_time(&mut self, site: usize, time: f64) {
        if let Some(index) = self.flips[site]
            .iter()
            .position(|&value| (value - time).abs() < 1e-15)
        {
            self.flips[site].remove(index);
        }
    }

    fn interaction_integral(&self) -> f64 {
        let beta = self.beta;
        let mut times = Vec::with_capacity(self.order() + 2);
        times.push(0.0);
        times.push(beta);
        for list in &self.flips {
            times.extend_from_slice(list);
        }
        times.sort_by(|a, b| a.partial_cmp(b).expect("finite times"));
        times.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
        let mut total = 0.0;
        for window in times.windows(2) {
            let start = window[0];
            let end = window[1];
            if end <= start {
                continue;
            }
            let middle = 0.5 * (start + end);
            let spins: Vec<i8> = self
                .initial
                .iter()
                .zip(&self.flips)
                .map(|(&initial, list)| {
                    let flips = list.iter().filter(|&&time| time < middle).count();
                    if flips % 2 == 0 {
                        initial
                    } else {
                        -initial
                    }
                })
                .collect();
            for edge in self.graph.edges() {
                total += self.coupling
                    * (spins[edge.source] * spins[edge.target]) as f64
                    * (end - start);
            }
        }
        total
    }
}

fn pair_count(count: usize) -> usize {
    count * (count.saturating_sub(1)) / 2
}
