use super::{gaussian, LatticeQmcError, Model, Path, Rng, RngExt, Worm};
use std::f64::consts::{LN_2, TAU};

pub(super) mod biased;
mod mc;
mod swap;
mod winding;

/// Counts exclude warmup. A sector ratio requires observed transitions both ways.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SectorCounts {
    closed: u64,
    open: u64,
    switches: u64,
}
impl SectorCounts {
    fn record(&mut self, was_open: bool, open: bool) {
        // Keep all three counters on the same prefix if the total is exhausted.
        if self.closed == u64::MAX - self.open {
            return;
        }
        self.closed += u64::from(!open);
        self.open += u64::from(open);
        self.switches += u64::from(open != was_open);
    }
    pub fn closed(&self) -> u64 {
        self.closed
    }
    pub fn open(&self) -> u64 {
        self.open
    }
    pub fn switches(&self) -> u64 {
        self.switches
    }
    /// Use for sums accumulated over exactly these production steps.
    pub fn normalize(&self, numerator: f64) -> Option<f64> {
        if self.closed == 0 || self.open == 0 || self.switches < 2 || !numerator.is_finite() {
            return None;
        }
        Some(numerator / self.closed as f64)
    }
}

/// Local alternative to the independence sampler. The initial burn-in budget
/// is fixed before sampling. Check convergence across independent chains too.
pub struct Segmented {
    worm: Worm,
    cycle_winding: bool,
    weighted_swap: bool,
    // Integer image of each destination at the beta seam. Interior beads
    // remain lifted. Their origin can change by an integer box translation.
    seam: Vec<i64>,
    remaining: usize,
    warmup: SectorCounts,
    production: SectorCounts,
}
impl Segmented {
    pub fn from_topology(
        m: Model,
        permutation: Vec<usize>,
        open: bool,
        burn_in: usize,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        m.validate()?;
        if burn_in == 0 {
            return Err(LatticeQmcError::parameter(
                "continuum",
                "positive burn-in required",
            ));
        }
        let mut seam = vec![0; m.dimensions * m.particles];
        let worm = Worm::initialize(m, permutation, open, rng, &mut seam)?;
        Ok(Self {
            worm,
            cycle_winding: false,
            weighted_swap: false,
            seam,
            remaining: burn_in,
            warmup: SectorCounts::default(),
            production: SectorCounts::default(),
        })
    }
    /// Mix in a symmetric whole-cycle winding attempt on one quarter of steps.
    /// Equivalent to Carlo's `cycle_winding=true`. Select before burn-in.
    #[must_use]
    pub fn with_cycle_winding(mut self) -> Self {
        self.cycle_winding = true;
        self
    }
    /// Bias swap partners towards nearby free connections in either sector.
    /// Equivalent to Carlo's `weighted_swap=true`. Select before burn-in.
    /// Can be combined with [Self::with_cycle_winding].
    #[must_use]
    pub fn with_weighted_swap(mut self) -> Self {
        self.weighted_swap = true;
        self
    }
    pub fn is_open(&self) -> bool {
        self.worm.path.open
    }
    pub fn counts(&self) -> SectorCounts {
        self.production
    }
    pub fn condensate_fraction(&self) -> Option<f64> {
        self.production
            .normalize(self.production.open as f64 / self.worm.model.bias)
    }
    /// No measurements during burn-in or after a burn-in without a round trip.
    pub fn measurement(&self) -> Option<&Worm> {
        (self.production.open != 0 || self.production.closed != 0).then_some(&self.worm)
    }
    pub fn step(&mut self, rng: &mut impl Rng) -> bool {
        self.advance(rng, true)
    }
    fn advance(&mut self, rng: &mut impl Rng, sampling: bool) -> bool {
        let was = self.worm.path.open;
        let accepted = self.propose(rng);
        self.record_step(was, accepted, sampling)
    }
    fn record_step(&mut self, was: bool, accepted: bool, sampling: bool) -> bool {
        self.worm.accepted = accepted;
        let open = self.worm.path.open;
        if self.remaining > 0 {
            self.remaining -= 1;
            self.warmup.record(was, open);
        } else if sampling && self.warmup.switches >= 2 {
            self.production.record(was, open);
        }
        accepted
    }
    fn propose(&mut self, rng: &mut impl Rng) -> bool {
        let m = self.worm.model;
        let (n, d, s) = (m.particles, m.dimensions, m.slices);
        let var = 2. * (m.lambda * m.beta) / s as f64;
        let old = &self.worm.path;
        let mut p = old.clone();
        let mut seam = self.seam.clone();
        if self.cycle_winding && rng.random_bool(0.25) {
            // Keep the local kernel's mixture weight identical in both sectors.
            if p.open {
                return false;
            }
            let ratio = winding::shift(m, &mut p, &mut seam, rng);
            return self.accept(p, seam, ratio, rng);
        }
        let i = rng.random_range(0..n);
        let mut log_ratio = 0.;
        let kind = rng.random_range(0..10);
        if kind < 2 {
            // A fixed-image conditional at t=0. The open start has no incoming link.
            let prev = p.permutation.iter().position(|&j| j == i).unwrap();
            for a in 0..d {
                let x = p.beads[(n + i) * d + a];
                let y = p.beads[((s - 1) * n + prev) * d + a] - seam[i * d + a] as f64 * m.length;
                p.beads[i * d + a] = if i == 0 && p.open {
                    x + var.sqrt() * gaussian(rng)
                } else {
                    (x + y) * 0.5 + (var * 0.5).sqrt() * gaussian(rng)
                };
            }
        } else if kind < 6 && s > 2 {
            let last = rng.random_range(2..s);
            let first = rng.random_range(0..last - 1);
            for a in 0..d {
                let target = p.beads[(last * n + i) * d + a];
                bridge(
                    &mut p.beads[i * d + a..],
                    n * d,
                    first,
                    last,
                    Some(target),
                    var,
                    rng,
                );
            }
        } else {
            log_ratio = self.propose_tails(&mut p, &mut seam, i, kind, var, rng);
        }
        self.accept(p, seam, log_ratio, rng)
    }

    fn propose_tails(
        &self,
        p: &mut Path,
        seam: &mut [i64],
        mut i: usize,
        kind: i32,
        var: f64,
        rng: &mut impl Rng,
    ) -> f64 {
        let m = self.worm.model;
        let (n, d, s) = (m.particles, m.dimensions, m.slices);
        let mut log_ratio = 0.;
        let mut other = None;
        if kind == 6 {
            i = p.permutation.iter().position(|&j| j == 0).unwrap();
            p.open = !p.open;
        } else if kind == 7 && n > 1 && !self.weighted_swap {
            let j = (i + rng.random_range(1..n)) % n;
            p.permutation.swap(i, j);
            other = Some(j);
        }
        let links = if rng.random_bool(0.8) {
            rng.random_range(1..=s.min(4))
        } else {
            s
        };
        let first = s - links;
        if kind == 7 && n > 1 && self.weighted_swap {
            let (j, correction) = swap::propose(m, p, first, i, rng);
            other = Some(j);
            log_ratio += correction;
        }
        // Choose the same source(s) and length in reverse. Each integrated
        // closed tail contributes V*K/q(image); a free end contributes bias.
        for src in std::iter::once(i).chain(other) {
            let dest = p.permutation[src];
            let cut = p.open && dest == 0;
            for a in 0..d {
                let start = p.beads[(first * n + src) * d + a];
                let idx = dest * d + a;
                seam[idx] = if cut {
                    0
                } else {
                    ((start - p.beads[idx]) / m.length).round() as i64 + image(rng)
                };
                let end = (!cut).then(|| p.beads[idx] + m.length * seam[idx] as f64);
                let x = bridge(&mut p.beads[src * d + a..], n * d, first, s, end, var, rng);
                if cut {
                    p.end[a] = x;
                }
            }
            log_ratio += tail_mass(m, p, seam, src, first)
                - tail_mass(m, &self.worm.path, &self.seam, src, first);
        }
        log_ratio
    }
    fn accept(
        &mut self,
        mut p: Path,
        seam: Vec<i64>,
        mut log_ratio: f64,
        rng: &mut impl Rng,
    ) -> bool {
        let m = self.worm.model;
        let (n, d, s) = (m.particles, m.dimensions, m.slices);
        let var = 2. * (m.lambda * m.beta) / s as f64;
        let v = m.potential(&p);
        log_ratio -= m.beta * (v - self.worm.potential);
        if log_ratio.is_nan() || rng.random::<f64>().ln() >= log_ratio {
            return false;
        }
        if !p.open {
            p.winding.fill(0);
            let mut sq = 0.;
            for (x, y) in p.beads.iter().zip(&p.beads[n * d..]) {
                sq += (x - y).powi(2) / var;
            }
            for (src, &dest) in p.permutation.iter().enumerate() {
                for a in 0..d {
                    let idx = dest * d + a;
                    p.winding[a] += seam[idx];
                    let delta = p.beads[idx] + m.length * seam[idx] as f64
                        - p.beads[((s - 1) * n + src) * d + a];
                    sq += delta.powi(2) / var;
                }
            }
            p.kinetic = (p.beads.len() as f64 - sq) / (2. * m.beta);
        }
        self.seam = seam;
        self.worm.path = p;
        self.worm.potential = v;
        true
    }
}

// Full support around the nearest image, q(0)=15/16, q(±k)=2^(-5-k).
fn image(rng: &mut impl Rng) -> i64 {
    if rng.random_range(0..16) != 0 {
        return 0;
    }
    let mut k = 1;
    while rng.random() {
        k += 1;
    }
    if rng.random() {
        k
    } else {
        -k
    }
}
fn tail_mass(m: Model, p: &Path, seam: &[i64], src: usize, first: usize) -> f64 {
    let dest = p.permutation[src];
    if p.open && dest == 0 {
        return m.bias.ln();
    }
    let var = 2. * (m.lambda * m.beta) * ((m.slices - first) as f64 / m.slices as f64);
    let d = m.dimensions;
    let mut log_mass = 0.;
    for a in 0..d {
        let idx = dest * d + a;
        let dx = p.beads[(first * m.particles + src) * d + a] - p.beads[idx];
        let k = (seam[idx] - (dx / m.length).round() as i64).abs();
        let log_q = if k == 0 {
            (15_f64 / 16.).ln()
        } else {
            -(5. + k as f64) * LN_2
        };
        let r = dx - m.length * seam[idx] as f64;
        log_mass += m.length.ln() - 0.5 * (TAU.ln() + var.ln() + r * r / var) - log_q;
    }
    log_mass
}
fn bridge(
    beads: &mut [f64],
    stride: usize,
    first: usize,
    last: usize,
    end: Option<f64>,
    var: f64,
    rng: &mut impl Rng,
) -> f64 {
    let mut x = beads[first * stride];
    for t in first + 1..=last {
        let left = (last + 1 - t) as f64;
        if let Some(y) = end {
            if t == last {
                return y;
            }
            x += (y - x) / left + (var * (1. - 1. / left)).sqrt() * gaussian(rng);
        } else {
            x += var.sqrt() * gaussian(rng);
        }
        if t < last {
            beads[t * stride] = x;
        }
    }
    x
}
