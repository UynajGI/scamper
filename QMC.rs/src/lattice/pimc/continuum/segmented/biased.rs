use super::{LatticeQmcError, Model, Path, Rng, RngExt, Segmented, Worm};
mod mc;
#[cfg(test)]
mod tests;

fn rare(p: &Path) -> bool {
    !p.open && p.winding.iter().any(|&w| w != 0)
}

/// Samples the segmented measure multiplied by exp(b) on closed nonzero winding.
/// Carlo requires `winding_log_bias` in [0,32] in addition to `burn_in` and
/// the model (whose `bias` still controls G). Check overlap and round trips.
/// Divide sums of WB*Z, WBCondensateG and WBG1Slab* by the simultaneous
/// WBClosed sum, and WBClosed by WBWeight for the physical sector probability.
/// Use paired blocks for errors. Raw sector counts describe the tilted chain only.
pub struct WindingBiased {
    chain: Segmented,
    b: f64,
}

/// One inverse-weighted observation. Open samples have unit weight and zero Z terms.
#[derive(Clone, Copy)]
pub struct WindingSample<'a> {
    worm: &'a Worm,
    pub weight: f64,
    pub closed: f64,
    pub open: f64,
    pub kinetic_z: f64,
    pub potential_z: f64,
    pub superfluid_z: f64,
    pub winding_squared_z: f64,
}
impl WindingSample<'_> {
    pub fn energy_z(&self) -> f64 {
        self.closed * (self.worm.potential + self.worm.path.kinetic().unwrap_or_default())
    }
    /// Topology diagnostic. Weight histogram entries before normalization.
    pub fn permutation(&self) -> &[usize] {
        self.worm.path.permutation()
    }
    /// Divide the accumulated numerator by the matching closed weight.
    pub fn g1_numerator(&self, region: impl FnOnce(&[f64]) -> bool) -> f64 {
        self.weight * self.worm.g1_numerator(region)
    }
}

/// Paired sums for direct callers. Start a fresh accumulator for each block.
#[derive(Default, Clone, Copy, Debug)]
pub struct WindingSums {
    closed: f64,
    flow: f64,
    w2: f64,
}
impl WindingSums {
    pub fn record(&mut self, v: &WindingSample<'_>) {
        self.closed += v.closed;
        self.flow += v.superfluid_z;
        self.w2 += v.winding_squared_z;
    }
    fn ratio(&self, x: f64) -> Option<f64> {
        let y = x / self.closed;
        (self.closed > 0. && self.closed.is_finite() && y.is_finite()).then_some(y)
    }
    pub fn superfluid_fraction(&self) -> Option<f64> {
        self.ratio(self.flow)
    }
    pub fn winding_squared(&self) -> Option<f64> {
        self.ratio(self.w2)
    }
}
impl WindingBiased {
    fn validate_bias(b: f64) -> Result<(), LatticeQmcError> {
        // Keep exp(-b) above the resolution of the outer uniform draw.
        if !(0.0..=32.).contains(&b) {
            return Err(LatticeQmcError::parameter(
                "continuum",
                "require winding_log_bias in [0,32]",
            ));
        }
        Ok(())
    }
    pub fn from_topology(
        m: Model,
        permutation: Vec<usize>,
        open: bool,
        burn_in: usize,
        b: f64,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        Self::validate_bias(b)?;
        Ok(Self {
            chain: Segmented::from_topology(m, permutation, open, burn_in, rng)?,
            b,
        })
    }
    pub fn is_open(&self) -> bool {
        self.chain.is_open()
    }
    /// Occupancy diagnostic for the boosted sector.
    pub fn is_rare(&self) -> bool {
        rare(&self.chain.worm.path)
    }
    pub fn measurement(&self) -> Option<WindingSample<'_>> {
        let worm = self.chain.measurement()?;
        let weight = if self.is_rare() { (-self.b).exp() } else { 1. };
        let open = f64::from(self.is_open());
        let w2 = worm
            .path
            .winding()
            .map_or(0., |w| w.iter().map(|&x| (x as f64).powi(2)).sum::<f64>());
        Some(WindingSample {
            worm,
            weight,
            open,
            closed: weight - open,
            kinetic_z: weight * worm.path.kinetic().unwrap_or_default(),
            potential_z: weight * worm.potential().unwrap_or_default(),
            superfluid_z: weight * worm.superfluid_fraction().unwrap_or_default(),
            winding_squared_z: weight * w2,
        })
    }
    pub fn step(&mut self, rng: &mut impl Rng) -> bool {
        self.step_diagnostics(rng).0
    }
    /// Returns (accepted, selected kink branch), including null attempts in G.
    pub fn step_diagnostics(&mut self, rng: &mut impl Rng) -> (bool, bool) {
        self.advance(rng, true)
    }
    fn advance(&mut self, rng: &mut impl Rng, sampling: bool) -> (bool, bool) {
        let was = self.is_open();
        let kink = rng.random_bool(0.25);
        let ok = if kink {
            !was && self.kink(rng)
        } else {
            // The base kernel is reversible for the untilted target. Only a departure
            // from the boosted set needs an extra veto, before recording this step.
            let saved = self.is_rare().then(|| {
                (
                    self.chain.worm.path.clone(),
                    self.chain.seam.clone(),
                    self.chain.worm.potential,
                )
            });
            let mut accepted = self.chain.propose(rng);
            if let Some((p, s, v)) = saved {
                if !self.is_rare() && rng.random::<f64>().ln() >= -self.b {
                    self.chain.worm.path = p;
                    self.chain.seam = s;
                    self.chain.worm.potential = v;
                    accepted = false;
                }
            }
            accepted
        };
        self.chain.record_step(was, ok, sampling);
        (ok, kink)
    }
    fn kink(&mut self, r: &mut impl Rng) -> bool {
        let m = self.chain.worm.model;
        let k = Kink {
            m,
            axis: r.random_range(0..m.dimensions),
            sign: if r.random() { 1 } else { -1 },
        };
        let path = &self.chain.worm.path;
        let q = k.weights(path, &self.chain.seam);
        let mut u = r.random::<f64>() * q.iter().sum::<f64>();
        let idx = q
            .iter()
            .position(|v| {
                u -= v;
                u <= 0.
            })
            .unwrap_or(q.len() - 1);
        let (p, s, log) = k.translate(path, &self.chain.seam, idx, self.b, &q);
        self.chain.accept(p, s, log, r)
    }
}

#[derive(Clone, Copy)]
struct Kink {
    m: Model,
    axis: usize,
    sign: i64,
}
impl Kink {
    fn next(&self, p: &Path, j: usize) -> usize {
        let n = self.m.particles;
        if j + n < self.m.slices * n {
            j + n
        } else {
            p.permutation[j % n]
        }
    }
    fn delta(&self, p: &Path, s: &[i64], j: usize) -> f64 {
        let k = self.next(p, j);
        let d = self.m.dimensions;
        let a = self.axis;
        p.beads[d * k + a] - p.beads[d * j + a]
            + if k < self.m.particles {
                self.m.length * s[d * k + a] as f64
            } else {
                0.
            }
    }
    // Five signed links around a candidate centre favour removable kinks.
    // Bound the proposal scores on extreme paths in BOTH directions.
    fn weights(&self, p: &Path, s: &[i64]) -> Vec<f64> {
        let count = self.m.particles * self.m.slices;
        if p.winding[self.axis] == 0 {
            return vec![1.; count];
        }
        (0..count)
            .map(|mut j| {
                let mut x = 0.;
                for _ in 0..5 {
                    x += self.delta(p, s, j);
                    j = self.next(p, j);
                }
                (-16. / self.m.length * self.sign as f64 * x)
                    .clamp(-300., 300.)
                    .exp()
            })
            .collect()
    }
    // The same anchor and opposite sign invert this unit-Jacobian translation.
    // Exactly M links cross one seam, even on a nontrivial exchange cycle.
    fn translate(
        &self,
        old: &Path,
        seam: &[i64],
        idx: usize,
        b: f64,
        q: &[f64],
    ) -> (Path, Vec<i64>, f64) {
        let m = self.m;
        let n = m.particles;
        let a = self.axis;
        let mut p = old.clone();
        let mut s = seam.to_vec();
        let center = (m.slices - 1) / 2;
        let mut j = idx;
        for _ in 0..2 {
            j = self.next(old, j);
        }
        for _ in 0..center {
            j = if j >= n {
                j - n
            } else {
                (m.slices - 1) * n + p.permutation.iter().position(|&i| i == j).unwrap()
            };
        }
        let shape = |k: usize| (-(k.abs_diff(center) as f64) * (n as f64).sqrt() / 8.).exp();
        let norm = (0..m.slices).map(shape).sum::<f64>();
        let mut shift = 0.;
        let mut log = 0.;
        let coeff = m.slices as f64 / (4. * (m.lambda * m.beta));
        for k in 0..m.slices {
            let dx = m.length * self.sign as f64 * shape(k) / norm;
            let x = self.delta(old, seam, j);
            log -= coeff * dx * (2. * x + dx);
            shift += dx;
            j = self.next(old, j);
            if j < n {
                s[m.dimensions * j + a] += self.sign;
                shift -= m.length * self.sign as f64;
            }
            if k + 1 < m.slices {
                p.beads[m.dimensions * j + a] += shift;
            }
        }
        p.winding[a] += self.sign;
        let rev = Self {
            sign: -self.sign,
            ..*self
        }
        .weights(&p, &s);
        log += (rev[idx] / rev.iter().sum::<f64>()).ln() - (q[idx] / q.iter().sum::<f64>()).ln()
            + b * (f64::from(rare(&p)) - f64::from(rare(old)));
        (p, s, log)
    }
}
