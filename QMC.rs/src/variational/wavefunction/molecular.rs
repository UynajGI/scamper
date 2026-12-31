//! Small molecular neural Slater–Jastrow states. Spin-up electrons first.
//! Each orbital is exp(−α|x|²) tanh(b+w·x), x=r−R. A shared hidden unit
//! adds u tanh(v|r_i−r_j|²+b_pair) to the log amplitude for each pair.
//! Nodes depend on the trainable orbital weights. Derivatives at nodes are undefined.
use super::{
    DeltaLog, GradBuffer, ParamGradBuffer, Point, Positions, VariationalError, WaveFunction,
    WaveFunctionParams,
};
use nalgebra::SMatrix;

const CAP: usize = 4;
type Block = SMatrix<f64, CAP, CAP>;

/// One nucleus-centered orbital with fixed positive Gaussian exponent.
#[derive(Clone, Copy, Debug)]
pub struct NeuralOrbital {
    pub center: Point,
    pub exponent: f64,
    /// Bias followed by the three Cartesian weights.
    pub weights: [f64; 4],
}

fn difference(a: Point, b: Point) -> Point {
    std::array::from_fn(|k| a[k] - b[k])
}
fn squared(x: Point) -> f64 {
    x.iter().map(|v| v * v).sum()
}

impl NeuralOrbital {
    fn features(&self, r: Point) -> (Point, f64, f64) {
        let x = difference(r, self.center);
        let z = self.weights[0]
            + x.iter()
                .zip(&self.weights[1..])
                .map(|(a, b)| a * b)
                .sum::<f64>();
        (x, -self.exponent * squared(x), z.tanh())
    }
}

/// One determinant per spin, at most four electrons per block. Fixed-size
/// stack workspaces keep both full recomputations and proposals allocation-free.
#[derive(Clone, Debug)]
pub struct MolecularNqs {
    orbitals: Vec<NeuralOrbital>,
    up: usize,
    pair: [f64; 3],
}

impl MolecularNqs {
    /// `pair = [u,v,b_pair]`. Empty individual spin blocks are allowed.
    pub fn new(
        mut up: Vec<NeuralOrbital>,
        down: Vec<NeuralOrbital>,
        pair: [f64; 3],
    ) -> Result<Self, VariationalError> {
        let count = up.len();
        if count > CAP || down.len() > CAP || (count == 0 && down.is_empty()) {
            return Err(VariationalError::invalid(
                "orbitals",
                "need 1–8 electrons, at most four per spin",
            ));
        }
        up.extend(down);
        for o in &up {
            VariationalError::require_positive("exponent", o.exponent)?;
            if o.center.iter().chain(&o.weights).any(|x| !x.is_finite()) {
                return Err(VariationalError::invalid(
                    "orbital",
                    "nonfinite center or weight",
                ));
            }
        }
        if pair.iter().any(|x| !x.is_finite()) {
            return Err(VariationalError::invalid("pair", "nonfinite pair weights"));
        }
        Ok(Self {
            orbitals: up,
            up: count,
            pair,
        })
    }

    fn scaled_block(
        orbitals: &[NeuralOrbital],
        offset: usize,
        position: impl Fn(usize) -> Point,
        log: &mut f64,
    ) -> Option<(Block, [f64; CAP])> {
        let mut block = Block::identity();
        let mut scales = [f64::NEG_INFINITY; CAP];
        for i in 0..orbitals.len() {
            let r = position(offset + i);
            // LU roundoff can leave a nonzero pivot for identical same-spin rows.
            if (offset..offset + i).any(|j| position(j) == r) {
                return None;
            }
            for o in orbitals {
                scales[i] = scales[i].max(o.features(r).1);
            }
            *log += scales[i];
            for (j, o) in orbitals.iter().enumerate() {
                let (_, g, t) = o.features(r);
                block[(i, j)] = (g - scales[i]).exp() * t;
            }
        }
        Some((block, scales))
    }

    fn add_pairs(
        &self,
        position: impl Fn(usize) -> Point,
        mut grad: Option<&mut [f64]>,
        mut params: Option<&mut [f64]>,
        mut log: f64,
        mut lap: f64,
    ) -> (f64, f64) {
        let n = self.orbitals.len();
        let [u, v, b] = self.pair;
        for i in 0..n {
            for j in 0..i {
                let d = difference(position(i), position(j));
                let r2 = squared(d);
                let t = (v * r2 + b).tanh();
                let dt = 1. - t * t;
                log += u * t;
                lap += u * v * dt * (12. - 16. * v * r2 * t);
                if let Some(out) = grad.as_deref_mut() {
                    for k in 0..3 {
                        let value = 2. * u * v * dt * d[k];
                        out[3 * i + k] += value;
                        out[3 * j + k] -= value;
                    }
                }
                if let Some(out) = params.as_deref_mut() {
                    out[4 * n] += t;
                    out[4 * n + 1] += u * dt * r2;
                    out[4 * n + 2] += u * dt;
                }
            }
        }
        (log, lap)
    }

    // The row scale cancels against the inverse in derivative contractions.
    // Differentiate the original orbitals, treating the numerical scale as fixed.
    fn evaluate(
        &self,
        cfg: &Positions,
        proposal: Option<(usize, Point)>,
        mut grad: Option<&mut [f64]>,
        mut params: Option<&mut [f64]>,
        laplacian: bool,
    ) -> (f64, f64, f64) {
        let n = self.orbitals.len();
        if cfg.n_particles() != n {
            return (0., f64::NEG_INFINITY, f64::NAN);
        }
        let position = |i| match proposal {
            Some((j, p)) if i == j => p,
            _ => cfg.particle(i),
        };
        let mut sign = 1.;
        let mut log = 0.;
        let mut lap = 0.;
        for range in [0..self.up, self.up..n] {
            if range.is_empty() {
                continue;
            }
            let offset = range.start;
            let orbitals = &self.orbitals[range];
            let Some((block, scales)) = Self::scaled_block(orbitals, offset, position, &mut log)
            else {
                return (0., f64::NEG_INFINITY, f64::NAN);
            };
            let lu = block.lu();
            sign *= lu.p().determinant::<f64>();
            for d in lu.lu_internal().diagonal().iter() {
                if *d == 0. {
                    return (0., f64::NEG_INFINITY, f64::NAN);
                }
                sign *= d.signum();
                log += d.abs().ln();
            }
            if grad.is_none() && params.is_none() && !laplacian {
                continue;
            }
            let Some(inv) = lu.try_inverse() else {
                return (0., f64::NEG_INFINITY, f64::NAN);
            };
            for i in 0..orbitals.len() {
                let mut drift = [0.; 3];
                for (j, o) in orbitals.iter().enumerate() {
                    let (x, g, t) = o.features(position(offset + i));
                    let c = inv[(j, i)] * (g - scales[i]).exp();
                    let dt = 1. - t * t;
                    if let Some(out) = params.as_deref_mut() {
                        let start = 4 * (offset + j);
                        out[start] += c * dt;
                        for k in 0..3 {
                            out[start + k + 1] += c * dt * x[k];
                        }
                    }
                    for k in 0..3 {
                        let a = -2. * o.exponent * x[k];
                        let w = o.weights[k + 1];
                        drift[k] += c * (a * t + w * dt);
                        lap += c * ((a * a - 2. * o.exponent) * t + 2. * w * dt * (a - t * w));
                    }
                }
                lap -= squared(drift);
                if let Some(out) = grad.as_deref_mut() {
                    for k in 0..3 {
                        out[3 * (offset + i) + k] += drift[k];
                    }
                }
            }
        }
        let (log, lap) = self.add_pairs(position, grad, params, log, lap);
        (sign, log, lap)
    }
}

impl WaveFunction for MolecularNqs {
    type Config = Positions;
    fn log_psi(&self, cfg: &Positions) -> f64 {
        self.evaluate(cfg, None, None, None, false).1
    }
    fn sign(&self, cfg: &Positions) -> f64 {
        self.evaluate(cfg, None, None, None, false).0
    }
    fn log_grad(&self, cfg: &Positions, out: &mut GradBuffer) {
        self.evaluate(cfg, None, Some(out.as_mut_slice()), None, false);
    }
    fn log_laplacian(&self, cfg: &Positions) -> f64 {
        self.evaluate(cfg, None, None, None, true).2
    }
    fn n_params(&self) -> usize {
        4 * self.orbitals.len() + 3
    }
    fn log_grad_params(&self, cfg: &Positions, out: &mut ParamGradBuffer) {
        self.evaluate(cfg, None, None, Some(out.as_mut_slice()), false);
    }
    fn update_params(&mut self, delta: &[f64]) {
        for (w, d) in self
            .orbitals
            .iter_mut()
            .flat_map(|o| &mut o.weights)
            .chain(&mut self.pair)
            .zip(delta)
        {
            *w += d;
        }
    }
    fn delta_log(&self, cfg: &Positions, particle: usize, new_pos: &Point) -> DeltaLog {
        DeltaLog {
            log_ratio: self
                .evaluate(cfg, Some((particle, *new_pos)), None, None, false)
                .1
                - self.log_psi(cfg),
        }
    }
    fn commit_move(&mut self, cfg: &mut Positions, particle: usize, new_pos: &Point) {
        cfg.set_particle(particle, *new_pos);
    }
    fn rebuild(&mut self, _cfg: &Positions) {}
}

impl WaveFunctionParams for MolecularNqs {
    fn param_values(&self) -> Vec<f64> {
        self.orbitals
            .iter()
            .flat_map(|o| o.weights)
            .chain(self.pair)
            .collect()
    }
    fn try_set_params(&mut self, values: &[f64]) -> Result<(), VariationalError> {
        if values.len() != self.n_params() || values.iter().any(|v| !v.is_finite()) {
            return Err(VariationalError::invalid(
                "params",
                "expected four weights per orbital and three pair weights, all finite",
            ));
        }
        for (w, v) in self
            .orbitals
            .iter_mut()
            .flat_map(|o| &mut o.weights)
            .chain(&mut self.pair)
            .zip(values)
        {
            *w = *v;
        }
        Ok(())
    }
}
