//! Canonical equal-time worm on a D-dimensional torus (D = 1..=3).
//!
//! A permutation joins the N strands at beta. In G, the link arriving at
//! particle zero ends at an independent coordinate instead. Global staging
//! resamples both ends, all images and all interior beads on every proposal.
//! Use [`Segmented`] when global refreshes freeze. Check independent chains,
//! sector transitions and winding statistics before interpreting ratios.
//!
//! ```
//! use qmc_rs::lattice::pimc::continuum::{Model, Worm};
//! use rand::SeedableRng;
//! let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(42);
//! let model = Model { particles: 2, slices: 8, dimensions: 1, length: 4.,
//!     beta: 1., lambda: 1., spring: 0., bias: 1. };
//! let mut worm = Worm::new(model, &mut rng)?;
//! worm.step(&mut rng);
//! # Ok::<(), qmc_rs::lattice::LatticeQmcError>(())
//! ```

mod mc;
mod segmented;
use crate::lattice::LatticeQmcError;
use rand::{distr::Open01, Rng, RngExt};
pub use segmented::biased::{WindingBiased, WindingSample, WindingSums};
pub use segmented::{SectorCounts, Segmented};
use std::f64::consts::{PI, TAU};

/// H = -lambda sum_i Laplacian_i + spring/2 sum_{i<j} |r_ij|min².
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Model {
    pub particles: usize,
    pub slices: usize,
    pub dimensions: usize,
    /// Side of the periodic cube.
    pub length: f64,
    pub beta: f64,
    /// hbar²/(2m).
    pub lambda: f64,
    /// Minimum-image harmonic pair coupling. Zero gives the ideal gas.
    pub spring: f64,
    /// Dimensionless G-sector multiplier, with endpoint measure dr/V.
    pub bias: f64,
}

impl Model {
    fn validate(&self) -> Result<(), LatticeQmcError> {
        let invalid = |s| LatticeQmcError::parameter("continuum", s);
        if !(1..=3).contains(&self.dimensions)
            || !(1..=1024).contains(&self.particles)
            || self.slices < 2
            || self.particles.saturating_mul(self.slices) > 1_000_000
        {
            return Err(invalid("require D=1..3, N=1..1024, M>=2 and NM<=1000000"));
        }
        if [self.length, self.beta, self.lambda, self.bias]
            .iter()
            .any(|x| !x.is_normal() || *x <= 0.)
            || self.spring < 0.
            || !self.spring.is_finite()
        {
            return Err(invalid(
                "require finite positive L, beta, lambda and bias, nonnegative spring",
            ));
        }
        let l2 = self.length * self.length;
        let width = self.lambda * self.beta / l2;
        // Bound the intermediate variance, winding displacements and energy
        // sums too. A finite dimensionless width alone does not guarantee this.
        if !l2.is_normal()
            || !(self.lambda * self.beta / self.slices as f64).is_normal()
            || !(l2 * 1e12).is_finite()
            || !(1e9 / self.beta).is_finite()
            || !(2. * self.beta).is_finite()
            || !(16. / self.bias).is_finite()
            || !(1e-12..=100.).contains(&width)
            || width * self.particles as f64 > 1000.
            || !(self.beta * self.spring * l2 * (self.particles as f64).powi(2)).is_finite()
            || !(self.spring * l2 * (self.particles as f64).powi(2)).is_finite()
        {
            return Err(invalid(
                "invalid action scale or image sum outside supported range",
            ));
        }
        Ok(())
    }

    fn distance(&self, x: f64) -> f64 {
        x - self.length * (x / self.length).round()
    }

    fn slice_energy(&self, slice: &[f64], end: Option<&[f64]>) -> f64 {
        let d = self.dimensions;
        let mut sum = 0.;
        for (i, x) in slice.chunks_exact(d).enumerate() {
            let x = if i == 0 { end.unwrap_or(x) } else { x };
            for y in slice[(i + 1) * d..].chunks_exact(d) {
                for (a, b) in x.iter().zip(y) {
                    sum += self.distance(a - b).powi(2);
                }
            }
        }
        self.spring * 0.5 * sum
    }

    // Symmetric primitive action. At a cut the endpoints carry half weight each.
    fn potential(&self, path: &Path) -> f64 {
        if self.spring == 0. {
            return 0.;
        }
        let mut slices = path.beads.chunks_exact(self.particles * self.dimensions);
        let first = slices.next().expect("validated slices");
        // Scale before summing when M times the energy could overflow.
        let scale = self.slices as f64;
        let mut total = self.slice_energy(first, None);
        if path.open {
            total = 0.5 * (total + self.slice_energy(first, Some(&path.end)));
        }
        total /= scale;
        for slice in slices {
            total += self.slice_energy(slice, None) / scale;
        }
        total
    }
}

/// Beads ordered by slice, particle, axis. Coordinates are lifted along each
/// permutation cycle so the kinetic links retain their periodic images.
#[derive(Clone, Debug, PartialEq)]
pub struct Path {
    beads: Vec<f64>,
    permutation: Vec<usize>,
    open: bool,
    end: Vec<f64>,
    winding: Vec<i64>,
    kinetic: f64,
}
impl Path {
    pub fn beads(&self) -> &[f64] {
        &self.beads
    }
    pub fn permutation(&self) -> &[usize] {
        &self.permutation
    }
    pub fn winding(&self) -> Option<&[i64]> {
        (!self.open).then_some(&self.winding)
    }
    pub fn endpoints(&self) -> Option<(&[f64], &[f64])> {
        self.open
            .then_some((&self.beads[..self.end.len()], &self.end))
    }
    /// Thermodynamic estimator of total kinetic energy. Variance grows with M.
    pub fn kinetic(&self) -> Option<f64> {
        (!self.open).then_some(self.kinetic)
    }
}

/// One-axis closed free heat kernel for a cycle of k strands.
struct Images {
    cumulative: Vec<f64>,
    log_trace: f64,
}
impl Images {
    fn new(m: &Model, k: usize) -> Self {
        let a = m.length.powi(2) / (4. * (m.lambda * m.beta) * k as f64);
        // Omitted individual weights below exp(-45), relative to w=0.
        let mut cumulative = vec![1.];
        let mut sum = 1.;
        for w in 1..=((45. / a).sqrt() as usize) {
            sum += 2. * (-a * (w * w) as f64).exp();
            cumulative.push(sum);
        }
        for p in &mut cumulative {
            *p /= sum;
        }
        Self {
            cumulative,
            log_trace: (sum * (a / PI).sqrt()).ln(),
        }
    }
    fn draw(&self, rng: &mut impl Rng) -> i64 {
        let u = rng.random::<f64>();
        let w = self.cumulative.partition_point(|p| *p <= u) as i64;
        if rng.random() {
            w
        } else {
            -w
        }
    }
}

fn gaussian(rng: &mut impl Rng) -> f64 {
    let u: f64 = rng.sample(Open01);
    (-2. * u.ln()).sqrt() * (TAU * rng.random::<f64>()).cos()
}

fn cycles(permutation: &[usize], mut visit: impl FnMut(usize, usize)) {
    let mut seen = vec![false; permutation.len()];
    for start in 0..permutation.len() {
        if seen[start] {
            continue;
        }
        let mut i = start;
        let mut k = 0;
        while !seen[i] {
            seen[i] = true;
            k += 1;
            i = permutation[i];
        }
        visit(start, k);
    }
}

/// Draw a complete free conditional path. A cut cycle is a free walk with
/// unit integrated weight, while a loop is a mixture of Brownian bridges.
fn stage(m: &Model, images: &[Images], p: &mut Path, rng: &mut impl Rng, seam: &mut [i64]) {
    let d = m.dimensions;
    let variance = 2. * (m.lambda * m.beta) / m.slices as f64;
    let mut squares = 0.;
    p.winding.fill(0);
    p.end.fill(0.);
    cycles(&p.permutation, |start, k| {
        let cut = p.open && start == 0;
        let links = m.slices * k;
        for axis in 0..d {
            let mut x = m.length * rng.random::<f64>();
            let mut target = x;
            if !cut {
                let w = images[k - 1].draw(rng);
                p.winding[axis] += w;
                if !seam.is_empty() {
                    seam[start * d + axis] = w;
                }
                target += m.length * w as f64;
            }
            let mut i = start;
            for j in 0..links {
                let t = j % m.slices;
                p.beads[(t * m.particles + i) * d + axis] = x;
                let left = (links - j) as f64;
                let next = if cut {
                    x + variance.sqrt() * gaussian(rng)
                } else if j + 1 == links {
                    target
                } else {
                    x + (target - x) / left + (variance * (1. - 1. / left)).sqrt() * gaussian(rng)
                };
                squares += (next - x).powi(2) / variance;
                x = next;
                if t + 1 == m.slices {
                    i = p.permutation[i];
                }
            }
            if cut {
                p.end[axis] = x;
            }
        }
    });
    p.kinetic = ((d * m.particles * m.slices) as f64 - squares) / (2. * m.beta);
}

/// Extended ensemble with a single tagged equal-time worm.
pub struct Worm {
    model: Model,
    images: Vec<Images>,
    path: Path,
    potential: f64,
    accepted: bool,
}
impl Worm {
    pub fn new(model: Model, rng: &mut impl Rng) -> Result<Self, LatticeQmcError> {
        model.validate()?;
        Self::from_topology(model, (0..model.particles).collect(), false, rng)
    }
    /// Stage a free path from a chosen permutation and sector for independent
    /// convergence checks. Interacting runs still require thermalization.
    pub fn from_topology(
        model: Model,
        permutation: Vec<usize>,
        open: bool,
        rng: &mut impl Rng,
    ) -> Result<Self, LatticeQmcError> {
        Self::initialize(model, permutation, open, rng, &mut [])
    }
    fn initialize(
        model: Model,
        permutation: Vec<usize>,
        open: bool,
        rng: &mut impl Rng,
        seam: &mut [i64],
    ) -> Result<Self, LatticeQmcError> {
        model.validate()?;
        let mut seen = vec![false; model.particles];
        if permutation.len() != model.particles
            || permutation
                .iter()
                .any(|&i| i >= seen.len() || std::mem::replace(&mut seen[i], true))
        {
            return Err(LatticeQmcError::parameter(
                "continuum",
                "invalid initial permutation",
            ));
        }
        let images: Vec<_> = (1..=model.particles)
            .map(|k| Images::new(&model, k))
            .collect();
        let mut path = Path {
            beads: vec![0.; model.particles * model.slices * model.dimensions],
            permutation,
            open,
            end: vec![0.; model.dimensions],
            winding: vec![0; model.dimensions],
            kinetic: 0.,
        };
        stage(&model, &images, &mut path, rng, seam);
        let potential = model.potential(&path);
        Ok(Self {
            model,
            images,
            path,
            potential,
            accepted: false,
        })
    }
    pub fn model(&self) -> &Model {
        &self.model
    }
    pub fn path(&self) -> &Path {
        &self.path
    }
    /// Closed-sector total potential energy, averaged over slices.
    pub fn potential(&self) -> Option<f64> {
        (!self.path.open).then_some(self.potential)
    }
    pub fn superfluid_fraction(&self) -> Option<f64> {
        let m = &self.model;
        let w2 = self
            .path
            .winding()?
            .iter()
            .map(|&w| (w as f64).powi(2))
            .sum::<f64>();
        Some(
            w2 * m.length.powi(2)
                / (2. * (m.lambda * m.beta) * (m.particles * m.dimensions) as f64),
        )
    }
    /// Signed minimum-image end minus start in G.
    pub fn displacement(&self) -> Option<Vec<f64>> {
        let (start, end) = self.path.endpoints()?;
        Some(
            end.iter()
                .zip(start)
                .map(|(b, a)| self.model.distance(b - a))
                .collect(),
        )
    }
    /// Numerator for the volume average of g1(r)=rho1(r)/(N/V) over a
    /// displacement region. Divide its sample sum by the closed count and
    /// the region's volume fraction. For the full box this gives N0/N.
    pub fn g1_numerator(&self, region: impl FnOnce(&[f64]) -> bool) -> f64 {
        if self.displacement().is_some_and(|r| region(&r)) {
            self.model.bias.recip()
        } else {
            0.
        }
    }
    fn log_mass(&self, p: &Path) -> f64 {
        let mut mass = 0.;
        cycles(&p.permutation, |start, k| {
            mass += if p.open && start == 0 {
                self.model.bias.ln()
            } else {
                self.model.dimensions as f64 * self.images[k - 1].log_trace
            };
        });
        mass
    }
    /// Symmetric open/close, exchange (also in G), or pure refresh proposal.
    /// The conditional free density cancels, leaving the integrated cycle
    /// masses and the primitive interaction action in the Hastings ratio.
    pub fn step(&mut self, rng: &mut impl Rng) -> bool {
        let mut next = self.path.clone();
        let n = self.model.particles;
        match rng.random_range(0..3) {
            0 => next.open = !next.open,
            1 if n > 1 => {
                let i = rng.random_range(0..n);
                let j = (i + rng.random_range(1..n)) % n;
                next.permutation.swap(i, j);
            }
            _ => {}
        }
        stage(&self.model, &self.images, &mut next, rng, &mut []);
        let v = self.model.potential(&next);
        let ratio = self.log_mass(&next)
            - self.log_mass(&self.path)
            - self.model.beta * (v - self.potential);
        self.accepted = rng.random::<f64>().ln() < ratio;
        if self.accepted {
            self.path = next;
            self.potential = v;
        }
        self.accepted
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_image_tail_and_winding_moment() {
        let m = Model {
            particles: 10,
            dimensions: 3,
            slices: 16,
            length: 4.,
            lambda: 1.,
            beta: 1600.,
            bias: 1.5,
            spring: 0.,
        };
        for k in [1, 10] {
            let images = Images::new(&m, k);
            let last = images.cumulative.len() - 1;
            let a = 0.0025 / k as f64;
            let weight = |w: usize| 2. * (-a * (w * w) as f64).exp();
            let tail = (last + 1..=2000).map(weight).sum::<f64>();
            let mut prev = 0.;
            let mut moment = 0.;
            for (w, &p) in images.cumulative.iter().enumerate() {
                assert!(p >= prev);
                moment += (w * w) as f64 * (p - prev);
                prev = p;
            }
            // At this width the first nonzero momentum mode is below underflow.
            println!(
                "k={k} last={last} tail={tail:e} log_z={} w2={moment}",
                images.log_trace
            );
            assert_eq!(prev, 1.);
            assert!(tail < 1e-18 && images.log_trace.abs() < 1e-13);
            assert!((2. * a * moment - 1.).abs() < 1e-12);
        }
    }
}
