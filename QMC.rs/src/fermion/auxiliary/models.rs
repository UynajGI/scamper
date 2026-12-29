use super::{AuxiliaryModel, FieldError};
use crate::fermion::HubbardModel;
use nalgebra::{DMatrix, DVector};
use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;

// The dense hopping builder stores one amplitude per unordered pair.
pub(super) fn validate_graph(base: &HubbardModel) -> Result<(), FieldError> {
    let mut pairs = std::collections::HashSet::new();
    for edge in base.graph().edges() {
        if edge.weight != 1. || !pairs.insert((edge.source, edge.target)) {
            return Err(FieldError::Invalid);
        }
    }
    Ok(())
}

fn binary(x: &[f64], size: usize) -> Result<f64, FieldError> {
    if x.len() != size || x.iter().any(|s| s.abs() != 1.) {
        return Err(FieldError::Invalid);
    }
    Ok(0.)
}
fn flip(x: &mut [f64], rng: &mut Xoshiro256PlusPlus) -> f64 {
    // Lazy flip also mixes the exactly free (all moves accepted) limit.
    if rng.random::<bool>() {
        x[rng.random_range(0..x.len())] *= -1.;
    }
    0.
}
impl AuxiliaryModel for HubbardModel {
    fn sites(&self) -> usize {
        self.site_count()
    }
    fn steps(&self) -> usize {
        self.slices()
    }
    fn action(&self, x: &[f64]) -> Result<f64, FieldError> {
        validate_graph(self)?;
        binary(x, self.field_count())
    }
    fn blocks(&self, x: &[f64], l: usize) -> [DMatrix<f64>; 2] {
        let n = self.sites();
        let h = DMatrix::from_row_slice(n, n, self.half_hop().data());
        [1., -1.].map(|spin| {
            let mut b = h.clone();
            for i in 0..n {
                b.column_mut(i)
                    .scale_mut((spin * self.lambda() * x[l * n + i]).exp());
            }
            b * &h
        })
    }
    fn propose(&self, x: &mut [f64], rng: &mut Xoshiro256PlusPlus) -> f64 {
        flip(x, rng)
    }
    fn identity(&self) -> String {
        format!(
            "Hirsch/{:?}/{:?}/{:?}/{:?}/{:?}/{}",
            self.graph(),
            self.hopping(),
            self.interaction(),
            self.chemical_potential(),
            self.beta(),
            self.steps()
        )
    }
}

/// Linear optical SSH and shifted Holstein on a free Hubbard lattice.
/// SSH uses CSR edge directions unless overridden by [`Self::with_ssh_bond_directions`].
#[derive(Clone, Debug)]
pub struct Phonons {
    base: HubbardModel,
    mass: f64,
    omega: f64,
    ssh: f64,
    ssh_bonds: Option<Vec<(usize, usize)>>,
    holstein: f64,
    noise: DMatrix<f64>,
}
impl Phonons {
    pub fn new(
        base: HubbardModel,
        mass: f64,
        omega: f64,
        ssh: f64,
        holstein: f64,
    ) -> Result<Self, FieldError> {
        validate_graph(&base)?;
        if base.interaction() != 0.
            || mass <= 0.
            || omega <= 0.
            || ![mass, omega, ssh, holstein].iter().all(|v| v.is_finite())
        {
            return Err(FieldError::Invalid);
        }
        let l = base.slices();
        let dt = base.delta_tau();
        let mut q = DMatrix::identity(l, l) * (mass * omega * omega * dt);
        for i in 0..l {
            let j = (i + 1) % l;
            q[(i, i)] += mass / dt;
            q[(j, j)] += mass / dt;
            q[(i, j)] -= mass / dt;
            q[(j, i)] -= mass / dt;
        }
        // Q=L L^T, hence L^-T times white noise has covariance Q^-1.
        let noise = q
            .cholesky()
            .ok_or(FieldError::Numerical)?
            .l()
            .transpose()
            .try_inverse()
            .ok_or(FieldError::Numerical)?;
        if !noise.iter().all(|v| v.is_finite()) {
            return Err(FieldError::Numerical);
        }
        Ok(Self {
            base,
            mass,
            omega,
            ssh,
            ssh_bonds: None,
            holstein,
            noise,
        })
    }

    /// Supply every graph bond exactly once, in any order. A pair `(i, j)`
    /// sets the symmetric hopping to `t - ssh * (x[j] - x[i])`.
    pub fn with_ssh_bond_directions(
        mut self,
        directions: impl AsRef<[(usize, usize)]>,
    ) -> Result<Self, FieldError> {
        let edges = self.base.graph().edges();
        let directions = directions.as_ref();
        if directions.len() != edges.len() {
            return Err(FieldError::Invalid);
        }
        let mut bonds = directions.to_vec();
        let endpoints = |&(i, j): &(usize, usize)| (i.min(j), i.max(j));
        bonds.sort_unstable_by_key(endpoints);
        if !bonds
            .iter()
            .map(endpoints)
            .eq(edges.iter().map(|e| (e.source, e.target)))
        {
            return Err(FieldError::Invalid);
        }
        self.ssh_bonds = bonds.iter().any(|(i, j)| i > j).then_some(bonds);
        Ok(self)
    }

    fn harmonic(&self, x: &[f64]) -> f64 {
        let dt = self.base.delta_tau();
        let n = self.sites();
        x.iter()
            .enumerate()
            .map(|(i, &v)| {
                let diff = v - x[(i + n) % x.len()];
                self.mass * 0.5 * (diff * diff / dt + dt * (self.omega * v).powi(2))
            })
            .sum()
    }
    /// Warm-up only. Pass an equilibrated block mean, target particles/site
    /// and a positive gain in energy units. Freeze μ before production.
    pub fn retune(&self, mean: f64, target: f64, gain: f64) -> Result<Self, FieldError> {
        if !(0.0..=2.).contains(&mean)
            || !(0.0..2.).contains(&target)
            || target == 0.
            || !gain.is_finite()
            || gain <= 0.
        {
            return Err(FieldError::Invalid);
        }
        self.with_mu(self.chemical_potential() + gain * (target - mean))
    }

    /// Change only the chemical potential, preserving SSH bond directions.
    pub fn with_mu(&self, mu: f64) -> Result<Self, FieldError> {
        let b = &self.base;
        let base = HubbardModel::new(b.graph().clone(), b.hopping(), 0., mu, b.beta(), b.slices())
            .map_err(|_| FieldError::Invalid)?;
        Ok(Self {
            base,
            ..self.clone()
        })
    }
    pub fn chemical_potential(&self) -> f64 {
        self.base.chemical_potential()
    }
}
pub(super) fn kinetic(
    base: &HubbardModel,
    onsite: impl Fn(usize) -> f64,
    bond: impl Fn(usize, usize, usize) -> f64,
) -> DMatrix<f64> {
    let n = base.site_count();
    let mut k = DMatrix::zeros(n, n);
    for i in 0..n {
        k[(i, i)] = onsite(i) - base.chemical_potential();
    }
    for (e, b) in base.graph().edges().iter().enumerate() {
        let (i, j) = (b.source, b.target);
        let value = -bond(e, i, j);
        k[(i, j)] = value;
        k[(j, i)] = value;
    }
    let a = k * (-base.delta_tau());
    if !a.iter().all(|v| v.is_finite()) {
        return DMatrix::from_element(n, n, f64::NAN);
    }
    a.exp()
}
impl AuxiliaryModel for Phonons {
    fn sites(&self) -> usize {
        self.base.sites()
    }
    fn steps(&self) -> usize {
        self.base.steps()
    }
    fn action(&self, x: &[f64]) -> Result<f64, FieldError> {
        if x.len() != self.base.field_count() {
            return Err(FieldError::Invalid);
        }
        Ok(self.harmonic(x) - self.base.delta_tau() * self.holstein * x.iter().sum::<f64>())
    }
    fn blocks(&self, x: &[f64], l: usize) -> [DMatrix<f64>; 2] {
        let v = &x[l * self.sites()..];
        let b = kinetic(
            &self.base,
            |i| self.holstein * v[i],
            |e, i, j| {
                let (from, to) = self.ssh_bonds.as_ref().map_or((i, j), |bonds| bonds[e]);
                self.base.hopping() - self.ssh * (v[to] - v[from])
            },
        );
        [b.clone(), b]
    }
    fn propose(&self, x: &mut [f64], rng: &mut Xoshiro256PlusPlus) -> f64 {
        let before = self.harmonic(x);
        let site = rng.random_range(0..self.sites());
        let z = DVector::from_fn(self.steps(), |_, _| {
            let r = (-2. * (-rng.random::<f64>()).ln_1p()).sqrt();
            r * (std::f64::consts::TAU * rng.random::<f64>()).cos()
        });
        for (l, &v) in (&self.noise * z).iter().enumerate() {
            x[l * self.sites() + site] = v;
        }
        self.harmonic(x) - before
    }
    fn identity(&self) -> String {
        let id = format!(
            "Optical/{}/{:?}/{:?}/{:?}/{:?}",
            self.base.identity(),
            self.mass,
            self.omega,
            self.ssh,
            self.holstein
        );
        match &self.ssh_bonds {
            Some(bonds) => format!("{id}/ssh/{bonds:?}"),
            None => id,
        }
    }
}

/// Restricted real-spin models. Ising Kondo has static S^z=±1/2 moments.
/// Z2 uses dynamical spatial links in the unprojected Hilbert space with
/// transverse field h>0 and no magnetic plaquette term.
#[derive(Clone, Debug)]
pub struct IsingMatter {
    base: HubbardModel,
    coupling: Coupling,
}
#[derive(Clone, Debug)]
enum Coupling {
    Kondo(f64),
    Links(f64),
}
impl IsingMatter {
    pub fn kondo(base: HubbardModel, j_z: f64) -> Result<Self, FieldError> {
        validate_graph(&base)?;
        if base.interaction() != 0. || !j_z.is_finite() {
            return Err(FieldError::Invalid);
        }
        Ok(Self {
            base,
            coupling: Coupling::Kondo(j_z),
        })
    }
    pub fn z2(base: HubbardModel, h: f64) -> Result<Self, FieldError> {
        validate_graph(&base)?;
        if base.interaction() != 0. || !h.is_finite() || h <= 0. || base.graph().edges().is_empty()
        {
            return Err(FieldError::Invalid);
        }
        Ok(Self {
            base,
            coupling: Coupling::Links(h),
        })
    }
}
impl AuxiliaryModel for IsingMatter {
    fn sites(&self) -> usize {
        self.base.sites()
    }
    fn steps(&self) -> usize {
        self.base.steps()
    }
    fn action(&self, x: &[f64]) -> Result<f64, FieldError> {
        match self.coupling {
            Coupling::Kondo(_) => binary(x, self.sites()),
            Coupling::Links(h) => {
                let m = self.base.graph().edges().len();
                binary(x, m * self.steps())?;
                let changes = (0..x.len())
                    .filter(|&i| x[i] != x[(i + m) % x.len()])
                    .count();
                Ok(-(changes as f64) * (h * self.base.delta_tau()).tanh().ln())
            }
        }
    }
    fn blocks(&self, x: &[f64], l: usize) -> [DMatrix<f64>; 2] {
        let t = self.base.hopping();
        match self.coupling {
            Coupling::Kondo(j) => {
                [1., -1.].map(|s| kinetic(&self.base, |i| s * j * x[i] * 0.25, |_, _, _| t))
            }
            Coupling::Links(_) => {
                let start = l * self.base.graph().edges().len();
                let b = kinetic(&self.base, |_| 0., |e, _, _| t * x[start + e]);
                [b.clone(), b]
            }
        }
    }
    fn propose(&self, x: &mut [f64], rng: &mut Xoshiro256PlusPlus) -> f64 {
        flip(x, rng)
    }
    fn identity(&self) -> String {
        format!("Ising/{}/{:?}", self.base.identity(), self.coupling)
    }
}
