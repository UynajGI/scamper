//! Partitioned quench of a noninteracting resonant level (one spin).
//! Exact bath elimination in each implicit midpoint step costs O(bath size).
//! Bath energies and dot energy are relative to the chemical potential.

use super::{
    inchworm::{fermi_dirac, KeldyshGrid},
    BathLevel, SteadyError as Error,
};
use nalgebra::Complex;
use std::f64::consts::TAU;

type C = Complex<f64>;

/// Discretise Γ(ω) on a symmetric interval by midpoint quadrature.
/// The level spacing must resolve the full requested time window.
pub fn discretize_bath(
    cutoff: f64,
    levels: usize,
    mut gamma: impl FnMut(f64) -> f64,
) -> Result<Vec<BathLevel>, Error> {
    let step = 2. * cutoff / levels as f64;
    if !(step.is_finite() && step > 0. && levels > 0) {
        return Err(Error::parameter(
            "bath",
            "expected positive finite cutoff and level count",
        ));
    }
    let mut bath = Vec::new();
    bath.try_reserve_exact(levels)
        .map_err(|_| Error::parameter("bath", "too many levels"))?;
    for i in 0..levels {
        let energy = step * (i as f64 + 0.5) - cutoff;
        let coupling = (gamma(energy) * step / TAU).sqrt();
        if !coupling.is_finite() {
            return Err(Error::parameter(
                "gamma",
                "expected finite nonnegative hybridisation",
            ));
        }
        bath.push(BathLevel::new(energy, coupling));
    }
    Ok(bath)
}

/// Observables at one time after switching on the coupling.
#[derive(Debug, Clone, Copy)]
pub struct QuenchPoint {
    /// Time from switch-on.
    pub time: f64,
    /// G^R(t,0) with θ(0+)=1.
    pub retarded: C,
    /// -i G^<(t,t) per spin.
    pub occupation: f64,
    /// Sum of particle and hole probabilities minus one, before any correction.
    pub norm_defect: f64,
}

/// Evolve the dot row of the single-particle propagator by the unitary
/// Cayley transform. The initial product state has no dot-bath coherence.
/// The retarded component is also the equilibrium retarded response at U=0.
pub fn quench(
    grid: KeldyshGrid,
    bath: &[BathLevel],
    epsilon: f64,
    temperature: f64,
    initial: f64,
) -> Result<Vec<QuenchPoint>, Error> {
    if !(epsilon.is_finite()
        && temperature.is_finite()
        && temperature > 0.
        && (0.0..=1.).contains(&initial)
        && grid.duration().is_finite())
    {
        return Err(Error::parameter(
            "quench",
            "invalid energy, temperature, population or duration",
        ));
    }
    let h = C::new(0., 0.5 * grid.dt());
    let mut pivot = 1. + h * epsilon;
    let mut modes = Vec::with_capacity(bath.len());
    for level in bath {
        let e = level.energy();
        let v = level.coupling();
        if !e.is_finite() || !v.is_finite() {
            return Err(Error::parameter("bath", "nonfinite star Hamiltonian"));
        }
        let inv = (1. + h * e).inv();
        let shift = h * v * inv;
        pivot -= h * v * shift;
        modes.push((inv, shift, fermi_dirac(e, temperature), C::default()));
    }
    let mut dot = C::new(1., 0.);
    let mut series = Vec::with_capacity(grid.steps());
    for index in 0..grid.steps() {
        let mut norm = dot.norm_sqr();
        let mut occupation = initial * norm;
        let mut rhs = dot;
        for &(.., shift, f, amplitude) in &modes {
            let weight = amplitude.norm_sqr();
            norm += weight;
            occupation += f * weight;
            rhs -= shift * amplitude;
        }
        if !norm.is_finite() || !occupation.is_finite() {
            return Err(Error::parameter("quench", "nonfinite propagation"));
        }
        series.push(QuenchPoint {
            time: grid.time(index),
            retarded: C::new(dot.im, -dot.re),
            occupation,
            norm_defect: norm - 1.,
        });
        // Solve (1+i dt H/2) y = U by its scalar Schur complement,
        // then U_next = 2y-U. H is real symmetric so a column suffices.
        let midpoint = rhs / pivot;
        dot = 2. * midpoint - dot;
        for (inv, shift, _, amplitude) in &mut modes {
            *amplitude = 2. * (*inv * *amplitude - *shift * midpoint) - *amplitude;
        }
    }
    Ok(series)
}
