//! Small-sector stochastic Fock projectors in R1c's real symmetric convention.
use super::fciqmc::{FciqmcError as Error, FockHamiltonian, FockState};
use rand::{Rng, RngExt};
use std::collections::BTreeMap;

pub mod ccmc;
pub mod dmqmc;
pub mod initiator;
pub mod mc;

/// Closed sector with sparse columns. Indices follow the supplied basis order.
#[derive(Debug)]
pub struct Sector {
    states: Vec<FockState>,
    index: BTreeMap<FockState, usize>,
    diagonal: Vec<f64>,
    edges: Vec<Vec<(usize, f64)>>,
}
impl Sector {
    pub fn new(h: &impl FockHamiltonian, states: Vec<FockState>) -> Result<Self, Error> {
        let index: BTreeMap<_, _> = states.iter().copied().zip(0..).collect();
        if states.is_empty() || index.len() != states.len() {
            return Err(Error::InvalidOptions("empty or duplicate basis"));
        }
        let mut diagonal = Vec::new();
        let mut edges = Vec::new();
        let mut buffer = Vec::new();
        for &s in &states {
            if !h.contains(s) {
                return Err(Error::InvalidState(s));
            }
            let d = h.diagonal(s);
            if !d.is_finite() {
                return Err(Error::InvalidColumn(s));
            }
            diagonal.push(d);
            buffer.clear();
            h.off_diagonal(s, &mut buffer);
            let mut col = BTreeMap::new();
            for &(t, v) in &buffer {
                let &j = index.get(&t).ok_or(Error::InvalidState(t))?;
                if s == t || !v.is_finite() || v == 0.0 || col.insert(j, v).is_some() {
                    return Err(Error::InvalidColumn(s));
                }
            }
            edges.push(col.into_iter().collect::<Vec<_>>());
        }
        for (i, column) in edges.iter().enumerate() {
            for &(j, v) in column {
                if !edges[j].contains(&(i, v)) {
                    return Err(Error::InvalidColumn(states[i]));
                }
            }
        }
        Ok(Self {
            states,
            index,
            diagonal,
            edges,
        })
    }
    pub fn states(&self) -> &[FockState] {
        &self.states
    }
    fn row(&self, i: usize, x: &[i64]) -> f64 {
        self.diagonal[i] * x[i] as f64
            + self.edges[i]
                .iter()
                .map(|&(j, v)| v * x[j] as f64)
                .sum::<f64>()
    }
}
fn time_step(dt: f64) -> Result<(), Error> {
    if dt.is_finite() && dt > 0.0 {
        Ok(())
    } else {
        Err(Error::InvalidOptions("invalid time step"))
    }
}
// Signed stochastic rounding, including multiple children per event.
fn deposit(dst: &mut i64, weight: f64, rng: &mut impl Rng) -> Result<(), Error> {
    if !weight.is_finite() || weight.abs() >= i64::MAX as f64 {
        return Err(Error::PopulationOverflow);
    }
    let n = weight.trunc() as i64
        + if rng.random::<f64>() < weight.fract().abs() {
            weight.signum() as i64
        } else {
            0
        };
    *dst = dst.checked_add(n).ok_or(Error::PopulationOverflow)?;
    Ok(())
}
