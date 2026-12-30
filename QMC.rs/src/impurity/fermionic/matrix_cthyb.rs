//! Real, flavour-diagonal finite-bath CT-HYB with a matrix local trace.
//!
//! See Gull et al., Rev. Mod. Phys. 83, 349 (2011), Sec. V. Unlike a
//! segment update, a pair update does not require alternating local events.
//! A separate Green sector samples an external creation at zero and an
//! annihilation at uniform tau. This also measures strings with zero weight
//! in the partition sector, where dividing two local traces would fail.

mod g4;
mod mc;

pub use g4::{MatrixG4, MatrixG4Measurement};

use std::collections::BTreeMap;
use std::sync::OnceLock;

use carlo_rs::compute::resident::ResidentBackend;
use carlo_rs::compute::solver::SolverPlan;
use carlo_rs::ComputeContext;
use nalgebra::DMatrix;
use rand::{Rng, RngExt};

use super::cthyb::{bath_error, bath_solver};
use super::local_matrix_trace::{
    LocalMatrixTrace, LocalOperator,
    LocalOperatorKind::{Annihilate, Create},
    LocalTraceValue,
};
use super::{BathLevel, KanamoriInteraction};
use crate::impurity::ImpurityError;

/// Raw correlated measurements. Sum each numerator and divide by the sum
/// of `denominator` across both sectors. Retain these together for blocking.
#[derive(Debug, Clone)]
pub struct MatrixMeasurement {
    /// Signed partition-sector indicator.
    pub denominator: f64,
    /// Sign in the sampled sector, excluding the conventional minus of G.
    pub sign: f64,
    /// Hybridization order, excluding the external pair.
    pub order: usize,
    /// Signed flavour densities followed by intra-orbital double occupancies.
    pub occupations: Vec<f64>,
    /// Signed bin means for -<T c(tau) c†(0)>, flavour-major, equal bins.
    pub green: Vec<f64>,
}

/// Reference sampler with full determinant and trace recomputation.
///
/// Carlo `FromParams` accepts `beta`, `u`, `j`, `bins`, and JSON strings
/// `epsilon` (one energy per orbital) and `bath` (one list of `[energy,V]`
/// pairs per orbital). Four proposals form a sweep. `MatrixSign` is the
/// extended sign. Divide the means of `MatrixOrder`, `MatrixOccupations`
/// and `MatrixGreen` by the mean of `MatrixDenominator` across chains.
/// Array ordering follows [`MatrixMeasurement`]. Keep chain means paired
/// for [`carlo_rs::evaluable::paired_ratio`], including zero numerators.
#[derive(Debug, Clone)]
pub struct MatrixCthyb {
    local: LocalMatrixTrace,
    bath: Vec<Vec<BathLevel>>,
    bins: usize,
    events: Vec<LocalOperator>,
    external: Option<(usize, f64)>,
    trace: LocalTraceValue,
    weight: LocalTraceValue,
    occupations: OnceLock<Vec<f64>>,
    spin_swaps: bool,
    failure: OnceLock<String>,
}

impl MatrixCthyb {
    /// Full Kanamori interaction, including exchange and pair transfer.
    pub fn kanamori(
        beta: f64,
        epsilon: &[f64],
        interaction: KanamoriInteraction,
        bath: Vec<Vec<BathLevel>>,
        bins: usize,
    ) -> Result<Self, ImpurityError> {
        Self::new(
            LocalMatrixTrace::kanamori(beta, epsilon, interaction)?,
            bath,
            bins,
        )
    }

    /// Supply a validated local Hamiltonian and one bath list per orbital.
    pub fn new(
        local: LocalMatrixTrace,
        bath: Vec<Vec<BathLevel>>,
        bins: usize,
    ) -> Result<Self, ImpurityError> {
        let n = local.flavours() / 2;
        if bins == 0 || bins > (isize::MAX as usize) / 8 / local.flavours() {
            return Err(ImpurityError::parameter("bins", "invalid Green grid size"));
        }
        if bath.len() != n
            || bath
                .iter()
                .flatten()
                .any(|level| !level.energy.is_finite() || !level.coupling.powi(2).is_finite())
        {
            return Err(ImpurityError::parameter(
                "bath",
                "expected one finite bath list per orbital",
            ));
        }
        let trace = local.trace_sorted(&[]);
        Ok(Self {
            local,
            bath,
            bins,
            events: Vec::new(),
            external: None,
            trace,
            weight: trace,
            occupations: OnceLock::new(),
            spin_swaps: false,
            failure: OnceLock::new(),
        })
    }

    /// Replace 1/16 of proposals with a spin swap on a random orbital.
    /// Useful for long-lived moments in a field. The Metropolis test retains
    /// the exact trace and bath ratio even when spin symmetry is broken.
    pub fn with_spin_swaps(mut self) -> Self {
        self.spin_swaps = true;
        self
    }

    /// First runtime failure. Discard partial results if set, even if the
    /// host has advanced its sweep counter to completion.
    pub fn runtime_error(&self) -> Option<&str> {
        self.failure.get().map(String::as_str)
    }

    fn check_state(&self) -> Result<(), ImpurityError> {
        match self.runtime_error() {
            Some(reason) => Err(ImpurityError::InvalidConfiguration(reason.into())),
            None => Ok(()),
        }
    }

    fn fail(&self, reason: &str) -> ImpurityError {
        ImpurityError::InvalidConfiguration(self.failure.get_or_init(|| reason.into()).clone())
    }

    /// One Metropolis proposal. The extended ensemble integrates the external
    /// pair with measure d tau / (beta * flavours), identical to its proposal.
    /// Insertion/removal select a common flavour and independent endpoints.
    pub fn step(&mut self, rng: &mut impl Rng) -> Result<bool, ImpurityError> {
        self.check_state()?;
        let beta = self.local.beta();
        let f = rng.random_range(0..self.local.flavours());
        let mut events = self.events.clone();
        let mut external = self.external;
        let mut proposal = 0.;
        let swap = self.spin_swaps && rng.random_ratio(1, 16);
        match if swap { 4 } else { rng.random_range(0..4) } {
            4 => {
                // This relabeling is its own inverse with unit Jacobian.
                for e in &mut events {
                    if e.flavour / 2 == f / 2 {
                        e.flavour ^= 1;
                    }
                }
                if let Some((head, _)) = &mut external {
                    if *head / 2 == f / 2 {
                        *head ^= 1;
                    }
                }
            }
            0 => {
                external = if external.is_some() {
                    None
                } else {
                    Some((f, rng.random_range(0.0..beta)))
                }
            }
            1 if external.is_some() && rng.random::<bool>() => {
                // Removing the worm may kill the trace. Exchanging its head
                // with a bath annihilation preserves the local string. The
                // reverse has the same choice count and unit Jacobian.
                use rand::seq::IteratorRandom;
                let (flavour, tau) = external.as_mut().expect("Green sector");
                let Some(head) = events
                    .iter_mut()
                    .filter(|e| e.flavour == *flavour && e.kind == Annihilate)
                    .choose(rng)
                else {
                    return Ok(false);
                };
                std::mem::swap(tau, &mut head.tau);
            }
            1 => {
                if events.is_empty() {
                    return Ok(false);
                }
                let i = rng.random_range(0..events.len());
                events[i].tau = rng.random_range(0.0..beta);
            }
            direction => {
                let Some(log_ratio) = self.propose_pair(&mut events, f, direction == 2, rng) else {
                    return Ok(false);
                };
                proposal = log_ratio;
            }
        }
        events.sort_unstable_by(|a, b| a.tau.total_cmp(&b.tau));
        if events.windows(2).any(|w| w[0].tau == w[1].tau)
            || events
                .iter()
                .any(|e| e.tau == 0. || external.is_some_and(|(_, t)| t == e.tau))
        {
            return Ok(false);
        }
        let (trace, weight) = self
            .evaluate(&events, external)
            .map_err(|reason| self.fail(reason))?;
        if weight.sign == 0. {
            return Ok(false);
        }
        if rng.random::<f64>().ln() >= weight.log_abs - self.weight.log_abs + proposal {
            return Ok(false);
        }
        self.occupations.take();
        self.events = events;
        self.external = external;
        self.trace = trace;
        self.weight = weight;
        Ok(true)
    }

    // Equal probabilities for insertion and removal. Only bath endpoints
    // count in the reverse proposal, even in an external sector.
    fn propose_pair(
        &self,
        events: &mut Vec<LocalOperator>,
        f: usize,
        insert: bool,
        rng: &mut impl Rng,
    ) -> Option<f64> {
        let beta = self.local.beta();
        let k = events
            .iter()
            .filter(|e| e.flavour == f && e.kind == Create)
            .count();
        if insert {
            for kind in [Create, Annihilate] {
                events.push(LocalOperator {
                    flavour: f,
                    kind,
                    tau: rng.random_range(0.0..beta),
                });
            }
            Some(2. * (beta.ln() - ((k + 1) as f64).ln()))
        } else {
            if k == 0 {
                return None;
            }
            for kind in [Create, Annihilate] {
                let (i, _) = events
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| e.flavour == f && e.kind == kind)
                    .nth(rng.random_range(0..k))
                    .expect("balanced bath string");
                events.remove(i);
            }
            Some(2. * ((k as f64).ln() - beta.ln()))
        }
    }

    fn evaluate(
        &self,
        events: &[LocalOperator],
        external: Option<(usize, f64)>,
    ) -> Result<(LocalTraceValue, LocalTraceValue), &'static str> {
        let pair = Self::external_pair(external);
        self.evaluate_string(events, pair.as_slice().as_flattened())
    }

    fn external_pair(external: Option<(usize, f64)>) -> Option<[LocalOperator; 2]> {
        external.map(|(flavour, tau)| {
            [
                LocalOperator {
                    flavour,
                    tau: 0.,
                    kind: Create,
                },
                LocalOperator {
                    flavour,
                    tau,
                    kind: Annihilate,
                },
            ]
        })
    }

    // Wick order is (create_i, annihilate_i) for each matched index, grouped
    // by flavour. Determinants account for all other bath pairings.
    fn wick_string(&self, events: &[LocalOperator], extra: usize) -> Vec<LocalOperator> {
        let mut string = Vec::with_capacity(events.len() + extra);
        for f in 0..self.local.flavours() {
            let times = |kind| {
                events
                    .iter()
                    .filter(move |e| e.flavour == f && e.kind == kind)
                    .copied()
            };
            for (start, end) in times(Create).zip(times(Annihilate)) {
                string.extend([start, end]);
            }
        }
        string
    }

    fn bath_matrix(&self, pairs: &[LocalOperator]) -> DMatrix<f64> {
        let k = pairs.len() / 2;
        let f = pairs[0].flavour;
        DMatrix::from_fn(k, k, |i, j| {
            // Delta(-delta), with antiperiodic continuation. Keep both
            // exponents nonpositive even for deep occupied bath levels.
            let delta = pairs[2 * i + 1].tau - pairs[2 * j].tau;
            let beta = self.local.beta();
            let (t, sign) = if delta < 0. {
                (delta + beta, -1.)
            } else {
                (delta, 1.)
            };
            sign * self.bath[f / 2]
                .iter()
                .map(|level| {
                    let e = level.energy;
                    let exponent = if e < 0. { e * t } else { -e * (beta - t) };
                    level.coupling.powi(2) * exponent.exp() / (1. + (-beta * e.abs()).exp())
                })
                .sum::<f64>()
        })
    }

    fn evaluate_string(
        &self,
        events: &[LocalOperator],
        external: &[LocalOperator],
    ) -> Result<(LocalTraceValue, LocalTraceValue), &'static str> {
        let mut string = self.wick_string(events, external.len());
        let mut sign = 1.;
        let mut log_abs = 0.;
        for pairs in string.chunk_by(|a, b| a.flavour == b.flavour) {
            let matrix = self.bath_matrix(pairs);
            if matrix.iter().any(|x| !x.is_finite()) {
                return Err("nonfinite matrix CT-HYB bath kernel");
            }
            let lu = matrix.lu();
            sign *= lu.p().determinant::<f64>();
            for i in 0..pairs.len() / 2 {
                let pivot = lu.lu_internal()[(i, i)];
                if !pivot.is_finite() {
                    return Err("nonfinite matrix CT-HYB pivot");
                }
                if pivot == 0. {
                    return Ok((LocalTraceValue::ZERO, LocalTraceValue::ZERO));
                }
                sign *= pivot.signum();
                log_abs += pivot.abs().ln();
            }
        }
        string.extend_from_slice(external);
        sign *= Self::chronological_sign(&mut string);
        let trace = self.local.trace_sorted(&string);
        let weight = LocalTraceValue {
            sign: sign * trace.sign,
            log_abs: log_abs + trace.log_abs,
        };
        if !(weight.sign == 0. && weight.log_abs == f64::NEG_INFINITY
            || weight.sign.abs() == 1. && weight.log_abs.is_finite())
        {
            return Err("invalid matrix CT-HYB weight");
        }
        Ok((trace, weight))
    }

    // Count inversions into chronological order, including external operators.
    fn chronological_sign(string: &mut [LocalOperator]) -> f64 {
        let mut sign = 1.;
        for i in 1..string.len() {
            let mut j = i;
            while j > 0 && string[j].tau < string[j - 1].tau {
                string.swap(j, j - 1);
                sign = -sign;
                j -= 1;
            }
        }
        sign
    }

    fn bath_sign(
        &self,
        plan: &mut SolverPlan,
        pairs: &[LocalOperator],
    ) -> Result<f64, ImpurityError> {
        let mut lu = plan.lu(&self.bath_matrix(pairs)).map_err(bath_error)?;
        // Carlo returns the final row permutation, not a list of swaps.
        // Undo its cycles in place; det(P) = det(P^-1) for P A = L U.
        let mut sign = 1.;
        for i in 0..lu.permutation.len() {
            while lu.permutation[i] != i {
                let j = lu.permutation[i];
                lu.permutation.swap(i, j);
                sign = -sign;
            }
            sign *= lu.u[(i, i)].signum();
        }
        Ok(sign)
    }

    /// Measure independent configurations in parallel, in `samplers` order.
    ///
    /// Each result retains the signed numerators and denominator together as
    /// in [`Self::measure`]. A runtime failure stays local to that sampler and
    /// does not suppress measurements from other chains.
    pub fn measure_batch(
        ctx: &carlo_rs::ComputeContext,
        samplers: &[Self],
    ) -> Vec<Result<MatrixMeasurement, ImpurityError>> {
        ctx.map_indexed(samplers.len(), |i| samplers[i].measure())
    }

    /// Recompute bath determinant signs on the selected backend, sharing a
    /// solver across all flavours and configurations of the same nonzero order.
    /// The local trace, occupation cache and Green binning stay on the host.
    /// A failed factorization or disagreement with the sampled sign invalidates
    /// only that measurement, without changing the chain or switching backends.
    pub fn measure_batch_with_backend(
        ctx: &ComputeContext,
        backend: ResidentBackend,
        samplers: &[Self],
    ) -> Vec<Result<MatrixMeasurement, ImpurityError>> {
        let mut signs: Vec<_> = samplers
            .iter()
            .map(|s| s.check_state().map(|()| s.trace.sign))
            .collect();
        let mut strings = ctx.map_indexed(samplers.len(), |i| {
            let sampler = &samplers[i];
            if signs[i].is_err() || sampler.events.is_empty() {
                Vec::new()
            } else {
                sampler.wick_string(&sampler.events, 2)
            }
        });
        let mut groups = BTreeMap::<usize, Vec<(usize, &[LocalOperator])>>::new();
        for (i, string) in strings.iter().enumerate() {
            for pairs in string.chunk_by(|a, b| a.flavour == b.flavour) {
                groups.entry(pairs.len() / 2).or_default().push((i, pairs));
            }
        }
        for (k, jobs) in groups {
            let mut workspace = bath_solver(ctx, backend, k, 0);
            for (i, pairs) in jobs {
                let Ok(sign) = &mut signs[i] else {
                    continue;
                };
                let determinant = match &mut workspace {
                    Ok((plan, _)) => samplers[i].bath_sign(plan, pairs),
                    Err(error) => Err(error.clone()),
                };
                match determinant {
                    Ok(value) => *sign *= value,
                    Err(error) => signs[i] = Err(error),
                }
            }
        }
        ctx.map_indexed_mut(&mut strings, |i, string| {
            let sampler = &samplers[i];
            let mut sign = signs[i].clone()?;
            let pair = Self::external_pair(sampler.external);
            string.extend_from_slice(pair.as_slice().as_flattened());
            sign *= Self::chronological_sign(string);
            if sign != sampler.weight.sign {
                return Err(ImpurityError::InvalidConfiguration(
                    "matrix CT-HYB backend sign differs from sampled weight".into(),
                ));
            }
            sampler.measure_signed(sign)
        })
    }

    /// Record once per fixed number of proposals, including rejected moves.
    pub fn measure(&self) -> Result<MatrixMeasurement, ImpurityError> {
        self.check_state()?;
        self.measure_signed(self.weight.sign)
    }

    fn measure_signed(&self, sign: f64) -> Result<MatrixMeasurement, ImpurityError> {
        let flavours = self.local.flavours();
        let mut green = vec![0.; flavours * self.bins];
        let (denominator, occupations) = if let Some((f, tau)) = self.external {
            let bin = ((tau / self.local.beta() * self.bins as f64) as usize).min(self.bins - 1);
            green[f * self.bins + bin] = -sign * green.len() as f64;
            (0., vec![0.; flavours + flavours / 2])
        } else {
            let mut values = self
                .occupations
                .get_or_init(|| self.local.occupations(&self.events, self.trace))
                .clone();
            for v in &mut values {
                *v *= sign;
            }
            (sign, values)
        };
        if occupations.iter().any(|x| !x.is_finite()) {
            return Err(self.fail("nonfinite matrix CT-HYB occupation"));
        }
        Ok(MatrixMeasurement {
            denominator,
            sign,
            order: self.events.len() / 2,
            occupations,
            green,
        })
    }
}
