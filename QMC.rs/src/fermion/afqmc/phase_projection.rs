use super::{AfqmcSampler, Constraint, PopulationControl, C};
use nalgebra::DMatrix;
use rand::{seq::SliceRandom, Rng};

pub(super) struct KineticGuide {
    pub(super) time: f64,
    bonds: Vec<(usize, usize, f64)>,
}

impl KineticGuide {
    pub(super) fn new(s: &AfqmcSampler, time: f64) -> Result<Self, String> {
        let mut bonds = Vec::new();
        for i in 0..s.kinetic.nrows() {
            for j in i + 1..s.kinetic.ncols() {
                let k = s.kinetic[(i, j)];
                if k != 0. {
                    bonds.push((i, j, k));
                }
            }
        }
        // Each spin projector has entries bounded by one. Leave room for
        // both the selection factor and its inverse in a normalized weight.
        let bound = 4. * time * bonds.iter().map(|b| b.2.abs()).sum::<f64>();
        if !(time.is_finite() && time > 0. && bound < f64::MAX.ln() / 2.) {
            return Err(
                "kinetic guide requires a positive finite time with bounded weights".into(),
            );
        }
        Ok(Self { time, bonds })
    }

    fn factor(&self, walker: &super::PhaseWalker) -> f64 {
        let hopping = |q: &DMatrix<C>| {
            let mut value = 0.;
            for &(i, j, k) in &self.bonds {
                for col in 0..q.ncols() {
                    value += k * (q[(i, col)].conj() * q[(j, col)]).re;
                }
            }
            value
        };
        let up = hopping(&walker.up);
        let down = if walker.up == walker.down {
            up
        } else {
            hopping(&walker.down)
        };
        (-2. * self.time * (up + down)).exp()
    }

    pub(super) fn resample(
        &self,
        s: &mut AfqmcSampler,
        rng: &mut impl Rng,
        log_growth: Option<&mut f64>,
    ) -> Result<(), String> {
        let n = s.phase_walkers.len();
        for w in &mut s.phase_walkers {
            w.weight *= self.factor(w);
            if !w.weight.is_finite() || w.weight < 0. {
                return Err("invalid kinetic selection weight".into());
            }
        }
        let tilted = log_growth
            .as_ref()
            .map(|_| s.phase_walkers.iter().map(|w| w.weight).sum::<f64>());
        s.resample_phase(rng);
        if n == 0 || s.phase_walkers.len() != n {
            return Err("lost kinetic selection population".into());
        }
        // Undo the selection bias before any further propagation or join.
        let mut total = 0.;
        for w in &mut s.phase_walkers {
            w.weight = self.factor(w).recip();
            total += w.weight;
        }
        if !total.is_finite() || total <= 0. {
            return Err("invalid inverse kinetic weights".into());
        }
        for w in &mut s.phase_walkers {
            w.weight *= n as f64 / total;
        }
        if let (Some(log), Some(tilted)) = (log_growth, tilted) {
            let n = n as f64;
            *log += ((tilted / n) * (total / n)).ln();
            if !log.is_finite() {
                return Err("nonfinite kinetic log growth".into());
            }
        }
        Ok(())
    }
}

/// Per-site observables from two independently projected populations.
#[derive(Debug, Clone, Copy)]
pub struct PhaseProjection {
    pub energy: f64,
    pub density: f64,
    pub double_occupancy: f64,
    /// Real part of the total overlap divided by the sum of overlap magnitudes.
    pub phase_signal: f64,
    pub mean_overlap: f64,
}

/// Failure to combine independent phase projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PhaseProjectionError {
    #[error("at least two replicas required, got {count}")]
    TooFewReplicas { count: usize },
    #[error("non-finite {field} in replica {index}")]
    NonFiniteInput { index: usize, field: &'static str },
    #[error("phase signal outside the allowed range in replica {index}")]
    InvalidPhaseSignal { index: usize },
    #[error("non-finite mean or standard error for {field}")]
    NonFiniteStatistics { field: &'static str },
    #[error("mean overlap is zero or below three standard errors in magnitude")]
    UnresolvedOverlap,
    #[error("mean phase signal is zero or below three standard errors in magnitude")]
    UnresolvedPhase,
}

impl PhaseProjection {
    /// Mean and standard error across independent, equal-budget runs. Pass one
    /// window average per run, with energy divided by the site count. Reject
    /// unresolved overlap or phase before comparing per-window ratios.
    pub fn resolved_replicas(rows: &[Self]) -> Option<(Self, Self)> {
        Self::try_resolved_replicas(rows).ok()
    }

    /// Compute [`Self::resolved_replicas`] with zero-based replica diagnostics.
    ///
    /// # Errors
    /// Returns [`PhaseProjectionError`] for invalid rows, non-finite statistics,
    /// or zero or unresolved signals. Exactly three SE passes either signal test.
    pub fn try_resolved_replicas(rows: &[Self]) -> Result<(Self, Self), PhaseProjectionError> {
        use PhaseProjectionError as Error;

        if rows.len() < 2 {
            return Err(Error::TooFewReplicas { count: rows.len() });
        }
        for (index, row) in rows.iter().enumerate() {
            for (field, value) in [
                ("mean_overlap", row.mean_overlap),
                ("phase_signal", row.phase_signal),
                ("energy", row.energy),
                ("density", row.density),
                ("double_occupancy", row.double_occupancy),
            ] {
                if !value.is_finite() {
                    return Err(Error::NonFiniteInput { index, field });
                }
            }
            if row.phase_signal.abs() > 1. + 1e-12 {
                return Err(Error::InvalidPhaseSignal { index });
            }
        }
        let n = rows.len() as f64;
        let stats = |field: &'static str, get: fn(&Self) -> f64| {
            let mean = rows.iter().map(get).sum::<f64>() / n;
            let ss = rows.iter().map(|r| (get(r) - mean).powi(2)).sum::<f64>();
            let se = (ss / (n * (n - 1.))).sqrt();
            if !mean.is_finite() || !se.is_finite() {
                return Err(Error::NonFiniteStatistics { field });
            }
            Ok([mean, se])
        };
        let overlap = stats("mean_overlap", |r| r.mean_overlap)?;
        let signal = stats("phase_signal", |r| r.phase_signal)?;
        for ([mean, se], error) in [
            (overlap, Error::UnresolvedOverlap),
            (signal, Error::UnresolvedPhase),
        ] {
            if mean == 0. || mean.abs() < 3. * se {
                return Err(error);
            }
        }
        let energy = stats("energy", |r| r.energy)?;
        let density = stats("density", |r| r.density)?;
        let double = stats("double_occupancy", |r| r.double_occupancy)?;
        let values = |i: usize| Self {
            energy: energy[i],
            density: density[i],
            double_occupancy: double[i],
            phase_signal: signal[i],
            mean_overlap: overlap[i],
        };
        Ok((values(0), values(1)))
    }
}

// The adjugate retains nonzero insertions even at exact overlap nodes.
fn insertion(left: &DMatrix<C>, right: &DMatrix<C>) -> (C, DMatrix<C>) {
    let bra = left.adjoint();
    let m = &bra * right;
    let n = m.nrows();
    let det = m.determinant();
    let adj = match n {
        1 => DMatrix::identity(1, 1),
        2 => DMatrix::from_row_slice(2, 2, &[m[(1, 1)], -m[(0, 1)], -m[(1, 0)], m[(0, 0)]]),
        _ => {
            if det.norm() > f64::EPSILON.sqrt() {
                if let Some(inv) = m.clone().try_inverse() {
                    return (det, right * (inv * det) * bra);
                }
            }
            DMatrix::from_fn(n, n, |i, j| {
                let minor = m.clone().remove_row(j).remove_column(i).determinant();
                if (i + j) % 2 == 0 {
                    minor
                } else {
                    -minor
                }
            })
        }
    };
    (det, right * adj * bra)
}

const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
type Sector = nalgebra::SMatrix<C, 6, 6>;

// For identical spin orbitals, v contains the six Slater minors. Summing
// v vᵀ and v v† separately gives the signed and modulus sums over all joins.
fn moments(walkers: &[super::PhaseWalker]) -> (Sector, Sector) {
    let mut signed = Sector::zeros();
    let mut modulus = Sector::zeros();
    for walker in walkers {
        let q = &walker.up;
        let v = PAIRS.map(|(a, b)| q[(a, 0)] * q[(b, 1)] - q[(a, 1)] * q[(b, 0)]);
        for (i, vi) in v.iter().enumerate() {
            for (j, vj) in v.iter().enumerate() {
                signed[(i, j)] += walker.weight * vi * vj;
                modulus[(i, j)] += walker.weight * vi * vj.conj();
            }
        }
    }
    // Gaussian fields and their negatives have the same QR selection law.
    // Average over conjugation on each side before forming the ratio.
    (
        signed.map(|z| C::new(z.re, 0.)),
        modulus.map(|z| C::new(z.re, 0.)),
    )
}

fn four_site_sums(left: &AfqmcSampler, right: &AfqmcSampler) -> [f64; 5] {
    let (l, la) = moments(&left.phase_walkers);
    let (r, ra) = moments(&right.phase_walkers);
    let mut kinetic = 0.;
    let mut double = 0.;
    let k = &right.kinetic;
    for (i, &(a, b)) in PAIRS.iter().enumerate() {
        for (j, &(c, d)) in PAIRS.iter().enumerate() {
            let common = usize::from(a == c || a == d) + usize::from(b == c || b == d);
            double += common as f64 * (l[(i, j)].conj() * r[(i, j)]).re;
            let hop = k[(a, c)] * f64::from(b == d) + k[(b, d)] * f64::from(a == c)
                - k[(a, d)] * f64::from(b == c)
                - k[(b, c)] * f64::from(a == d);
            kinetic += 2. * hop * l.row(i).dotc(&r.row(j)).re;
        }
    }
    let overlap = l.dotc(&r).re;
    let count = right.phase_walkers.len() as f64;
    [overlap, la.dotc(&ra).re, kinetic, 4. * overlap, double].map(|x| x / count)
}

impl AfqmcSampler {
    pub(super) fn staggered_phase(
        model: super::HubbardModel,
        walkers: usize,
        field: f64,
    ) -> Result<Self, String> {
        let n = model.site_count() / 2;
        let mut s = Self::build(model, walkers, Constraint::Phase, n, n, Some(field))?;
        s.released_phase = true;
        s.norm_guided = true;
        Ok(s)
    }

    /// Project a fresh bra from the same trial with independent Gaussian fields, keeping
    /// the ket and its random stream untouched. Pass a separate RNG for the bra.
    /// Identical two-particle spin sectors on four sites sum over all left/right
    /// pairs. Other sectors use a uniformly shuffled one-to-one matching.
    /// Estimate uncertainties across full replicas, since ket windows share ancestry.
    pub fn independent_phase_projection(
        &self,
        left_steps: usize,
        rng: &mut impl Rng,
    ) -> Result<PhaseProjection, String> {
        self.project_bra(left_steps, rng, None, None)
    }

    pub(super) fn project_bra(
        &self,
        left_steps: usize,
        rng: &mut impl Rng,
        guide: Option<&KineticGuide>,
        mut log_growth: Option<&mut f64>,
    ) -> Result<PhaseProjection, String> {
        if self.constraint != Constraint::Phase
            || !self.norm_guided
            || !self.released_phase
            || self.population_control != PopulationControl::Resample
            || self.phase_walkers.is_empty()
        {
            return Err("independent projection requires live norm-guided Phase walkers with systematic resampling".into());
        }
        let count = self.phase_walkers.len();
        let mut left = match self.staggered_field {
            Some(field) => Self::staggered_phase(self.model.clone(), count, field)?,
            None => Self::with_phase_norm_guide(
                self.model.clone(),
                count,
                self.occupied_up,
                self.occupied_down,
            )?,
        };
        for _ in 0..left_steps {
            if let Some(guide) = guide {
                left.propagate_phase(rng);
                guide.resample(&mut left, rng, log_growth.as_deref_mut())?;
            } else if let Some(log) = log_growth.as_deref_mut() {
                // Same sweep as the untracked bra, observing weights before reset.
                left.propagate_phase(rng);
                let total = left.phase_walkers.iter().map(|w| w.weight).sum::<f64>();
                *log += (total / count as f64).ln();
                if !log.is_finite() {
                    return Err("nonfinite bra log growth".into());
                }
                left.resample_phase(rng);
            } else {
                left.sweep(rng);
            }
        }
        if left.phase_walkers.len() != count {
            return Err("independent bra population became extinct".into());
        }
        left.phase_walkers.shuffle(rng);
        self.finish_bra_projection(&left, count)
    }

    fn finish_bra_projection(&self, left: &Self, count: usize) -> Result<PhaseProjection, String> {
        let balanced = self.model.site_count() == 4
            && self.occupied_up == 2
            && self.occupied_down == 2
            && self
                .phase_walkers
                .iter()
                .chain(&left.phase_walkers)
                .all(|w| w.up == w.down);
        let [overlap, magnitude, kinetic, density, double] = if balanced {
            four_site_sums(left, self)
        } else {
            self.matched_sums(left)
        };
        if overlap.abs() <= f64::EPSILON * magnitude || !magnitude.is_finite() || magnitude <= 0. {
            return Err("unresolved independent Phase overlap".into());
        }
        let norm = overlap * self.model.site_count() as f64;
        let density = density / norm;
        let double_occupancy = double / norm;
        let energy =
            kinetic / norm + self.model.interaction() * (double_occupancy - 0.5 * density + 0.25);
        if ![energy, density, double_occupancy]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err("nonfinite independent Phase projection".into());
        }
        Ok(PhaseProjection {
            energy,
            density,
            double_occupancy,
            phase_signal: overlap / magnitude,
            mean_overlap: overlap / count as f64,
        })
    }

    fn matched_sums(&self, left: &Self) -> [f64; 5] {
        let mut overlap = 0.;
        let mut magnitude = 0.;
        let mut kinetic = 0.;
        let mut density = 0.;
        let mut double = 0.;
        for (l, r) in left.phase_walkers.iter().zip(&self.phase_walkers) {
            let (u, a) = insertion(&l.up, &r.up);
            let (d, b) = insertion(&l.down, &r.down);
            let weight = l.weight * r.weight;
            overlap += weight * (u * d).re;
            magnitude += weight * (u * d).norm();
            for (i, k) in self.kinetic.iter().enumerate() {
                kinetic += weight * k * (a[i] * d + b[i] * u).re;
            }
            for i in 0..self.model.site_count() {
                density += weight * (a[(i, i)] * d + b[(i, i)] * u).re;
                double += weight * (a[(i, i)] * b[(i, i)]).re;
            }
        }
        [overlap, magnitude, kinetic, density, double]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{fermion::HubbardModel, graph::CsrGraph};
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    #[test]
    fn exterior_sum_matches_all_cartesian_pairs() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(12003);
        let model =
            HubbardModel::new(CsrGraph::square(2, 2, false).unwrap(), 1., 2., 0.3, 0.1, 4).unwrap();
        let mut right = AfqmcSampler::with_phase_norm_guide(model, 13, 2, 2).unwrap();
        let mut left = right.clone();
        for _ in 0..19 {
            right.sweep(&mut rng);
        }
        for _ in 0..11 {
            left.sweep(&mut rng);
        }
        for (i, w) in left.phase_walkers.iter_mut().enumerate() {
            let phase = C::from_polar(1., i as f64 * 0.2);
            w.up *= phase;
            w.down *= phase;
            w.weight = (i + 1) as f64 / 13.;
        }
        let actual = four_site_sums(&left, &right);
        let mut expected = [0.; 5];
        for _ in 0..2 {
            for _ in 0..13 {
                left.phase_walkers.rotate_left(1);
                for (slot, value) in expected.iter_mut().zip(right.matched_sums(&left)) {
                    *slot += value / 26.;
                }
            }
            for w in &mut left.phase_walkers {
                w.up = w.up.conjugate();
                w.down = w.down.conjugate();
            }
        }
        for (value, reference) in actual.into_iter().zip(expected) {
            assert!((value - reference).abs() < 1e-12, "{value} {reference}");
        }
    }

    #[test]
    fn singular_joins_keep_the_transition_matrix_element() {
        for n in 1..=4 {
            let left = DMatrix::<C>::identity(n + 1, n);
            let mut right = left.clone();
            right.swap_rows(n - 1, n);
            let (z, matrix) = insertion(&left, &right);
            assert_eq!(z, C::default());
            assert_eq!(matrix[(n, n - 1)], C::new(1., 0.));
            assert_eq!(matrix.norm(), 1.);
        }
    }
}
