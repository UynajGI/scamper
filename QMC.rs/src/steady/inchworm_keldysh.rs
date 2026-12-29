//! Steady-state Keldysh inchworm (IQMC) with restricted propagators.
//!
//! [`super::keldysh`] samples the single-orbital Anderson model on the closed
//! Keldysh contour with continuous-time quantum Monte Carlo and is exact in the
//! `U = 0` limit, but its statistical error grows with `U` and with the time
//! difference. This module is the deterministic counterpart on the same model
//! and the same contour. It uses a layer-based initial pass followed by a
//! self-consistent weak-coupling Dyson solve. The expansion is in U, with
//! hybridisation already included in the free contour propagator.
//!
//! # Equations
//!
//! `docs/ref/notes/inchworm-algorithm.md` and Erpenbeck *et al.*, PRL
//! **130**, 186301 (2023), motivate the initial advance by contour
//! separation. This implementation propagates a single-particle kernel
//! with `G(i,i) = n`. It does not enumerate the restricted many-body
//! propagator diagrams of the hybridisation expansion. At `U = 0` the
//! free kernel is returned directly. The historical NCA and OCA labels
//! here refer to the bubble and optional crossing channel below.
//!
//! The self-consistent second-order Born skeleton is
//!
//! ```text
//! Sigma_2(s, s') = U^2 G(s, s') G(s, s') G(s', s)
//! ```
//!
//! The stored kernel is the physical contour propagator divided by `i`.
//! The two tail weights each carry `-i`, so their product supplies the
//! minus sign in the imaginary-time Dyson correction. At half filling the
//! isolated atom has `G^R(t) = -i cos(U t/2)`. Higher orders are ladder chains
//!
//! ```text
//! Sigma = Sigma_2 + sum_{r >= 1} U^r (Pi_h W)^r Sigma_2
//! ```
//!
//! with the particle-hole bubble `Pi_h(s, s') = G(s, s') G(s', s)` and, for the
//! OCA closure, the one-crossing cousins that replace exactly one bubble by the
//! particle-particle bubble `Pi_p(s, s') = G(s, s') G(s, s')`. `W` is the
//! contour quadrature weight of the contracted vertex.
//!
//! The contour-ordered Dyson equation is discretised with the trapezoid weight
//! on *both* contracted indices, `G = G0 + G0 W Sigma W G`, the same measure
//! that [`Self::layer_advance`] uses. Weighting only the inner index (the
//! earlier form) is not the discretisation of the convolution: it shifted the
//! `U = 0.2` calibration from `n = 0.5829` (`dn = +8.8e-4`) to `0.5771`
//! (`dn = -4.9e-3`) and inflated the `dt`-halving drift from `0.02%` to `1.7%`.
//!
//! The static Hartree vertex is *not* a skeleton of the expansion above; it is
//! folded into the propagator as the level shift `eps_0 -> eps_0 + U n`
//! (note §7 initialises the self-consistency from the lower orders). This keeps
//! the equal-time contour ambiguity out of the self-energy and reuses the
//! closed-form kernel.
//!
//! # What this module does and does not do
//!
//! It is deterministic: there is no Monte Carlo weight, so `mean_phase` is not
//! a Metropolis average. It is the deterministic analogue -- the phase
//! cancellation of the truncated diagram series at the probe times. It is the
//! right diagnostic for the same question (how much do the retained orders
//! cancel) and it is reported next to the vertex-order histogram so that the
//! truncation is visible. Increasing the rung count does not guarantee
//! accuracy or conservation. Check both against independent references.
//!
//! # Known limitations
//!
//! * The self-consistency closes on `G(t, t)` evaluated at `probe.origin()`
//!   ([`InchwormKeldysh::solve`]). Equal-time interpolation stays on the
//!   diagonal. Finite quadrature still permits density drift, and off-grid
//!   unequal-time probes within one spacing can sample the fermionic jump.
//! * The skeleton is truncated, not enumerated: there is no explicit
//!   inchworm-proper predicate, no Wang-Landau normalisation and no stochastic
//!   error bar, so "every diagram counted exactly once" (note §5) is only
//!   tested through its consequences (`U = 0` exactness, the third-order
//!   family and the plateau in time).
//!
//! [`super::keldysh`]: super::keldysh

use nalgebra::{Complex, DMatrix};

use super::keldysh::{ContourPropagator, KeldyshContour, KeldyshModel, KeldyshProbe};
use super::SteadyError;

/// Complex contour-ordered propagator value.
type C = Complex<f64>;

/// Maximum number of terms of the Dyson Neumann series used by the phase
/// diagnostic.
const NEUMANN_TERMS: usize = 64;

/// Quadrature grid on the closed Keldysh contour.
///
/// The contour is parametrised by `s in [0, L]` with `L = 2 T_max + beta`. The
/// grid is uniform *per branch*: `n` cells of width `dt = T_max / n` on the
/// forward and backward real-time branches, and `m` cells of width
/// `dt_im = beta / m` on the imaginary tail, with `n` and `m` chosen from the
/// requested resolution so that both turning points are grid nodes. Forcing the
/// turning points onto the grid is not cosmetic: `J(s) = dz/ds` jumps there, and
/// a node that straddles the jump turns the quadrature into a first-order
/// scheme whose error depends on the parity of the resolution.
///
/// The weights are the piecewise trapezoid rule of `J`: a free end carries half
/// a cell, an interior node a full cell, and a turning point the sum of the two
/// one-sided half cells. The weights of the closed contour therefore sum to
/// `-i beta` exactly, for every resolution.
#[derive(Debug, Clone, PartialEq)]
pub struct ContourGrid {
    contour: KeldyshContour,
    forward_cells: usize,
    tail_cells: usize,
    spacing: f64,
    tail_spacing: f64,
    parameters: Vec<f64>,
    weights: Vec<C>,
}

impl ContourGrid {
    /// Builds a grid of about `steps` cells on `contour`.
    ///
    /// `steps` is a target, not a promise: the branch resolutions are rounded so
    /// that `T_max` and `2 T_max` are nodes. The realised cell count is
    /// [`Self::steps`].
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] for fewer than eight requested
    /// cells, or a contour without positive finite real and imaginary extents.
    pub fn new(contour: KeldyshContour, steps: usize) -> Result<Self, SteadyError> {
        if steps < 8 {
            return Err(SteadyError::parameter(
                "steps",
                "at least eight contour cells are required",
            ));
        }
        let max_time = contour.max_time();
        let beta = contour.beta();
        let length = contour.length();
        if !length.is_finite() || length <= 0.0 || max_time <= 0.0 || beta <= 0.0 {
            return Err(SteadyError::parameter(
                "contour",
                "the contour needs a positive finite real extent and inverse temperature",
            ));
        }
        let target = length / steps as f64;
        let forward_cells = ((max_time / target).round() as usize).max(1);
        let spacing = max_time / forward_cells as f64;
        let tail_cells = ((beta / spacing).round() as usize).max(1);
        let tail_spacing = beta / tail_cells as f64;
        let points = 2 * forward_cells + tail_cells + 1;
        let mut parameters = Vec::with_capacity(points);
        let mut weights = Vec::with_capacity(points);
        for index in 0..=forward_cells {
            parameters.push(index as f64 * spacing);
            weights.push(if index == 0 {
                C::new(0.5 * spacing, 0.0)
            } else if index == forward_cells {
                // the turning point is shared by the two real-time branches and
                // their currents cancel
                C::new(0.0, 0.0)
            } else {
                C::new(spacing, 0.0)
            });
        }
        for index in 1..=forward_cells {
            parameters.push(max_time + index as f64 * spacing);
            weights.push(if index == forward_cells {
                // second turning point: half of the backward branch and half of
                // the imaginary tail
                C::new(-0.5 * spacing, -0.5 * tail_spacing)
            } else {
                C::new(-spacing, 0.0)
            });
        }
        for index in 1..=tail_cells {
            parameters.push(2.0 * max_time + index as f64 * tail_spacing);
            weights.push(if index == tail_cells {
                C::new(0.0, -0.5 * tail_spacing)
            } else {
                C::new(0.0, -tail_spacing)
            });
        }
        Ok(Self {
            contour,
            forward_cells,
            tail_cells,
            spacing,
            tail_spacing,
            parameters,
            weights,
        })
    }

    /// The contour the grid discretises.
    #[must_use]
    pub fn contour(&self) -> KeldyshContour {
        self.contour
    }

    /// Realised number of cells, `2 n + m`.
    #[must_use]
    pub fn steps(&self) -> usize {
        2 * self.forward_cells + self.tail_cells
    }

    /// Number of cells on each real-time branch.
    #[must_use]
    pub fn forward_cells(&self) -> usize {
        self.forward_cells
    }

    /// Cell width `dt` of the two real-time branches.
    #[must_use]
    pub fn spacing(&self) -> f64 {
        self.spacing
    }

    /// Cell width of the imaginary tail.
    #[must_use]
    pub fn tail_spacing(&self) -> f64 {
        self.tail_spacing
    }

    /// Number of grid nodes, `steps + 1`.
    #[must_use]
    pub fn points(&self) -> usize {
        self.parameters.len()
    }

    /// Contour parameter of node `index`.
    #[must_use]
    pub fn parameter(&self, index: usize) -> f64 {
        self.parameters[index]
    }

    /// Quadrature weights of every node.
    #[must_use]
    pub fn weights(&self) -> &[C] {
        &self.weights
    }

    /// Sum of the quadrature weights, which must equal `-i beta`.
    #[must_use]
    pub fn weight_sum(&self) -> C {
        self.weights
            .iter()
            .fold(C::new(0.0, 0.0), |total, weight| total + weight)
    }

    /// Node index of a contour parameter, if the parameter lands on the grid.
    #[must_use]
    pub fn index_of(&self, parameter: f64) -> Option<usize> {
        if !parameter.is_finite() {
            return None;
        }
        self.parameters
            .iter()
            .position(|&node| (node - parameter).abs() <= 1.0e-9 * (1.0 + node.abs()))
    }

    /// Restriction of the closed-form kernel to the grid, row-major.
    #[must_use]
    pub fn bare_propagator(&self, propagator: &ContourPropagator) -> Vec<C> {
        let points = self.points();
        let mut values = vec![C::new(0.0, 0.0); points * points];
        for row in 0..points {
            for column in 0..points {
                values[row * points + column] =
                    propagator.kernel(self.parameters[row], self.parameters[column]);
            }
        }
        values
    }

    /// Locates `parameter` between two nodes and snaps to a node when the
    /// deviation is below the roundoff of the local cell width.
    fn bracket(&self, parameter: f64) -> (usize, f64) {
        let last = self.points() - 1;
        let clamped = parameter.clamp(0.0, self.parameters[last]);
        let mut lower = 0;
        while lower + 1 < last && self.parameters[lower + 1] <= clamped {
            lower += 1;
        }
        let width = self.parameters[lower + 1] - self.parameters[lower];
        let mut fraction = if width > 0.0 {
            (clamped - self.parameters[lower]) / width
        } else {
            0.0
        };
        if fraction < 1.0e-9 {
            fraction = 0.0;
        } else if fraction > 1.0 - 1.0e-9 {
            fraction = 1.0;
        }
        (lower, fraction)
    }

    /// Interpolate along the diagonal at equal times to avoid crossing the
    /// fermionic jump. Elsewhere use bilinear interpolation.
    #[must_use]
    pub fn evaluate(&self, values: &[C], row: f64, column: f64) -> C {
        let points = self.points();
        let (row0, row_fraction) = self.bracket(row);
        let row1 = (row0 + 1).min(points - 1);
        if row == column {
            return values[row0 * points + row0] * (1.0 - row_fraction)
                + values[row1 * points + row1] * row_fraction;
        }
        let (column0, column_fraction) = self.bracket(column);
        let column1 = (column0 + 1).min(points - 1);
        let first = values[row0 * points + column0] * (1.0 - column_fraction)
            + values[row0 * points + column1] * column_fraction;
        let second = values[row1 * points + column0] * (1.0 - column_fraction)
            + values[row1 * points + column1] * column_fraction;
        first * (1.0 - row_fraction) + second * row_fraction
    }
}

/// Control parameters of the deterministic inchworm.
///
/// `steps` is the contour resolution, `max_rungs` the number of retained
/// ladder rungs (`1` keeps only the NCA bubble, `2` adds the first
/// one-crossing cousin when `oca` is set), and the remaining fields drive the
/// fixed-point iteration of the self-consistency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InchwormKeldyshConfig {
    /// Number of contour cells.
    pub steps: usize,
    /// Retained ladder rungs of the skeleton self-energy.
    pub max_rungs: usize,
    /// Retain the one-crossing (OCA) cousins of every rung.
    pub oca: bool,
    /// Maximum number of fixed-point sweeps.
    pub sweeps: usize,
    /// Linear mixing of the fixed-point update.
    pub mixing: f64,
    /// Convergence tolerance on the largest matrix increment.
    pub tolerance: f64,
}

impl Default for InchwormKeldyshConfig {
    fn default() -> Self {
        Self {
            steps: 130,
            max_rungs: 1,
            oca: false,
            sweeps: 200,
            mixing: 0.6,
            tolerance: 1.0e-11,
        }
    }
}

impl InchwormKeldyshConfig {
    /// Default configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Replaces the contour resolution.
    #[must_use]
    pub fn with_steps(mut self, steps: usize) -> Self {
        self.steps = steps;
        self
    }

    /// Replaces the truncation order.
    #[must_use]
    pub fn with_rungs(mut self, max_rungs: usize, oca: bool) -> Self {
        self.max_rungs = max_rungs;
        self.oca = oca;
        self
    }

    /// Replaces the fixed-point iteration control.
    #[must_use]
    pub fn with_iteration(mut self, sweeps: usize, mixing: f64, tolerance: f64) -> Self {
        self.sweeps = sweeps;
        self.mixing = mixing;
        self.tolerance = tolerance;
        self
    }

    /// Validates the configuration.
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] for an empty truncation, a
    /// non-positive sweep budget, or a mixing weight outside `(0, 1]`.
    pub fn validate(&self) -> Result<(), SteadyError> {
        if self.max_rungs == 0 {
            return Err(SteadyError::parameter(
                "max_rungs",
                "at least the NCA bubble is required",
            ));
        }
        if self.sweeps == 0 {
            return Err(SteadyError::parameter(
                "sweeps",
                "at least one fixed-point sweep is required",
            ));
        }
        if !self.mixing.is_finite() || self.mixing <= 0.0 || self.mixing > 1.0 {
            return Err(SteadyError::parameter(
                "mixing",
                "the mixing weight must lie in (0, 1]",
            ));
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(SteadyError::parameter(
                "tolerance",
                "the tolerance must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Skeleton self-energy of the truncated expansion, with the diagnostic weights
/// of the retained orders.
struct Skeleton {
    values: Vec<C>,
    orders: Vec<(usize, f64)>,
    cancellation: f64,
}

/// Outcome of one deterministic inchworm solve.
#[derive(Debug, Clone, PartialEq)]
pub struct InchwormKeldyshSolution {
    occupation: f64,
    max_density_drift: f64,
    max_collision_residual: f64,
    one_pass_occupation: f64,
    lesser: Vec<C>,
    greater: Vec<C>,
    retarded: Vec<C>,
    offsets: Vec<f64>,
    hartree_shift: f64,
    sweeps: usize,
    residual: f64,
    density_residual: f64,
    mean_phase: f64,
    mean_order: f64,
    phase_self_energy: f64,
    contracted: bool,
    order_weights: Vec<(usize, f64)>,
}

impl InchwormKeldyshSolution {
    /// Steady-state occupation per spin, `Re G(s0, s0)` at the probe origin.
    #[must_use]
    pub fn occupation(&self) -> f64 {
        self.occupation
    }

    /// Largest absolute deviation of the forward-branch equal-time density
    /// from its probe-origin value. In equilibrium it should vanish.
    #[must_use]
    pub fn max_density_drift(&self) -> f64 {
        self.max_density_drift
    }

    /// Maximum forward-branch diagonal norm of `Sigma W G - G W Sigma`.
    /// The local interaction commutes with the density. Its contribution
    /// to the continuity equation must vanish at a conserving fixed point.
    #[must_use]
    pub fn max_collision_residual(&self) -> f64 {
        self.max_collision_residual
    }

    /// Occupation after a single application of the inchworm map to the bare
    /// input, i.e. after the first fixed-point sweep. The difference to
    /// [`Self::occupation`] is what the restricted-propagator dressing adds on
    /// top of the lowest-order advance.
    #[must_use]
    pub fn one_pass_occupation(&self) -> f64 {
        self.one_pass_occupation
    }

    /// `G^<(dt) = i conj(G(s0, s0 + dt))` at the probe offsets.
    #[must_use]
    pub fn lesser(&self) -> &[C] {
        &self.lesser
    }

    /// `G^>(dt) = i G(s0 + dt, s0)` at the probe offsets.
    #[must_use]
    pub fn greater(&self) -> &[C] {
        &self.greater
    }

    /// Retarded propagator `G^r(dt) = theta(dt) (G^> - G^<)` at the probe
    /// offsets. At zero offset the contour ties resolve to the later point, so
    /// the value is the equal-time anticommutator `-i`.
    #[must_use]
    pub fn retarded(&self) -> &[C] {
        &self.retarded
    }

    /// Probe time differences, in the order of the constructor.
    #[must_use]
    pub fn offsets(&self) -> &[f64] {
        &self.offsets
    }

    /// Hartree level shift `U n` folded into the propagator.
    #[must_use]
    pub fn hartree_shift(&self) -> f64 {
        self.hartree_shift
    }

    /// Fixed-point sweeps actually performed.
    #[must_use]
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }

    /// Largest matrix increment of the last sweep.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.residual
    }

    /// Density increment of the last sweep.
    #[must_use]
    pub fn density_residual(&self) -> f64 {
        self.density_residual
    }

    /// Deterministic phase-cancellation measure of the Dyson Neumann series at
    /// the probe offsets: `|sum_m t_m| / sum_m |t_m|`. This is not a Metropolis
    /// average; see the module documentation.
    #[must_use]
    pub fn mean_phase(&self) -> f64 {
        self.mean_phase
    }

    /// Magnitude-weighted mean diagram order of the same series, counting the
    /// two vertices of the lowest self-energy insertion.
    #[must_use]
    pub fn mean_order(&self) -> f64 {
        self.mean_order
    }

    /// Phase-cancellation measure of the skeleton self-energy terms alone.
    #[must_use]
    pub fn phase_self_energy(&self) -> f64 {
        self.phase_self_energy
    }

    /// Whether the Dyson Neumann series contracted over the retained terms.
    /// When it did not, [`Self::mean_phase`] is a truncated partial sum.
    #[must_use]
    pub fn contracted(&self) -> bool {
        self.contracted
    }

    /// Magnitude-weighted histogram of the retained skeleton orders, as
    /// `(vertex order, weight)` with the weights normalised to one.
    #[must_use]
    pub fn order_weights(&self) -> &[(usize, f64)] {
        &self.order_weights
    }
}

/// Deterministic steady-state inchworm on the closed Keldysh contour.
#[derive(Debug, Clone, PartialEq)]
pub struct InchwormKeldysh {
    model: KeldyshModel,
    grid: ContourGrid,
    config: InchwormKeldyshConfig,
}

impl InchwormKeldysh {
    /// Builds the solver for `model`.
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] for an invalid configuration or
    /// a contour that cannot be gridded.
    pub fn new(model: &KeldyshModel, config: InchwormKeldyshConfig) -> Result<Self, SteadyError> {
        config.validate()?;
        let grid = ContourGrid::new(model.contour(), config.steps)?;
        Ok(Self {
            model: model.clone(),
            grid,
            config,
        })
    }

    /// The model being solved.
    #[must_use]
    pub fn model(&self) -> &KeldyshModel {
        &self.model
    }

    /// The contour grid.
    #[must_use]
    pub fn grid(&self) -> &ContourGrid {
        &self.grid
    }

    /// The configuration.
    #[must_use]
    pub fn config(&self) -> &InchwormKeldyshConfig {
        &self.config
    }

    /// Solves the self-consistency and samples the probe.
    ///
    /// # Errors
    ///
    /// Returns [`SteadyError::InvalidParameter`] when the probe reaches past the
    /// forward branch, or when the Dyson matrix is singular on the grid.
    pub fn solve(&self, probe: &KeldyshProbe) -> Result<InchwormKeldyshSolution, SteadyError> {
        let contour = self.model.contour();
        let reach = probe.origin() + probe.offsets().iter().copied().fold(0.0, f64::max);
        if reach > contour.max_time() + 1.0e-12 {
            return Err(SteadyError::parameter(
                "probe",
                "the probe must stay on the forward branch",
            ));
        }
        let points = self.grid.points();
        let interaction = self.model.interaction().abs();
        let base = ContourPropagator::new(&self.model);
        let bare = self.grid.bare_propagator(&base);
        let mut occupation = base.occupation();
        let mut green = bare.clone();
        let mut one_pass = occupation;
        let mut sweeps = 0_usize;
        let mut residual = 0.0_f64;
        let mut density_residual = 0.0_f64;
        let mut hartree = 0.0_f64;
        let mut skeleton = Skeleton {
            values: vec![C::new(0.0, 0.0); points * points],
            orders: vec![(2, 0.0)],
            cancellation: 1.0,
        };

        if interaction > 0.0 {
            // One literal inchworm pass: bare self-energy, layers in order of
            // contour separation, dressed below the split only.
            skeleton = self.self_energy(&bare, points);
            green = self.layer_advance(&bare, &skeleton.values, points);
            for sweep in 1..=self.config.sweeps {
                hartree = interaction * occupation;
                let shifted = self.shifted_bare(hartree)?;
                skeleton = self.self_energy(&green, points);
                let updated = self.dyson(&shifted, &skeleton.values, points)?;
                let mut increment = 0.0_f64;
                for (slot, fresh) in green.iter_mut().zip(updated.iter()) {
                    increment = increment.max((*fresh - *slot).norm());
                    *slot = *slot * (1.0 - self.config.mixing) + *fresh * self.config.mixing;
                }
                let next = self.occupation_at(&green, probe.origin());
                if sweep == 1 {
                    one_pass = next;
                }
                density_residual = (next - occupation).abs();
                occupation = next;
                residual = increment;
                sweeps = sweep;
                if increment <= self.config.tolerance {
                    break;
                }
            }
        }

        // Probe extraction.
        let origin = probe.origin();
        let mut lesser = Vec::with_capacity(probe.offsets().len());
        let mut greater = Vec::with_capacity(probe.offsets().len());
        let mut retarded = Vec::with_capacity(probe.offsets().len());
        for &offset in probe.offsets() {
            let forward = self.grid.evaluate(&green, origin, origin + offset);
            let backward = self.grid.evaluate(&green, origin + offset, origin);
            lesser.push(C::new(0.0, 1.0) * forward.conj());
            if offset == 0.0 {
                greater.push(C::new(0.0, 1.0) * (occupation - 1.0));
                retarded.push(C::new(0.0, -1.0));
            } else {
                greater.push(C::new(0.0, 1.0) * backward);
                retarded.push(C::new(0.0, 1.0) * backward - C::new(0.0, 1.0) * forward.conj());
            }
        }

        let phase_self_energy = skeleton.cancellation;
        let raw: f64 = skeleton.orders.iter().map(|(_, weight)| weight).sum();
        let order_weights = skeleton
            .orders
            .iter()
            .map(|&(order, weight)| (order, if raw > 0.0 { weight / raw } else { 0.0 }))
            .collect();
        let (mean_phase, mean_order, contracted) = if interaction > 0.0 {
            let shifted = self.shifted_bare(hartree)?;
            self.expansion_diagnostics(&shifted, &skeleton.values, origin, probe.offsets(), points)
        } else {
            (1.0, 0.0, true)
        };

        let max_density_drift = (0..=self.grid.forward_cells())
            .map(|i| (green[i * points + i].re - occupation).abs())
            .fold(0.0, f64::max);
        // Use the self-energy actually used by the last Dyson solve. This
        // also exposes any mismatch due to incomplete fixed-point iteration.
        let max_collision_residual = (0..=self.grid.forward_cells())
            .map(|i| {
                self.grid
                    .weights()
                    .iter()
                    .enumerate()
                    .map(|(j, &w)| {
                        let ij = i * points + j;
                        let ji = j * points + i;
                        w * (skeleton.values[ij] * green[ji] - green[ij] * skeleton.values[ji])
                    })
                    .sum::<C>()
                    .norm()
            })
            .fold(0.0, f64::max);
        Ok(InchwormKeldyshSolution {
            occupation,
            max_density_drift,
            max_collision_residual,
            one_pass_occupation: one_pass,
            lesser,
            greater,
            retarded,
            offsets: probe.offsets().to_vec(),
            hartree_shift: hartree,
            sweeps,
            residual,
            density_residual,
            mean_phase,
            mean_order,
            phase_self_energy,
            contracted,
            order_weights,
        })
    }

    /// Occupation at a contour parameter.
    fn occupation_at(&self, green: &[C], parameter: f64) -> f64 {
        self.grid.evaluate(green, parameter, parameter).re
    }

    /// Bare propagator of the model with the impurity level shifted by `shift`.
    fn shifted_bare(&self, shift: f64) -> Result<Vec<C>, SteadyError> {
        if shift == 0.0 {
            return Ok(self
                .grid
                .bare_propagator(&ContourPropagator::new(&self.model)));
        }
        let model = KeldyshModel::from_matrices(
            self.model.bath_one_body().clone(),
            self.model.couplings().to_vec(),
            self.model.epsilon_0() + shift,
            0.0,
            self.model.contour(),
        )?;
        Ok(self.grid.bare_propagator(&ContourPropagator::new(&model)))
    }

    /// Skeleton self-energy of the truncated hybridisation expansion.
    #[allow(clippy::needless_range_loop)]
    fn self_energy(&self, green: &[C], points: usize) -> Skeleton {
        let interaction = self.model.interaction();
        let square = interaction * interaction;
        let mut seed = vec![C::new(0.0, 0.0); points * points];
        for row in 0..points {
            for column in 0..points {
                let forward = green[row * points + column];
                let backward = green[column * points + row];
                seed[row * points + column] = square * forward * forward * backward;
            }
        }
        let mut total = seed.clone();
        let mut orders = vec![(2_usize, magnitude(&seed))];
        let mut retained = magnitude(&seed);
        if self.config.max_rungs > 1 {
            // Bubble kernels with the weight of the contracted (right) vertex
            // folded into the column index.
            let weights = &self.grid.weights;
            let mut hole = vec![C::new(0.0, 0.0); points * points];
            let mut particle = vec![C::new(0.0, 0.0); points * points];
            for row in 0..points {
                for column in 0..points {
                    let forward = green[row * points + column];
                    let backward = green[column * points + row];
                    hole[row * points + column] = forward * backward * weights[column];
                    particle[row * points + column] = forward * forward * weights[column];
                }
            }
            let mut chain = seed.clone();
            for rung in 1..self.config.max_rungs {
                chain = contour_product(&hole, &chain, points);
                let scale = interaction.powi(rung as i32);
                for (slot, term) in total.iter_mut().zip(chain.iter()) {
                    *slot += *term * scale;
                }
                let mut weight = scale.abs() * magnitude(&chain);
                if self.config.oca {
                    // Exactly one of the `rung` bubbles is the particle-particle
                    // one; enumerate its position and reuse the particle-hole
                    // chain on both sides.
                    let mut prefix = Vec::with_capacity(rung);
                    let mut inner = seed.clone();
                    prefix.push(inner.clone());
                    for _ in 0..rung - 1 {
                        inner = contour_product(&hole, &inner, points);
                        prefix.push(inner.clone());
                    }
                    for position in 0..rung {
                        let mut cousin = contour_product(&particle, &prefix[position], points);
                        for _ in 0..rung - 1 - position {
                            cousin = contour_product(&hole, &cousin, points);
                        }
                        for (slot, term) in total.iter_mut().zip(cousin.iter()) {
                            *slot += *term * scale;
                        }
                        weight += scale.abs() * magnitude(&cousin);
                    }
                }
                orders.push((2 + rung, weight));
                retained += weight;
            }
        }
        let cancellation = if retained > 0.0 {
            magnitude(&total) / retained
        } else {
            1.0
        };
        Skeleton {
            values: total,
            orders,
            cancellation,
        }
    }

    /// One application of the inchworm map: a single pass over contour-separation
    /// layers with the restricted propagator `Gbar` (note §4, Eq. 39). Entries of
    /// separation `layer` only read strictly smaller separations, so the pass is
    /// a genuine layer-by-layer advance rather than a self-consistent solve.
    #[allow(clippy::needless_range_loop)]
    fn layer_advance(&self, bare: &[C], sigma: &[C], points: usize) -> Vec<C> {
        let weights = &self.grid.weights;
        let mut green = bare.to_vec();
        // Each column depends only on shorter separations in that column.
        // Cache the inner sum for every middle index, including future rows,
        // so advancing a layer adds just one term per index (O(N^3) total).
        for column in 0..points {
            let mut inner = vec![C::new(0.0, 0.0); points];
            for row in column + 1..points {
                let lower = row - 1;
                for middle in column..points {
                    inner[middle] += sigma[middle * points + lower]
                        * weights[lower]
                        * green[lower * points + column];
                }
                let mut value = bare[row * points + column];
                let mut feedback = C::new(0.0, 0.0);
                for middle in column..=row {
                    let incoming = bare[row * points + middle];
                    if incoming.norm() == 0.0 {
                        continue;
                    }
                    value += incoming * weights[middle] * inner[middle];
                    feedback +=
                        incoming * weights[middle] * sigma[middle * points + row] * weights[row];
                }
                green[row * points + column] = value / (C::new(1.0, 0.0) - feedback);
            }
        }
        green
    }

    /// Resolves the contour-ordered Dyson equation `G = G0 + G0 Sigma W G`.
    #[allow(clippy::needless_range_loop)]
    fn dyson(&self, bare: &[C], sigma: &[C], points: usize) -> Result<Vec<C>, SteadyError> {
        let weights = &self.grid.weights;
        let mut lhs = DMatrix::<C>::zeros(points, points);
        for row in 0..points {
            for column in 0..points {
                let mut accumulator = C::new(0.0, 0.0);
                for middle in 0..points {
                    // Both contraction points carry the trapezoid weight: the
                    // continuum convolution is ∫∫ G0(i,m) Sigma(m,n) G(n,j).
                    // Dropping the weight on the inner index made the Dyson
                    // solution dependent on the contour position, so that the
                    // fixed point closed at `probe.origin()` differed from the
                    // one closed elsewhere (see the literature audit).
                    accumulator += bare[row * points + middle]
                        * sigma[middle * points + column]
                        * weights[middle];
                }
                let entry = accumulator * weights[column];
                lhs[(row, column)] = if row == column {
                    C::new(1.0, 0.0) - entry
                } else {
                    -entry
                };
            }
        }
        let rhs = DMatrix::<C>::from_fn(points, points, |row, column| bare[row * points + column]);
        let solution = lhs
            .lu()
            .solve(&rhs)
            .ok_or_else(|| SteadyError::parameter("dyson", "the Dyson matrix is singular"))?;
        let mut values = vec![C::new(0.0, 0.0); points * points];
        for row in 0..points {
            for column in 0..points {
                values[row * points + column] = solution[(row, column)];
            }
        }
        Ok(values)
    }

    /// One term of the Neumann series, `A <- G0 Sigma W A`.
    #[allow(clippy::needless_range_loop)]
    fn dyson_step(&self, bare: &[C], sigma: &[C], current: &[C], points: usize) -> Vec<C> {
        let weights = &self.grid.weights;
        let mut dressed = vec![C::new(0.0, 0.0); points * points];
        for row in 0..points {
            for column in 0..points {
                let mut accumulator = C::new(0.0, 0.0);
                for middle in 0..points {
                    accumulator += sigma[row * points + middle]
                        * weights[middle]
                        * current[middle * points + column];
                }
                dressed[row * points + column] = accumulator;
            }
        }
        contour_product(bare, &dressed, points)
    }

    /// Phase cancellation of the Dyson Neumann series at the probe offsets.
    fn expansion_diagnostics(
        &self,
        bare: &[C],
        sigma: &[C],
        origin: f64,
        offsets: &[f64],
        points: usize,
    ) -> (f64, f64, bool) {
        let mut current = bare.to_vec();
        let mut retained = vec![current.clone()];
        let mut previous = matrix_norm(&current);
        let mut contracted = true;
        for _ in 1..NEUMANN_TERMS {
            current = self.dyson_step(bare, sigma, &current, points);
            let norm = matrix_norm(&current);
            if norm == 0.0 || norm <= 1.0e-15 * previous.max(1.0e-300) {
                break;
            }
            if norm > previous {
                contracted = false;
            }
            previous = norm;
            retained.push(current.clone());
        }
        let mut phase_total = 0.0_f64;
        let mut phase_weight = 0.0_f64;
        let mut order_total = 0.0_f64;
        for &offset in offsets {
            let mut value = C::new(0.0, 0.0);
            let mut magnitude = 0.0_f64;
            let mut order = 0.0_f64;
            for (term, matrix) in retained.iter().enumerate() {
                let entry = self.grid.evaluate(matrix, origin, origin + offset);
                value += entry;
                magnitude += entry.norm();
                order += term as f64 * entry.norm();
            }
            phase_total += value.norm();
            phase_weight += magnitude;
            order_total += order;
        }
        let mean_phase = if phase_weight > 0.0 {
            phase_total / phase_weight
        } else {
            1.0
        };
        let mean_order = if phase_weight > 0.0 {
            order_total / phase_weight + 2.0
        } else {
            2.0
        };
        (mean_phase, mean_order, contracted)
    }
}

/// Contour-ordered product of two grid matrices, `sum_k left(i, k) right(k, j)`.
#[allow(clippy::needless_range_loop)]
fn contour_product(left: &[C], right: &[C], points: usize) -> Vec<C> {
    let mut product = vec![C::new(0.0, 0.0); points * points];
    for row in 0..points {
        for column in 0..points {
            let mut accumulator = C::new(0.0, 0.0);
            for middle in 0..points {
                accumulator += left[row * points + middle] * right[middle * points + column];
            }
            product[row * points + column] = accumulator;
        }
    }
    product
}

/// Sum of the entry magnitudes of a grid matrix.
fn magnitude(values: &[C]) -> f64 {
    values.iter().map(|value| value.norm()).sum()
}

/// Frobenius norm of a grid matrix.
fn matrix_norm(values: &[C]) -> f64 {
    values
        .iter()
        .map(|value| value.norm_sqr())
        .sum::<f64>()
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::steady::keldysh::BathLevel;

    fn bath() -> Vec<BathLevel> {
        vec![BathLevel::new(-1.0, 0.8), BathLevel::new(1.0, 0.8)]
    }

    fn model(interaction: f64, max_time: f64) -> KeldyshModel {
        KeldyshModel::new(
            -0.3,
            interaction,
            KeldyshContour::new(max_time, 5.0).unwrap(),
            &bath(),
        )
        .unwrap()
    }

    #[test]
    fn weights_sum_to_minus_i_beta() {
        let grid = ContourGrid::new(KeldyshContour::new(4.0, 5.0).unwrap(), 130).unwrap();
        let sum = grid.weight_sum();
        assert!((sum.re).abs() < 1.0e-12, "real part {}", sum.re);
        assert!((sum.im + 5.0).abs() < 1.0e-12, "imaginary part {}", sum.im);
        // the turning points carry the average of the two branches
        let turn = grid.index_of(4.0).expect("turning point on the grid");
        assert!(grid.weights()[turn].norm() < 1.0e-15);
        let tail = grid.index_of(8.0).expect("tail junction on the grid");
        assert!((grid.weights()[tail].re + 0.5 * grid.spacing()).abs() < 1.0e-12);
        assert!((grid.weights()[tail].im + 0.5 * grid.tail_spacing()).abs() < 1.0e-12);
        assert_eq!(grid.steps(), 2 * grid.forward_cells() + grid.tail_cells);
        assert!(grid.parameter(grid.points() - 1) - 13.0 < 1.0e-12);
    }

    #[test]
    fn bare_grid_matches_closed_form_kernel() {
        let reference = model(0.0, 4.0);
        let propagator = ContourPropagator::new(&reference);
        let grid = ContourGrid::new(reference.contour(), 130).unwrap();
        let values = grid.bare_propagator(&propagator);
        let points = grid.points();
        for row in [0_usize, 8, 40, 80, 130] {
            for column in [0_usize, 5, 40, 90, 130] {
                let expected = propagator.kernel(grid.parameter(row), grid.parameter(column));
                assert!((values[row * points + column] - expected).norm() < 1.0e-14);
            }
        }
        assert!((values[5 * points + 5].re - propagator.occupation()).abs() < 1.0e-14);
    }

    #[test]
    fn u_zero_is_structurally_exact() {
        let reference = model(0.0, 4.0);
        let propagator = ContourPropagator::new(&reference);
        let config = InchwormKeldyshConfig::new().with_steps(130);
        let solver = InchwormKeldysh::new(&reference, config).unwrap();
        let probe = KeldyshProbe::new(0.8, vec![0.0, 0.3, 0.7, 1.3]).unwrap();
        let solution = solver.solve(&probe).unwrap();
        assert!(
            (solution.occupation() - propagator.occupation()).abs() < 1.0e-12,
            "{} vs {}",
            solution.occupation(),
            propagator.occupation()
        );
        assert!((solution.lesser()[0] - C::new(0.0, propagator.occupation())).norm() < 1.0e-12);
        assert!(
            (solution.greater()[0] - C::new(0.0, propagator.occupation() - 1.0)).norm() < 1.0e-12
        );
        assert!((solution.retarded()[0] - C::new(0.0, -1.0)).norm() < 1.0e-15);
        assert!(solution.mean_phase() > 1.0 - 1.0e-12);
        assert!(solution.sweeps() == 0);
    }
}
