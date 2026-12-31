//! Half-filled grand-canonical DQMC with a moving imaginary-time origin.

use nalgebra::DMatrix;
use rand::{Rng, RngExt};
use thiserror::Error;

use crate::capabilities::determinant::{DenseMatrix, MatrixError};
use crate::fermion::stabilization::{dense_from_nalgebra, nalgebra_from_dense, LogScaleProduct};
use crate::fermion::HubbardModel;
use crate::graph::CsrGraph;

// Re-factor short products before their singular scales become unresolved.
// The same spacing bounds the distance over which we propagate G by similarity.
const BLOCK_SLICES: usize = 4;

/// Errors from initializing or sweeping the half-filled thermal sampler.
#[derive(Debug, Error)]
pub enum ThermalDqmcError {
    /// The particle–hole reduction requires zero chemical potential.
    #[error("thermal DQMC requires zero chemical potential in the shifted Hubbard convention")]
    NonzeroChemicalPotential,
    /// The hopping graph admits no particle–hole sublattice transformation.
    #[error("thermal DQMC requires a bipartite hopping graph")]
    NonbipartiteGraph,
    /// One of the supplied auxiliary fields was neither -1 nor +1.
    #[error("invalid HS field {value} at index {index}, expected -1 or +1")]
    InvalidField {
        /// Slice-major field index.
        index: usize,
        /// Supplied field value.
        value: i8,
    },
    /// A ratio or Green's function acquired a non-finite entry.
    #[error("non-finite thermal DQMC arithmetic at slice {slice}")]
    NonFinite {
        /// Slice in the current traversal.
        slice: usize,
    },
    /// The stabilized factorization failed or the field length was incorrect.
    #[error(transparent)]
    Matrix(#[from] MatrixError),
}

/// Configuration-resolved estimators in the symmetric slice convention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalDqmcObservables {
    /// Total density per site (both spins).
    pub density: f64,
    /// Double occupancy per site.
    pub double_occupancy: f64,
    /// Total shifted Hubbard energy per site.
    pub energy: f64,
    /// Sign of the two-spin determinant weight, always +1 in this sector.
    pub sign: f64,
    /// Natural logarithm of the absolute two-spin determinant weight.
    pub log_abs_weight: f64,
}

/// Result of one complete forward sweep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalDqmcSweepReport {
    /// Accepted local flips.
    pub accepted: u64,
    /// Proposed local flips.
    pub proposed: u64,
    /// Natural logarithm of the final absolute determinant weight.
    pub log_abs_weight: f64,
    /// Number of stabilized Green's function resets during the sweep.
    pub rebuilds: usize,
    /// Largest entrywise difference between propagated and rebuilt Greens.
    pub max_green_drift: f64,
    /// Largest difference between accumulated flip log ratios and rebuilt log weights.
    pub max_log_weight_drift: f64,
}

/// Opt-in finite-temperature sampler for a bipartite Hubbard model at `mu = 0`.
///
/// The determinant traces sum over all particle numbers. Particle–hole symmetry
/// fixes the total density at half filling and gives a positive two-spin weight.
/// The sampler shifts the equal-time Green's function to each auxiliary-field
/// slice, then periodically resets it from stabilized left and right products.
/// The legacy [`super::DqmcSampler`] is a separate entry point.
pub struct ThermalDqmcSampler {
    model: HubbardModel,
    fields: Vec<i8>,
    sublattice: Vec<f64>,
    kinetic: KineticFactors,
    // At the cut before slice zero, in the potential-slice basis.
    green: DMatrix<f64>,
    log_abs_weight: f64,
}

impl ThermalDqmcSampler {
    /// Start from a random Ising field.
    pub fn new(model: HubbardModel, rng: &mut impl Rng) -> Result<Self, ThermalDqmcError> {
        let fields = (0..model.field_count())
            .map(|_| if rng.random::<bool>() { 1 } else { -1 })
            .collect();
        Self::from_fields(model, fields)
    }

    /// Start from specified Ising fields, ordered by slice and then site.
    pub fn from_fields(model: HubbardModel, fields: Vec<i8>) -> Result<Self, ThermalDqmcError> {
        if model.chemical_potential() != 0.0 {
            return Err(ThermalDqmcError::NonzeroChemicalPotential);
        }
        if fields.len() != model.field_count() {
            return Err(MatrixError::DimensionMismatch {
                expected: model.field_count(),
                actual: fields.len(),
            }
            .into());
        }
        for (index, &value) in fields.iter().enumerate() {
            if value != -1 && value != 1 {
                return Err(ThermalDqmcError::InvalidField { index, value });
            }
        }
        let sublattice = sublattice_signs(model.graph())?;
        let kinetic = KineticFactors::new(&model, &sublattice)?;
        let sites = model.site_count();
        let mut product = LogScaleProduct::new(sites);
        for block in fields.chunks(BLOCK_SLICES * sites) {
            product.push(&kinetic.block(block))?;
        }
        let (green, _, spin_log_det) = product.cyclic_equal_time(&LogScaleProduct::new(sites))?;
        let log_abs_weight = log_weight(model.lambda(), field_sum(&fields), spin_log_det, 0)?;
        Ok(Self {
            model,
            fields,
            sublattice,
            kinetic,
            green,
            log_abs_weight,
        })
    }

    /// Current auxiliary fields, ordered by slice and then site.
    pub fn fields(&self) -> &[i8] {
        &self.fields
    }

    /// Natural logarithm of the absolute two-spin determinant weight.
    pub fn log_abs_weight(&self) -> f64 {
        self.log_abs_weight
    }

    /// The up and down equal-time Greens at slice zero in the model's
    /// symmetric basis, where `G_ii = 1 - <n_i>`.
    pub fn equal_time_greens(&self) -> (DenseMatrix, DenseMatrix) {
        let up = &self.kinetic.half_hop * &self.green * &self.kinetic.inverse_half_hop;
        // P_down = J P_up^(-T) J, so G_down = I - J G_up^T J.
        let down = DMatrix::identity(up.nrows(), up.ncols())
            - conjugate_sublattice(&up.transpose(), &self.sublattice);
        (dense_from_nalgebra(&up), dense_from_nalgebra(&down))
    }

    /// Measure the configuration in the symmetric convention of [`HubbardModel`].
    pub fn measure(&self) -> ThermalDqmcObservables {
        let (up, down) = self.equal_time_greens();
        let sites = self.model.site_count();
        let mut double = 0.0;
        for i in 0..sites {
            double += (1.0 - up[(i, i)]) * (1.0 - down[(i, i)]);
        }
        let double_occupancy = double / sites as f64;
        let kinetic = self.model.kinetic_energy(&up) + self.model.kinetic_energy(&down);
        ThermalDqmcObservables {
            density: 1.0,
            double_occupancy,
            energy: kinetic / sites as f64 + self.model.interaction() * (double_occupancy - 0.25),
            sign: 1.0,
            log_abs_weight: self.log_abs_weight,
        }
    }

    /// Sweep the auxiliary field once. The configuration is committed after
    /// the final stabilized solve succeeds.
    pub fn sweep(
        &mut self,
        rng: &mut impl Rng,
    ) -> Result<ThermalDqmcSweepReport, ThermalDqmcError> {
        self.sweep_observed::<false>(rng, |_, _, _| {})
    }

    fn build_suffixes<const CHECK: bool>(
        &self,
        fields: &[i8],
        block_fields: usize,
        identity: &LogScaleProduct,
        observe: &mut impl FnMut(&'static str, usize, Option<usize>),
    ) -> Result<Vec<LogScaleProduct>, ThermalDqmcError> {
        let mut suffix = identity.clone();
        let mut suffixes = Vec::with_capacity(fields.len().div_ceil(block_fields) - 1);
        for (index, block) in fields.chunks(block_fields).enumerate().skip(1).rev() {
            let slice = index * BLOCK_SLICES;
            observe("suffix", slice, None);
            let product = self.kinetic.sweep_block::<CHECK>(block, slice)?;
            suffix.push(&product.transpose())?;
            suffixes.push(suffix.clone());
        }
        Ok(suffixes)
    }

    // Keep the ordinary sweep free of extra dense scans. The observer sees
    // the last operation even when a fallible solve aborts before commit.
    pub(crate) fn sweep_observed<const CHECK: bool>(
        &mut self,
        rng: &mut impl Rng,
        mut observe: impl FnMut(&'static str, usize, Option<usize>),
    ) -> Result<ThermalDqmcSweepReport, ThermalDqmcError> {
        let sites = self.model.site_count();
        let block_fields = BLOCK_SLICES * sites;
        let mut fields = self.fields.clone();
        let mut green = self.green.clone();
        let mut max_green_drift = 0.0_f64;
        let mut max_log_weight_drift = 0.0_f64;
        let lambda = self.model.lambda();
        let mut flips = FlipState {
            accepted: 0,
            field_sum: field_sum(&fields),
            carried_log_weight: self.log_abs_weight,
        };

        // Build the transpose of each unvisited suffix, so both checkpoint
        // chains can use left-multiplication in the log-scale factorization.
        // The first block starts from the stabilized G already in the sampler.
        let identity = LogScaleProduct::new(sites);
        let mut suffixes =
            self.build_suffixes::<CHECK>(&fields, block_fields, &identity, &mut observe)?;

        let mut prefix = LogScaleProduct::new(sites);
        for (block_index, block) in fields.chunks_mut(block_fields).enumerate() {
            let first_slice = block_index * BLOCK_SLICES;
            if block_index > 0 {
                let suffix = suffixes.pop().expect("one suffix per later block");
                observe("reset", first_slice, None);
                let (fresh, _, spin_log_det) = prefix.cyclic_equal_time(&suffix)?;
                max_green_drift = max_green_drift.max(green_drift(&green, &fresh, first_slice)?);
                green = fresh;
                let fresh_log_weight =
                    log_weight(lambda, flips.field_sum, spin_log_det, first_slice)?;
                max_log_weight_drift =
                    max_log_weight_drift.max((flips.carried_log_weight - fresh_log_weight).abs());
                if CHECK && !max_log_weight_drift.is_finite() {
                    return Err(ThermalDqmcError::NonFinite { slice: first_slice });
                }
                flips.carried_log_weight = fresh_log_weight;
                observe("rebuilt", first_slice, None);
            }
            for (offset, slice_fields) in block.chunks_mut(sites).enumerate() {
                let slice = first_slice + offset;
                observe("wrap", slice, None);
                self.kinetic.wrap(&mut green, slice_fields);
                if CHECK && !green.iter().all(|v| v.is_finite()) {
                    return Err(ThermalDqmcError::NonFinite { slice });
                }
                flips.update_slice::<CHECK>(
                    &mut green,
                    slice_fields,
                    slice,
                    lambda,
                    rng,
                    &mut observe,
                )?;
            }
            observe("prefix", first_slice, None);
            let product = self.kinetic.sweep_block::<CHECK>(block, first_slice)?;
            prefix.push(&product)?;
        }

        // After the last slice the cut is again at the origin, now with all
        // flipped slices in the prefix. Retain the exact reset for measurement.
        observe("reset", self.model.slices(), None);
        let (fresh, _, spin_log_det) = prefix.cyclic_equal_time(&identity)?;
        max_green_drift = max_green_drift.max(green_drift(&green, &fresh, self.model.slices())?);
        let log_abs_weight =
            log_weight(lambda, flips.field_sum, spin_log_det, self.model.slices())?;
        max_log_weight_drift =
            max_log_weight_drift.max((flips.carried_log_weight - log_abs_weight).abs());
        if CHECK && !max_log_weight_drift.is_finite() {
            return Err(ThermalDqmcError::NonFinite {
                slice: self.model.slices(),
            });
        }
        observe("rebuilt", self.model.slices(), None);
        self.green = fresh;
        self.fields = fields;
        self.log_abs_weight = log_abs_weight;
        Ok(ThermalDqmcSweepReport {
            accepted: flips.accepted,
            proposed: self.fields.len() as u64,
            log_abs_weight,
            rebuilds: self.fields.len().div_ceil(block_fields),
            max_green_drift,
            max_log_weight_drift,
        })
    }
}

struct FlipState {
    accepted: u64,
    field_sum: i64,
    carried_log_weight: f64,
}

impl FlipState {
    fn update_slice<const CHECK: bool>(
        &mut self,
        green: &mut DMatrix<f64>,
        slice_fields: &mut [i8],
        slice: usize,
        lambda: f64,
        rng: &mut impl Rng,
        observe: &mut impl FnMut(&'static str, usize, Option<usize>),
    ) -> Result<(), ThermalDqmcError> {
        for (site, field) in slice_fields.iter_mut().enumerate() {
            observe("ratio", slice, Some(site));
            let exponent = -2.0 * lambda * f64::from(*field);
            let delta = exponent.exp_m1();
            let ratio = flip_ratio(green, site, delta);
            if !ratio.is_finite() {
                return Err(ThermalDqmcError::NonFinite { slice });
            }
            // det(I + P_down) = det(I + P_up) / det(P_up).
            // The signed up-spin ratio can cross zero. Squaring it
            // gives the positive two-spin ratio, with det(P_up)'s
            // field multiplier removed in log space.
            let log_ratio = 2.0 * ratio.abs().ln() - exponent;
            if rng.random::<f64>().ln() < log_ratio.min(0.0) {
                observe("flip", slice, Some(site));
                apply_flip(green, site, delta, ratio);
                self.field_sum -= 2 * i64::from(*field);
                *field = -*field;
                self.carried_log_weight += log_ratio;
                if CHECK
                    && (!self.carried_log_weight.is_finite()
                        || !green.iter().all(|v| v.is_finite()))
                {
                    return Err(ThermalDqmcError::NonFinite { slice });
                }
                self.accepted += 1;
            }
        }
        Ok(())
    }
}

struct KineticFactors {
    half_hop: DMatrix<f64>,
    inverse_half_hop: DMatrix<f64>,
    hop: DMatrix<f64>,
    inverse_hop: DMatrix<f64>,
    potential: [f64; 2],
}

impl KineticFactors {
    fn new(model: &HubbardModel, sublattice: &[f64]) -> Result<Self, ThermalDqmcError> {
        let half_hop = nalgebra_from_dense(model.half_hop());
        let hop = &half_hop * &half_hop;
        let potential = [(-model.lambda()).exp(), model.lambda().exp()];
        if !hop.iter().all(|entry| entry.is_finite()) || !(2.0 * model.lambda()).exp().is_finite() {
            return Err(ThermalDqmcError::NonFinite { slice: 0 });
        }
        // J K J = -K at half filling, giving the inverse hopping factors.
        let inverse_half_hop = conjugate_sublattice(&half_hop, sublattice);
        let inverse_hop = conjugate_sublattice(&hop, sublattice);
        Ok(Self {
            half_hop,
            inverse_half_hop,
            hop,
            inverse_hop,
            potential,
        })
    }

    fn diagonal(&self, field: i8) -> f64 {
        self.potential[usize::from(field > 0)]
    }

    // The moving basis uses B = D H^2 = H^-1 (H D H) H, where H is half a hop.
    // Left-multiplying by the newest slice puts its D at the left of the
    // cyclic product, allowing a diagonal row update at the changed site.
    fn sweep_block<const CHECK: bool>(
        &self,
        fields: &[i8],
        slice: usize,
    ) -> Result<DMatrix<f64>, ThermalDqmcError> {
        let product = self.block(fields);
        if CHECK && !product.iter().all(|v| v.is_finite()) {
            return Err(ThermalDqmcError::NonFinite { slice });
        }
        Ok(product)
    }

    fn block(&self, fields: &[i8]) -> DMatrix<f64> {
        let sites = self.hop.nrows();
        let mut slices = fields.chunks(sites);
        let mut block = self.hop.clone();
        for (site, &field) in slices.next().expect("nonempty block").iter().enumerate() {
            block.row_mut(site).scale_mut(self.diagonal(field));
        }
        for slice in slices {
            block = &self.hop * block;
            for (site, &field) in slice.iter().enumerate() {
                block.row_mut(site).scale_mut(self.diagonal(field));
            }
        }
        block
    }

    fn wrap(&self, green: &mut DMatrix<f64>, fields: &[i8]) {
        // Moving the cut through B gives B G B^-1 (Iazzi–Troyer, Eq. 28).
        *green = &self.hop * &*green * &self.inverse_hop;
        for (column, &field) in fields.iter().enumerate() {
            let inverse = self.diagonal(-field);
            for (row, value) in green.column_mut(column).iter_mut().enumerate() {
                *value *= self.diagonal(fields[row]) * inverse;
            }
        }
    }
}

fn flip_ratio(green: &DMatrix<f64>, site: usize, delta: f64) -> f64 {
    1.0 + delta * (1.0 - green[(site, site)])
}

fn apply_flip(green: &mut DMatrix<f64>, site: usize, delta: f64, ratio: f64) {
    // Sherman–Morrison for P' = (I + delta e_i e_i^T) P, using P G = I - G.
    let column = green.column(site).into_owned();
    let mut row = -green.row(site).transpose();
    row[site] += 1.0;
    green.ger(-delta / ratio, &column, &row, 1.0);
}

fn field_sum(fields: &[i8]) -> i64 {
    fields.iter().map(|&field| i64::from(field)).sum()
}

fn log_weight(
    lambda: f64,
    field_sum: i64,
    spin_log_det: f64,
    slice: usize,
) -> Result<f64, ThermalDqmcError> {
    // At mu = 0, det(H^2) = 1. Only the up-spin field factors contribute
    // to det(P_up), which is strictly positive on every configuration.
    let log_abs_weight = 2.0 * spin_log_det - lambda * field_sum as f64;
    if !log_abs_weight.is_finite() {
        return Err(ThermalDqmcError::NonFinite { slice });
    }
    Ok(log_abs_weight)
}

fn green_drift(
    carried: &DMatrix<f64>,
    fresh: &DMatrix<f64>,
    slice: usize,
) -> Result<f64, ThermalDqmcError> {
    let mut max = 0.0_f64;
    for (a, b) in carried.iter().zip(fresh.iter()) {
        let drift = (a - b).abs();
        if !drift.is_finite() {
            return Err(ThermalDqmcError::NonFinite { slice });
        }
        max = max.max(drift);
    }
    Ok(max)
}

fn conjugate_sublattice(matrix: &DMatrix<f64>, signs: &[f64]) -> DMatrix<f64> {
    DMatrix::from_fn(signs.len(), signs.len(), |i, j| {
        signs[i] * signs[j] * matrix[(i, j)]
    })
}

fn sublattice_signs(graph: &CsrGraph) -> Result<Vec<f64>, ThermalDqmcError> {
    let mut signs = vec![0.0; graph.site_count()];
    let mut stack = Vec::new();
    for site in 0..signs.len() {
        if signs[site] != 0.0 {
            continue;
        }
        signs[site] = 1.0;
        stack.push(site);
        while let Some(current) = stack.pop() {
            for neighbor in graph.neighbors(current) {
                let site = neighbor.site;
                if signs[site] == signs[current] {
                    return Err(ThermalDqmcError::NonbipartiteGraph);
                }
                if signs[site] == 0.0 {
                    signs[site] = -signs[current];
                    stack.push(site);
                }
            }
        }
    }
    Ok(signs)
}
