//! Metropolis sampler for the Hubbard HS field with equal-time Green's
//! function updates.
//!
//! A local flip of the HS field at `(l, i)` changes the slice propagator
//! `B_l` by a diagonal rank-one term. With `B' = B + u v^T` the determinant
//! ratio is `1 + v^T (I+B)^-1 u` and the inverse follows from
//! Sherman-Morrison. Prefix/suffix propagators supply `u` and `v` for every
//! slice.
//!
//! # Product strategies
//!
//! [`DqmcSampler::update_path`] selects how the propagator products behind
//! `u` and `v` are maintained:
//!
//! - [`DeterminantPath::Recompute`] (default, the reference path): after every
//!   accepted flip the full prefix and suffix arrays are rebuilt from scratch,
//!   at `O(slices * N^3)` per accepted flip. This is the path the ED anchors
//!   were validated on, and the path every runnable adapter uses by default.
//! - [`DeterminantPath::Cached`]: slice matrices are cached, the suffix
//!   products are stored as checkpoints every `anchor_interval` slices, and the
//!   running prefix is rolled forward once per slice block. `u` is the cached
//!   suffix checkpoint (times at most `anchor_interval` local slices) applied
//!   to the half-hop column, and `v` comes from the rolling prefix, so no
//!   product is rebuilt per flip. This is the check-pointed two-partial-product
//!   form of Gubernatis, Kawashima, and Werner, *Quantum Monte Carlo Methods*
//!   (2016), §7.4, Eq. (7.54), and the interval factorization of Iazzi and
//!   Troyer (2015), Supplementary Material, "Stabilization procedure",
//!   Eqs. (18)-(20).
//!
//! Within one slice block all `N` site flips share the same prefix and suffix
//! product — a flip at slice `l` changes neither `B_{l-1}..B_0` nor
//! `B_{L-1}..B_{l+1}` — so the product update is a *delayed block update*: it
//! happens once per block instead of once per accepted flip. The equal-time
//! Green's function itself is carried across the sweep by Sherman-Morrison
//! rank-one updates and re-factorized at an interval adapted to the measured
//! drift (see below); `stabilize` additionally re-orthogonalizes the
//! checkpoint chain and the final product with QR (Iazzi–Troyer Eqs. (18)-(20)).
//!
//! With `stabilize = false` the cached path performs exactly the same
//! floating-point operations on `u`, `v`, and `G` as the reference path — it
//! only skips products that did not change — so the accept/reject sequence,
//! the RNG draw order, the field history, and the observables are bitwise
//! identical (`tests/fermion/dqmc.rs`).
//!
//! # Drift and the rebuild interval
//!
//! Both paths carry the same `G` and therefore the same Sherman-Morrison
//! rounding error, reported by [`DqmcUpdateCounters::max_green_drift`]. The
//! sampler adapts the interval to that measurement: above `DRIFT_LIMIT = 1e-3`
//! the interval is halved (down to one accepted update), below
//! `DRIFT_TARGET = 1e-5` it is doubled again, up to `REBUILD_INTERVAL = 64`.
//! In the weakly coupled corner the drift stays below `1e-5` (measured
//! `1.6e-11` for a four-site chain at `beta = 2, U = 1`), so the trajectory is
//! unchanged and the cached path stays bitwise identical to the reference
//! path; that identity is what `cached_products_match_the_reference_path_bitwise`
//! and `cached_checkpoint_spacing_does_not_change_decisions` assert.
//!
//! With a fixed interval of 64 the measured `max |G_cached - G_fresh|` is
//! `1.6e-11` for a four-site chain at `beta = 2` (2500 sweeps, 141k updates),
//! `2.1e-6` for a `2x2` lattice at `beta = 4` and `9.5e-2` for a `4x4` lattice
//! at `beta = 4` (short runs; the maximum grows with the number of rebuilds).
//! The `2x2` number is what the adaptive interval removes: at `beta = 4, U = 4,
//! L = 32` the fixed 64 gives `1.37e4` and the adaptive interval `6.6e1`, and
//! the double-occupancy bias against exact diagonalization falls from
//! `z = 3.2` to `z = 0.4`.
//!
//! # Validated envelope
//!
//! The determinant ratio `1 + v^T (I+B)^-1 u` is exact in exact arithmetic, but
//! the prefix/suffix factors reach `max |B| = 1.9e15` (up spin) and `8.7e11`
//! (down spin) on the `2x2` torus at `beta = 8, U = 4`, where the ratio is a
//! difference of `O(1e14)` terms that cancels to `O(1)`. Measured relative
//! ratio error against a 60-digit `Decimal` reference: up to `21` with the
//! cached `G` and `38` even with the exact `G`. That is a limit of this
//! formulation, not of the product bookkeeping, so the sampler is only
//! validated where the cancellation is tolerable:
//!
//! - validated against ED at half filling: `beta <= 2` for `U <= 6`, and
//!   `beta = 4` for `U = 4`, on the four-site ring and the `2x2` torus
//!   (`tests/fermion/dqmc.rs`:
//!   `ring_four_sites_matches_ed_at_moderate_coupling`,
//!   `two_by_two_torus_matches_ed_at_moderate_coupling`);
//! - measured but biased, recorded by the `#[ignore]` reproducer
//!   `moderate_coupling_breakdown_is_bounded`: `beta = 4, U = 6` (double
//!   occupancy `+60 %`, `z = 5.3`; `beta = 8, U = 4` energy `+8.6 %`).
//!
//! Repairing the second regime needs the time-ordered propagation that never
//! forms the full product (White 1989; Bai and Scalettar 1990), which is out
//! of scope here.
//!
//! # Why not propagate the Green's function instead?
//!
//! The alternative delayed update advances the equal-time Green's function
//! from slice to slice with `G(t', t') = B(t', t) G(t, t) B(t', t)^-1`
//! (GKW 2016, Eq. (7.41); Iazzi–Troyer Eq. (28)). At `O(N^3)` per slice it
//! costs the same as rolling the prefix plus one checkpoint multiplication, but
//! it needs `B_l^-1` for every slice and is not numerically stable without the
//! periodic full recomputation this module already performs (Iazzi–Troyer,
//! below Eq. (28)). It buys no asymptotic gain at these matrix sizes and is
//! deliberately not implemented; [`DqmcUpdateCounters`] reports the cost the
//! implemented scheme actually pays.
//!
//! [`stabilized_configuration`] evaluates a fixed HS field at low temperature
//! with a split-scale solve. The sampler's sweep still uses the full-time
//! prefix/suffix ratios described above.

mod compute;
mod thermal;

#[cfg(feature = "mpi")]
pub use compute::stabilized_configuration_batch_with_mpi_checkpoint;
pub use compute::{
    stabilized_configuration_batch_with_backend, stabilized_configuration_batch_with_pool,
    stabilized_configuration_batch_with_pool_checkpoint,
    stabilized_configuration_batch_with_pool_stats, DqmcBatchExecutor, DqmcCheckpoint,
    DqmcCheckpointError, DqmcPoolReport, DqmcWorkspaceStats,
};
pub use thermal::{
    ThermalDqmcError, ThermalDqmcObservables, ThermalDqmcSampler, ThermalDqmcSweepReport,
};

use carlo_rs::compute::{ComputeContext, ComputeError};
use nalgebra::DMatrix;
use rand::{Rng, RngExt};

use super::stabilization::{LogScaleProduct, StabilizedProduct};
use crate::capabilities::determinant::{DenseMatrix, DeterminantPath, InverseMatrix, MatrixError};
use crate::fermion::hubbard::{DqmcObservables, HubbardModel};

/// Upper bound on the accepted updates between two full Green's function
/// re-factorizations.
///
/// The sampler adapts the actual interval at run time between
/// [`DRIFT_TARGET`] and this value: a Sherman-Morrison update accumulates
/// rounding at a rate set by the conditioning of `I + B`, and factorizing only
/// every 64 accepted updates lets that error walk the Green's function into a
/// wrong basin once `max |B|` reaches O(1e3). Measured on the 2x2 torus with a
/// fixed interval of 64: drift `4.3e1` at beta = 4, U = 4 and `1.4e5` at
/// beta = 8, U = 4; the same runs at interval 1 give `8.5e-6` and `7.9e0`.
const REBUILD_INTERVAL: usize = 64;
/// Drift above which the rebuild interval is halved.
const DRIFT_LIMIT: f64 = 1e-3;
/// Drift below which the rebuild interval is doubled again.
const DRIFT_TARGET: f64 = 1e-5;
/// Random field configurations tried before declaring the model singular.
const INITIAL_ATTEMPTS: usize = 16;
/// Default slice spacing of the cached suffix checkpoints.
///
/// At unit spacing every slice is a checkpoint, so `u` needs no local
/// multiplications; larger values trade memory for at most
/// `anchor_interval - 1` slice products per block. The spacing never changes a
/// Metropolis decision (see the module docs).
pub const DEFAULT_ANCHOR_INTERVAL: usize = 1;
const SPIN_UP: usize = 0;
const SPIN_DOWN: usize = 1;
// Keep short products resolved even when the full imaginary-time interval
// spans hundreds of orders of magnitude, on both fixed-field paths.
const BLOCK_SLICES: usize = 4;

/// A spin sector's equal-time inverse and signed logarithmic determinant.
#[derive(Debug, Clone)]
pub struct StabilizedSpin {
    /// `(I + B_spin)^-1`, in the convention `G_ii = 1 - <n_i>`.
    pub green: DenseMatrix,
    /// Sign of `det(I + B_spin)`.
    pub sign: f64,
    /// Natural logarithm of `|det(I + B_spin)|`.
    pub log_abs_det: f64,
}

/// Stabilized fixed-configuration result for the two HS spin sectors.
#[derive(Debug, Clone)]
pub struct StabilizedDqmcConfiguration {
    /// Spin `+1`.
    pub up: StabilizedSpin,
    /// Spin `-1`.
    pub down: StabilizedSpin,
}

impl StabilizedDqmcConfiguration {
    /// Sign and natural logarithm of the absolute two-spin determinant weight.
    pub fn sign_and_log_abs_weight(&self) -> (f64, f64) {
        (
            self.up.sign * self.down.sign,
            self.up.log_abs_det + self.down.log_abs_det,
        )
    }

    /// Total density and double occupancy per site for this HS configuration.
    pub fn density_and_double_occupancy(&self) -> (f64, f64) {
        let sites = self.up.green.rows();
        let mut density = 0.0;
        let mut double = 0.0;
        for site in 0..sites {
            let up = 1.0 - self.up.green[(site, site)];
            let down = 1.0 - self.down.green[(site, site)];
            density += up + down;
            double += up * down;
        }
        (density / sites as f64, double / sites as f64)
    }
}

/// Evaluate the equal-time Green's functions at slice zero and the logarithmic
/// determinant weight for a fixed HS configuration (`fields[slice * sites + site]`).
///
/// Uses the model's symmetric slice propagator (Kong et al. 2025, Eq. (5))
/// and refactors short time blocks before solving the shifted system. This
/// evaluator is independent of the sampler's prefix/suffix update path.
pub fn stabilized_configuration(
    model: &HubbardModel,
    fields: &[i8],
) -> Result<StabilizedDqmcConfiguration, MatrixError> {
    if fields.len() != model.field_count() {
        return Err(MatrixError::DimensionMismatch {
            expected: model.field_count(),
            actual: fields.len(),
        });
    }

    let evaluate = |spin| {
        let sites = model.site_count();
        let mut product = LogScaleProduct::new(sites);
        for first in (0..model.slices()).step_by(BLOCK_SLICES) {
            let mut block = DMatrix::identity(sites, sites);
            for slice in first..(first + BLOCK_SLICES).min(model.slices()) {
                block = to_nalgebra(&model.slice_matrix(spin, slice, fields), sites) * block;
            }
            product.push(&block)?;
        }
        let (green, sign, log_abs_det) = product.equal_time()?;
        Ok(StabilizedSpin {
            green,
            sign,
            log_abs_det,
        })
    };
    Ok(StabilizedDqmcConfiguration {
        up: evaluate(1.0)?,
        down: evaluate(-1.0)?,
    })
}

/// Evaluate independent HS configurations in input order using the same
/// block stabilization and spin ordering as [`stabilized_configuration`].
/// Workspace errors affect the batch; dimension and factorization errors
/// stay at the corresponding configuration's index.
pub fn stabilized_configuration_batch(
    ctx: &ComputeContext,
    model: &HubbardModel,
    configurations: &[impl AsRef<[i8]> + Sync],
) -> Result<Vec<Result<StabilizedDqmcConfiguration, MatrixError>>, ComputeError> {
    let sites = model.site_count();
    let elements = configurations
        .len()
        .min(ctx.threads())
        .checked_mul(sites)
        .and_then(|n| n.checked_mul(sites))
        .ok_or(ComputeError::ShapeOverflow)?;
    // Spins run sequentially. Allow for Q/T, block and slice products,
    // scale/pivot vectors and the shifted LU solve per concurrent evaluation.
    let _scratch = ctx.reserve::<[f64; 12]>(elements)?;
    Ok(ctx.map_indexed(configurations.len(), |i| {
        stabilized_configuration(model, configurations[i].as_ref())
    }))
}

/// One sweep report.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DqmcSweepReport {
    /// Accepted local flips.
    pub accepted: u64,
    /// Proposed local flips.
    pub proposed: u64,
    /// Absolute determinant weight after the sweep.
    pub weight: f64,
}

/// Work counters and Green's function drift diagnostics.
///
/// `local_updates` counts rank-one (Sherman-Morrison) Green's function
/// updates, `rebuilds` counts full re-factorizations of the equal-time Green's
/// function, `anchor_rebuilds` counts rebuilds of the cached suffix
/// checkpoints, `slice_products` counts the slice-matrix products spent forming
/// checkpoints, rolling the prefix, and refreshing touched slices, and
/// `cache_hits` counts flip ratios answered from cached products.
///
/// `last_green_drift` and `max_green_drift` are the `max |G_cached - G_fresh|`
/// entries measured whenever a cached Green's function is replaced by a fresh
/// factorization, i.e. the accumulated Sherman-Morrison rounding error.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DqmcUpdateCounters {
    /// Applied rank-one Green's function updates.
    pub local_updates: u64,
    /// Full equal-time Green's function re-factorizations.
    pub rebuilds: u64,
    /// Rebuilds of the cached suffix checkpoints.
    pub anchor_rebuilds: u64,
    /// Slice-matrix products spent in the cached path.
    pub slice_products: u64,
    /// Flip ratios answered from cached products.
    pub cache_hits: u64,
    /// Drift measured at the most recent re-factorization.
    pub last_green_drift: f64,
    /// Largest drift seen since the last counter reset.
    pub max_green_drift: f64,
}

impl DqmcUpdateCounters {
    /// Reset every counter and diagnostic.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

// ---------------------------------------------------------------------------
// Reference product representation: full prefix and suffix arrays.
// ---------------------------------------------------------------------------

/// Prefix and suffix propagator arrays of the reference path.
///
/// `prefix[l] = B_{l-1} .. B_0` and `suffix[l] = B_{L-1} .. B_l`, with
/// `prefix[0] = suffix[L] = I`.
struct FullProducts {
    prefix: Vec<DenseMatrix>,
    suffix: Vec<DenseMatrix>,
}

impl FullProducts {
    fn build(
        model: &HubbardModel,
        spin: f64,
        fields: &[i8],
        stabilize: bool,
    ) -> Result<(Self, InverseMatrix), MatrixError> {
        let (mut prefix, mut suffix) = spin_products(model, spin, fields);
        let final_product = if stabilize {
            stabilized_final_product(model, spin, fields)?
        } else {
            prefix[model.slices()].clone()
        };
        prefix[model.slices()] = final_product.clone();
        suffix[0] = final_product.clone();
        let green = green_from(final_product, model)?;
        Ok((Self { prefix, suffix }, green))
    }

    fn refresh(&mut self, model: &HubbardModel, spin: f64, fields: &[i8]) {
        let (prefix, suffix) = spin_products(model, spin, fields);
        self.prefix = prefix;
        self.suffix = suffix;
    }

    fn rebuild_green(
        &mut self,
        green: &mut InverseMatrix,
        model: &HubbardModel,
        spin: f64,
        fields: &[i8],
        stabilize: bool,
        counters: &mut DqmcUpdateCounters,
    ) -> Result<(), MatrixError> {
        let final_product = if stabilize {
            stabilized_final_product(model, spin, fields)?
        } else {
            self.prefix[model.slices()].clone()
        };
        self.prefix[model.slices()] = final_product.clone();
        self.suffix[0] = final_product.clone();
        let fresh = green_from(final_product, model)?;
        record_drift(counters, green, &fresh);
        *green = fresh;
        Ok(())
    }
}

fn spin_products(
    model: &HubbardModel,
    spin: f64,
    fields: &[i8],
) -> (Vec<DenseMatrix>, Vec<DenseMatrix>) {
    let slices = model.slices();
    let sites = model.site_count();
    let mut prefix = Vec::with_capacity(slices + 1);
    prefix.push(DenseMatrix::identity(sites));
    for slice in 0..slices {
        let slice_matrix = model.slice_matrix(spin, slice, fields);
        let previous = prefix.last().expect("prefix seeded");
        prefix.push(
            slice_matrix
                .multiply(previous)
                .expect("square prefix product"),
        );
    }
    let mut suffix = vec![DenseMatrix::identity(sites); slices + 1];
    for slice in (0..slices).rev() {
        let slice_matrix = model.slice_matrix(spin, slice, fields);
        suffix[slice] = suffix[slice + 1]
            .multiply(&slice_matrix)
            .expect("square suffix product");
    }
    (prefix, suffix)
}

fn green_from(mut matrix: DenseMatrix, model: &HubbardModel) -> Result<InverseMatrix, MatrixError> {
    for site in 0..model.site_count() {
        matrix[(site, site)] += 1.0;
    }
    InverseMatrix::new(&matrix)
}

fn stabilized_final_product(
    model: &HubbardModel,
    spin: f64,
    fields: &[i8],
) -> Result<DenseMatrix, MatrixError> {
    let sites = model.site_count();
    let mut product = StabilizedProduct::new(sites, 8)?;
    for slice in 0..model.slices() {
        let slice_matrix = model.slice_matrix(spin, slice, fields);
        let nalgebra = DMatrix::from_fn(sites, sites, |row, column| slice_matrix.get(row, column));
        product.push(&nalgebra)?;
    }
    let product = product.product();
    let mut dense = DenseMatrix::zeros(sites, sites);
    for row in 0..sites {
        for column in 0..sites {
            dense[(row, column)] = product[(row, column)];
        }
    }
    Ok(dense)
}

// ---------------------------------------------------------------------------
// Cached product representation: slice matrices plus suffix checkpoints.
// ---------------------------------------------------------------------------

/// Cached slice propagators and interval suffix checkpoints.
///
/// The suffix chain is stored at the anchor slices `0, k, 2k, ..., L`, so
/// `suffix(l)` for an arbitrary `l` is the nearest checkpoint followed by at
/// most `k - 1` cached slice matrices. The prefix of the slice being processed
/// is a rolling product, rolled forward once per slice block. Every product is
/// formed with the same left-to-right accumulation the reference path uses, so
/// both paths agree bitwise.
struct CachedProducts {
    size: usize,
    slices: usize,
    anchor_interval: usize,
    anchor_slices: Vec<usize>,
    /// `slice_matrices[l] = B_l` for the current field configuration.
    slice_matrices: Vec<DenseMatrix>,
    /// `anchors[j] = B_{L-1} .. B_{anchor_slices[j]}`.
    anchors: Vec<DenseMatrix>,
    /// Rolling prefix `B_{l-1} .. B_0` of the slice being processed.
    prefix: DenseMatrix,
    /// Suffix `B_{L-1} .. B_{l+1}` of the slice being processed.
    suffix_local: DenseMatrix,
    scratch_a: DenseMatrix,
    scratch_b: DenseMatrix,
    row_buffer: Vec<f64>,
}

impl CachedProducts {
    fn new(
        model: &HubbardModel,
        spin: f64,
        fields: &[i8],
        anchor_interval: usize,
        stabilize: bool,
        counters: &mut DqmcUpdateCounters,
    ) -> Result<(Self, InverseMatrix), MatrixError> {
        let size = model.site_count();
        let slices = model.slices();
        let anchor_interval = anchor_interval.max(1);
        let anchor_slices = anchor_slice_list(slices, anchor_interval);
        let mut products = Self {
            size,
            slices,
            anchor_interval,
            slice_matrices: vec![DenseMatrix::zeros(size, size); slices],
            anchors: vec![DenseMatrix::zeros(size, size); anchor_slices.len()],
            anchor_slices,
            prefix: DenseMatrix::identity(size),
            suffix_local: DenseMatrix::identity(size),
            scratch_a: DenseMatrix::identity(size),
            scratch_b: DenseMatrix::zeros(size, size),
            row_buffer: vec![0.0; size],
        };
        products.refresh(model, spin, fields, stabilize, counters)?;
        let green = products.equal_time_green(model, spin, fields, stabilize, counters)?;
        Ok((products, green))
    }

    /// Recompute every cached slice matrix and checkpoint, and restart the
    /// rolling prefix from the identity product (slice zero).
    fn refresh(
        &mut self,
        model: &HubbardModel,
        spin: f64,
        fields: &[i8],
        stabilize: bool,
        counters: &mut DqmcUpdateCounters,
    ) -> Result<(), MatrixError> {
        for slice in 0..self.slices {
            self.slice_matrices[slice] = model.slice_matrix(spin, slice, fields);
        }
        fill_identity(&mut self.prefix);
        self.build_anchors(stabilize, counters)
    }

    /// Recompute one slice matrix after accepted flips at that slice.
    fn refresh_slice(&mut self, model: &HubbardModel, spin: f64, slice: usize, fields: &[i8]) {
        self.slice_matrices[slice] = model.slice_matrix(spin, slice, fields);
    }

    fn build_anchors(
        &mut self,
        stabilize: bool,
        counters: &mut DqmcUpdateCounters,
    ) -> Result<(), MatrixError> {
        let last = self.anchor_slices.len() - 1;
        fill_identity(&mut self.anchors[last]);
        if stabilize {
            // Re-orthogonalize every `anchor_interval` slices with QR
            // (Iazzi–Troyer Eqs. (18)-(20)). Suffix products grow to the right,
            // so the chunk products are pushed top down with `push_right` and
            // the accumulated `Q R` after each push is the suffix of the next
            // anchor slice.
            let mut product = StabilizedProduct::new(self.size, self.anchor_interval)?;
            let mut failed = false;
            for anchor in (0..last).rev() {
                self.build_chunk(anchor, counters);
                let chunk = to_nalgebra(&self.scratch_a, self.size);
                if product.push_right(&chunk).is_err() {
                    failed = true;
                    break;
                }
                from_nalgebra_into(&product.product(), &mut self.anchors[anchor]);
            }
            if !failed {
                counters.anchor_rebuilds += 1;
                return Ok(());
            }
            // A rank-deficient chunk means the QR chain cannot be trusted at
            // this configuration; fall back to the exact products rather than
            // leaving stale checkpoints behind.
            fill_identity(&mut self.anchors[last]);
        }
        for anchor in (0..last).rev() {
            copy_into(&self.anchors[anchor + 1], &mut self.scratch_a);
            let from = self.anchor_slices[anchor + 1];
            let to = self.anchor_slices[anchor];
            for slice in (to..from).rev() {
                self.post_multiply_scratch(slice);
                counters.slice_products += 1;
            }
            copy_into(&self.scratch_a, &mut self.anchors[anchor]);
        }
        counters.anchor_rebuilds += 1;
        Ok(())
    }

    /// `scratch_a` <- `B_{to-1} .. B_{from}` for the chunk above `anchor`.
    fn build_chunk(&mut self, anchor: usize, counters: &mut DqmcUpdateCounters) {
        let from = self.anchor_slices[anchor + 1];
        let to = self.anchor_slices[anchor];
        fill_identity(&mut self.scratch_a);
        for slice in (to..from).rev() {
            self.post_multiply_scratch(slice);
            counters.slice_products += 1;
        }
    }

    /// `scratch_a <- scratch_a * slice_matrices[slice]`.
    fn post_multiply_scratch(&mut self, slice: usize) {
        multiply_into(
            &self.scratch_a,
            &self.slice_matrices[slice],
            &mut self.scratch_b,
            &mut self.row_buffer,
        )
        .expect("square scratch product");
        std::mem::swap(&mut self.scratch_a, &mut self.scratch_b);
    }

    /// Form `suffix_local = B_{L-1} .. B_{target}` from the checkpoints.
    fn form_suffix(&mut self, target: usize, counters: &mut DqmcUpdateCounters) {
        let anchor = match self.anchor_slices.binary_search(&target) {
            Ok(index) => index,
            Err(index) => index,
        };
        let from = self.anchor_slices[anchor];
        copy_into(&self.anchors[anchor], &mut self.suffix_local);
        for slice in (target..from).rev() {
            multiply_into(
                &self.suffix_local,
                &self.slice_matrices[slice],
                &mut self.scratch_a,
                &mut self.row_buffer,
            )
            .expect("square suffix product");
            std::mem::swap(&mut self.suffix_local, &mut self.scratch_a);
            counters.slice_products += 1;
        }
    }

    /// `prefix <- B_slice * prefix`.
    fn roll_prefix(&mut self, slice: usize, counters: &mut DqmcUpdateCounters) {
        multiply_into(
            &self.slice_matrices[slice],
            &self.prefix,
            &mut self.scratch_a,
            &mut self.row_buffer,
        )
        .expect("square prefix product");
        std::mem::swap(&mut self.prefix, &mut self.scratch_a);
        counters.slice_products += 1;
    }

    /// Fully re-factorized equal-time Green's function.
    fn equal_time_green(
        &mut self,
        model: &HubbardModel,
        spin: f64,
        fields: &[i8],
        stabilize: bool,
        counters: &mut DqmcUpdateCounters,
    ) -> Result<InverseMatrix, MatrixError> {
        if stabilize {
            let product = stabilized_final_product(model, spin, fields)?;
            return green_from(product, model);
        }
        // Horner form of `B_{L-1} .. B_0`, matching `spin_products`.
        fill_identity(&mut self.scratch_a);
        for slice in 0..self.slices {
            multiply_into(
                &self.slice_matrices[slice],
                &self.scratch_a,
                &mut self.scratch_b,
                &mut self.row_buffer,
            )
            .expect("square product");
            std::mem::swap(&mut self.scratch_a, &mut self.scratch_b);
            counters.slice_products += 1;
        }
        let mut product = DenseMatrix::zeros(self.size, self.size);
        copy_into(&self.scratch_a, &mut product);
        green_from(product, model)
    }
}

/// Sorted anchor slices `0, k, 2k, ..., L`.
fn anchor_slice_list(slices: usize, interval: usize) -> Vec<usize> {
    let interval = interval.max(1);
    let mut anchors: Vec<usize> = (0..=slices).step_by(interval).collect();
    if anchors.last().copied() != Some(slices) {
        anchors.push(slices);
    }
    anchors
}

// ---------------------------------------------------------------------------
// Sampler
// ---------------------------------------------------------------------------

/// Which propagator cache the sampler maintains.
enum ProductStore {
    Full {
        up: FullProducts,
        down: FullProducts,
    },
    Cached {
        up: Box<CachedProducts>,
        down: Box<CachedProducts>,
    },
}

/// Per-flip scratch vectors, allocated once per sampler and reused.
struct FlipScratch {
    u: [Vec<f64>; 2],
    v: [Vec<f64>; 2],
    prefix_column: Vec<f64>,
    green_column: Vec<f64>,
}

impl FlipScratch {
    fn new(sites: usize) -> Self {
        Self {
            u: [vec![0.0; sites], vec![0.0; sites]],
            v: [vec![0.0; sites], vec![0.0; sites]],
            prefix_column: vec![0.0; sites],
            green_column: vec![0.0; sites],
        }
    }
}

/// HS-field configuration and sampler.
pub struct DqmcSampler {
    model: HubbardModel,
    fields: Vec<i8>,
    greens: [InverseMatrix; 2],
    products: ProductStore,
    /// Column `site` of `e^{-dt K/2}`, cached once per sampler.
    half_hop_columns: Vec<Vec<f64>>,
    scratch: FlipScratch,
    accepted: u64,
    proposed: u64,
    updates_since_rebuild: usize,
    rebuild_interval: usize,
    anchor_interval: usize,
    stabilize: bool,
    counters: DqmcUpdateCounters,
}

#[cfg(feature = "hdf5")]
mod checkpoint {
    use super::*;
    use crate::capabilities::snapshot::{fields, State};
    fields!(
        DqmcUpdateCounters,
        local_updates,
        rebuilds,
        anchor_rebuilds,
        slice_products,
        cache_hits,
        last_green_drift,
        max_green_drift
    );
    fields!(FlipScratch, u, v, prefix_column, green_column);
    fields!(FullProducts, prefix, suffix);
    // Dimensions, anchor positions and half-hop columns are fixed by the model.
    fields!(
        CachedProducts,
        slice_matrices,
        anchors,
        prefix,
        suffix_local,
        scratch_a,
        scratch_b,
        row_buffer
    );
    impl State for ProductStore {
        fn put(&self, out: &mut Vec<u8>) {
            match self {
                Self::Full { up, down } => {
                    up.put(out);
                    down.put(out);
                }
                Self::Cached { up, down } => {
                    up.put(out);
                    down.put(out);
                }
            }
        }
        fn read_state(&mut self, input: &mut &[u8]) -> Option<()> {
            match self {
                Self::Full { up, down } => {
                    up.read_state(input)?;
                    down.read_state(input)
                }
                Self::Cached { up, down } => {
                    up.read_state(input)?;
                    down.read_state(input)?;
                    (up.row_buffer.len() == up.size && down.row_buffer.len() == down.size)
                        .then_some(())
                }
            }
        }
    }
    fields!(
        DqmcSampler,
        fields,
        greens,
        products,
        scratch,
        accepted,
        proposed,
        updates_since_rebuild,
        rebuild_interval,
        counters
    );
    impl DqmcSampler {
        pub(in crate::fermion) fn valid_clock(&self, steps: u64) -> bool {
            let n = self.model.site_count();
            let scratch = &self.scratch;
            self.fields.len() == self.model.field_count()
                && self.fields.iter().all(|&f| matches!(f, -1 | 1))
                && self.greens.iter().all(|g| g.size() == n)
                && scratch.u.iter().chain(&scratch.v).all(|v| v.len() == n)
                && scratch.prefix_column.len() == n
                && scratch.green_column.len() == n
                && self.accepted <= self.proposed
                && steps.checked_mul(self.fields.len() as u64) == Some(self.proposed)
                && self.rebuild_interval.is_power_of_two()
                && self.rebuild_interval <= REBUILD_INTERVAL
                && self.updates_since_rebuild < self.rebuild_interval
                && self.counters.last_green_drift >= 0.0
                && self.counters.max_green_drift >= self.counters.last_green_drift
        }
    }
}

impl DqmcSampler {
    /// Construct a random HS configuration with the reference product path.
    pub fn new(model: HubbardModel, rng: &mut impl Rng) -> Result<Self, MatrixError> {
        Self::with_update_path(
            model,
            rng,
            DeterminantPath::Recompute,
            DEFAULT_ANCHOR_INTERVAL,
            false,
        )
    }

    /// Construct with optional QR-stabilized periodic rebuilds.
    pub fn with_stabilization(
        model: HubbardModel,
        rng: &mut impl Rng,
        stabilize: bool,
    ) -> Result<Self, MatrixError> {
        Self::with_update_path(
            model,
            rng,
            DeterminantPath::Recompute,
            DEFAULT_ANCHOR_INTERVAL,
            stabilize,
        )
    }

    /// Construct with an explicit product cache strategy.
    ///
    /// `anchor_interval` is the checkpoint spacing of the cached suffix
    /// products (clamped to at least one) and is ignored by the reference path.
    /// `stabilize` re-orthogonalizes the checkpoint chain and the final product
    /// with QR.
    pub fn with_update_path(
        model: HubbardModel,
        rng: &mut impl Rng,
        path: DeterminantPath,
        anchor_interval: usize,
        stabilize: bool,
    ) -> Result<Self, MatrixError> {
        let anchor_interval = anchor_interval.max(1);
        let mut counters = DqmcUpdateCounters::default();
        for _ in 0..INITIAL_ATTEMPTS {
            let fields: Vec<i8> = (0..model.field_count())
                .map(|_| if rng.random::<bool>() { 1 } else { -1 })
                .collect();
            let Ok((products, greens)) = build_state(
                &model,
                &fields,
                path,
                anchor_interval,
                stabilize,
                &mut counters,
            ) else {
                continue;
            };
            // Retrying an overflow would condition the initial field distribution on its weight.
            checked_weight(&greens)?;
            let half_hop_columns = (0..model.site_count())
                .map(|site| model.half_hop_column(site))
                .collect();
            let scratch = FlipScratch::new(model.site_count());
            return Ok(Self {
                model,
                fields,
                greens,
                products,
                half_hop_columns,
                scratch,
                accepted: 0,
                proposed: 0,
                updates_since_rebuild: 0,
                rebuild_interval: REBUILD_INTERVAL,
                anchor_interval,
                stabilize,
                counters,
            });
        }
        Err(MatrixError::Singular)
    }

    /// Model parameters.
    pub fn model(&self) -> &HubbardModel {
        &self.model
    }

    /// Current HS fields, row-major `slice * sites + site`.
    pub fn fields(&self) -> &[i8] {
        &self.fields
    }

    /// Active product cache strategy.
    pub fn update_path(&self) -> DeterminantPath {
        match self.products {
            ProductStore::Full { .. } => DeterminantPath::Recompute,
            ProductStore::Cached { .. } => DeterminantPath::Cached,
        }
    }

    /// Checkpoint spacing of the cached suffix products.
    pub fn anchor_interval(&self) -> usize {
        self.anchor_interval
    }

    /// Whether QR re-orthogonalization is enabled.
    pub fn is_stabilized(&self) -> bool {
        self.stabilize
    }

    /// Work counters and Green's function drift diagnostics.
    pub fn counters(&self) -> DqmcUpdateCounters {
        self.counters
    }

    /// Reset the work counters and drift diagnostics.
    pub fn reset_counters(&mut self) {
        self.counters.reset();
    }

    /// Overall acceptance rate.
    pub fn acceptance(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    /// Accepted updates currently allowed between two re-factorizations.
    ///
    /// Starts at [`REBUILD_INTERVAL`] and adapts to the measured drift.
    pub fn rebuild_interval(&self) -> usize {
        self.rebuild_interval
    }

    /// Absolute determinant weight of the current configuration.
    pub fn weight(&self) -> f64 {
        (self.greens[SPIN_UP].log_abs_det() + self.greens[SPIN_DOWN].log_abs_det()).exp()
    }

    /// One full sweep: attempt every HS field once.
    pub fn sweep(&mut self, rng: &mut impl Rng) -> DqmcSweepReport {
        let Self {
            model,
            fields,
            greens,
            products,
            half_hop_columns,
            scratch,
            accepted,
            proposed,
            updates_since_rebuild,
            rebuild_interval,
            stabilize,
            counters,
            ..
        } = self;
        let sites = model.site_count();
        let slices = model.slices();
        let accepted_before = *accepted;
        match products {
            ProductStore::Full { up, down } => {
                for index in 0..fields.len() {
                    *proposed += 1;
                    let slice = index / sites;
                    let site = index % sites;
                    let ratio = flip_ratio(
                        model,
                        fields,
                        index,
                        &half_hop_columns[site],
                        (&up.suffix[slice + 1], &up.prefix[slice]),
                        (&down.suffix[slice + 1], &down.prefix[slice]),
                        greens,
                        scratch,
                    );
                    if ratio.abs() <= f64::MIN_POSITIVE {
                        continue;
                    }
                    if rng.random::<f64>() >= ratio.abs().min(1.0) {
                        continue;
                    }
                    fields[index] = -fields[index];
                    let up_ok = greens[SPIN_UP]
                        .rank_one_update(&scratch.u[SPIN_UP], &scratch.v[SPIN_UP])
                        .is_ok();
                    let down_ok = greens[SPIN_DOWN]
                        .rank_one_update(&scratch.u[SPIN_DOWN], &scratch.v[SPIN_DOWN])
                        .is_ok();
                    if !up_ok || !down_ok {
                        fields[index] = -fields[index];
                        recover_full(model, fields, up, down, greens, *stabilize, counters);
                        continue;
                    }
                    up.refresh(model, 1.0, fields);
                    down.refresh(model, -1.0, fields);
                    // The reference path rebuilds both `slices`-long product
                    // chains after every accepted flip.
                    counters.slice_products += 4 * slices as u64;
                    *accepted += 1;
                    counters.local_updates += 1;
                    *updates_since_rebuild += 1;
                    if *updates_since_rebuild >= *rebuild_interval {
                        up.rebuild_green(
                            &mut greens[SPIN_UP],
                            model,
                            1.0,
                            fields,
                            *stabilize,
                            counters,
                        )
                        .ok();
                        down.rebuild_green(
                            &mut greens[SPIN_DOWN],
                            model,
                            -1.0,
                            fields,
                            *stabilize,
                            counters,
                        )
                        .ok();
                        *updates_since_rebuild = 0;
                        *rebuild_interval =
                            adapt_rebuild_interval(*rebuild_interval, counters.last_green_drift);
                    }
                }
            }
            ProductStore::Cached { up, down } => {
                up.refresh(model, 1.0, fields, *stabilize, counters).ok();
                down.refresh(model, -1.0, fields, *stabilize, counters).ok();
                let mut slice_dirty = false;
                for slice in 0..slices {
                    up.form_suffix(slice + 1, counters);
                    down.form_suffix(slice + 1, counters);
                    for (site, half_hop_column) in half_hop_columns.iter().enumerate() {
                        let index = slice * sites + site;
                        *proposed += 1;
                        let ratio = flip_ratio(
                            model,
                            fields,
                            index,
                            half_hop_column,
                            (&up.suffix_local, &up.prefix),
                            (&down.suffix_local, &down.prefix),
                            greens,
                            scratch,
                        );
                        counters.cache_hits += 1;
                        if ratio.abs() <= f64::MIN_POSITIVE {
                            continue;
                        }
                        if rng.random::<f64>() >= ratio.abs().min(1.0) {
                            continue;
                        }
                        fields[index] = -fields[index];
                        let up_ok = greens[SPIN_UP]
                            .rank_one_update(&scratch.u[SPIN_UP], &scratch.v[SPIN_UP])
                            .is_ok();
                        let down_ok = greens[SPIN_DOWN]
                            .rank_one_update(&scratch.u[SPIN_DOWN], &scratch.v[SPIN_DOWN])
                            .is_ok();
                        if !up_ok || !down_ok {
                            fields[index] = -fields[index];
                            recover_cached(
                                model, fields, up, down, greens, slice, *stabilize, counters,
                            );
                            slice_dirty = false;
                            continue;
                        }
                        // Delayed block update: only the slice matrix changed;
                        // the prefix and suffix products stay valid until the
                        // end of the block.
                        slice_dirty = true;
                        *accepted += 1;
                        counters.local_updates += 1;
                        *updates_since_rebuild += 1;
                        if *updates_since_rebuild >= *rebuild_interval {
                            if slice_dirty {
                                up.refresh_slice(model, 1.0, slice, fields);
                                down.refresh_slice(model, -1.0, slice, fields);
                                slice_dirty = false;
                            }
                            if let Ok(fresh) =
                                up.equal_time_green(model, 1.0, fields, *stabilize, counters)
                            {
                                record_drift(counters, &greens[SPIN_UP], &fresh);
                                greens[SPIN_UP] = fresh;
                            }
                            if let Ok(fresh) =
                                down.equal_time_green(model, -1.0, fields, *stabilize, counters)
                            {
                                record_drift(counters, &greens[SPIN_DOWN], &fresh);
                                greens[SPIN_DOWN] = fresh;
                            }
                            *updates_since_rebuild = 0;
                            *rebuild_interval = adapt_rebuild_interval(
                                *rebuild_interval,
                                counters.last_green_drift,
                            );
                        }
                    }
                    if slice_dirty {
                        up.refresh_slice(model, 1.0, slice, fields);
                        down.refresh_slice(model, -1.0, slice, fields);
                        slice_dirty = false;
                    }
                    up.roll_prefix(slice, counters);
                    down.roll_prefix(slice, counters);
                }
            }
        }
        DqmcSweepReport {
            accepted: *accepted - accepted_before,
            proposed: fields.len() as u64,
            weight: (greens[SPIN_UP].log_abs_det() + greens[SPIN_DOWN].log_abs_det()).exp(),
        }
    }

    /// Check that the absolute weight remains representable after updates.
    pub fn try_measure(&self) -> Result<DqmcObservables, MatrixError> {
        checked_weight(&self.greens)?;
        Ok(self.measure())
    }

    /// Measure the current configuration from the cached Green's functions.
    pub fn measure(&self) -> DqmcObservables {
        self.model
            .observables_from_greens(&self.greens[SPIN_UP], &self.greens[SPIN_DOWN])
    }

    /// Equal-time `Re <c^dag_a c_b>` for one spin (`+1` up, `-1` down).
    pub fn green_element(&self, spin: f64, site_a: usize, site_b: usize) -> f64 {
        let green = if spin > 0.0 {
            &self.greens[SPIN_UP]
        } else {
            &self.greens[SPIN_DOWN]
        };
        let delta = if site_a == site_b { 1.0 } else { 0.0 };
        delta - green.inverse()[(site_b, site_a)]
    }
}

/// Ratio for a proposed flip, staging `u` and `v` in `scratch`.
#[allow(clippy::too_many_arguments)]
fn flip_ratio(
    model: &HubbardModel,
    fields: &[i8],
    index: usize,
    column: &[f64],
    up: (&DenseMatrix, &DenseMatrix),
    down: (&DenseMatrix, &DenseMatrix),
    greens: &[InverseMatrix; 2],
    scratch: &mut FlipScratch,
) -> f64 {
    let field = f64::from(fields[index]);
    let sinh = (model.lambda() * field).sinh();
    matvec_into(up.0, column, &mut scratch.u[SPIN_UP]);
    transpose_matvec_into(up.1, column, &mut scratch.prefix_column);
    for (value, entry) in scratch.v[SPIN_UP].iter_mut().zip(&scratch.prefix_column) {
        *value = -2.0 * sinh * entry;
    }
    let ratio_up = staged_ratio(
        &greens[SPIN_UP],
        &scratch.u[SPIN_UP],
        &scratch.v[SPIN_UP],
        &mut scratch.green_column,
    );
    // The down-spin coupling carries the opposite sign.
    matvec_into(down.0, column, &mut scratch.u[SPIN_DOWN]);
    transpose_matvec_into(down.1, column, &mut scratch.prefix_column);
    for (value, entry) in scratch.v[SPIN_DOWN].iter_mut().zip(&scratch.prefix_column) {
        *value = 2.0 * sinh * entry;
    }
    let ratio_down = staged_ratio(
        &greens[SPIN_DOWN],
        &scratch.u[SPIN_DOWN],
        &scratch.v[SPIN_DOWN],
        &mut scratch.green_column,
    );
    ratio_up * ratio_down
}

/// `1 + v^T G u` for one spin, using the cached inverse.
fn staged_ratio(green: &InverseMatrix, u: &[f64], v: &[f64], buffer: &mut [f64]) -> f64 {
    matvec_into(green.inverse(), u, buffer);
    1.0 + dot(v, buffer)
}

/// Rebuild products and Green's functions of the reference path after a
/// singular rank-one update.
fn recover_full(
    model: &HubbardModel,
    fields: &[i8],
    up: &mut FullProducts,
    down: &mut FullProducts,
    greens: &mut [InverseMatrix; 2],
    stabilize: bool,
    counters: &mut DqmcUpdateCounters,
) {
    if let Ok((fresh, green)) = FullProducts::build(model, 1.0, fields, stabilize) {
        *up = fresh;
        greens[SPIN_UP] = green;
        counters.rebuilds += 1;
    }
    if let Ok((fresh, green)) = FullProducts::build(model, -1.0, fields, stabilize) {
        *down = fresh;
        greens[SPIN_DOWN] = green;
        counters.rebuilds += 1;
    }
}

/// Rebuild the cached products and Green's functions after a singular rank-one
/// update, and restore the rolling prefix of `slice`.
#[allow(clippy::too_many_arguments)]
fn recover_cached(
    model: &HubbardModel,
    fields: &[i8],
    up: &mut CachedProducts,
    down: &mut CachedProducts,
    greens: &mut [InverseMatrix; 2],
    slice: usize,
    stabilize: bool,
    counters: &mut DqmcUpdateCounters,
) {
    if up.refresh(model, 1.0, fields, stabilize, counters).is_err() {
        return;
    }
    if down
        .refresh(model, -1.0, fields, stabilize, counters)
        .is_err()
    {
        return;
    }
    for earlier in 0..slice {
        up.roll_prefix(earlier, counters);
        down.roll_prefix(earlier, counters);
    }
    up.form_suffix(slice + 1, counters);
    down.form_suffix(slice + 1, counters);
    if let Ok(fresh) = up.equal_time_green(model, 1.0, fields, stabilize, counters) {
        record_drift(counters, &greens[SPIN_UP], &fresh);
        greens[SPIN_UP] = fresh;
    }
    if let Ok(fresh) = down.equal_time_green(model, -1.0, fields, stabilize, counters) {
        record_drift(counters, &greens[SPIN_DOWN], &fresh);
        greens[SPIN_DOWN] = fresh;
    }
}

fn checked_weight(greens: &[InverseMatrix; 2]) -> Result<f64, MatrixError> {
    let log_abs_weight = greens[SPIN_UP].log_abs_det() + greens[SPIN_DOWN].log_abs_det();
    let weight = log_abs_weight.exp();
    if weight.is_finite() && weight > 0.0 {
        return Ok(weight);
    }
    Err(MatrixError::WeightOutOfRange { log_abs_weight })
}

fn build_state(
    model: &HubbardModel,
    fields: &[i8],
    path: DeterminantPath,
    anchor_interval: usize,
    stabilize: bool,
    counters: &mut DqmcUpdateCounters,
) -> Result<(ProductStore, [InverseMatrix; 2]), MatrixError> {
    match path {
        DeterminantPath::Recompute => {
            let (up, up_green) = FullProducts::build(model, 1.0, fields, stabilize)?;
            let (down, down_green) = FullProducts::build(model, -1.0, fields, stabilize)?;
            Ok((ProductStore::Full { up, down }, [up_green, down_green]))
        }
        DeterminantPath::Cached => {
            let (up, up_green) =
                CachedProducts::new(model, 1.0, fields, anchor_interval, stabilize, counters)?;
            let (down, down_green) =
                CachedProducts::new(model, -1.0, fields, anchor_interval, stabilize, counters)?;
            Ok((
                ProductStore::Cached {
                    up: Box::new(up),
                    down: Box::new(down),
                },
                [up_green, down_green],
            ))
        }
    }
}

fn record_drift(counters: &mut DqmcUpdateCounters, cached: &InverseMatrix, fresh: &InverseMatrix) {
    let size = cached.size();
    debug_assert_eq!(size, fresh.size());
    let mut drift = 0.0_f64;
    for row in 0..size {
        for column in 0..size {
            let difference =
                (cached.inverse()[(row, column)] - fresh.inverse()[(row, column)]).abs();
            if difference > drift {
                drift = difference;
            }
        }
    }
    counters.last_green_drift = drift;
    counters.max_green_drift = counters.max_green_drift.max(drift);
    counters.rebuilds += 1;
}

/// Next rebuild interval for a measured drift.
///
/// Above [`DRIFT_LIMIT`] the accumulated Green's function is no longer a
/// faithful inverse, so the interval is halved down to one accepted update;
/// below [`DRIFT_TARGET`] it is doubled again, up to [`REBUILD_INTERVAL`].
fn adapt_rebuild_interval(interval: usize, drift: f64) -> usize {
    if drift > DRIFT_LIMIT {
        (interval / 2).max(1)
    } else if drift < DRIFT_TARGET {
        (interval * 2).min(REBUILD_INTERVAL)
    } else {
        interval
    }
}

// ---------------------------------------------------------------------------
// Dense helpers that reproduce the reference accumulation order.
// ---------------------------------------------------------------------------

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum::<f64>()
}

fn copy_into(source: &DenseMatrix, destination: &mut DenseMatrix) {
    debug_assert_eq!(source.rows(), destination.rows());
    debug_assert_eq!(source.columns(), destination.columns());
    let columns = source.columns();
    for row in 0..source.rows() {
        for column in 0..columns {
            destination.set(row, column, source.get(row, column));
        }
    }
}

fn fill_identity(matrix: &mut DenseMatrix) {
    let size = matrix.rows();
    for row in 0..size {
        for column in 0..size {
            matrix.set(row, column, if row == column { 1.0 } else { 0.0 });
        }
    }
}

fn to_nalgebra(matrix: &DenseMatrix, size: usize) -> DMatrix<f64> {
    DMatrix::from_fn(size, size, |row, column| matrix.get(row, column))
}

fn from_nalgebra_into(source: &DMatrix<f64>, destination: &mut DenseMatrix) {
    for row in 0..source.nrows() {
        for column in 0..source.ncols() {
            destination.set(row, column, source[(row, column)]);
        }
    }
}

/// `destination <- left * right` with the accumulation order of
/// [`DenseMatrix::multiply`], so cached and reference products agree bitwise.
fn multiply_into(
    left: &DenseMatrix,
    right: &DenseMatrix,
    destination: &mut DenseMatrix,
    row_buffer: &mut [f64],
) -> Result<(), MatrixError> {
    let rows = left.rows();
    let inner_size = left.columns();
    let columns = right.columns();
    if right.rows() != inner_size || destination.rows() != rows || destination.columns() != columns
    {
        return Err(MatrixError::DimensionMismatch {
            expected: rows * columns,
            actual: destination.rows() * destination.columns(),
        });
    }
    if row_buffer.len() < columns {
        return Err(MatrixError::DimensionMismatch {
            expected: columns,
            actual: row_buffer.len(),
        });
    }
    let right_data = right.data();
    for row in 0..rows {
        let buffer = &mut row_buffer[..columns];
        buffer.fill(0.0);
        for inner in 0..inner_size {
            let factor = left.get(row, inner);
            if factor == 0.0 {
                continue;
            }
            let right_row = &right_data[inner * columns..(inner + 1) * columns];
            for (accumulator, entry) in buffer.iter_mut().zip(right_row) {
                *accumulator += factor * entry;
            }
        }
        for (column, value) in buffer.iter().enumerate() {
            destination.set(row, column, *value);
        }
    }
    Ok(())
}

fn matvec_into(matrix: &DenseMatrix, vector: &[f64], out: &mut [f64]) {
    let rows = matrix.rows();
    let columns = matrix.columns();
    let data = matrix.data();
    debug_assert_eq!(vector.len(), columns);
    debug_assert_eq!(out.len(), rows);
    for (row, value) in out[..rows].iter_mut().enumerate() {
        let row_data = &data[row * columns..(row + 1) * columns];
        let mut sum = 0.0;
        for (entry, vector_entry) in row_data.iter().zip(vector) {
            sum += entry * vector_entry;
        }
        *value = sum;
    }
}

fn transpose_matvec_into(matrix: &DenseMatrix, vector: &[f64], out: &mut [f64]) {
    let columns = matrix.columns();
    let out = &mut out[..columns];
    out.fill(0.0);
    for (row, entry) in vector.iter().enumerate().take(matrix.rows()) {
        for (column, value) in out.iter_mut().enumerate() {
            *value += matrix.get(row, column) * entry;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::CsrGraph;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    fn model() -> HubbardModel {
        HubbardModel::new(
            CsrGraph::chain(2, false).expect("graph"),
            1.0,
            1.0,
            0.0,
            1.0,
            4,
        )
        .expect("model")
    }

    #[test]
    fn anchor_slice_list_covers_the_interval_boundaries() {
        assert_eq!(anchor_slice_list(4, 1), vec![0, 1, 2, 3, 4]);
        assert_eq!(anchor_slice_list(4, 2), vec![0, 2, 4]);
        assert_eq!(anchor_slice_list(5, 2), vec![0, 2, 4, 5]);
        assert_eq!(anchor_slice_list(3, 8), vec![0, 3]);
    }

    #[test]
    fn dense_helpers_match_the_reference_arithmetic() {
        let size = 3;
        let mut left = DenseMatrix::zeros(size, size);
        let mut right = DenseMatrix::zeros(size, size);
        for row in 0..size {
            for column in 0..size {
                left.set(row, column, (0.31 * (row * size + column) as f64).cos());
                right.set(
                    row,
                    column,
                    (0.17 * (row * size + column) as f64).sin() + 0.3,
                );
            }
        }
        let expected = left.multiply(&right).expect("reference product");
        let mut computed = DenseMatrix::zeros(size, size);
        let mut buffer = vec![0.0; size];
        multiply_into(&left, &right, &mut computed, &mut buffer).expect("product");
        for row in 0..size {
            for column in 0..size {
                assert_eq!(
                    computed.get(row, column).to_bits(),
                    expected.get(row, column).to_bits(),
                    "product entry ({row},{column})"
                );
            }
        }
        let vector: Vec<f64> = (0..size).map(|index| 0.4 - 0.2 * index as f64).collect();
        let mut computed = vec![0.0; size];
        matvec_into(&left, &vector, &mut computed);
        let expected = left.matvec(&vector);
        for index in 0..size {
            assert_eq!(computed[index].to_bits(), expected[index].to_bits());
        }
        let mut computed = vec![0.0; size];
        transpose_matvec_into(&left, &vector, &mut computed);
        let expected = left.transpose_matvec(&vector);
        for index in 0..size {
            assert_eq!(computed[index].to_bits(), expected[index].to_bits());
        }
    }

    #[test]
    fn flip_ratio_matches_full_determinant_ratio() {
        let model = model();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        let sampler = DqmcSampler::new(model.clone(), &mut rng).expect("sampler");
        let index = 0;
        let old = sampler
            .model
            .weight_and_sign(sampler.fields())
            .expect("old weight")
            .0;
        let sites = sampler.model.site_count();
        let slice = index / sites;
        let site = index % sites;
        let column = sampler.model.half_hop_column(site);
        let ProductStore::Full { up, down } = &sampler.products else {
            return;
        };
        let mut scratch = FlipScratch::new(sites);
        let ratio = flip_ratio(
            &sampler.model,
            &sampler.fields,
            index,
            &column,
            (&up.suffix[slice + 1], &up.prefix[slice]),
            (&down.suffix[slice + 1], &down.prefix[slice]),
            &sampler.greens,
            &mut scratch,
        );
        let mut fields = sampler.fields().to_vec();
        fields[index] = -fields[index];
        let new = sampler
            .model
            .weight_and_sign(&fields)
            .expect("new weight")
            .0;
        assert!(
            (ratio - new / old).abs() < 1e-10,
            "cached ratio {ratio} vs full {}",
            new / old
        );
    }

    #[test]
    fn cached_green_matches_full_recompute() {
        let model = model();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(11);
        let mut sampler = DqmcSampler::with_update_path(
            model.clone(),
            &mut rng,
            DeterminantPath::Cached,
            1,
            false,
        )
        .expect("sampler");
        for _ in 0..10 {
            sampler.sweep(&mut rng);
        }
        let reference = model
            .green_function(1.0, sampler.fields())
            .expect("reference");
        for row in 0..sampler.model.site_count() {
            for column in 0..sampler.model.site_count() {
                assert!(
                    (sampler.greens[SPIN_UP].inverse()[(row, column)]
                        - reference.inverse()[(row, column)])
                        .abs()
                        < 1e-8
                );
            }
        }
    }

    #[test]
    fn cached_and_reference_paths_take_identical_decisions() {
        let model = model();
        let mut reference_rng = Xoshiro256PlusPlus::seed_from_u64(23);
        let mut cached_rng = Xoshiro256PlusPlus::seed_from_u64(23);
        let mut reference =
            DqmcSampler::new(model.clone(), &mut reference_rng).expect("reference sampler");
        let mut cached = DqmcSampler::with_update_path(
            model,
            &mut cached_rng,
            DeterminantPath::Cached,
            2,
            false,
        )
        .expect("cached sampler");
        assert_eq!(reference.fields(), cached.fields());
        for _ in 0..8 {
            let left = reference.sweep(&mut reference_rng);
            let right = cached.sweep(&mut cached_rng);
            assert_eq!(left.accepted, right.accepted);
            assert_eq!(left.proposed, right.proposed);
            assert_eq!(left.weight.to_bits(), right.weight.to_bits());
            assert_eq!(reference.fields(), cached.fields());
        }
        assert!(cached.counters().local_updates > 0);
        assert!(cached.counters().anchor_rebuilds > 0);
        assert_eq!(reference.counters().anchor_rebuilds, 0);
    }
}
