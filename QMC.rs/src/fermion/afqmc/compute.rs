//! Explicit resident propagation for Hirsch and charge-channel slices.

mod phase;

use carlo_rs::compute::adaptive::{AdaptiveReport, RetryPolicy};
use carlo_rs::compute::dense::DenseShape;
use carlo_rs::compute::fleet::DevicePool;
use carlo_rs::compute::resident::{ResidentBackend, ResidentSession, Slot};
use carlo_rs::compute::{
    ComputeContext, ComputeError, ComputeError::ShapeOverflow, MemoryReservation,
};
use nalgebra::DMatrix;
use rand::Rng;

use super::{sample_path_fields, AfqmcSampler, Constraint, PathStep, Walker};

struct OrbitalBatch<'a> {
    walkers: &'a [Walker],
    fields: &'a [i8],
    sites: usize,
    hop: Slot,
}

struct Proposal {
    up: DMatrix<f64>,
    down: DMatrix<f64>,
    ratio: Option<f64>,
}

impl AfqmcSampler {
    /// Advance one projection step on an explicit CPU or CUDA backend.
    /// Fields and population control follow [`Self::sweep`] in walker order;
    /// batched products and QR can differ in rounding. No backend fallback.
    ///
    /// # Errors
    /// Real paired norm guidance is unsupported. On error the sampler
    /// and RNG are unchanged. Cloning the RNG must snapshot its stream (not
    /// share a handle to the same mutable generator).
    pub fn sweep_with_backend(
        &mut self,
        ctx: &ComputeContext,
        backend: ResidentBackend,
        rng: &mut (impl Rng + Clone),
    ) -> Result<(), ComputeError> {
        if self.constraint == Constraint::Phase {
            return self.sweep_phase_with_backend(ctx, backend, rng);
        }
        let field_count = self.path_field_count()?;
        if self.walkers.is_empty() {
            self.finish_path(0, rng);
            return Ok(());
        }
        let (step, walkers) = self.path_step();
        let _workspace = step.reserve_batch(ctx, walkers.len(), field_count)?;
        let mut next_rng = rng.clone();
        let fields = sample_path_fields(&mut next_rng, field_count);
        let proposals = step.propose_batch(ctx, backend, walkers, &fields)?;
        let rejections = step.commit_batch(walkers, &fields, proposals);
        self.finish_path(rejections, &mut next_rng);
        *rng = next_rng;
        Ok(())
    }

    pub fn sweep_with_pool(
        &mut self,
        pool: &DevicePool,
        policy: RetryPolicy,
        rng: &mut (impl Rng + Clone),
    ) -> Result<AdaptiveReport, ComputeError> {
        if self.constraint == Constraint::Phase {
            return self.sweep_phase_with_pool(pool, policy, rng);
        }
        let field_count = self.path_field_count()?;
        let mut next_rng = rng.clone();
        let fields = sample_path_fields(&mut next_rng, field_count);
        let (step, walkers) = self.path_step();
        let sites = step.model.site_count();
        let (proposals, report) = pool.map(walkers.len(), policy, |ctx, backend, range| {
            let local = &fields[range.start * sites..range.end * sites];
            let _workspace = step.reserve_batch(ctx, range.len(), local.len())?;
            step.propose_batch(ctx, backend, &walkers[range], local)
        })?;
        let rejections = step.commit_batch(walkers, &fields, proposals);
        self.finish_path(rejections, &mut next_rng);
        *rng = next_rng;
        Ok(report)
    }

    fn path_field_count(&self) -> Result<usize, ComputeError> {
        if self.norm_guided {
            return Err(ComputeError::Unsupported(
                "resident AFQMC requires a real overlap-guided path",
            ));
        }
        self.walkers
            .len()
            .checked_mul(self.model.site_count())
            .ok_or(ShapeOverflow)
    }
}

impl PathStep<'_> {
    fn reserve_batch(
        &self,
        ctx: &ComputeContext,
        count: usize,
        field_count: usize,
    ) -> Result<[MemoryReservation; 4], ComputeError> {
        let columns = self
            .trial_up
            .ncols()
            .checked_add(self.trial_down.ncols())
            .ok_or(ShapeOverflow)?;
        let orbitals = field_count.checked_mul(columns).ok_or(ShapeOverflow)?;
        Ok([
            ctx.reserve::<i8>(field_count)?,
            ctx.reserve::<Proposal>(count)?,
            ctx.reserve::<f64>(orbitals)?,
            ctx.reserve::<[f64; 2]>(count)?,
        ])
    }

    fn propose_batch(
        &self,
        ctx: &ComputeContext,
        backend: ResidentBackend,
        walkers: &[Walker],
        fields: &[i8],
    ) -> Result<Vec<Proposal>, ComputeError> {
        if walkers.is_empty() {
            return Ok(Vec::new());
        }
        let sites = self.model.site_count();
        let mut proposals = self.propagate_batch(ctx, backend, walkers, fields)?;
        {
            // One overlap at a time: transpose, product and determinant scratch.
            let _scratch =
                ctx.reserve::<[f64; 4]>(sites.checked_mul(sites).ok_or(ShapeOverflow)?)?;
            for (walker, p) in walkers.iter().zip(&mut proposals) {
                p.ratio = self.accepted_ratio(walker, &p.up, &p.down);
            }
        }
        if self.absorbing_path {
            orthogonalize(ctx, backend, &mut proposals)?;
        }
        Ok(proposals)
    }

    fn commit_batch(
        &self,
        walkers: &mut [Walker],
        fields: &[i8],
        proposals: Vec<Proposal>,
    ) -> usize {
        let mut rejections = 0;
        let updates = walkers.iter_mut().zip(proposals);
        for ((walker, p), field) in updates.zip(fields.chunks_exact(self.model.site_count())) {
            if !self.commit(walker, field, p.ratio, p.up, p.down) {
                rejections += 1;
            }
        }
        rejections
    }

    fn propagate_batch(
        &self,
        ctx: &ComputeContext,
        backend: ResidentBackend,
        walkers: &[Walker],
        fields: &[i8],
    ) -> Result<Vec<Proposal>, ComputeError> {
        let batch = walkers.len();
        let sites = self.model.site_count();
        let up_cols = self.trial_up.ncols();
        let down_cols = self.trial_down.ncols();
        let mut proposals: Vec<_> = (0..batch)
            .map(|_| Proposal {
                up: DMatrix::zeros(sites, up_cols),
                down: DMatrix::zeros(sites, down_cols),
                ratio: None,
            })
            .collect();
        let max_cols = up_cols.max(down_cols);
        if max_cols == 0 {
            return Ok(proposals);
        }
        // One batch of H = exp(-dt K/2), plus three orbital-sized slots
        // reused across spins. Pack and download only one host batch at a time.
        let hops = fields.len().checked_mul(sites).ok_or(ShapeOverflow)?;
        let capacity = fields
            .len()
            .checked_mul(max_cols)
            .and_then(|n| n.checked_mul(3))
            .and_then(|n| n.checked_add(hops))
            .ok_or(ShapeOverflow)?;
        let _host = ctx.reserve::<f64>(hops)?;
        let mut session = ctx.resident(backend, capacity)?;
        let hop = session.allocate(hops)?;
        let mut packed = Vec::with_capacity(hops);
        for col in 0..sites {
            packed.extend((0..sites).map(|row| self.model.half_hop()[(row, col)]));
        }
        for _ in 1..batch {
            packed.extend_from_within(..sites * sites);
        }
        session.upload(hop, &packed)?;
        drop(packed);

        let orbitals = OrbitalBatch {
            walkers,
            fields,
            sites,
            hop,
        };
        for (up, cols) in [(true, up_cols), (false, down_cols)] {
            if cols == 0 {
                continue;
            }
            self.propagate_spin(&mut session, &orbitals, &mut proposals, up, cols)?;
        }
        Ok(proposals)
    }

    fn propagate_spin(
        &self,
        session: &mut ResidentSession,
        orbitals: &OrbitalBatch<'_>,
        proposals: &mut [Proposal],
        up: bool,
        cols: usize,
    ) -> Result<(), ComputeError> {
        let OrbitalBatch {
            walkers,
            fields,
            sites,
            hop,
        } = *orbitals;
        let batch = walkers.len();
        let shape = DenseShape {
            rows: sites,
            inner: sites,
            cols,
        };
        let len = fields.len() * cols;
        let phi = session.allocate(len)?;
        let work = session.allocate(len)?;
        let diagonal = session.allocate(len)?;
        let mut values = Vec::with_capacity(len);
        for walker in walkers {
            let matrix = if up { &walker.up } else { &walker.down };
            values.extend_from_slice(matrix.as_slice());
        }
        session.upload(phi, &values)?;
        session.gemm_batch(work, hop, phi, shape, batch)?;

        // Apply H D_sigma H to the occupied columns without forming B_sigma.
        values.clear();
        let spin = if up { 1.0 } else { -1.0 };
        let coupling = spin * self.model.lambda();
        for field in fields.chunks_exact(sites) {
            let start = values.len();
            values.extend(field.iter().map(|&s| (coupling * f64::from(s)).exp()));
            for _ in 1..cols {
                values.extend_from_within(start..start + sites);
            }
        }
        session.upload(diagonal, &values)?;
        drop(values);
        session.multiply(phi, diagonal, work)?;
        session.gemm_batch(work, hop, phi, shape, batch)?;
        let result = session.download(work)?;
        for (p, matrix) in proposals.iter_mut().zip(result.chunks_exact(sites * cols)) {
            let target = if up { &mut p.up } else { &mut p.down };
            target.as_mut_slice().copy_from_slice(matrix);
        }
        session.release(diagonal)?;
        session.release(work)?;
        session.release(phi)?;
        Ok(())
    }
}

fn orthogonalize(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    proposals: &mut [Proposal],
) -> Result<(), ComputeError> {
    let Some(first) = proposals.iter().find(|p| p.ratio.is_some()) else {
        return Ok(());
    };
    let sites = first.up.nrows();
    let up = first.up.ncols();
    let down = first.down.ncols();
    // Share one plan when the two fillings match; otherwise release it
    // before preparing the other shape.
    for cols in [up, if down == up { 0 } else { down }] {
        if cols == 0 {
            continue;
        }
        let mut plan = ctx.prepare_qr(backend, sites, cols)?;
        for p in proposals.iter_mut().filter(|p| p.ratio.is_some()) {
            for matrix in [&mut p.up, &mut p.down] {
                if matrix.ncols() != cols {
                    continue;
                }
                let mut factors = plan.qr(matrix)?;
                // Choose positive R diagonals as in the serial path. The
                // pre-QR ratio already accounts for the determinant magnitude.
                for j in 0..cols {
                    let diagonal = factors.r[(j, j)];
                    if diagonal == 0.0 {
                        return Err(ComputeError::Execution(
                            "singular QR for an accepted AFQMC walker".into(),
                        ));
                    }
                    if diagonal < 0.0 {
                        factors.q.column_mut(j).neg_mut();
                    }
                }
                *matrix = factors.q;
            }
        }
    }
    Ok(())
}
