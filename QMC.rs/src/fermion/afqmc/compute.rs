//! Explicit resident propagation for Hirsch and charge-channel slices.

mod phase;

use carlo_rs::compute::dense::DenseShape;
use carlo_rs::compute::resident::ResidentBackend;
use carlo_rs::compute::{ComputeContext, ComputeError, ComputeError::ShapeOverflow};
use nalgebra::DMatrix;
use rand::Rng;

use super::{sample_path_fields, AfqmcSampler, Constraint};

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
        if self.norm_guided {
            return Err(ComputeError::Unsupported(
                "resident AFQMC requires a real overlap-guided path",
            ));
        }
        let count = self.walkers.len();
        if count == 0 {
            self.finish_path(0, rng);
            return Ok(());
        }
        let sites = self.model.site_count();
        let field_count = count.checked_mul(sites).ok_or(ShapeOverflow)?;
        let columns = self
            .occupied_up
            .checked_add(self.occupied_down)
            .ok_or(ShapeOverflow)?;
        let orbitals = field_count.checked_mul(columns).ok_or(ShapeOverflow)?;
        let _fields = ctx.reserve::<i8>(field_count)?;
        let _proposals = ctx.reserve::<Proposal>(count)?;
        let _orbitals = ctx.reserve::<f64>(orbitals)?;
        let _weights = ctx.reserve::<[f64; 2]>(count)?;

        let mut next_rng = rng.clone();
        let fields = sample_path_fields(&mut next_rng, field_count);
        let mut proposals = self.propagate_batch(ctx, backend, &fields)?;
        let (step, walkers) = self.path_step();
        {
            // One overlap at a time: transpose, product and determinant scratch.
            let _scratch =
                ctx.reserve::<[f64; 4]>(sites.checked_mul(sites).ok_or(ShapeOverflow)?)?;
            for (walker, p) in walkers.iter().zip(&mut proposals) {
                p.ratio = step.accepted_ratio(walker, &p.up, &p.down);
            }
        }
        if step.absorbing_path {
            orthogonalize(ctx, backend, &mut proposals)?;
        }

        // All fallible work is complete. Only now update weights and ancestry.
        let mut rejections = 0;
        let updates = walkers.iter_mut().zip(proposals);
        for ((walker, p), field) in updates.zip(fields.chunks_exact(sites)) {
            if !step.commit(walker, field, p.ratio, p.up, p.down) {
                rejections += 1;
            }
        }
        self.finish_path(rejections, &mut next_rng);
        *rng = next_rng;
        Ok(())
    }

    fn propagate_batch(
        &self,
        ctx: &ComputeContext,
        backend: ResidentBackend,
        fields: &[i8],
    ) -> Result<Vec<Proposal>, ComputeError> {
        let batch = self.walkers.len();
        let sites = self.model.site_count();
        let mut proposals: Vec<_> = (0..batch)
            .map(|_| Proposal {
                up: DMatrix::zeros(sites, self.occupied_up),
                down: DMatrix::zeros(sites, self.occupied_down),
                ratio: None,
            })
            .collect();
        let max_cols = self.occupied_up.max(self.occupied_down);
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

        for (up, cols) in [(true, self.occupied_up), (false, self.occupied_down)] {
            if cols == 0 {
                continue;
            }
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
            for walker in &self.walkers {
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
        }
        Ok(proposals)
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
