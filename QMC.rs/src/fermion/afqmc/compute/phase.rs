use carlo_rs::compute::adaptive::{AdaptiveReport, RetryPolicy};
use carlo_rs::compute::dense::DenseShape;
use carlo_rs::compute::fleet::DevicePool;
use carlo_rs::compute::linalg::MatrixOp;
use carlo_rs::compute::resident::{ComplexProduct, ResidentBackend};
use carlo_rs::compute::{
    ComputeContext, ComputeError, ComputeError::ShapeOverflow, MemoryReservation,
};
use nalgebra::DMatrix;
use rand::Rng;

use super::super::{norm_fields, AfqmcSampler, PhaseSample, PhaseUpdate, C};

#[derive(Clone)]
enum Draw {
    Overlap(PhaseSample),
    Norm(Vec<f64>),
}

impl Draw {
    fn fields(&self) -> &[f64] {
        match self {
            Self::Overlap(sample) => &sample.fields,
            Self::Norm(fields) => fields,
        }
    }
}

impl AfqmcSampler {
    pub(super) fn sweep_phase_with_backend(
        &mut self,
        ctx: &ComputeContext,
        backend: ResidentBackend,
        rng: &mut (impl Rng + Clone),
    ) -> Result<(), ComputeError> {
        let _workspace = self.reserve_phase_batch(ctx, self.phase_walkers.len())?;
        let mut next_rng = rng.clone();
        let draws = self.phase_draws(&mut next_rng);
        let (products, _host) = self.phase_products(ctx, backend, 0, &draws)?;
        let mut remaining = products.as_slice();
        for (index, draw) in draws.into_iter().enumerate() {
            if let Some(update) = self.phase_proposal(index, draw, &mut remaining) {
                self.commit_phase(index, update);
            }
        }
        self.record_effective(self.effective_samples());
        self.control_population_phase(&mut next_rng);
        *rng = next_rng;
        Ok(())
    }

    pub(super) fn sweep_phase_with_pool(
        &mut self,
        pool: &DevicePool,
        policy: RetryPolicy,
        rng: &mut (impl Rng + Clone),
    ) -> Result<AdaptiveReport, ComputeError> {
        let mut next_rng = rng.clone();
        let draws = self.phase_draws(&mut next_rng);
        let (updates, report) = pool.map(draws.len(), policy, |ctx, backend, range| {
            let _workspace = self.reserve_phase_batch(ctx, range.len())?;
            let local = &draws[range.clone()];
            let (products, _host) = self.phase_products(ctx, backend, range.start, local)?;
            let _updates = ctx.reserve::<Option<PhaseUpdate>>(range.len())?;
            let _orbitals = ctx.reserve::<C>(products.len())?;
            let mut remaining = products.as_slice();
            Ok(range
                .zip(local.iter().cloned())
                .map(|(index, draw)| self.phase_proposal(index, draw, &mut remaining))
                .collect())
        })?;
        for (index, update) in updates.into_iter().enumerate() {
            if let Some(update) = update {
                self.commit_phase(index, update);
            }
        }
        self.record_effective(self.effective_samples());
        self.control_population_phase(&mut next_rng);
        *rng = next_rng;
        Ok(report)
    }

    fn reserve_phase_batch(
        &self,
        ctx: &ComputeContext,
        count: usize,
    ) -> Result<[MemoryReservation; 4], ComputeError> {
        let sites = self.model.site_count();
        let square = sites.checked_mul(sites).ok_or(ShapeOverflow)?;
        let fields = count.checked_mul(sites).ok_or(ShapeOverflow)?;
        Ok([
            ctx.reserve::<[f64; 2]>(count)?,
            ctx.reserve::<Option<Draw>>(count)?,
            ctx.reserve::<f64>(fields)?,
            ctx.reserve::<[C; 12]>(if count == 0 { 0 } else { square })?,
        ])
    }

    fn phase_draws(&self, rng: &mut impl Rng) -> Vec<Option<Draw>> {
        let sites = self.model.site_count();
        let mut draws = Vec::with_capacity(self.phase_walkers.len());
        for (index, walker) in self.phase_walkers.iter().enumerate() {
            let draw = if walker.weight <= 0.0 {
                None
            } else if self.norm_guided {
                Some(Draw::Norm(norm_fields(sites, rng)))
            } else {
                // Singular moments reject without consuming Gaussian draws.
                self.phase_moments(index)
                    .map(|moments| Draw::Overlap(self.phase_sample(&moments, rng, sites)))
            };
            draws.push(draw);
        }
        draws
    }

    fn phase_proposal(
        &self,
        index: usize,
        draw: Option<Draw>,
        remaining: &mut &[C],
    ) -> Option<PhaseUpdate> {
        if self.phase_walkers[index].weight <= 0.0 {
            return None;
        }
        let Some(draw) = draw else {
            return Some(PhaseUpdate::Reject(None));
        };
        let sites = self.model.site_count();
        let stride = sites * (self.occupied_up + self.occupied_down);
        let (pair, rest) = remaining.split_at(stride);
        *remaining = rest;
        let (up, down) = pair.split_at(sites * self.occupied_up);
        let up = DMatrix::from_column_slice(sites, self.occupied_up, up);
        let down = DMatrix::from_column_slice(sites, self.occupied_down, down);
        Some(match draw {
            Draw::Overlap(sample) => self.phase_update_from_orbitals(index, sample, up, down),
            Draw::Norm(fields) => self.norm_update_from_orbitals(index, fields, up, down),
        })
    }

    fn phase_products(
        &self,
        ctx: &ComputeContext,
        backend: ResidentBackend,
        start: usize,
        draws: &[Option<Draw>],
    ) -> Result<(Vec<C>, MemoryReservation), ComputeError> {
        let sites = self.model.site_count();
        let square = sites.checked_mul(sites).ok_or(ShapeOverflow)?;
        let columns = self
            .occupied_up
            .checked_add(self.occupied_down)
            .ok_or(ShapeOverflow)?;
        let stride = sites.checked_mul(columns).ok_or(ShapeOverflow)?;
        let batch = draws.iter().flatten().count();
        let hops = square.checked_mul(batch).ok_or(ShapeOverflow)?;
        let orbitals = stride.checked_mul(batch).ok_or(ShapeOverflow)?;
        // Packing storage is dropped before the final orbital download.
        let host = ctx.reserve::<C>(hops.max(orbitals))?;
        if batch == 0 {
            return Ok((Vec::new(), host));
        }
        let plan = ComplexProduct {
            shape: DenseShape {
                rows: columns,
                inner: sites,
                cols: sites,
            },
            left: MatrixOp::Normal,
            right: MatrixOp::Normal,
            batch,
        };
        // The arena counts f64 words, two per complex element.
        let capacity = orbitals
            .checked_mul(2)
            .and_then(|n| n.checked_add(hops))
            .and_then(|n| n.checked_mul(2))
            .ok_or(ShapeOverflow)?;
        let mut session = ctx.resident(backend, capacity)?;
        let hop = session.allocate_complex(hops)?;
        let phi = session.allocate_complex(orbitals)?;
        let work = session.allocate_complex(orbitals)?;

        // Carlo reads row-major matrices. Concatenating nalgebra's column-major
        // spin blocks gives [up down]^T, so multiply on the right by H^T and
        // then (H D)^T, without conjugation or an intermediate readback.
        let mut packed = Vec::with_capacity(hops.max(orbitals));
        self.pack_phase_walkers(&mut packed, start, draws);
        session.upload_complex(phi, &packed)?;
        packed.clear();
        for _ in 0..plan.batch {
            packed.extend_from_slice(self.half_hop.as_slice());
        }
        session.upload_complex(hop, &packed)?;
        session.complex_gemm_batch(work, phi, hop, plan)?;

        self.apply_phase_fields(&mut packed, sites, draws);
        session.upload_complex(hop, &packed)?;
        drop(packed);
        session.complex_gemm_batch(phi, work, hop, plan)?;
        Ok((session.download_complex(phi)?, host))
    }

    fn pack_phase_walkers(&self, packed: &mut Vec<C>, start: usize, draws: &[Option<Draw>]) {
        for (walker, draw) in self.phase_walkers[start..].iter().zip(draws) {
            if draw.is_some() {
                packed.extend_from_slice(walker.up.as_slice());
                packed.extend_from_slice(walker.down.as_slice());
            }
        }
    }

    fn apply_phase_fields(&self, packed: &mut [C], sites: usize, draws: &[Option<Draw>]) {
        let matrices = packed.chunks_exact_mut(self.half_hop.len());
        for (matrix, draw) in matrices.zip(draws.iter().flatten()) {
            for (column, &field) in matrix.chunks_exact_mut(sites).zip(draw.fields()) {
                let factor = self.phase_factor(field);
                for value in column {
                    *value *= factor;
                }
            }
        }
    }
}
