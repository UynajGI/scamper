use carlo_rs::compute::dense::DenseShape;
use carlo_rs::compute::linalg::MatrixOp;
use carlo_rs::compute::resident::{ComplexProduct, ResidentBackend};
use carlo_rs::compute::{ComputeContext, ComputeError, ComputeError::ShapeOverflow};
use nalgebra::DMatrix;
use rand::Rng;

use super::super::{norm_fields, AfqmcSampler, PhaseSample, PhaseUpdate, C};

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
        let count = self.phase_walkers.len();
        let sites = self.model.site_count();
        let square = sites.checked_mul(sites).ok_or(ShapeOverflow)?;
        let columns = self
            .occupied_up
            .checked_add(self.occupied_down)
            .ok_or(ShapeOverflow)?;
        let stride = sites.checked_mul(columns).ok_or(ShapeOverflow)?;
        let _weights = ctx.reserve::<[f64; 2]>(count)?;
        let _draws = ctx.reserve::<Option<Draw>>(count)?;
        let _fields = ctx.reserve::<f64>(count.checked_mul(sites).ok_or(ShapeOverflow)?)?;
        // Moments, overlap and QR only need scratch for one walker at a time.
        let _scratch = ctx.reserve::<[C; 12]>(if count == 0 { 0 } else { square })?;

        let mut next_rng = rng.clone();
        let mut draws = Vec::with_capacity(count);
        for (index, walker) in self.phase_walkers.iter().enumerate() {
            let draw = if walker.weight <= 0.0 {
                None
            } else if self.norm_guided {
                Some(Draw::Norm(norm_fields(sites, &mut next_rng)))
            } else {
                // Singular moments reject without consuming Gaussian draws.
                self.phase_moments(index)
                    .map(|moments| Draw::Overlap(self.phase_sample(&moments, &mut next_rng, sites)))
            };
            draws.push(draw);
        }
        let batch = draws.iter().flatten().count();
        let hops = square.checked_mul(batch).ok_or(ShapeOverflow)?;
        let orbitals = stride.checked_mul(batch).ok_or(ShapeOverflow)?;
        // Packing storage is dropped before the final orbital download.
        let _host = ctx.reserve::<C>(hops.max(orbitals))?;
        let products = if batch == 0 {
            Vec::new()
        } else {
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
            self.phase_products(ctx, backend, &draws, plan, hops, orbitals)?
        };

        // All fallible work has finished. Only sampled walkers occupy batch slots.
        let mut remaining = products.as_slice();
        for (index, draw) in draws.into_iter().enumerate() {
            if self.phase_walkers[index].weight <= 0.0 {
                continue;
            }
            let Some(draw) = draw else {
                self.commit_phase(index, PhaseUpdate::Reject(None));
                continue;
            };
            let (pair, rest) = remaining.split_at(stride);
            remaining = rest;
            let (up, down) = pair.split_at(sites * self.occupied_up);
            let up = DMatrix::from_column_slice(sites, self.occupied_up, up);
            let down = DMatrix::from_column_slice(sites, self.occupied_down, down);
            let update = match draw {
                Draw::Overlap(sample) => self.phase_update_from_orbitals(index, sample, up, down),
                Draw::Norm(fields) => self.norm_update_from_orbitals(index, fields, up, down),
            };
            self.commit_phase(index, update);
        }
        self.record_effective(self.effective_samples());
        self.control_population_phase(&mut next_rng);
        *rng = next_rng;
        Ok(())
    }

    fn phase_products(
        &self,
        ctx: &ComputeContext,
        backend: ResidentBackend,
        draws: &[Option<Draw>],
        plan: ComplexProduct,
        hops: usize,
        orbitals: usize,
    ) -> Result<Vec<C>, ComputeError> {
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
        for (walker, draw) in self.phase_walkers.iter().zip(draws) {
            if draw.is_some() {
                packed.extend_from_slice(walker.up.as_slice());
                packed.extend_from_slice(walker.down.as_slice());
            }
        }
        session.upload_complex(phi, &packed)?;
        packed.clear();
        for _ in 0..plan.batch {
            packed.extend_from_slice(self.half_hop.as_slice());
        }
        session.upload_complex(hop, &packed)?;
        session.complex_gemm_batch(work, phi, hop, plan)?;

        let sites = self.model.site_count();
        let matrices = packed.chunks_exact_mut(self.half_hop.len());
        for (matrix, draw) in matrices.zip(draws.iter().flatten()) {
            for (column, &field) in matrix.chunks_exact_mut(sites).zip(draw.fields()) {
                let factor = self.phase_factor(field);
                for value in column {
                    *value *= factor;
                }
            }
        }
        session.upload_complex(hop, &packed)?;
        drop(packed);
        session.complex_gemm_batch(phi, work, hop, plan)?;
        session.download_complex(phi)
    }
}
