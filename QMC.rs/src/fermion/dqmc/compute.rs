use carlo_rs::compute::adaptive::{AdaptiveReport, RetryPolicy};
use carlo_rs::compute::dense::DenseShape;
use carlo_rs::compute::fleet::DevicePool;
use carlo_rs::compute::linalg::LinalgError;
use carlo_rs::compute::resident::{ResidentBackend, ResidentSession, Slot};
use carlo_rs::compute::solver::SolverPlan;
use carlo_rs::compute::{ComputeContext, ComputeError};
use nalgebra::DMatrix;
use thiserror::Error;

use super::{StabilizedDqmcConfiguration, StabilizedSpin, BLOCK_SLICES};
use crate::capabilities::determinant::MatrixError;
use crate::fermion::stabilization::{dense_from_nalgebra, nalgebra_from_dense, LogScaleProduct};
use crate::fermion::HubbardModel;

const SPINS: usize = 2;

type ConfigurationResult = Result<StabilizedDqmcConfiguration, MatrixError>;

pub fn stabilized_configuration_batch_with_pool(
    pool: &DevicePool,
    policy: RetryPolicy,
    model: &HubbardModel,
    configurations: &[impl AsRef<[i8]> + Sync],
) -> Result<(Vec<ConfigurationResult>, AdaptiveReport), ComputeError> {
    pool.map(configurations.len(), policy, |ctx, backend, range| {
        stabilized_configuration_batch_with_backend(ctx, backend, model, &configurations[range])
    })
}

/// Evaluate fixed HS fields in input order on an explicit CPU or native CUDA backend.
/// Both spins share resident short-block GEMMs; pivoting and logarithmic scales
/// remain on the host. One solver plan handles all split-scale systems.
/// Numerical and field-length errors are local to a configuration. Workspace
/// and backend failures abort the batch without falling back to another backend.
pub fn stabilized_configuration_batch_with_backend(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    model: &HubbardModel,
    configurations: &[impl AsRef<[i8]> + Sync],
) -> Result<Vec<Result<StabilizedDqmcConfiguration, MatrixError>>, ComputeError> {
    if configurations.is_empty() {
        return Ok(Vec::new());
    }
    let sites = model.site_count();
    let elements = sites
        .checked_mul(sites)
        .ok_or(ComputeError::ShapeOverflow)?;
    // Both Q/D/T products, packed half hops, readback, pivoted QR and shifted
    // LU scratch. The resident arena and solver account for their own storage.
    let _scratch = ctx.reserve::<[f64; 18]>(elements)?;
    let mut blocks = SpinBlocks::new(ctx, backend, model, elements)?;
    let mut solver = ctx.prepare_solver(backend, sites, sites)?;
    let mut results = Vec::with_capacity(configurations.len());
    for configuration in configurations {
        let result = match blocks.evaluate(model, configuration.as_ref(), &mut solver) {
            Ok(value) => Ok(value),
            Err(EvaluationError::Matrix(error)) => Err(error),
            Err(EvaluationError::Compute(ComputeError::NonFinite(_))) => Err(MatrixError::Singular),
            // SolverPlan reports zero pivots as execution errors on both engines.
            Err(EvaluationError::Compute(ComputeError::Execution(message)))
                if message == LinalgError::Singular.to_string()
                    || message.starts_with("cuSOLVER singular pivot at index ") =>
            {
                Err(MatrixError::Singular)
            }
            Err(EvaluationError::Compute(error)) => return Err(error),
        };
        results.push(result);
    }
    Ok(results)
}

#[derive(Debug, Error)]
enum EvaluationError {
    #[error(transparent)]
    Matrix(#[from] MatrixError),
    #[error(transparent)]
    Compute(#[from] ComputeError),
}

struct SpinBlocks {
    session: ResidentSession,
    hop: Slot,
    scaled: Slot,
    slice: Slot,
    block: Slot,
    half_hop: DMatrix<f64>,
    packed: Vec<f64>,
    uploaded: bool,
}

impl SpinBlocks {
    fn new(
        ctx: &ComputeContext,
        backend: ResidentBackend,
        model: &HubbardModel,
        elements: usize,
    ) -> Result<Self, ComputeError> {
        let pair = elements
            .checked_mul(SPINS)
            .ok_or(ComputeError::ShapeOverflow)?;
        let capacity = pair.checked_mul(4).ok_or(ComputeError::ShapeOverflow)?;
        let mut session = ctx.resident(backend, capacity)?;
        let half_hop = nalgebra_from_dense(model.half_hop());
        Ok(Self {
            hop: session.allocate(pair)?,
            scaled: session.allocate(pair)?,
            slice: session.allocate(pair)?,
            block: session.allocate(pair)?,
            session,
            packed: half_hop.as_slice().repeat(SPINS),
            half_hop,
            uploaded: false,
        })
    }

    fn evaluate(
        &mut self,
        model: &HubbardModel,
        fields: &[i8],
        solver: &mut SolverPlan,
    ) -> Result<StabilizedDqmcConfiguration, EvaluationError> {
        if fields.len() != model.field_count() {
            return Err(MatrixError::DimensionMismatch {
                expected: model.field_count(),
                actual: fields.len(),
            }
            .into());
        }
        if !self.uploaded {
            self.session.upload(self.hop, &self.packed)?;
            self.uploaded = true;
        }
        let sites = model.site_count();
        let mut products = [LogScaleProduct::new(sites), LogScaleProduct::new(sites)];
        for block in fields.chunks(BLOCK_SLICES * sites) {
            for (index, slice) in block.chunks_exact(sites).enumerate() {
                self.append_slice(slice, model.lambda(), index == 0)?;
            }
            let values = self.session.download(self.block)?;
            for (product, data) in products.iter_mut().zip(values.chunks_exact(sites * sites)) {
                product.push(&DMatrix::from_column_slice(sites, sites, data))?;
            }
        }
        let [up, down] = products;
        Ok(StabilizedDqmcConfiguration {
            up: solve_spin(solver, up)?,
            down: solve_spin(solver, down)?,
        })
    }

    fn append_slice(
        &mut self,
        fields: &[i8],
        lambda: f64,
        first: bool,
    ) -> Result<(), ComputeError> {
        let sites = fields.len();
        let shape = DenseShape {
            rows: sites,
            inner: sites,
            cols: sites,
        };
        // Pack H D_sigma by scaling whole column-major columns. H is resident
        // in both lanes, so B_l = (H D_sigma) H needs only one batched GEMM.
        for (lane, spin) in self.packed.chunks_exact_mut(sites * sites).zip([1.0, -1.0]) {
            for (j, column) in lane.chunks_exact_mut(sites).enumerate() {
                let scale = (spin * lambda * f64::from(fields[j])).exp();
                for (dst, src) in column.iter_mut().zip(self.half_hop.column(j).iter()) {
                    *dst = scale * src;
                }
            }
        }
        self.session.upload(self.scaled, &self.packed)?;
        self.session
            .gemm_batch(self.slice, self.scaled, self.hop, shape, SPINS)?;
        if first {
            std::mem::swap(&mut self.block, &mut self.slice);
        } else {
            // H D_sigma is dead now; reuse its slot for B_l ... B_first.
            self.session
                .gemm_batch(self.scaled, self.slice, self.block, shape, SPINS)?;
            std::mem::swap(&mut self.block, &mut self.scaled);
        }
        Ok(())
    }
}

fn solve_spin(
    solver: &mut SolverPlan,
    product: LogScaleProduct,
) -> Result<StabilizedSpin, EvaluationError> {
    let (shifted, rhs) = product.equal_time_system();
    let report = solver.solve(&shifted, &rhs)?;
    // SolveReport does not expose pivots. Factor only the scaled coefficient
    // matrix for its signed log weight, never the full imaginary-time product.
    let (sign, log_abs_det) = product.equal_time_weight(&shifted.lu())?;
    Ok(StabilizedSpin {
        green: dense_from_nalgebra(&report.solution),
        sign,
        log_abs_det,
    })
}
