use super::{
    ComputeContext, ComputeError, DenseShape, DeviceSpec, Environment, SelectedProducts, Selection,
    SelectionTable, TimingBasis, Workload,
};
use crate::compute::adaptive::{AdaptiveReport, RetryPolicy};
use crate::compute::fleet::{DenseWorkers, DevicePool};

struct Prepared {
    environment: Environment,
    workers: DenseWorkers,
}

/// One live layout, bound to the original host budget. Changing the selected
/// layout, shape, sample count or environment releases the old arenas. Inputs
/// are uploaded again on every call. Drop this object to release its budget.
pub struct BatchDenseSession {
    host: ComputeContext,
    prepared: Option<Prepared>,
}

impl BatchDenseSession {
    /// Does not open any devices. The first automatic dispatch is cold.
    pub fn new(host: &ComputeContext) -> Self {
        Self {
            host: host.clone(),
            prepared: None,
        }
    }

    /// Explicitly pay startup costs for one layout, even if cold dispatch
    /// would choose CPU. The warmup runs a real batch and discards its values;
    /// it does not bypass the profile or speedup checks on subsequent calls.
    pub fn prepare(
        &mut self,
        shape: DenseShape,
        left: &[Vec<f64>],
        right: &[Vec<f64>],
        devices: &[DeviceSpec],
    ) -> Result<(), ComputeError> {
        self.prepared = None;
        let layouts = [devices.to_vec()];
        let environment = Environment::capture(&self.host, &layouts)?;
        let mut workers = DevicePool::new(&self.host, devices)?.dense_workers(shape, left.len())?;
        workers.execute(left, right, RetryPolicy::FailFast)?;
        if !workers.initialized() {
            return Err(ComputeError::InvalidInput("warmup did not use every lane"));
        }
        if Environment::capture(&self.host, &layouts)? != environment {
            return Err(ComputeError::Execution(
                "environment changed during warmup".into(),
            ));
        }
        self.prepared = Some(Prepared {
            environment,
            workers,
        });
        Ok(())
    }

    /// Only a successful, fully initialized batch can authorize steady-state
    /// scoring, and only for the exact workers used to execute that choice.
    pub fn auto_batch_dense(
        &mut self,
        table: &SelectionTable,
        shape: DenseShape,
        left: &[Vec<f64>],
        right: &[Vec<f64>],
        candidates: &[Vec<DeviceSpec>],
    ) -> Result<SelectedProducts, ComputeError> {
        let workload = Workload::batch_dense(shape, left.len());
        let (selection, environment) =
            table.select_entry(&self.host, &workload, candidates, |devices, current| {
                if self.prepared.as_ref().is_some_and(|p| {
                    p.environment == *current && p.workers.matches(shape, left.len(), devices)
                }) {
                    TimingBasis::SteadyState
                } else {
                    TimingBasis::ColdStart
                }
            });
        if selection.timing_basis == TimingBasis::ColdStart {
            // A stale or displaced layout must not compete for the new budget.
            self.prepared = None;
        }
        let Some(environment) = environment else {
            return run_cpu(&self.host, shape, left, right, selection);
        };
        match self.run_selected(shape, left, right, &selection, environment) {
            Ok((values, report)) => Ok(SelectedProducts {
                selection,
                values,
                report,
            }),
            Err(
                ComputeError::Execution(_)
                | ComputeError::BudgetExceeded { .. }
                | ComputeError::Unsupported(_),
            ) => {
                let fallback = Selection::cpu(&self.host, left.len(), "selected_layout_failed");
                run_cpu(&self.host, shape, left, right, fallback)
            }
            Err(error) => Err(error),
        }
    }

    fn run_selected(
        &mut self,
        shape: DenseShape,
        left: &[Vec<f64>],
        right: &[Vec<f64>],
        selection: &Selection,
        environment: &Environment,
    ) -> Result<(Vec<Vec<f64>>, AdaptiveReport), ComputeError> {
        // Take ownership so any error drops all lanes before CPU fallback.
        let mut prepared = match selection.timing_basis {
            TimingBasis::SteadyState => self
                .prepared
                .take()
                .ok_or_else(|| ComputeError::Execution("resident layout unavailable".into()))?,
            TimingBasis::ColdStart => Prepared {
                environment: environment.clone(),
                workers: DevicePool::new(&self.host, &selection.devices)?
                    .dense_workers(shape, left.len())?,
            },
        };
        let result = prepared
            .workers
            .execute(left, right, RetryPolicy::FailFast)?;
        if prepared.workers.initialized() {
            self.prepared = Some(prepared);
        }
        Ok(result)
    }
}

pub(super) fn run_cpu(
    host: &ComputeContext,
    shape: DenseShape,
    left: &[Vec<f64>],
    right: &[Vec<f64>],
    selection: Selection,
) -> Result<SelectedProducts, ComputeError> {
    let (values, report) = DevicePool::new(host, &selection.devices)?.batch_dense(
        shape,
        left,
        right,
        RetryPolicy::FailFast,
    )?;
    Ok(SelectedProducts {
        selection,
        values,
        report,
    })
}
