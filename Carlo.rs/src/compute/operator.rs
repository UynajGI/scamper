use std::collections::btree_map::{BTreeMap, Entry};
use std::mem::size_of;

use super::{ComputeContext, ComputeError, ExecutionPlan, MemoryReservation};

pub trait Operator: Send + Sync {
    type Input: ?Sized;
    type Output;
    type Scratch: Default + Send;

    fn scratch_len(&self, input: &Self::Input) -> Result<usize, ComputeError>;

    fn execute(
        &self,
        context: &ComputeContext,
        input: &Self::Input,
        scratch: &mut [Self::Scratch],
    ) -> Result<Self::Output, ComputeError>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct OperatorPlan {
    pub execution: ExecutionPlan,
    pub scratch_elements: usize,
    pub scratch_bytes: usize,
}

type PreparedCall<'a, I, O> = dyn FnMut(&I) -> Result<O, ComputeError> + Send + 'a;

/// A fixed-capacity scratch allocation for one caller at a time. The kernel
/// borrows the context, but neither the prototype nor past inputs are retained.
#[must_use]
pub struct PreparedOperator<'a, I: ?Sized, O> {
    plan: OperatorPlan,
    invoke: Box<PreparedCall<'a, I, O>>,
    _reservation: MemoryReservation,
}

impl<I: ?Sized, O> PreparedOperator<'_, I, O> {
    pub fn plan(&self) -> OperatorPlan {
        self.plan
    }

    pub fn execute(&mut self, input: &I) -> Result<O, ComputeError> {
        (self.invoke)(input)
    }
}

fn scratch_bytes<T>(elements: usize) -> Result<usize, ComputeError> {
    elements
        .checked_mul(size_of::<T>())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or(ComputeError::ShapeOverflow)
}

impl ComputeContext {
    pub fn plan_operator<K: Operator>(
        &self,
        kernel: &K,
        input: &K::Input,
    ) -> Result<OperatorPlan, ComputeError> {
        let scratch_elements = kernel.scratch_len(input)?;
        let scratch_bytes = scratch_bytes::<K::Scratch>(scratch_elements)?;
        let available = self.memory_limit_bytes() - self.reserved_bytes();
        if scratch_bytes > available {
            return Err(ComputeError::BudgetExceeded {
                requested: scratch_bytes,
                available,
            });
        }
        Ok(OperatorPlan {
            execution: self.plan(),
            scratch_elements,
            scratch_bytes,
        })
    }

    fn allocate_scratch<T>(
        &self,
        plan: OperatorPlan,
    ) -> Result<(Vec<T>, MemoryReservation), ComputeError> {
        let reservation = self.reserve_bytes(plan.scratch_bytes)?;
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(plan.scratch_elements)
            .map_err(|e| ComputeError::Execution(e.to_string()))?;
        Ok((scratch, reservation))
    }

    /// Reserve the prototype's scratch size once. Every call gets the exact
    /// requested number of freshly initialized elements, even after an error.
    pub fn prepare_operator<'a, K: Operator>(
        &'a self,
        kernel: &'a K,
        prototype: &K::Input,
    ) -> Result<PreparedOperator<'a, K::Input, K::Output>, ComputeError> {
        let plan = self.plan_operator(kernel, prototype)?;
        let (mut scratch, reservation) = self.allocate_scratch::<K::Scratch>(plan)?;
        let invoke = move |input: &K::Input| {
            let len = kernel.scratch_len(input)?;
            if len > plan.scratch_elements {
                return Err(ComputeError::InvalidInput(
                    "operator scratch exceeds prepared capacity",
                ));
            }
            scratch.clear();
            scratch.resize_with(len, K::Scratch::default);
            let output = kernel.execute(self, input, &mut scratch);
            scratch.clear();
            output
        };
        Ok(PreparedOperator {
            plan,
            invoke: Box::new(invoke),
            _reservation: reservation,
        })
    }

    pub fn execute<K: Operator>(
        &self,
        kernel: &K,
        input: &K::Input,
    ) -> Result<K::Output, ComputeError> {
        let plan = self.plan_operator(kernel, input)?;
        let (mut scratch, _reservation) = self.allocate_scratch::<K::Scratch>(plan)?;
        scratch.resize_with(plan.scratch_elements, K::Scratch::default);
        kernel.execute(self, input, &mut scratch)
    }
}

trait Registered<I: ?Sized, O>: Send + Sync {
    fn plan(&self, context: &ComputeContext, input: &I) -> Result<OperatorPlan, ComputeError>;
    fn prepare<'a>(
        &'a self,
        context: &'a ComputeContext,
        prototype: &I,
    ) -> Result<PreparedOperator<'a, I, O>, ComputeError>;
    fn run(&self, context: &ComputeContext, input: &I) -> Result<O, ComputeError>;
}

impl<I: ?Sized, O, K: Operator<Input = I, Output = O>> Registered<I, O> for K {
    fn plan(&self, context: &ComputeContext, input: &I) -> Result<OperatorPlan, ComputeError> {
        context.plan_operator(self, input)
    }

    fn prepare<'a>(
        &'a self,
        context: &'a ComputeContext,
        prototype: &I,
    ) -> Result<PreparedOperator<'a, I, O>, ComputeError> {
        context.prepare_operator(self, prototype)
    }

    fn run(&self, context: &ComputeContext, input: &I) -> Result<O, ComputeError> {
        context.execute(self, input)
    }
}

pub struct OperatorRegistry<I: ?Sized, O> {
    kernels: BTreeMap<String, Box<dyn Registered<I, O>>>,
}

impl<I: ?Sized, O> Default for OperatorRegistry<I, O> {
    fn default() -> Self {
        Self {
            kernels: BTreeMap::new(),
        }
    }
}

impl<I: ?Sized, O> OperatorRegistry<I, O> {
    pub fn register<K: Operator<Input = I, Output = O> + 'static>(
        &mut self,
        name: &str,
        kernel: K,
    ) -> Result<(), ComputeError> {
        if name.is_empty() || name.trim() != name {
            return Err(ComputeError::InvalidInput("invalid operator name"));
        }
        match self.kernels.entry(name.to_owned()) {
            Entry::Occupied(_) => Err(ComputeError::InvalidInput("operator already registered")),
            Entry::Vacant(slot) => {
                slot.insert(Box::new(kernel));
                Ok(())
            }
        }
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.kernels.keys().map(String::as_str)
    }

    fn get(&self, name: &str) -> Result<&dyn Registered<I, O>, ComputeError> {
        self.kernels
            .get(name)
            .map(Box::as_ref)
            .ok_or(ComputeError::Unsupported("unregistered operator"))
    }

    pub fn plan(
        &self,
        name: &str,
        context: &ComputeContext,
        input: &I,
    ) -> Result<OperatorPlan, ComputeError> {
        self.get(name)?.plan(context, input)
    }

    pub fn prepare<'a>(
        &'a self,
        name: &str,
        context: &'a ComputeContext,
        prototype: &I,
    ) -> Result<PreparedOperator<'a, I, O>, ComputeError> {
        self.get(name)?.prepare(context, prototype)
    }

    pub fn execute(
        &self,
        name: &str,
        context: &ComputeContext,
        input: &I,
    ) -> Result<O, ComputeError> {
        self.get(name)?.run(context, input)
    }
}
