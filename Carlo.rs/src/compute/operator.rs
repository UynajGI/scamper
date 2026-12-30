use std::collections::btree_map::{BTreeMap, Entry};
use std::mem::size_of;

use super::{ComputeContext, ComputeError, ExecutionPlan};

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

impl ComputeContext {
    pub fn plan_operator<K: Operator>(
        &self,
        kernel: &K,
        input: &K::Input,
    ) -> Result<OperatorPlan, ComputeError> {
        let scratch_elements = kernel.scratch_len(input)?;
        let scratch_bytes = scratch_elements
            .checked_mul(size_of::<K::Scratch>())
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(ComputeError::ShapeOverflow)?;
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

    pub fn execute<K: Operator>(
        &self,
        kernel: &K,
        input: &K::Input,
    ) -> Result<K::Output, ComputeError> {
        let plan = self.plan_operator(kernel, input)?;
        let _reservation = self.reserve_bytes(plan.scratch_bytes)?;
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(plan.scratch_elements)
            .map_err(|e| ComputeError::Execution(e.to_string()))?;
        scratch.resize_with(plan.scratch_elements, K::Scratch::default);
        kernel.execute(self, input, &mut scratch)
    }
}

trait Registered<I: ?Sized, O>: Send + Sync {
    fn plan(&self, context: &ComputeContext, input: &I) -> Result<OperatorPlan, ComputeError>;
    fn run(&self, context: &ComputeContext, input: &I) -> Result<O, ComputeError>;
}

impl<I: ?Sized, O, K: Operator<Input = I, Output = O>> Registered<I, O> for K {
    fn plan(&self, context: &ComputeContext, input: &I) -> Result<OperatorPlan, ComputeError> {
        context.plan_operator(self, input)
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

    pub fn execute(
        &self,
        name: &str,
        context: &ComputeContext,
        input: &I,
    ) -> Result<O, ComputeError> {
        self.get(name)?.run(context, input)
    }
}
