//! Row-major CPU storage. Shapes, offsets and strides count elements, not bytes.

use super::{ComputeContext, ComputeError, MemoryReservation};

/// Rank zero denotes a scalar. Any zero extent denotes an empty array.
pub(super) fn element_count(shape: &[usize]) -> Result<usize, ComputeError> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1usize, |n, &dim| {
        n.checked_mul(dim).ok_or(ComputeError::ShapeOverflow)
    })
}

fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![0; shape.len()];
    if !shape.contains(&0) {
        // The shape product has already been checked.
        let mut step = 1;
        for (stride, &dim) in strides.iter_mut().zip(shape).rev() {
            *stride = step;
            step *= dim;
        }
    }
    strides
}

/// An owned CPU allocation charged to its context until dropped or exported.
/// The charge covers the vector's capacity, not nested allocations inside `T`.
#[derive(Debug)]
pub struct Buffer<T> {
    data: Vec<T>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    _reservation: MemoryReservation,
}

impl ComputeContext {
    /// Adopt an existing vector without copying elements.
    pub fn buffer<T>(&self, data: Vec<T>, shape: &[usize]) -> Result<Buffer<T>, ComputeError> {
        Buffer::from_vec(self, data, shape)
    }

    /// Reserve storage before allocating and filling the array.
    pub fn filled_buffer<T: Clone>(
        &self,
        shape: &[usize],
        value: T,
    ) -> Result<Buffer<T>, ComputeError> {
        let len = element_count(shape)?;
        let reservation = self.reserve::<T>(len)?;
        let mut data = Vec::new();
        data.try_reserve_exact(len)
            .map_err(|e| ComputeError::Execution(e.to_string()))?;
        data.resize(len, value);
        Ok(Buffer::new(data, shape, reservation))
    }
}

impl<T> Buffer<T> {
    /// Require an exact shape match, including a single value for `[]`.
    pub fn from_vec(
        ctx: &ComputeContext,
        data: Vec<T>,
        shape: &[usize],
    ) -> Result<Self, ComputeError> {
        if element_count(shape)? != data.len() {
            return Err(ComputeError::InvalidInput(
                "buffer shape does not match length",
            ));
        }
        let reservation = ctx.reserve::<T>(data.capacity())?;
        Ok(Self::new(data, shape, reservation))
    }

    fn new(data: Vec<T>, shape: &[usize], reservation: MemoryReservation) -> Self {
        Self {
            data,
            shape: shape.to_vec(),
            strides: row_major_strides(shape),
            _reservation: reservation,
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }

    /// Transfer ownership to the caller and release the context's charge.
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    pub fn view(&self) -> BufferView<'_, T> {
        BufferView {
            data: &self.data,
            shape: &self.shape,
            strides: &self.strides,
            offset: 0,
            len: self.len(),
        }
    }

    /// Strides may overlap or be zero: this view cannot write.
    pub fn strided_view<'a>(
        &'a self,
        shape: &'a [usize],
        strides: &'a [usize],
        offset: usize,
    ) -> Result<BufferView<'a, T>, ComputeError> {
        BufferView::new(&self.data, shape, strides, offset)
    }

    pub fn view_mut(&mut self) -> BufferViewMut<'_, T> {
        BufferViewMut {
            data: &mut self.data,
            shape: &self.shape,
        }
    }

    /// Exclusive access is restricted to a contiguous row-major subrange.
    pub fn contiguous_view_mut<'a>(
        &'a mut self,
        shape: &'a [usize],
        offset: usize,
    ) -> Result<BufferViewMut<'a, T>, ComputeError> {
        let end = offset
            .checked_add(element_count(shape)?)
            .ok_or(ComputeError::ShapeOverflow)?;
        let data = self
            .data
            .get_mut(offset..end)
            .ok_or(ComputeError::InvalidInput("mutable view out of bounds"))?;
        Ok(BufferViewMut { data, shape })
    }
}

/// Borrowed read-only data and layout, including batched or transposed arrays.
#[derive(Debug, Clone, Copy)]
pub struct BufferView<'a, T> {
    data: &'a [T],
    shape: &'a [usize],
    strides: &'a [usize],
    offset: usize,
    len: usize,
}

impl<'a, T> BufferView<'a, T> {
    /// Empty layouts allow a one-past-end offset but never address an element.
    pub fn new(
        data: &'a [T],
        shape: &'a [usize],
        strides: &'a [usize],
        offset: usize,
    ) -> Result<Self, ComputeError> {
        if shape.len() != strides.len() {
            return Err(ComputeError::InvalidInput("shape and stride ranks differ"));
        }
        let len = element_count(shape)?;
        let mut end = offset;
        if len != 0 {
            for (&dim, &step) in shape.iter().zip(strides) {
                let span = (dim - 1)
                    .checked_mul(step)
                    .ok_or(ComputeError::ShapeOverflow)?;
                end = end.checked_add(span).ok_or(ComputeError::ShapeOverflow)?;
            }
            end = end.checked_add(1).ok_or(ComputeError::ShapeOverflow)?;
        }
        if end > data.len() {
            return Err(ComputeError::InvalidInput("view out of bounds"));
        }
        Ok(Self {
            data,
            shape,
            strides,
            offset,
            len,
        })
    }

    pub fn shape(&self) -> &[usize] {
        self.shape
    }

    pub fn strides(&self) -> &[usize] {
        self.strides
    }

    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Every valid coordinate is bounded by the maximum address checked at construction.
    pub fn get(&self, index: &[usize]) -> Option<&'a T> {
        if index.len() != self.shape.len() || self.is_empty() {
            return None;
        }
        let mut pos = self.offset;
        for ((&i, &dim), &step) in index.iter().zip(self.shape).zip(self.strides) {
            if i >= dim {
                return None;
            }
            pos += i * step;
        }
        self.data.get(pos)
    }

    /// Traverse in logical row-major order regardless of physical layout.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &'a T> + '_ {
        (0..self.len).map(|i| self.broadcast_at(self.shape, i))
    }

    // Caller checks trailing-axis compatibility and the linear output index.
    pub(super) fn broadcast_at(&self, output: &[usize], mut i: usize) -> &'a T {
        let mut pos = self.offset;
        for ((&dim, &step), &extent) in self
            .shape
            .iter()
            .zip(self.strides)
            .rev()
            .zip(output.iter().rev())
        {
            if dim != 1 {
                pos += (i % extent) * step;
            }
            i /= extent;
        }
        &self.data[pos]
    }
}

/// A contiguous, exclusively borrowed region. No writable broadcast aliases.
#[derive(Debug)]
pub struct BufferViewMut<'a, T> {
    data: &'a mut [T],
    shape: &'a [usize],
}

impl<T> BufferViewMut<'_, T> {
    pub fn shape(&self) -> &[usize] {
        self.shape
    }

    pub fn as_slice(&self) -> &[T] {
        self.data
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.data
    }

    pub fn get_mut(&mut self, index: &[usize]) -> Option<&mut T> {
        if index.len() != self.shape.len() || self.data.is_empty() {
            return None;
        }
        let mut pos = 0;
        for (&i, &dim) in index.iter().zip(self.shape) {
            if i >= dim {
                return None;
            }
            pos = pos * dim + i;
        }
        self.data.get_mut(pos)
    }
}
