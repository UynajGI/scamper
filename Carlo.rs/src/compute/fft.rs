//! Double-precision CPU Fourier transforms. Shapes are row-major (last axis
//! contiguous). Each consecutive tensor is an independent batch item, as is
//! every combination of indices on axes not selected for transformation.

use std::f64::consts::TAU;
use std::mem::size_of;
use std::ops::{Add, Mul, Sub};

use rayon::prelude::*;

use super::{Complex64, ComputeContext, ComputeError, MemoryReservation};

/// Sign of the exponent, independent of the scaling convention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FftDirection {
    /// Negative exponent.
    Forward,
    /// Positive exponent.
    Inverse,
}

/// `N` is the product of the transformed lengths only, excluding batches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FftNormalization {
    /// No scaling in either direction.
    None,
    /// Divide the forward transform by `N`.
    Forward,
    /// Divide the inverse transform by `N`.
    Inverse,
    /// Divide both transforms by `sqrt(N)`.
    Ortho,
}

impl FftNormalization {
    fn scale(self, direction: FftDirection, length: usize) -> f64 {
        match (self, direction) {
            (Self::Forward, FftDirection::Forward) | (Self::Inverse, FftDirection::Inverse) => {
                1.0 / length as f64
            }
            (Self::Ortho, _) => 1.0 / (length as f64).sqrt(),
            _ => 1.0,
        }
    }
}

/// Adapter for callers with a native complex pair of doubles. Only twiddle
/// factors cross this boundary; data and scratch stay in the caller's type.
pub trait FftValue: Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> {
    fn from_complex(value: Complex64) -> Self;
    fn scaled(self, factor: f64) -> Self;
}

impl FftValue for Complex64 {
    #[inline]
    fn from_complex(value: Complex64) -> Self {
        value
    }

    #[inline]
    fn scaled(self, factor: f64) -> Self {
        self * factor
    }
}

#[derive(Debug)]
struct Axis {
    length: usize,
    stride: usize,
    // One forward step per radix-2 stage, or all reduced roots for direct DFT.
    roots: Vec<Complex64>,
}

impl Axis {
    fn root_count(length: usize) -> usize {
        if length.is_power_of_two() {
            length.trailing_zeros() as usize
        } else {
            length
        }
    }

    fn new(length: usize, stride: usize) -> Self {
        let roots = (0..Self::root_count(length))
            .map(|index| {
                let angle = if length.is_power_of_two() {
                    -TAU / (1usize << (index + 1)) as f64
                } else {
                    -TAU * index as f64 / length as f64
                };
                Complex64::new(angle.cos(), angle.sin())
            })
            .collect();
        Self {
            length,
            stride,
            roots,
        }
    }

    fn transform_line<T: FftValue>(
        &self,
        data: &mut [T],
        temp: &mut [T],
        direction: FftDirection,
        scale: f64,
    ) {
        let root = |index: usize| {
            let z = self.roots[index];
            T::from_complex(match direction {
                FftDirection::Forward => z,
                FftDirection::Inverse => z.conj(),
            })
        };
        if self.length.is_power_of_two() {
            let bits = self.length.trailing_zeros();
            for i in 1..self.length {
                let j = i.reverse_bits() >> (usize::BITS - bits);
                if j > i {
                    data.swap(i, j);
                }
            }
            for stage in 0..bits {
                let width = 2usize << stage;
                let step = root(stage as usize);
                for block in data.chunks_exact_mut(width) {
                    let (left, right) = block.split_at_mut(width / 2);
                    let mut phase = T::from_complex(Complex64::new(1., 0.));
                    for (a, b) in left.iter_mut().zip(right) {
                        let odd = *b * phase;
                        *b = *a - odd;
                        *a = *a + odd;
                        phase = phase * step;
                    }
                }
            }
            if scale != 1.0 {
                for z in data {
                    *z = z.scaled(scale);
                }
            }
        } else {
            // Direct DFT for arbitrary lengths. Increment the reduced phase
            // instead of multiplying two potentially large indices.
            let output = &mut temp[..self.length];
            for (k, slot) in output.iter_mut().enumerate() {
                let mut sum = T::from_complex(Complex64::default());
                let mut phase = 0;
                for &z in data.iter() {
                    sum = sum + z * root(phase);
                    phase += k;
                    if phase >= self.length {
                        phase -= self.length;
                    }
                }
                *slot = sum.scaled(scale);
            }
            data.copy_from_slice(output);
        }
    }

    fn transform_blocks<T: FftValue>(
        &self,
        data: &mut [T],
        line: &mut [T],
        temp: &mut [T],
        direction: FftDirection,
        normalization: FftNormalization,
    ) {
        let scale = normalization.scale(direction, self.length);
        for block in data.chunks_exact_mut(self.length * self.stride) {
            if self.stride == 1 {
                self.transform_line(block, temp, direction, scale);
                continue;
            }
            let line = &mut line[..self.length];
            for inner in 0..self.stride {
                for (offset, slot) in line.iter_mut().enumerate() {
                    *slot = block[inner + offset * self.stride];
                }
                self.transform_line(line, temp, direction, scale);
                for (offset, &value) in line.iter().enumerate() {
                    block[inner + offset * self.stride] = value;
                }
            }
        }
    }
}

/// Reusable, immutable plan. Twiddles are budgeted for its lifetime; concurrent
/// calls reserve independent scratch from the same context. Power-of-two axes
/// use radix-2, other axes use a direct quadratic DFT without implicit padding.
#[derive(Debug)]
pub struct FftPlan {
    context: ComputeContext,
    volume: usize,
    axes: Vec<Axis>,
    line_len: usize,
    temp_len: usize,
    _storage: MemoryReservation,
}

impl FftPlan {
    /// Axes must be distinct and are executed in the supplied order.
    pub fn new(
        context: &ComputeContext,
        shape: &[usize],
        axes: &[usize],
    ) -> Result<Self, ComputeError> {
        if shape.is_empty() || shape.contains(&0) || axes.is_empty() {
            return Err(ComputeError::InvalidInput("empty FFT shape or axes"));
        }
        let volume = shape.iter().try_fold(1usize, |n, &length| {
            n.checked_mul(length).ok_or(ComputeError::ShapeOverflow)
        })?;
        if volume > isize::MAX as usize / size_of::<Complex64>() {
            return Err(ComputeError::ShapeOverflow);
        }
        let mut bytes = 0usize;
        for (i, &axis) in axes.iter().enumerate() {
            if axis >= shape.len() || axes[..i].contains(&axis) {
                return Err(ComputeError::InvalidInput("invalid or repeated FFT axis"));
            }
            let roots = Axis::root_count(shape[axis]) * size_of::<Complex64>();
            bytes = bytes
                .checked_add(size_of::<Axis>() + roots)
                .ok_or(ComputeError::ShapeOverflow)?;
        }
        let storage = context.reserve_bytes(bytes)?;
        let mut line_len = 0;
        let mut temp_len = 0;
        let mut planned = Vec::with_capacity(axes.len());
        for &axis in axes {
            let length = shape[axis];
            let stride = shape[axis + 1..].iter().product();
            if stride != 1 {
                line_len = line_len.max(length);
            }
            if !length.is_power_of_two() {
                temp_len = temp_len.max(length);
            }
            planned.push(Axis::new(length, stride));
        }
        Ok(Self {
            context: context.clone(),
            volume,
            axes: planned,
            line_len,
            temp_len,
            _storage: storage,
        })
    }

    /// Required lengths of the gather line and direct-DFT scratch respectively.
    pub fn scratch_lengths(&self) -> (usize, usize) {
        (self.line_len, self.temp_len)
    }

    /// Allocation-free serial kernel for native complex buffers. Processes all
    /// complete blocks of each axis, leaving that axis's short tail untouched.
    /// IEEE non-finite values propagate to the caller. For checked full tensors
    /// use [`Self::transform`].
    ///
    /// # Panics
    /// If the supplied workspaces are shorter than [`Self::scratch_lengths`].
    pub fn transform_blocks<T: FftValue>(
        &self,
        data: &mut [T],
        direction: FftDirection,
        normalization: FftNormalization,
        line: &mut [T],
        temp: &mut [T],
    ) {
        for axis in &self.axes {
            axis.transform_blocks(data, line, temp, direction, normalization);
        }
    }

    // Reduce parallelism before rejecting a batch for lack of scratch. The
    // actual reservation remains authoritative if another caller is active.
    fn workers(&self, count: usize, slots_per_worker: usize) -> usize {
        let available = self.context.memory_limit_bytes() - self.context.reserved_bytes();
        let capacity = (available / size_of::<Complex64>())
            .checked_div(slots_per_worker)
            .unwrap_or(usize::MAX);
        self.context.threads().min(count).min(capacity.max(1))
    }

    fn check_len(&self, len: usize) -> Result<(), ComputeError> {
        if len == 0 || !len.is_multiple_of(self.volume) {
            return Err(ComputeError::InvalidInput("expected complete FFT batches"));
        }
        Ok(())
    }

    /// Transform one or more complete tensors in place. Independent blocks
    /// can run on the context's workers. A non-finite result is reported after
    /// execution (the input buffer is not restored).
    pub fn transform(
        &self,
        data: &mut [Complex64],
        direction: FftDirection,
        normalization: FftNormalization,
    ) -> Result<(), ComputeError> {
        self.check_len(data.len())?;
        check_finite(data)?;
        let width = self.line_len + self.temp_len;
        // In row-major layout the largest selected block is a multiple of
        // every smaller block. Leading unselected axes are batches as well.
        let block = self
            .axes
            .iter()
            .map(|axis| axis.length * axis.stride)
            .max()
            .unwrap_or(self.volume);
        let workers = self.workers(data.len() / block, width);
        let scratch_len = width
            .checked_mul(workers)
            .ok_or(ComputeError::ShapeOverflow)?;
        let _scratch = self.context.reserve::<Complex64>(scratch_len)?;
        let mut scratch = vec![Complex64::default(); scratch_len];
        if workers == 1 {
            let (line, temp) = scratch.split_at_mut(self.line_len);
            self.transform_blocks(data, direction, normalization, line, temp);
        } else {
            let chunk = (data.len() / block).div_ceil(workers) * block;
            self.context.install(|| {
                if width == 0 {
                    data.par_chunks_mut(chunk).for_each(|batch| {
                        self.transform_blocks(batch, direction, normalization, &mut [], &mut []);
                    });
                } else {
                    data.par_chunks_mut(chunk)
                        .zip(scratch.par_chunks_mut(width))
                        .for_each(|(batch, workspace)| {
                            let (line, temp) = workspace.split_at_mut(self.line_len);
                            self.transform_blocks(batch, direction, normalization, line, temp);
                        });
                }
            });
        }
        check_finite(data)
    }

    /// Real input to the full complex spectrum (no half-spectrum packing).
    pub fn forward_real(
        &self,
        input: &[f64],
        normalization: FftNormalization,
    ) -> Result<Vec<Complex64>, ComputeError> {
        self.check_len(input.len())?;
        let _output = self.context.reserve::<Complex64>(input.len())?;
        let mut data: Vec<_> = input.iter().map(|&x| Complex64::new(x, 0.)).collect();
        self.transform(&mut data, FftDirection::Forward, normalization)?;
        Ok(data)
    }

    /// Real part of the inverse of a full spectrum. Supply a Hermitian spectrum
    /// along the selected axes for a lossless real round trip.
    pub fn inverse_real(
        &self,
        spectrum: &[Complex64],
        normalization: FftNormalization,
    ) -> Result<Vec<f64>, ComputeError> {
        self.check_len(spectrum.len())?;
        let _work = self.context.reserve::<Complex64>(spectrum.len())?;
        let mut data = spectrum.to_vec();
        self.transform(&mut data, FftDirection::Inverse, normalization)?;
        let _output = self.context.reserve::<f64>(data.len())?;
        Ok(data.iter().map(|z| z.re).collect())
    }

    /// Circular convolution along the selected axes, independently per batch.
    /// The inverse divides by the transformed volume, yielding the sum, not mean.
    pub fn convolve(
        &self,
        left: &[Complex64],
        right: &[Complex64],
    ) -> Result<Vec<Complex64>, ComputeError> {
        self.check_len(left.len())?;
        if left.len() != right.len() {
            return Err(ComputeError::InvalidInput("convolution length mismatch"));
        }
        let _left = self.context.reserve::<Complex64>(left.len())?;
        let _right = self.context.reserve::<Complex64>(right.len())?;
        let mut a = left.to_vec();
        let mut b = right.to_vec();
        self.convolve_in_place(&mut a, &mut b)?;
        Ok(a)
    }

    fn convolve_in_place(
        &self,
        a: &mut [Complex64],
        b: &mut [Complex64],
    ) -> Result<(), ComputeError> {
        self.transform(a, FftDirection::Forward, FftNormalization::None)?;
        self.transform(b, FftDirection::Forward, FftNormalization::None)?;
        for (x, y) in a.iter_mut().zip(b) {
            *x *= *y;
        }
        self.transform(a, FftDirection::Inverse, FftNormalization::Inverse)
    }
}

fn check_finite(data: &[Complex64]) -> Result<(), ComputeError> {
    if data.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(ComputeError::NonFinite("FFT"));
    }
    Ok(())
}

/// Linear 1D convolution, explicitly padded to `fft_len >= a.len()+b.len()-1`.
/// Only the non-padded output is returned.
pub fn linear_convolution(
    context: &ComputeContext,
    a: &[Complex64],
    b: &[Complex64],
    fft_len: usize,
) -> Result<Vec<Complex64>, ComputeError> {
    if a.is_empty() || b.is_empty() {
        return Err(ComputeError::InvalidInput("empty convolution input"));
    }
    let len = a
        .len()
        .checked_add(b.len() - 1)
        .ok_or(ComputeError::ShapeOverflow)?;
    if fft_len < len {
        return Err(ComputeError::InvalidInput(
            "insufficient convolution padding",
        ));
    }
    let plan = FftPlan::new(context, &[fft_len], &[0])?;
    let _left = context.reserve::<Complex64>(fft_len)?;
    let _right = context.reserve::<Complex64>(fft_len)?;
    let mut left = vec![Complex64::default(); fft_len];
    let mut right = vec![Complex64::default(); fft_len];
    left[..a.len()].copy_from_slice(a);
    right[..b.len()].copy_from_slice(b);
    plan.convolve_in_place(&mut left, &mut right)?;
    left.truncate(len);
    Ok(left)
}

/// Sum independent, unnormalized autocorrelations in series order. `sample`
/// reads `(series, position)` without requiring a transposed copy. Padding to
/// `fft_len >= 2*length-1` gives linear lags; `fft_len == length` gives periodic
/// lags. Returns `0..length` in either case. No product crosses series boundaries.
pub fn summed_autocorrelation(
    context: &ComputeContext,
    series: usize,
    length: usize,
    fft_len: usize,
    sample: impl Fn(usize, usize) -> f64,
) -> Result<Vec<f64>, ComputeError> {
    if series == 0 || length == 0 || fft_len < length {
        return Err(ComputeError::InvalidInput("invalid autocorrelation shape"));
    }
    let plan = FftPlan::new(context, &[fft_len], &[0])?;
    let _power = context.reserve::<Complex64>(fft_len)?;
    let mut power = vec![Complex64::default(); fft_len];
    // Bound the number of simultaneously padded rows, not the number of
    // chains/components. Serial calls retain O(fft_len) auxiliary storage.
    let batch = plan.workers(series, fft_len + plan.temp_len);
    let slots = fft_len
        .checked_mul(batch)
        .ok_or(ComputeError::ShapeOverflow)?;
    let work_storage = context.reserve::<Complex64>(slots)?;
    let mut work = vec![Complex64::default(); slots];
    for start in (0..series).step_by(batch) {
        let rows = batch.min(series - start);
        let active = &mut work[..rows * fft_len];
        active.fill(Complex64::default());
        for (index, row) in active.chunks_exact_mut(fft_len).enumerate() {
            for (position, z) in row[..length].iter_mut().enumerate() {
                z.re = sample(start + index, position);
            }
        }
        plan.transform(active, FftDirection::Forward, FftNormalization::None)?;
        for row in active.chunks_exact(fft_len) {
            for (p, z) in power.iter_mut().zip(row) {
                p.re += z.norm_sqr();
            }
        }
    }
    drop(work);
    drop(work_storage);
    plan.transform(&mut power, FftDirection::Inverse, FftNormalization::Inverse)?;
    let _output = context.reserve::<f64>(length)?;
    Ok(power[..length].iter().map(|z| z.re).collect())
}
