//! Determinant-free FFT worldline prototype for the fermionic Hubbard model.
//!
//! # What this module is
//!
//! The existing [`fermion::dqmc`](crate::fermion::dqmc) solver integrates the
//! fermions out analytically and pays an `O(N^3)` determinant per update. This
//! module prototypes the complementary route of Kong et al. (2025): sample the
//! *joint* distribution of single-particle worldlines and Hirsch auxiliary
//! fields, never forming a determinant. The ingredient that makes that route
//! competitive is the convolution structure of the single-particle transfer
//! kernel in momentum space, which lets the forward pass of a block update run
//! on FFTs.
//!
//! Reference: *FFT-accelerated auxiliary variable MCMC for fermionic lattice
//! models: a determinant-free approach with `O(N log N)` complexity*
//! (`docs/ref/md/monte-carlo/Kong 等 - 2025 - ... .md`). Equation numbers below
//! are that file's.
//!
//! * Eq. (4) / Eq. (17): discrete Hirsch transformation
//!   `exp(-dt U (n_up-1/2)(n_down-1/2)) = 1/2 sum_{s=+-1} exp(lambda s (n_up-n_down))`
//!   with `cosh(lambda) = exp(dt U/2)`. This is the decomposition already used
//!   by [`HubbardModel`]; the appendix version, Eq. (29), has the sign of the
//!   exponent flipped and is not used.
//! * Eq. (5) / Eq. (37): symmetric (Strang) Trotter splitting
//!   `exp(-dt(K+V)) = exp(-dt K/2) exp(-dt V) exp(-dt K/2) + O(dt^3)`.
//! * Eq. (8)-(12): the single-slice transfer kernel. With `|r>` the position
//!   basis, `|k>` plane waves, `D(k) = exp(-dt eps_k/2)` and `W_{l,sigma}(r)`
//!   the potential weight at slice `l`,
//!
//!   ```text
//!   T_{l,sigma}(k', k) = D(k) D(k') What_{l,sigma}(k' - k) / V
//!   What_{l,sigma}(q)  = sum_r W_{l,sigma}(r) e^{+i q r}
//!   eps_k              = -2 t sum_axis cos(k_axis) - mu
//!   ```
//!
//!   The Fourier factor depends only on the momentum difference. The code uses
//!   the plane-wave convention documented by [`FourierKernel::element`].
//! * Eq. (15): forward messages
//!   `alpha_{l+1}(k) = D(k) sum_{k'} What_l(k-k') D(k') alpha_l(k') / V`.
//! * Eq. (16): formal backward factor before taking a non-negative measure
//!   `P(k_l | k_{l+1}) prop alpha_l(k_l) D(k_{l+1}) What_l(k_{l+1}-k_l) D(k_l) / V`.
//! * Eq. (18): exact Gibbs conditional for the auxiliary field,
//!   `P(s_{r l} = +1) = (1 + tanh(lambda m_{r l}))/2` with the local imbalance
//!   `m_{r l} = n_up - n_down`. It is exact because the Hirsch prior over
//!   `s = +-1` is flat and, in the *position-resolved* path integral, the
//!   fermion likelihood factorizes over spacetime points.
//! * Eq. (21) and Sec. A.2: modulus/phase reweighting when the configuration
//!   weight is not positive.
//! * Sec. 3.6 (lines 259-263): the `O(V log N)` per-sweep cost claim; line 219
//!   states that the weights are real and sign-free at half filling on
//!   bipartite lattices.
//!
//! # What is implemented and validated here
//!
//! 1. [`MomentumGrid`]: 1D chain and 2D square momentum grids (separable DFT
//!    per axis, radix-2 with a direct `O(L^2)` fallback), the dispersion
//!    `eps_k`, index differences, and the phase factors used by local field
//!    updates.
//! 2. [`FourierKernel`]: `What_{l,sigma}`, `D(k)`, kernel elements and
//!    matrices, the FFT convolution `gamma(k) = sum_{k'} What(k-k') a(k')`
//!    (two transforms instead of `N^2` complex products), the exact complex
//!    forward messages of Eq. (15), and the FFT-only block propagator
//!    `T_{l1-1} ... T_{l0}`. [`FourierKernel::from_hubbard`] rebuilds a kernel
//!    from a validated [`HubbardModel`] and *checks* that the grid reproduces
//!    the model's `e^{-dt K/2}`, so a convention mismatch is a hard error
//!    instead of silent nonsense.
//! 3. FFBS: [`FourierKernel::sample_segment`] resamples a worldline segment
//!    with fixed endpoints from `prod_l |T_l(k_{l+1}, k_l)|`. The forward
//!    pass convolves with `|What_l|` by FFT, with kinetic factors on both legs.
//! 4. Auxiliary fields: [`gibbs_probability_plus`] and [`gibbs_field_sweep`]
//!    implement Eq. (18) for a position-resolved configuration.
//!    [`FieldUpdate::Gibbs`] and [`FieldUpdate::Metropolis`] condition on the
//!    momentum links of the modulus target.
//! 5. Sign/phase accounting: [`canonical_sector_weight`] evaluates the
//!    canonical (fixed particle number) worldline weight by summing
//!    permutation cycles, `e_N = (1/N!) sum_perm prod_cycles (-1)^{c-1} tr(T^c)`.
//!    That is the determinant-free worldline sum *including* the fermionic
//!    parity, and it also returns the sum of absolute cycle terms, so the sign
//!    efficiency `|signed| / absolute` is available: that is exactly what the
//!    reweighting has to pay for. [`WorldlineSampler`] tracks the phase of the
//!    configuration weight along its trajectory.
//!
//! # Validation scope
//!
//! The kernel, its complex path sums, and the permutation-cycle sector
//! weights agree with exact references. The permutation-resolved signed
//! estimator has small-ring canonical ED checks in `tests/fermion_fft_coupled.rs`.
//! Its statistical precision depends on the mean reweighting phase.
//!
//! In the plane-wave basis, Hermitian transfer matrices can have complex
//! entries. The non-negative path update sums products of entrywise moduli.
//! The signed canonical estimator restores the phase and permutation parity
//! only through reweighting. The identity-closure [`WorldlineSampler`] gives
//! a labelled modulus diagnostic, whose momentum occupations can exceed the
//! Pauli bound.
//!
//! The position-resolved Hirsch conditional uses the occupations at the
//! potential factor. For a momentum-only path that site index has been summed
//! over coherently. Retaining it explicitly restores the local conditional,
//! with the plane-wave phases carried by the augmented weight. Taking an
//! entrywise modulus after summing over sites gives a different measure from
//! taking each position-resolved summand's modulus before summing.
//!
//! Only the convolution steps have FFT operation counts. Whole-sweep cost
//! also includes field proposals, cycle updates, and closure moves. The
//! direct DFT fallback for non-radix-2 lengths and direct sums used to resolve
//! near-zero FFT outputs add work beyond the ordinary radix-2 path. The
//! interacting 32x32 figure conditions and their spin observables are outside
//! this validation.
//!
//! A second structural finding is worth recording. The antisymmetrization that a
//! determinant performs in `O(N^3)` is, in this representation, the
//! permutation-cycle sum of [`canonical_sector_weight`], which costs `O(N! N^3)`
//! *and* cancels catastrophically. At half filling the measured cycle-expansion
//! sign efficiency `|sum c| / sum |c|` is `7e-3` (4-site ring, one spin) and
//! `5e-2` (4x4 torus), so the fermionic parity — not the FFT — is the real
//! obstacle to a determinant-free sampler.
//!
//! At `U = 0` the potential weights are all one, `What(q) = V delta_{q,0}`, and
//! the kernel is diagonal: worldline momenta are frozen. The free-fermion
//! benchmark therefore uses the exact cycle-expansion weight rather than the
//! Monte Carlo chain, which is not ergodic in that limit.
//!
//! # Measured evidence
//!
//! Every number below is asserted by a test in this module or in
//! `tests/fermion/dqmc.rs`.
//!
//! | check | anchor | result |
//! |---|---|---|
//! | momentum kernel vs real space | `HubbardModel::slice_matrix`: rings of 4 and 8 sites and a 4x4 torus, `U = 0, 2, 4`, `mu = 0, 0.3, -0.2`, random half-filled fields | `< 1e-11` absolute |
//! | FFT path sum vs dense product | `HubbardModel::propagator` (the committed DQMC `B_{L-1}...B_0`) | `4.4e-11` / `1.1e-11` (4-site ring), `4.5e-10` / `5.4e-10` (4x4 torus), i.e. `1e-11` relative |
//! | free-fermion `n_k` | `1/(1+e^{beta eps_k})`, 4-site ring, `beta = 2`, `mu = 0.3` | `< 1e-10`; `n_k = 0.9901, 0.6461, 0.6461, 0.0320` |
//! | free-fermion density / energy | Fermi sums and `HubbardModel::lattice_green_function` | density `1.156828137642`, energy per site `-1.304801174728`, `< 1e-9` |
//! | FFBS block distribution | brute-force enumeration, non-negative injected kernel, 20 000 draws, three endpoint pairs | `abs(observed - exact) < 0.02` |
//! | Gibbs conditional | `e^{2 lambda m}/(1+e^{2 lambda m})` plus a 4 000-draw Bernoulli test | `1e-12` (closed form), `0.02` (frequency) |
//! | convolution cost | one convolution on 4 / 16 / 64 sites | 4 / 16 / 64 pointwise products against 16 / 256 / 4096 dense ones (4x, 16x, 64x) |
//! | FFBS cost | one segment with fields cached | `2 * slices * dims` transforms, plus checks for near-zero FFT results |
//! | half-filling sign | cycle-expansion efficiency at `U = 4`, `beta = 2` | `7.1e-3` / `1.9e-3` (4-site ring, up/down), `5.2e-2` / `4.7e-2` (4x4 torus) |
//! | Complex-link FFBS | all 16 paths with two interior momenta, 20 000 draws | max joint probability error `< 0.02` |
//!
//! To measure one sweep in release mode, run
//! `cargo test -p qmc-rs --release --all-features --test suite fermion_dqmc::fft_worldline_timing -- --ignored --nocapture`.

use rand::{Rng, RngExt};
use thiserror::Error;

use crate::fermion::hubbard::HubbardModel;

/// Spin label of the up spins (`sigma = +1`).
pub const SPIN_UP: usize = 0;
/// Spin label of the down spins (`sigma = -1`).
pub const SPIN_DOWN: usize = 1;
/// Number of spin species.
pub const SPINS: usize = 2;

const TAU: f64 = std::f64::consts::TAU;
/// Tolerance of the grid-versus-model check in [`FourierKernel::from_hubbard`].
const GRID_CHECK_TOLERANCE: f64 = 1e-10;
/// Magnitudes below this are treated as zero.
const WEIGHT_FLOOR: f64 = 1e-300;

/// Error raised by the momentum-space worldline prototype.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum FftError {
    /// The grid must have at least one axis and no empty axis.
    #[error("momentum grid dimensions must be non-empty and positive, got {dims:?}")]
    InvalidGrid {
        /// Offending dimensions.
        dims: Vec<usize>,
    },
    /// A buffer length did not match the grid or the field configuration.
    #[error("buffer length {actual} does not match the required length {expected}")]
    DimensionMismatch {
        /// Required length.
        expected: usize,
        /// Supplied length.
        actual: usize,
    },
    /// The model and the grid do not describe the same lattice.
    #[error(
        "the {dims:?} momentum grid does not reproduce the model's e^(-dt K/2) \
         (max deviation {deviation:e}); the graph is not the matching periodic torus"
    )]
    GridModelMismatch {
        /// Requested grid dimensions.
        dims: Vec<usize>,
        /// Largest entrywise deviation from the model half-hop matrix.
        deviation: f64,
    },
    /// A model parameter or particle count was rejected.
    #[error("invalid parameter: {reason}")]
    InvalidParameter {
        /// Human-readable reason.
        reason: String,
    },
    /// A worldline state was inconsistent with the grid.
    #[error("invalid worldline state: {reason}")]
    InvalidState {
        /// Human-readable reason.
        reason: String,
    },
}

// ---------------------------------------------------------------------------
// Minimal complex arithmetic
// ---------------------------------------------------------------------------

/// Minimal `f64` complex number.
///
/// A local type keeps the module dependency-free and lets the hot convolution
/// loops work directly on two `f64` fields.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct C64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl C64 {
    /// Construct from parts.
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Real number.
    pub const fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// Complex conjugate.
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// Squared modulus.
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Modulus.
    pub fn abs(self) -> f64 {
        self.norm_sqr().sqrt()
    }

    /// Multiply by a real scalar.
    pub fn scale(self, factor: f64) -> Self {
        Self::new(self.re * factor, self.im * factor)
    }

    /// Unit-modulus phase, or `1` for a vanishing value.
    pub fn unit_phase(self) -> Self {
        let magnitude = self.abs();
        if magnitude < WEIGHT_FLOOR {
            Self::real(1.0)
        } else {
            self.scale(1.0 / magnitude)
        }
    }

    /// `e^{i angle}`.
    pub fn exp_i(angle: f64) -> Self {
        Self::new(angle.cos(), angle.sin())
    }
}

impl std::ops::Add for C64 {
    type Output = C64;

    fn add(self, other: C64) -> C64 {
        C64::new(self.re + other.re, self.im + other.im)
    }
}

impl std::ops::AddAssign for C64 {
    fn add_assign(&mut self, other: C64) {
        self.re += other.re;
        self.im += other.im;
    }
}

impl std::ops::Sub for C64 {
    type Output = C64;

    fn sub(self, other: C64) -> C64 {
        C64::new(self.re - other.re, self.im - other.im)
    }
}

impl std::ops::Mul for C64 {
    type Output = C64;

    fn mul(self, other: C64) -> C64 {
        C64::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }
}

impl std::ops::Div for C64 {
    type Output = C64;

    /// Division, returning `0` for a vanishing denominator.
    fn div(self, other: C64) -> C64 {
        let denominator = other.norm_sqr();
        if denominator < WEIGHT_FLOOR {
            C64::default()
        } else {
            (self * other.conj()).scale(1.0 / denominator)
        }
    }
}

impl std::iter::Sum for C64 {
    fn sum<I: Iterator<Item = C64>>(iter: I) -> C64 {
        iter.fold(C64::default(), |accumulator, value| accumulator + value)
    }
}

// ---------------------------------------------------------------------------
// Momentum grid and FFT
// ---------------------------------------------------------------------------

/// Separable momentum grid on a periodic hypercubic torus.
///
/// Site indices follow the [`CsrGraph`](crate::graph::CsrGraph) convention:
/// axis `0` is the fastest varying axis and
/// `index = sum_axis coordinate[axis] * stride[axis]`. The momentum on axis `a`
/// is `k_a = 2 pi n_a / L_a`, so the plane wave is
/// `lang r | k rangle = e^{+i k r} / sqrt(V)`, which is the convention of
/// Eq. (8)-(9) and the reason `What(q) = sum_r W(r) e^{+i q r}` in Eq. (11).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MomentumGrid {
    dims: Vec<usize>,
    strides: Vec<usize>,
    sites: usize,
}

impl MomentumGrid {
    /// Build a grid with the given axis lengths.
    pub fn new(dims: &[usize]) -> Result<Self, FftError> {
        if dims.is_empty() || dims.contains(&0) {
            return Err(FftError::InvalidGrid {
                dims: dims.to_vec(),
            });
        }
        let mut strides = vec![1usize; dims.len()];
        for axis in 1..dims.len() {
            strides[axis] = strides[axis - 1] * dims[axis - 1];
        }
        let sites = dims.iter().product();
        Ok(Self {
            dims: dims.to_vec(),
            strides,
            sites,
        })
    }

    /// One-dimensional periodic chain.
    pub fn chain(sites: usize) -> Result<Self, FftError> {
        Self::new(&[sites])
    }

    /// Two-dimensional square torus.
    pub fn square(width: usize, height: usize) -> Result<Self, FftError> {
        Self::new(&[width, height])
    }

    /// Number of spatial sites.
    pub const fn site_count(&self) -> usize {
        self.sites
    }

    /// Axis lengths.
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    /// Stride of one axis.
    pub fn stride(&self, axis: usize) -> usize {
        self.strides[axis]
    }

    /// Longest axis, i.e. the scratch length every transform needs.
    pub fn scratch_width(&self) -> usize {
        self.dims.iter().copied().max().unwrap_or(1)
    }

    /// Site index of a set of coordinates (axis `0` fastest).
    pub fn index(&self, coordinates: &[usize]) -> usize {
        coordinates
            .iter()
            .zip(&self.strides)
            .map(|(&coordinate, &stride)| coordinate * stride)
            .sum()
    }

    /// Coordinates of a site.
    pub fn coordinates(&self, site: usize) -> Vec<usize> {
        self.dims
            .iter()
            .zip(&self.strides)
            .map(|(&length, &stride)| (site / stride) % length)
            .collect()
    }

    /// Wave number `2 pi n_a / L_a` on one axis at one momentum index.
    pub fn wave_number(&self, momentum: usize, axis: usize) -> f64 {
        let length = self.dims[axis];
        let quantum = (momentum / self.strides[axis]) % length;
        TAU * quantum as f64 / length as f64
    }

    /// Single-particle dispersion `eps_k = -2 t sum_axis cos(k_axis) - mu`.
    ///
    /// This is the eigenvalue of `K = -t A - mu I` on the periodic torus, i.e.
    /// the exponent in Eq. (8)-(9).
    pub fn dispersion(&self, momentum: usize, hopping: f64, chemical_potential: f64) -> f64 {
        let mut sum = 0.0;
        for axis in 0..self.dims.len() {
            sum += self.wave_number(momentum, axis).cos();
        }
        -2.0 * hopping * sum - chemical_potential
    }

    /// Momentum index of `n_left - n_right`, reduced per axis into `0..L`.
    pub fn difference(&self, left: usize, right: usize) -> usize {
        let mut index = 0;
        for axis in 0..self.dims.len() {
            let length = self.dims[axis];
            let stride = self.strides[axis];
            let a = (left / stride) % length;
            let b = (right / stride) % length;
            index += ((a + length - b) % length) * stride;
        }
        index
    }

    /// Phase factor `e^{+i q r}` for a momentum index `q` and a site index `r`.
    pub fn plane_phase(&self, momentum: usize, site: usize) -> C64 {
        let mut angle = 0.0;
        for axis in 0..self.dims.len() {
            let length = self.dims[axis];
            let stride = self.strides[axis];
            let quantum = (momentum / stride) % length;
            let position = (site / stride) % length;
            angle += TAU * (quantum * position) as f64 / length as f64;
        }
        C64::exp_i(angle)
    }

    /// Forward transform `y_n = sum_r x_r e^{-i k_n r}` (no normalization).
    ///
    /// Allocates scratch; use [`Self::transform_into`] in hot loops.
    pub fn transform(&self, data: &mut [C64]) {
        self.transform_with(data, false);
    }

    /// Inverse transform `x_r = (1/V) sum_n y_n e^{+i k_n r}`.
    ///
    /// Allocates scratch; use [`Self::transform_into`] in hot loops.
    pub fn inverse_transform(&self, data: &mut [C64]) {
        self.transform_with(data, true);
    }

    /// Transform in either direction, allocating the scratch lines.
    pub fn transform_with(&self, data: &mut [C64], inverse: bool) {
        let width = self.scratch_width();
        let mut scratch = vec![C64::default(); width];
        let mut line = vec![C64::default(); width];
        self.transform_into(data, inverse, &mut scratch, &mut line);
    }

    /// Transform in either direction reusing caller-owned scratch buffers.
    ///
    /// Both buffers must hold at least [`Self::scratch_width`] entries.
    pub fn transform_into(
        &self,
        data: &mut [C64],
        inverse: bool,
        scratch: &mut [C64],
        line: &mut [C64],
    ) {
        for axis in 0..self.dims.len() {
            let length = self.dims[axis];
            let stride = self.strides[axis];
            let block = length * stride;
            let mut base = 0;
            while base + block <= data.len() {
                for inner in 0..stride {
                    for (offset, slot) in scratch[..length].iter_mut().enumerate() {
                        *slot = data[base + offset * stride + inner];
                    }
                    dft(&mut scratch[..length], &mut line[..length], inverse);
                    for (offset, value) in scratch[..length].iter().enumerate() {
                        data[base + offset * stride + inner] = *value;
                    }
                }
                base += block;
            }
        }
    }
}

/// In-place 1D DFT (sign `-1` forward, `+1` inverse with `1/n` normalization).
fn dft(data: &mut [C64], scratch: &mut [C64], inverse: bool) {
    let length = data.len();
    if length <= 1 {
        return;
    }
    if length.is_power_of_two() {
        dft_radix2(data, inverse);
    } else {
        dft_direct(data, scratch, inverse);
    }
}

/// Iterative radix-2 Cooley-Tukey transform.
fn dft_radix2(data: &mut [C64], inverse: bool) {
    let length = data.len();
    let mut reversed = 0;
    for index in 1..length {
        let mut bit = length >> 1;
        while reversed & bit != 0 {
            reversed ^= bit;
            bit >>= 1;
        }
        reversed |= bit;
        if index < reversed {
            data.swap(index, reversed);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut span = 2;
    while span <= length {
        let twiddle = C64::exp_i(sign * TAU / span as f64);
        for start in (0..length).step_by(span) {
            let mut factor = C64::real(1.0);
            for offset in 0..span / 2 {
                let even = data[start + offset];
                let odd = data[start + offset + span / 2] * factor;
                data[start + offset] = even + odd;
                data[start + offset + span / 2] = even - odd;
                factor = factor * twiddle;
            }
        }
        span <<= 1;
    }
    if inverse {
        let scale = 1.0 / length as f64;
        for value in data.iter_mut() {
            *value = value.scale(scale);
        }
    }
}

/// Direct `O(n^2)` DFT, used when the axis length is not a power of two.
///
/// The angle is reduced modulo `n` before the trigonometric call so that the
/// phase stays accurate for long axes.
fn dft_direct(data: &mut [C64], scratch: &mut [C64], inverse: bool) {
    let length = data.len();
    let sign = if inverse { 1.0 } else { -1.0 };
    let scale = if inverse { 1.0 / length as f64 } else { 1.0 };
    for (quantum, slot) in scratch[..length].iter_mut().enumerate() {
        let mut sum = C64::default();
        for (position, value) in data.iter().enumerate() {
            let angle = sign * TAU * ((quantum * position) % length) as f64 / length as f64;
            sum += *value * C64::exp_i(angle);
        }
        *slot = sum.scale(scale);
    }
    data.copy_from_slice(&scratch[..length]);
}

// ---------------------------------------------------------------------------
// Transfer kernel
// ---------------------------------------------------------------------------

/// Counters for the FFT convolution path.
///
/// `transforms` counts one-dimensional DFTs actually executed (each axis of a
/// multi-dimensional transform counts separately), `multiplies` counts the
/// pointwise complex multiplications, and `direct_multiplies` counts what a
/// dense `O(N^2)` convolution of the same problem would have cost. The ratio is
/// the measured evidence behind any `O(N log N)` statement, and it is *only*
/// about the convolution: nothing here justifies a claim about the total
/// sampler cost.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConvolutionCounters {
    /// One-dimensional transforms executed.
    pub transforms: u64,
    /// One-dimensional transform length.
    pub transform_length: u64,
    /// Pointwise complex multiplications.
    pub multiplies: u64,
    /// Dense convolution multiplies avoided.
    pub direct_multiplies: u64,
}

impl ConvolutionCounters {
    /// Reset all counters.
    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

/// Single-particle transfer kernel in the plane-wave (momentum) basis.
///
/// Holds `D(k) = exp(-dt eps_k/2)`, the potential weights
/// `W_{l,sigma}(r) = exp(sigma lambda s_{r l})`, their transforms
/// `What_{l,sigma}(q)`, the FFT multipliers for convolution by `|What|`,
/// and reusable FFT scratch.
#[derive(Clone, Debug)]
pub struct FourierKernel {
    grid: MomentumGrid,
    hopping: f64,
    chemical_potential: f64,
    interaction: f64,
    beta: f64,
    slices: usize,
    delta_tau: f64,
    lambda: f64,
    half_kinetic: Vec<f64>,
    weight: Vec<f64>,
    what: Vec<C64>,
    modulus_spectrum: Vec<f64>,
    support: Option<strict::HirschSupport>,
    scratch: Vec<C64>,
    line: Vec<C64>,
    gamma: Vec<C64>,
    counters: ConvolutionCounters,
}

impl FourierKernel {
    /// Build a kernel on a periodic torus.
    ///
    /// `interaction` follows the shifted Hirsch convention of
    /// [`HubbardModel`]: `U sum_r (n_up - 1/2)(n_down - 1/2)`.
    pub fn new(
        grid: MomentumGrid,
        hopping: f64,
        chemical_potential: f64,
        interaction: f64,
        beta: f64,
        slices: usize,
    ) -> Result<Self, FftError> {
        if !hopping.is_finite() {
            return Err(FftError::InvalidParameter {
                reason: "hopping must be finite".into(),
            });
        }
        if !chemical_potential.is_finite() {
            return Err(FftError::InvalidParameter {
                reason: "chemical potential must be finite".into(),
            });
        }
        if !interaction.is_finite() || interaction < 0.0 {
            return Err(FftError::InvalidParameter {
                reason: "interaction must be finite and non-negative".into(),
            });
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(FftError::InvalidParameter {
                reason: "beta must be finite and positive".into(),
            });
        }
        if slices < 2 {
            return Err(FftError::InvalidParameter {
                reason: "at least two Trotter slices are required".into(),
            });
        }
        let delta_tau = beta / slices as f64;
        let lambda = if interaction == 0.0 {
            0.0
        } else {
            (0.5 * delta_tau * interaction).exp().acosh()
        };
        let sites = grid.site_count();
        let half_kinetic = (0..sites)
            .map(|momentum| {
                (-0.5 * delta_tau * grid.dispersion(momentum, hopping, chemical_potential)).exp()
            })
            .collect();
        let width = grid.scratch_width();
        let mut kernel = Self {
            grid,
            hopping,
            chemical_potential,
            interaction,
            beta,
            slices,
            delta_tau,
            lambda,
            half_kinetic,
            weight: vec![1.0; SPINS * slices * sites],
            what: vec![C64::default(); SPINS * slices * sites],
            support: None,
            modulus_spectrum: vec![0.0; SPINS * slices * sites],
            scratch: vec![C64::default(); width],
            line: vec![C64::default(); width],
            gamma: vec![C64::default(); sites],
            counters: ConvolutionCounters::default(),
        };
        // Start from the uniform `s = +1` field configuration so that the
        // kernel is usable before the first `set_fields`.
        kernel.set_fields(&vec![1i8; slices * sites])?;
        Ok(kernel)
    }

    /// Rebuild a kernel from a validated [`HubbardModel`] and a momentum grid.
    ///
    /// The parameters (`t`, `mu`, `U`, `beta`, `slices`) are copied from the
    /// model, and the grid is *checked* against it: `e^{-dt K/2}` rebuilt from
    /// the grid's dispersion must reproduce every column of
    /// [`HubbardModel::half_hop_column`] to `1e-10`. A graph that is not the
    /// matching periodic torus is rejected with
    /// [`FftError::GridModelMismatch`] instead of silently computing a
    /// different model.
    ///
    /// Note that [`HubbardModel`] ignores the `Edge::weight` field, so a
    /// `CsrGraph` axis of length `2` with periodic boundaries collapses to a
    /// single unit bond rather than a doubly counted one. The matching grid for
    /// such a graph is the *cycle* of rank order, not the tensor grid: for
    /// example `CsrGraph::square(2, 2, true)` is a four-site ring and must be
    /// described by [`MomentumGrid::chain(4)`]. `4x4` and larger periodic
    /// lattices match their tensor grid directly.
    pub fn from_hubbard(model: &HubbardModel, grid: MomentumGrid) -> Result<Self, FftError> {
        let kernel = Self::new(
            grid,
            model.hopping(),
            model.chemical_potential(),
            model.interaction(),
            model.beta(),
            model.slices(),
        )?;
        let sites = kernel.grid.site_count();
        if sites != model.site_count() {
            return Err(FftError::DimensionMismatch {
                expected: model.site_count(),
                actual: sites,
            });
        }
        let deviation = kernel.half_hop_deviation(model);
        if deviation.is_nan() || deviation > GRID_CHECK_TOLERANCE {
            return Err(FftError::GridModelMismatch {
                dims: kernel.grid.dims().to_vec(),
                deviation,
            });
        }
        Ok(kernel)
    }

    /// Largest deviation between the grid's `e^{-dt K/2}` and the model's.
    fn half_hop_deviation(&self, model: &HubbardModel) -> f64 {
        let sites = self.grid.site_count();
        let mut column = (0..sites)
            .map(|momentum| C64::real(self.half_kinetic[momentum]))
            .collect::<Vec<_>>();
        self.grid.inverse_transform(&mut column);
        // `column[r] = (1/V) sum_k D(k) e^{i k r}`, i.e. `lang r | e^{-dt K/2} | 0 rangle`,
        // which by translation invariance equals `lang r' | e^{-dt K/2} | r'+r rangle`.
        let mut deviation: f64 = 0.0;
        for column_site in 0..sites {
            let model_column = model.half_hop_column(column_site);
            for (row_site, expected) in model_column.iter().enumerate() {
                let shift = self.grid.difference(row_site, column_site);
                deviation = deviation.max((column[shift].re - expected).abs());
            }
        }
        deviation
    }

    /// Momentum grid.
    pub fn grid(&self) -> &MomentumGrid {
        &self.grid
    }

    /// Spatial site count.
    pub fn site_count(&self) -> usize {
        self.grid.site_count()
    }

    /// Trotter slice count.
    pub const fn slices(&self) -> usize {
        self.slices
    }

    /// Trotter step.
    pub const fn delta_tau(&self) -> f64 {
        self.delta_tau
    }

    /// Inverse temperature.
    pub const fn beta(&self) -> f64 {
        self.beta
    }

    /// Hopping amplitude.
    pub const fn hopping(&self) -> f64 {
        self.hopping
    }

    /// Chemical potential.
    pub const fn chemical_potential(&self) -> f64 {
        self.chemical_potential
    }

    /// Hubbard interaction.
    pub const fn interaction(&self) -> f64 {
        self.interaction
    }

    /// Hirsch coupling with `cosh(lambda) = exp(dt U / 2)`.
    pub const fn lambda(&self) -> f64 {
        self.lambda
    }

    /// `D(k) = exp(-dt eps_k / 2)`.
    pub fn half_kinetic(&self, momentum: usize) -> f64 {
        self.half_kinetic[momentum]
    }

    /// FFT convolution counters.
    pub fn counters(&self) -> ConvolutionCounters {
        self.counters
    }

    /// Reset the FFT convolution counters.
    pub fn reset_counters(&mut self) {
        self.counters.reset();
    }

    fn slot(&self, slice: usize, spin: usize) -> usize {
        (slice * SPINS + spin) * self.grid.site_count()
    }

    /// Potential weight `W_{l,sigma}(r) = exp(sigma lambda s_{r l})`.
    pub fn potential_weight(&self, slice: usize, spin: usize, site: usize) -> f64 {
        self.weight[self.slot(slice, spin) + site]
    }

    /// Transform of the potential weight, `What_{l,sigma}(q)`.
    pub fn potential_transform(&self, slice: usize, spin: usize) -> &[C64] {
        let start = self.slot(slice, spin);
        &self.what[start..start + self.grid.site_count()]
    }

    /// Single-site Gibbs conditional for the momentum-space modulus target.
    ///
    /// Kong 2025, Eq. (18) is the position-resolved form
    /// `P(s = +1) = (1 + tanh(lambda m)) / 2` with `m = n_up - n_down` at one
    /// spacetime point. The determinant-free representation of Eq. (12)-(16)
    /// keeps no positions: a worldline is a sequence of momenta and the field
    /// enters only through the transform
    /// `What_{l,sigma}(q) = sum_r W_{l,sigma}(r) e^{+i q r}`. Flipping
    /// `s_{r l}` replaces exactly one term of that sum,
    ///
    /// ```text
    /// What^{s}_{l,sigma}(q) = A_{l,sigma}(q) + e^{sigma lambda s} e^{i q r},
    /// A_{l,sigma}(q) = What_{l,sigma}(q) - W_{l,sigma}(r) e^{i q r},
    /// ```
    ///
    /// so the conditional of the modulus target that the samplers below
    /// actually sample is
    ///
    /// ```text
    /// P(s = +1) = prod |What^{+1}_{l,sigma}(q_p)|
    ///             / sum_{s'} prod |What^{s'}_{l,sigma}(q_p)|,
    /// ```
    ///
    /// with `q_p = k_{l+1} - k_l` over every link leaving slice `l`. Common
    /// kinetic factors cancel between the two candidates. The implementation
    /// defaults to a coefficient floor. Strict sampling preserves exact zeros.
    /// Conditioning on the explicit sites at the potential factor instead
    /// gives a field likelihood proportional to `exp(lambda s m)` and the
    /// odds `exp(2 lambda m)` in Eq. (18). A momentum transfer labels a
    /// Fourier coefficient with contributions from all sites.
    ///
    /// `links` holds `(spin, k_next, k)` for the links leaving `slice`.
    pub fn field_gibbs_probability(
        &self,
        slice: usize,
        site: usize,
        links: &[(usize, usize, usize)],
    ) -> f64 {
        debug_assert!(slice < self.slices);
        debug_assert!(site < self.grid.site_count());
        let lambda = self.lambda;
        let mut log_plus = 0.0;
        let mut log_minus = 0.0;
        for &(spin, k_next, k) in links {
            let sigma = if spin == SPIN_UP { 1.0 } else { -1.0 };
            let transfer = self.grid.difference(k_next, k);
            if let Some(support) = &self.support {
                let (plus, minus) = support.candidates(slice, site, spin, transfer);
                log_plus += plus.ln();
                log_minus += minus.ln();
                continue;
            }
            let plane = self.grid.plane_phase(transfer, site);
            // Remove the present contribution of `(slice, site)` from the
            // transform, then add the two candidate values back in turn.
            let base = self.potential_transform(slice, spin)[transfer]
                - plane.scale(self.potential_weight(slice, spin, site));
            let plus = (base + plane.scale((sigma * lambda).exp())).abs();
            let minus = (base + plane.scale((-sigma * lambda).exp())).abs();
            log_plus += plus.max(WEIGHT_FLOOR).ln();
            log_minus += minus.max(WEIGHT_FLOOR).ln();
        }
        let scale = log_plus.max(log_minus);
        if !scale.is_finite() {
            return 0.5;
        }
        let plus = (log_plus - scale).exp();
        let minus = (log_minus - scale).exp();
        plus / (plus + minus)
    }

    /// Recompute `W` and `What` for both spins on one slice.
    ///
    /// For each spin, refresh both the Fourier coefficients and the cached
    /// FFT multiplier of their entrywise moduli.
    pub fn refresh_slice(&mut self, slice: usize, fields: &[i8]) {
        let sites = self.grid.site_count();
        for spin in 0..SPINS {
            let sigma = if spin == SPIN_UP { 1.0 } else { -1.0 };
            let start = self.slot(slice, spin);
            for site in 0..sites {
                let field = f64::from(fields[slice * sites + site]);
                self.weight[start + site] = (sigma * self.lambda * field).exp();
            }
        }
        if let Some(support) = &mut self.support {
            support.refresh(slice, &fields[slice * sites..(slice + 1) * sites]);
        }
        for spin in 0..SPINS {
            self.refresh_transform(slice, spin);
        }
    }

    /// Recompute `What` and the modulus-convolution multiplier for one slice
    /// and spin from the stored weights.
    fn refresh_transform(&mut self, slice: usize, spin: usize) {
        let sites = self.grid.site_count();
        let start = self.slot(slice, spin);
        if let Some(support) = &self.support {
            for q in 0..sites {
                self.what[start + q] = support.current(slice, spin, q);
                self.gamma[q] = C64::real(self.what[start + q].abs());
            }
        } else {
            for site in 0..sites {
                self.gamma[site] = C64::real(self.weight[start + site]);
            }
            let (grid, gamma, scratch, line) = (
                &self.grid,
                &mut self.gamma,
                &mut self.scratch,
                &mut self.line,
            );
            grid.transform_into(gamma, false, scratch, line);
            self.counters.transforms += self.grid.dims().len() as u64;
            self.counters.transform_length = sites as u64;
            // `What = conj(forward transform of the real weight)`.
            for site in 0..sites {
                self.what[start + site] = self.gamma[site].conj();
                self.gamma[site] = C64::real(self.gamma[site].abs());
            }
        }
        // Cache the FFT multiplier for convolution by |What|. Since W is
        // real, |What| is even and its transform is real.
        self.grid
            .transform_into(&mut self.gamma, false, &mut self.scratch, &mut self.line);
        self.counters.transforms += self.grid.dims().len() as u64;
        for (multiplier, value) in self.modulus_spectrum[start..start + sites]
            .iter_mut()
            .zip(&self.gamma)
        {
            *multiplier = value.re;
        }
    }

    /// Overwrite the potential weights of one slice and spin directly.
    ///
    /// This is the hook for potentials that are not Hirsch fields (an impurity,
    /// a trap, a modulated chemical potential) and it is what lets the unit
    /// tests drive the sampling machinery with an exactly enumerable kernel.
    /// The remaining slices keep whatever [`Self::set_fields`] or
    /// [`Self::refresh_slice`] installed.
    pub fn set_potential_weight(
        &mut self,
        slice: usize,
        spin: usize,
        weights: &[f64],
    ) -> Result<(), FftError> {
        let sites = self.grid.site_count();
        if weights.len() != sites {
            return Err(FftError::DimensionMismatch {
                expected: sites,
                actual: weights.len(),
            });
        }
        if slice >= self.slices || spin >= SPINS {
            return Err(FftError::InvalidState {
                reason: format!("slice {slice} or spin {spin} is out of range"),
            });
        }
        let start = self.slot(slice, spin);
        if self.support.is_some() {
            return Err(FftError::InvalidState {
                reason: "strict sampling requires Hirsch fields".into(),
            });
        }
        self.weight[start..start + sites].copy_from_slice(weights);
        self.refresh_transform(slice, spin);
        Ok(())
    }

    /// Recompute every slice from a field configuration.
    ///
    /// `fields` is row-major `slice * sites + site`, matching
    /// [`HubbardModel::slice_matrix`].
    pub fn set_fields(&mut self, fields: &[i8]) -> Result<(), FftError> {
        let expected = self.slices * self.grid.site_count();
        if fields.len() != expected {
            return Err(FftError::DimensionMismatch {
                expected,
                actual: fields.len(),
            });
        }
        for slice in 0..self.slices {
            self.refresh_slice(slice, fields);
        }
        Ok(())
    }

    /// One transfer-kernel element `T_{l,sigma}(k', k)` (row `k_prime`,
    /// column `k`) from Eq. (12):
    /// `D(k) D(k') What_{l,sigma}(k' - k) / V`.
    ///
    /// The argument is `k' - k` (row minus column) so that the element is
    /// consistent with the forward-message recursion of Eq. (15), where the
    /// convolution takes the *new* momentum as the output index. With
    /// `lang r | k rangle = e^{-i k r}/sqrt(V)` and
    /// `What(q) = sum_r W(r) e^{+i q r}` this is exactly
    /// `lang k' | e^{-dt K/2} e^{-dt V} e^{-dt K/2} | k rangle`. Because
    /// `What(-q) = conj(What(q))` the kernel is Hermitian.
    pub fn element(&self, slice: usize, spin: usize, k_prime: usize, k: usize) -> C64 {
        let transform = self.potential_transform(slice, spin);
        let sites = self.grid.site_count();
        let difference = self.grid.difference(k_prime, k);
        transform[difference]
            .scale(self.half_kinetic[k_prime] * self.half_kinetic[k] / sites as f64)
    }

    /// Modulus of [`Self::element`], `|T_{l,sigma}(k', k)|`.
    ///
    /// The plane-wave kernel is Hermitian but not real, so its modulus is a
    /// *different* matrix. That distinction matters for importance sampling:
    /// forward-backward messages built from `|T|` are the exact conditional
    /// weights of the modulus target `prod_l |T_l(k_{l+1}, k_l)|`, whereas
    /// taking the modulus of complex messages is not exact for either target.
    pub fn modulus_element(&self, slice: usize, spin: usize, k_prime: usize, k: usize) -> f64 {
        let transform = self.potential_transform(slice, spin);
        let sites = self.grid.site_count();
        let difference = self.grid.difference(k_prime, k);
        transform[difference].abs() * self.half_kinetic[k_prime] * self.half_kinetic[k]
            / sites as f64
    }

    /// Kong 2025, Eq. (14): exact ratio of the joint measure for moving the
    /// link `k_l -> k'_l` of one worldline while the two neighbouring links
    /// `k_{l-1} -> k_l` and `k'_l -> k_{l+1}` stay fixed.
    ///
    /// Eq. (14) reads
    ///
    /// ```text
    /// R = exp[-dt (eps_{k'} - eps_k)]
    ///     * What_{l-1}(k' - k_{l-1}) What_l(k_{l+1} - k')
    ///     / [What_{l-1}(k - k_{l-1}) What_l(k_{l+1} - k)] .
    /// ```
    ///
    /// The implementation multiplies the two exact Eq. (12) elements instead of
    /// hard-coding that expression, and the two are the same number: every
    /// element carries one `1/V` and one `D` factor per leg, so the `1/V`s
    /// cancel and `D(k')^2 / D(k)^2 = exp[-dt (eps_{k'} - eps_k)]` reproduces
    /// the kinetic prefactor of Eq. (14) exactly. Tying the two forms together
    /// is what makes it impossible for the sign and the `1/V` convention to
    /// drift apart between [`Self::element`] and this update.
    pub fn local_link_ratio(
        &self,
        spin: usize,
        slice: usize,
        previous: usize,
        next: usize,
        k: usize,
        k_prime: usize,
    ) -> C64 {
        let before = (slice + self.slices - 1) % self.slices;
        let incoming_new = self.element(before, spin, k_prime, previous);
        let outgoing_new = self.element(slice, spin, next, k_prime);
        let incoming_old = self.element(before, spin, k, previous);
        let outgoing_old = self.element(slice, spin, next, k);
        (incoming_new * outgoing_new) / (incoming_old * outgoing_old)
    }

    /// Kong 2025, Eq. (14): one Metropolis update of a single worldline link.
    ///
    /// The proposal is uniform over the `V` momenta, so the acceptance
    /// probability is `min(1, |R|)`. As everywhere else in this module the
    /// sampled target is the modulus `|R|`; the phase of `R` is returned in
    /// [`LocalLinkMove::ratio`] so that a caller that sign-reweights
    /// (Eq. 21) can carry it.
    pub fn sample_local_link(
        &self,
        spin: usize,
        slice: usize,
        previous: usize,
        next: usize,
        k: usize,
        rng: &mut impl Rng,
    ) -> LocalLinkMove {
        let sites = self.grid.site_count();
        let k_prime = rng.random_range(0..sites);
        let ratio = self.local_link_ratio(spin, slice, previous, next, k, k_prime);
        let modulus = ratio.abs();
        let accepted = modulus >= 1.0 || rng.random::<f64>() < modulus;
        LocalLinkMove {
            accepted,
            proposed: k_prime,
            ratio,
        }
    }

    /// Full kernel matrix, row-major `matrix[k_prime * sites + k]`.
    pub fn matrix(&self, slice: usize, spin: usize) -> Vec<C64> {
        let sites = self.grid.site_count();
        let mut matrix = vec![C64::default(); sites * sites];
        for k_prime in 0..sites {
            for k in 0..sites {
                matrix[k_prime * sites + k] = self.element(slice, spin, k_prime, k);
            }
        }
        matrix
    }

    /// Transform a momentum-basis matrix into the real-space basis:
    ///
    /// ```text
    /// M_{r' r} = (1/V) sum_{k k'} e^{-i k' r'} M(k', k) e^{+i k r}
    /// ```
    ///
    /// `O(N^4)`; a cold path used to validate the momentum kernel against
    /// [`HubbardModel::slice_matrix`] and [`HubbardModel::propagator`].
    pub fn to_real_space(&self, matrix: &[C64]) -> Vec<f64> {
        let sites = self.grid.site_count();
        let normalisation = 1.0 / sites as f64;
        let mut real = vec![0.0; sites * sites];
        for r_prime in 0..sites {
            for r in 0..sites {
                let mut sum = C64::default();
                for k_prime in 0..sites {
                    let bra = self.grid.plane_phase(k_prime, r_prime).conj();
                    for k in 0..sites {
                        let ket = self.grid.plane_phase(k, r);
                        sum += bra * matrix[k_prime * sites + k] * ket;
                    }
                }
                real[r_prime * sites + r] = sum.scale(normalisation).re;
            }
        }
        real
    }

    /// Real-space slice propagator rebuilt from the momentum kernel.
    ///
    /// Must equal `HubbardModel::slice_matrix(spin, slice, fields)`; this is the
    /// validation anchor for every convention in this module.
    pub fn real_space_matrix(&self, slice: usize, spin: usize) -> Vec<f64> {
        self.to_real_space(&self.matrix(slice, spin))
    }

    /// Convolution `gamma_n = sum_m What_{l,sigma}(n - m) a_m` with `a = input`.
    ///
    /// Uses `gamma = inverse_transform(V * W * transform(a))`, which follows
    /// from `transform(What) = V * W` for real `W`; two transforms replace `N^2`
    /// complex multiplications.
    pub fn convolve(&mut self, slice: usize, spin: usize, input: &[C64], output: &mut [C64]) {
        self.convolve_with(slice, spin, input, output, false);
    }

    fn convolve_with(
        &mut self,
        slice: usize,
        spin: usize,
        input: &[C64],
        output: &mut [C64],
        modulus: bool,
    ) {
        let sites = self.grid.site_count();
        let start = self.slot(slice, spin);
        self.gamma[..sites].copy_from_slice(&input[..sites]);
        let (grid, gamma, scratch, line) = (
            &self.grid,
            &mut self.gamma,
            &mut self.scratch,
            &mut self.line,
        );
        grid.transform_into(&mut gamma[..sites], false, scratch, line);
        self.counters.transforms += 2 * self.grid.dims().len() as u64;
        self.counters.transform_length = sites as u64;
        for (site, value) in gamma[..sites].iter_mut().enumerate() {
            let multiplier = if modulus {
                self.modulus_spectrum[start + site]
            } else {
                sites as f64 * self.weight[start + site]
            };
            *value = value.scale(multiplier);
        }
        self.counters.multiplies += sites as u64;
        self.counters.direct_multiplies += (sites * sites) as u64;
        grid.transform_into(&mut gamma[..sites], true, scratch, line);
        output[..sites].copy_from_slice(&self.gamma[..sites]);
    }

    fn convolve_modulus(&mut self, slice: usize, spin: usize, input: &[C64], output: &mut [C64]) {
        self.convolve_with(slice, spin, input, output, true);
        let start = self.slot(slice, spin);
        let coefficients = self.potential_transform(slice, spin);
        let diagonal = coefficients[1..].iter().all(|value| value.abs() == 0.0);
        // The DC multiplier is sum_q |What(q)|. Together with the total input
        // mass it bounds the scale before cancellation in the inverse FFT.
        // Re-evaluate near-zero outputs with non-negative terms so roundoff
        // cannot invent support or erase a small but admissible continuation.
        let input_mass: f64 = input.iter().map(|value| value.re).sum();
        let roundoff = 16.0
            * f64::EPSILON
            * self.site_count() as f64
            * self.modulus_spectrum[start]
            * input_mass;
        for (destination, value) in output.iter_mut().enumerate() {
            if diagonal {
                value.re = coefficients[0].abs() * input[destination].re;
            } else if value.re <= roundoff {
                value.re = input
                    .iter()
                    .enumerate()
                    .filter(|(_, message)| message.re > 0.0)
                    .map(|(source, message)| {
                        coefficients[self.grid.difference(destination, source)].abs() * message.re
                    })
                    .sum();
            }
            value.im = 0.0;
        }
    }

    /// Dense `O(N^2)` convolution with the same result as [`Self::convolve`].
    ///
    /// Reference implementation used to validate the FFT path.
    pub fn convolve_direct(&self, slice: usize, spin: usize, input: &[C64]) -> Vec<C64> {
        let sites = self.grid.site_count();
        let transform = self.potential_transform(slice, spin);
        let mut output = vec![C64::default(); sites];
        for (n, value) in output.iter_mut().enumerate() {
            let mut sum = C64::default();
            for (m, source) in input.iter().enumerate() {
                sum += transform[self.grid.difference(n, m)] * *source;
            }
            *value = sum;
        }
        output
    }

    /// Forward messages of Eq. (15) for the closed segment `indices`.
    ///
    /// `indices` lists slices in path order; the kernel step from
    /// `indices[i]` to `indices[i + 1]` is `T_{indices[i]}` and
    /// `alpha_0 = e_{start}`. Messages are written to `scratch.messages` as
    /// `messages[i * sites + k]`. They are complex: the plane-wave kernel is
    /// Hermitian, not real, so a message is generally complex.
    pub fn forward_messages(
        &mut self,
        spin: usize,
        indices: &[usize],
        start: usize,
        scratch: &mut MessageScratch,
    ) -> Result<(), FftError> {
        self.forward_messages_with(spin, indices, start, scratch, false)
    }

    fn forward_messages_with(
        &mut self,
        spin: usize,
        indices: &[usize],
        start: usize,
        scratch: &mut MessageScratch,
        modulus: bool,
    ) -> Result<(), FftError> {
        let sites = self.grid.site_count();
        if indices.len() * sites > scratch.messages.len() {
            return Err(FftError::DimensionMismatch {
                expected: indices.len() * sites,
                actual: scratch.messages.len(),
            });
        }
        scratch.messages[..sites].fill(C64::default());
        scratch.messages[start] = C64::real(1.0);
        for step in 1..indices.len() {
            let previous = (step - 1) * sites;
            for momentum in 0..sites {
                scratch.input[momentum] =
                    scratch.messages[previous + momentum].scale(self.half_kinetic[momentum]);
            }
            let MessageScratch { input, gamma, .. } = scratch;
            if modulus {
                self.convolve_modulus(indices[step - 1], spin, input, gamma);
            } else {
                self.convolve(indices[step - 1], spin, input, gamma);
            }
            let messages = &mut scratch.messages[step * sites..(step + 1) * sites];
            for (momentum, message) in messages.iter_mut().enumerate() {
                *message =
                    scratch.gamma[momentum].scale(self.half_kinetic[momentum] / sites as f64);
            }
            if modulus {
                // A common scale cancels in every backward conditional and
                // avoids accumulating tiny or huge weights on long segments.
                let scale = messages.iter().map(|value| value.re).fold(0.0, f64::max);
                if scale > 0.0 {
                    for message in messages {
                        message.re /= scale;
                    }
                }
            }
        }
        Ok(())
    }

    /// Sum over all intermediate momenta of a segment: the product
    /// `T_{indices[m-2]} ... T_{indices[0]}` in the momentum basis, row-major
    /// as `[end * sites + start]`.
    ///
    /// This is the single-particle propagator evaluated *only* by FFT
    /// convolutions: no dense matrix product and no determinant.
    pub fn segment_propagator(
        &mut self,
        spin: usize,
        indices: &[usize],
        scratch: &mut MessageScratch,
    ) -> Result<Vec<C64>, FftError> {
        let sites = self.grid.site_count();
        let mut propagator = vec![C64::default(); sites * sites];
        for start in 0..sites {
            self.forward_messages(spin, indices, start, scratch)?;
            let last = (indices.len() - 1) * sites;
            for end in 0..sites {
                propagator[end * sites + start] = scratch.messages[last + end];
            }
        }
        Ok(propagator)
    }

    /// Full propagator `T_{L-1} ... T_0` for one spin.
    pub fn propagator(
        &mut self,
        spin: usize,
        scratch: &mut MessageScratch,
    ) -> Result<Vec<C64>, FftError> {
        let indices: Vec<usize> = (0..=self.slices).map(|slice| slice % self.slices).collect();
        self.segment_propagator(spin, &indices, scratch)
    }

    /// Resample the interior of a worldline segment with fixed endpoints.
    ///
    /// `indices` lists slices in path order; `momenta[indices[0]]` and
    /// `momenta[indices[m - 1]]` are held fixed and the entries in between are
    /// drawn from `P(k_l | k_{l+1}) prop alpha_l(k_l) |T_l(k_{l+1}, k_l)|`,
    /// where `alpha` also propagates through the entrywise modulus `|T_l|`.
    /// The resulting joint conditional has weight `prod_l |T_l(k_{l+1}, k_l)|`.
    /// This uses the FFBS recursion of Eqs. (15) and (16) on the non-negative
    /// importance measure used for modulus/phase reweighting in Eq. (21).
    ///
    /// Returns the change in the log-modulus of the segment weight.
    pub fn sample_segment(
        &mut self,
        spin: usize,
        indices: &[usize],
        momenta: &mut [usize],
        scratch: &mut MessageScratch,
        rng: &mut impl Rng,
    ) -> Result<f64, FftError> {
        let sites = self.grid.site_count();
        if indices.len() < 2 {
            return Err(FftError::InvalidState {
                reason: "a segment needs at least two slice indices".into(),
            });
        }
        let start = momenta[indices[0]];
        let end = momenta[indices[indices.len() - 1]];
        self.forward_messages_with(spin, indices, start, scratch, true)?;
        let mut delta = 0.0;
        let mut next = end;
        let mut old_next = end;
        for step in (0..indices.len() - 1).rev() {
            let slice = indices[step];
            let base = step * sites;
            let mut total = 0.0;
            for (momentum, weight) in scratch.conditional[..sites].iter_mut().enumerate() {
                let transition = self.modulus_element(slice, spin, next, momentum);
                *weight = scratch.messages[base + momentum].re * transition;
                total += *weight;
            }
            if !total.is_finite() || total <= 0.0 {
                return Err(FftError::InvalidState {
                    reason: "every continuation of the segment has vanishing weight".into(),
                });
            }
            let chosen = draw_weighted(&scratch.conditional[..sites], total, rng);
            let old = momenta[slice];
            delta += self
                .modulus_element(slice, spin, next, chosen)
                .max(WEIGHT_FLOOR)
                .ln()
                - self
                    .modulus_element(slice, spin, old_next, old)
                    .max(WEIGHT_FLOOR)
                    .ln();
            momenta[slice] = chosen;
            next = chosen;
            old_next = old;
        }
        Ok(delta)
    }
}

/// Reusable buffers for the FFT forward pass and the FFBS backward pass.
#[derive(Debug, Clone)]
pub struct MessageScratch {
    input: Vec<C64>,
    gamma: Vec<C64>,
    messages: Vec<C64>,
    conditional: Vec<f64>,
}

impl MessageScratch {
    /// Allocate for `blocks` slices of `sites` momenta.
    pub fn new(sites: usize, blocks: usize) -> Self {
        Self {
            input: vec![C64::default(); sites],
            gamma: vec![C64::default(); sites],
            messages: vec![C64::default(); blocks * sites],
            conditional: vec![0.0; sites],
        }
    }

    /// Forward messages from the last propagation. [`FourierKernel::forward_messages`]
    /// writes complex amplitudes and [`FourierKernel::sample_segment`] writes
    /// scaled non-negative messages.
    pub fn messages(&self) -> &[C64] {
        &self.messages
    }
}

// ---------------------------------------------------------------------------
// Sign / phase accounting and canonical sector weights
// ---------------------------------------------------------------------------

/// Weight of one canonical (fixed particle number) sector.
///
/// The worldline representation of a Fock-space trace decomposes by particle
/// number, `det(I + T) = sum_N e_N(T)`, and the sector weight is the sum over
/// permutations of the products around each permutation cycle:
///
/// ```text
/// e_N(T) = (1/N!) sum_{perm in S_N} prod_{cycles c} (-1)^{|c|-1} tr(T^{|c|})
/// ```
///
/// Every cycle is one closed worldline of length `|c| * L_tau`, so this *is*
/// the determinant-free worldline sum including the fermionic parity
/// `(-1)^{N - #cycles}`. `absolute` is the same sum with every cycle product
/// replaced by its modulus, so `sign_efficiency = |signed| / absolute` is the
/// reweighting price a sampler pays.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SectorWeight {
    /// Signed sum in the complex plane.
    pub signed: C64,
    /// Sum of the absolute values of the individual cycle products.
    pub absolute: f64,
    /// Number of permutation terms summed.
    pub terms: usize,
}

impl SectorWeight {
    /// `|signed| / absolute`: the fraction of the weight that survives sign
    /// (or phase) cancellation, i.e. the average sign of the cycle expansion.
    pub fn sign_efficiency(&self) -> f64 {
        if self.absolute <= 0.0 {
            0.0
        } else {
            self.signed.abs() / self.absolute
        }
    }

    /// Mean phase of the terms, `signed / absolute`.
    pub fn mean_phase(&self) -> C64 {
        if self.absolute <= 0.0 {
            C64::default()
        } else {
            self.signed.scale(1.0 / self.absolute)
        }
    }
}

/// Enumerate the permutations of `0..n` (Heap's algorithm).
fn permutations(n: usize) -> Vec<Vec<usize>> {
    let mut current: Vec<usize> = (0..n).collect();
    let mut out = vec![current.clone()];
    let mut counters = vec![0usize; n];
    let mut index = 0;
    while index < n {
        if counters[index] < index {
            if index.is_multiple_of(2) {
                current.swap(0, index);
            } else {
                current.swap(counters[index], index);
            }
            out.push(current.clone());
            counters[index] += 1;
            index = 0;
        } else {
            counters[index] = 0;
            index += 1;
        }
    }
    out
}

/// Cycles of a permutation, as lists of element indices.
fn cycles(permutation: &[usize]) -> Vec<Vec<usize>> {
    let mut seen = vec![false; permutation.len()];
    let mut out = Vec::new();
    for start in 0..permutation.len() {
        if seen[start] {
            continue;
        }
        let mut cycle = Vec::new();
        let mut current = start;
        while !seen[current] {
            seen[current] = true;
            cycle.push(current);
            current = permutation[current];
        }
        out.push(cycle);
    }
    out
}

/// `tr(T^power)` of a row-major complex matrix.
fn trace_power(matrix: &[C64], sites: usize, power: usize) -> C64 {
    if power == 0 {
        return C64::real(sites as f64);
    }
    let mut product = vec![C64::default(); sites * sites];
    for site in 0..sites {
        product[site * sites + site] = C64::real(1.0);
    }
    let mut next = vec![C64::default(); sites * sites];
    for _ in 0..power {
        for row in 0..sites {
            for column in 0..sites {
                let mut sum = C64::default();
                for inner in 0..sites {
                    sum += product[row * sites + inner] * matrix[inner * sites + column];
                }
                next[row * sites + column] = sum;
            }
        }
        std::mem::swap(&mut product, &mut next);
    }
    (0..sites).map(|site| product[site * sites + site]).sum()
}

/// Canonical-sector worldline weight from the permutation-cycle expansion.
///
/// `propagator` is the row-major single-particle propagator `T_{L-1}...T_0` for
/// one spin (see [`FourierKernel::propagator`]). No determinant and no matrix
/// inverse is computed: the return value is the explicit worldline cycle sum.
///
/// # Cost
///
/// The sum runs over all `N!` permutations and evaluates one `tr(T^|c|)` per
/// cycle, i.e. `O(N! N^3)`. That factorial cost is the antisymmetrization
/// itself, which in DQMC is what the `O(N^3)` determinant buys; the FFT
/// acceleration applies to the *path sums* ([`FourierKernel::propagator`] is
/// `O(L N^2 log N)` per spin), not to this sum. Practical particle numbers here
/// are therefore small (`N <= 4` in the tests); this is a reference and
/// validation tool, not a production estimator.
pub fn canonical_sector_weight(
    propagator: &[C64],
    sites: usize,
    particles: usize,
) -> Result<SectorWeight, FftError> {
    if particles == 0 || particles > sites {
        return Err(FftError::InvalidParameter {
            reason: format!("particle number {particles} must lie in 1..={sites}"),
        });
    }
    if propagator.len() != sites * sites {
        return Err(FftError::DimensionMismatch {
            expected: sites * sites,
            actual: propagator.len(),
        });
    }
    let mut signed = C64::default();
    let mut absolute = 0.0;
    let mut terms = 0;
    for permutation in permutations(particles) {
        let mut term = C64::real(1.0);
        let mut magnitude = 1.0;
        for cycle in cycles(&permutation) {
            let trace = trace_power(propagator, sites, cycle.len());
            if (cycle.len() - 1) % 2 == 1 {
                term = term.scale(-1.0);
            }
            term = term * trace;
            magnitude *= trace.abs();
        }
        signed += term;
        absolute += magnitude;
        terms += 1;
    }
    let factorial = (1..=particles).map(|value| value as f64).product::<f64>();
    Ok(SectorWeight {
        signed: signed.scale(1.0 / factorial),
        absolute: absolute / factorial,
        terms,
    })
}

// ---------------------------------------------------------------------------
// Auxiliary-field updates
// ---------------------------------------------------------------------------

/// Outcome of one Kong 2025 Eq. (14) local-link update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalLinkMove {
    /// Whether the proposed momentum was accepted.
    pub accepted: bool,
    /// The proposed momentum `k'_l`.
    pub proposed: usize,
    /// Exact complex ratio of Eq. (14) for that proposal.
    pub ratio: C64,
}

/// Auxiliary-field update strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldUpdate {
    /// Keep the supplied field configuration fixed.
    Fixed,
    /// Metropolis on the modulus of the worldline path weight.
    ///
    /// This is *not* the exact Gibbs step of Eq. (18): the momentum-only
    /// worldline state has already summed over the positions that the closed
    /// form needs. The proposal flips one `s -> -s`, and the acceptance ratio
    /// is `prod_{sigma,p} |T'_{l,sigma}(k', k) / T_{l,sigma}(k', k)|` over the
    /// links leaving slice `l`. It is evaluated from
    /// `What' = What + (W' - W) e^{+i q r}` in `O(1)` per worldline, so only an
    /// accepted flip refreshes the slice.
    Metropolis,

    /// Single-site Gibbs on the modulus of the worldline path weight.
    ///
    /// One pass draws every field from its momentum-space conditional,
    /// [`FourierKernel::field_gibbs_probability`], i.e. Bayes' rule on the same
    /// modulus target that [`FieldUpdate::Metropolis`] explores: no rejection,
    /// no accept/reject autocorrelation, at the price of evaluating both
    /// candidate probabilities instead of only their ratio. Eq. (18) gives
    /// the conditional for site occupations in a position-resolved path.
    Gibbs,
}

/// Exact Gibbs conditional of Eq. (18): `P(s = +1) = (1 + tanh(lambda m))/2`.
///
/// `imbalance` is `m = n_up - n_down` at one spacetime point of the
/// position-resolved worldline representation. A vanishing `lambda` (the
/// non-interacting limit) gives `1/2`, as it must.
pub fn gibbs_probability_plus(lambda: f64, imbalance: i32) -> f64 {
    0.5 * (1.0 + (lambda * f64::from(imbalance)).tanh())
}

/// Exact Gibbs sweep of the auxiliary fields, Eq. (18).
///
/// `fields` is row-major `slice * sites + site`; `imbalance` holds
/// `n_up - n_down` for the same spacetime points, i.e. the number of up-spin
/// worldlines minus down-spin worldlines *at that site and slice*. The closed
/// form is exact when those occupations come from a position-resolved
/// worldline configuration, because then the flat Hirsch prior times the
/// factorized likelihood is a Bernoulli with exactly that probability.
///
/// The kernel is refreshed for every touched slice.
///
/// Returns the number of fields that changed.
pub fn gibbs_field_sweep(
    kernel: &mut FourierKernel,
    fields: &mut [i8],
    imbalance: &[i32],
    rng: &mut impl Rng,
) -> Result<usize, FftError> {
    let sites = kernel.site_count();
    let expected = kernel.slices() * sites;
    if fields.len() != expected || imbalance.len() != expected {
        return Err(FftError::DimensionMismatch {
            expected,
            actual: fields.len().min(imbalance.len()),
        });
    }
    let lambda = kernel.lambda();
    let mut changed = 0;
    for slice in 0..kernel.slices() {
        let mut touched = false;
        for site in 0..sites {
            let index = slice * sites + site;
            let probability = gibbs_probability_plus(lambda, imbalance[index]);
            let proposal: i8 = if rng.random::<f64>() < probability {
                1
            } else {
                -1
            };
            if fields[index] != proposal {
                fields[index] = proposal;
                touched = true;
                changed += 1;
            }
        }
        if touched {
            kernel.refresh_slice(slice, fields);
        }
    }
    Ok(changed)
}

// ---------------------------------------------------------------------------
// Worldline sampler
// ---------------------------------------------------------------------------

/// Report of one worldline sweep.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WorldlineSweepReport {
    /// Segment resamples performed.
    pub segments: u64,
    /// Auxiliary-field flips accepted.
    pub field_accepted: u64,
    /// Auxiliary-field flips proposed.
    pub field_proposed: u64,
    /// Log-modulus of the configuration weight after the sweep.
    pub log_weight: f64,
}

impl WorldlineSweepReport {
    /// Field acceptance rate.
    pub fn field_acceptance(&self) -> f64 {
        if self.field_proposed == 0 {
            0.0
        } else {
            self.field_accepted as f64 / self.field_proposed as f64
        }
    }
}

/// Joint holder of auxiliary fields and momentum worldlines.
///
/// The state is `slices * sites` Ising fields plus `particles` closed momentum
/// worldlines per spin, `momenta[spin * particles + p][slice]`. Closure uses
/// the identity permutation (`k_L = k_0`). Permutation cycles, which the
/// determinant-free formulation needs for the fermionic parity, are *not*
/// sampled here; [`canonical_sector_weight`] evaluates their weights exactly
/// but no split/merge move is implemented.
///
/// # What measure this samples
///
/// The target is `prod_l |T_l|` on labelled paths with identity closure.
/// [`Self::momentum_histogram`] sums to `particles` per spin by construction.
/// Its entries can exceed one particle per momentum state: on a four-site
/// ring at `U = 2`, `beta = 2`, `L = 8` the exact modulus marginal reaches
/// `n_0 = 1.29` per spin (see
/// `modulus_marginal_on_a_four_site_ring_is_not_pauli_bounded` in
/// `tests/fermion_fft_coupled.rs`).
///
/// [`CoupledWorldlineSampler`] includes closure permutations and reweights
/// by [`CoupledWeight::signed_phase`] for the canonical `n_k` of Eq. (22).
#[derive(Debug, Clone)]
pub struct WorldlineSampler {
    kernel: FourierKernel,
    fields: Vec<i8>,
    momenta: Vec<Vec<usize>>,
    particles: usize,
    field_update: FieldUpdate,
    scratch: MessageScratch,
    indices: Vec<usize>,
    phase_sum: C64,
    phase_count: u64,
    segments: u64,
}

impl WorldlineSampler {
    /// Build a sampler with a random field configuration and random momenta.
    pub fn new(
        kernel: FourierKernel,
        particles: usize,
        field_update: FieldUpdate,
        rng: &mut impl Rng,
    ) -> Result<Self, FftError> {
        let sites = kernel.site_count();
        if particles == 0 || particles > sites {
            return Err(FftError::InvalidParameter {
                reason: format!("particle number {particles} must lie in 1..={sites}"),
            });
        }
        let fields: Vec<i8> = (0..kernel.slices() * sites)
            .map(|_| if rng.random::<bool>() { 1 } else { -1 })
            .collect();
        let momenta: Vec<Vec<usize>> = (0..SPINS * particles)
            .map(|_| {
                (0..kernel.slices())
                    .map(|_| rng.random_range(0..sites))
                    .collect()
            })
            .collect();
        let mut kernel = kernel;
        kernel.set_fields(&fields)?;
        let slices = kernel.slices();
        Ok(Self {
            scratch: MessageScratch::new(sites, slices + 1),
            indices: vec![0usize; slices + 1],
            kernel,
            fields,
            momenta,
            particles,
            field_update,
            phase_sum: C64::default(),
            phase_count: 0,
            segments: 0,
        })
    }

    /// Kernel.
    pub fn kernel(&self) -> &FourierKernel {
        &self.kernel
    }

    /// Mutable kernel access for diagnostics and field injections.
    pub fn kernel_mut(&mut self) -> &mut FourierKernel {
        &mut self.kernel
    }

    /// Auxiliary fields, row-major `slice * sites + site`.
    pub fn fields(&self) -> &[i8] {
        &self.fields
    }

    /// Momentum worldlines, `momenta[spin * particles + p][slice]`.
    pub fn momenta(&self) -> &[Vec<usize>] {
        &self.momenta
    }

    /// Particles per spin.
    pub const fn particles(&self) -> usize {
        self.particles
    }

    /// Active field update strategy.
    pub const fn field_update(&self) -> FieldUpdate {
        self.field_update
    }

    /// Momentum occupation `n_k` for one spin on the *modulus* measure: the
    /// fraction of imaginary time each worldline spends in each momentum
    /// state, so the entries sum to `particles` exactly.
    ///
    /// This is a histogram of labelled worldlines, not the fermionic
    /// `n_k = <c^dag_k c_k>`: the closure is the identity and nothing is
    /// antisymmetrised, so the entries are bounded by `particles` rather than
    /// by one and do not estimate a canonical observable. See the
    /// [`WorldlineSampler`] docs for the measured violation, and
    /// [`CoupledWorldlineSampler::momentum_histogram`] for the sign-reweighted
    /// estimator.
    pub fn momentum_histogram(&self, spin: usize) -> Vec<f64> {
        let sites = self.kernel.site_count();
        let mut histogram = vec![0.0; sites];
        for particle in 0..self.particles {
            for &momentum in &self.momenta[spin * self.particles + particle] {
                histogram[momentum] += 1.0;
            }
        }
        let samples = self.kernel.slices() as f64;
        for value in &mut histogram {
            *value /= samples;
        }
        histogram
    }

    /// Weight `prod_l T_l(k_{l+1}, k_l)` of one closed worldline.
    ///
    /// Returns `(log |w|, phase)` with a unit-modulus phase.
    pub fn worldline_weight(&self, spin: usize, particle: usize) -> (f64, C64) {
        let slices = self.kernel.slices();
        let path = &self.momenta[spin * self.particles + particle];
        let mut log_magnitude = 0.0;
        let mut phase = C64::real(1.0);
        for slice in 0..slices {
            let next = (slice + 1) % slices;
            let element = self.kernel.element(slice, spin, path[next], path[slice]);
            log_magnitude += element.abs().max(WEIGHT_FLOOR).ln();
            phase = phase * element.unit_phase();
        }
        (log_magnitude, phase)
    }

    /// Phase of the full configuration weight (identity closure, so no
    /// permutation parity enters).
    pub fn configuration_phase(&self) -> C64 {
        let mut phase = C64::real(1.0);
        for spin in 0..SPINS {
            for particle in 0..self.particles {
                phase = phase * self.worldline_weight(spin, particle).1;
            }
        }
        phase
    }

    /// Mean sampled phase `lang w / |w| rangle`.
    pub fn average_phase(&self) -> C64 {
        if self.phase_count == 0 {
            C64::default()
        } else {
            self.phase_sum.scale(1.0 / self.phase_count as f64)
        }
    }

    /// Number of sweeps that contributed to [`Self::average_phase`].
    pub const fn phase_samples(&self) -> u64 {
        self.phase_count
    }

    /// One sweep: optional momentum-space field pass, then an FFBS pass over every
    /// worldline with a round-robin anchor slice so that every slice can move.
    pub fn sweep(&mut self, rng: &mut impl Rng) -> WorldlineSweepReport {
        let slices = self.kernel.slices();
        let mut report = WorldlineSweepReport::default();
        match self.field_update {
            FieldUpdate::Fixed => {}
            FieldUpdate::Metropolis => {
                let (accepted, proposed) = self.metropolis_field_sweep(rng);
                report.field_accepted = accepted;
                report.field_proposed = proposed;
            }
            FieldUpdate::Gibbs => {
                let sites = self.kernel.site_count();
                report.field_proposed = (self.kernel.slices() * sites) as u64;
                report.field_accepted = self.gibbs_field_sweep(rng);
            }
        }
        for spin in 0..SPINS {
            for particle in 0..self.particles {
                let anchor = (self.segments as usize + particle) % slices;
                for (offset, index) in self.indices.iter_mut().enumerate() {
                    *index = (anchor + offset) % slices;
                }
                let slot = spin * self.particles + particle;
                let mut momenta = std::mem::take(&mut self.momenta[slot]);
                let result = self.kernel.sample_segment(
                    spin,
                    &self.indices,
                    &mut momenta,
                    &mut self.scratch,
                    rng,
                );
                self.momenta[slot] = momenta;
                if result.is_ok() {
                    self.segments += 1;
                    report.segments += 1;
                }
            }
        }
        report.log_weight = (0..SPINS)
            .flat_map(|spin| (0..self.particles).map(move |particle| (spin, particle)))
            .map(|(spin, particle)| self.worldline_weight(spin, particle).0)
            .sum();
        self.phase_sum += self.configuration_phase();
        self.phase_count += 1;
        report
    }

    /// One Gibbs pass over the auxiliary fields of the momentum-space modulus
    /// target.
    ///
    /// Every field is drawn from [`FourierKernel::field_gibbs_probability`]
    /// evaluated on the links of the current worldlines, so the pass is exact
    /// for the modulus target this sampler explores. Returns the number of
    /// fields that changed. A changed field costs one slice refresh, exactly
    /// like an accepted Metropolis flip.
    pub fn gibbs_field_sweep(&mut self, rng: &mut impl Rng) -> u64 {
        let sites = self.kernel.site_count();
        let slices = self.kernel.slices();
        let mut links: Vec<(usize, usize, usize)> = Vec::with_capacity(SPINS * self.particles);
        let mut changed = 0;
        for slice in 0..slices {
            let next = (slice + 1) % slices;
            for site in 0..sites {
                links.clear();
                for spin in 0..SPINS {
                    for particle in 0..self.particles {
                        let path = &self.momenta[spin * self.particles + particle];
                        links.push((spin, path[next], path[slice]));
                    }
                }
                let probability = self.kernel.field_gibbs_probability(slice, site, &links);
                let value: i8 = if rng.random::<f64>() < probability {
                    1
                } else {
                    -1
                };
                let index = slice * sites + site;
                if self.fields[index] != value {
                    self.fields[index] = value;
                    self.kernel.refresh_slice(slice, &self.fields);
                    changed += 1;
                }
            }
        }
        changed
    }

    /// One Metropolis pass over all auxiliary fields.
    ///
    /// The target is the modulus of the worldline weight; the phase is tracked
    /// separately by [`Self::configuration_phase`]. Each flip only touches the
    /// kernel entries for links leaving that slice, so the ratio is
    /// `O(#worldlines)` and only an accepted flip refreshes the slice.
    pub fn metropolis_field_sweep(&mut self, rng: &mut impl Rng) -> (u64, u64) {
        let sites = self.kernel.site_count();
        let slices = self.kernel.slices();
        let lambda = self.kernel.lambda();
        let mut accepted = 0;
        let mut proposed = 0;
        for slice in 0..slices {
            let next = (slice + 1) % slices;
            for site in 0..sites {
                proposed += 1;
                let index = slice * sites + site;
                let current = f64::from(self.fields[index]);
                let proposed_value = -current;
                let mut ratio = C64::real(1.0);
                for spin in 0..SPINS {
                    let sigma = if spin == SPIN_UP { 1.0 } else { -1.0 };
                    let delta =
                        (sigma * lambda * proposed_value).exp() - (sigma * lambda * current).exp();
                    if delta == 0.0 {
                        continue;
                    }
                    let transform = self.kernel.potential_transform(slice, spin);
                    for particle in 0..self.particles {
                        let path = &self.momenta[spin * self.particles + particle];
                        let transfer = self.kernel.grid().difference(path[slice], path[next]);
                        let phase = self.kernel.grid().plane_phase(transfer, site);
                        let old = transform[transfer];
                        if old.abs() < WEIGHT_FLOOR {
                            continue;
                        }
                        let new = old + phase.scale(delta);
                        ratio = ratio * (new / old);
                    }
                }
                if rng.random::<f64>() >= ratio.abs().min(1.0) {
                    continue;
                }
                self.fields[index] = if proposed_value > 0.0 { 1 } else { -1 };
                self.kernel.refresh_slice(slice, &self.fields);
                accepted += 1;
            }
        }
        (accepted, proposed)
    }
}

// ---------------------------------------------------------------------------
// Canonical, permutation-resolved worldline sampler
// ---------------------------------------------------------------------------

/// Equal-time longitudinal spin estimators for one coupled configuration.
///
/// The samples use `S^z = (n_up - n_down) / 2`. Their canonical means require
/// the complex parity/phase ratio estimator of [`CoupledWeight::signed_phase`].
#[derive(Debug, Clone, PartialEq)]
pub struct SpinCorrelations {
    /// `C(r)`, averaged over all origins, in the kernel grid's site order.
    pub real_space: Vec<f64>,
    /// `S^zz(q) = sum_r exp(i q r) C(r)`, in the kernel's momentum order.
    pub structure_factor: Vec<f64>,
}

/// Fermionic sign and complex phase of one worldline configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoupledWeight {
    /// `sum_l ln |T_l(k_{l+1}, k_l)|` over both spins.
    pub log_modulus: f64,
    /// Product of transfer elements divided by the sampled link magnitudes.
    /// A forbidden path contributes zero even when sampled via the floor.
    pub phase: C64,
    /// `(-1)^(N - c(sigma))` for the sampled closure permutation.
    pub parity: f64,
}

impl CoupledWeight {
    /// `parity * phase`, the factor the reweighted estimator needs.
    ///
    /// Observables are averaged over a run as `sum_i s_i O_i / sum_i s_i`
    /// with `s_i = signed_phase()`, the sign reweighting of Kong et al.
    /// Eq. (21). `O_i` must be a functional of the sampled worldline;
    /// momentum occupations come from
    /// [`CoupledWorldlineSampler::momentum_histogram`], and
    /// [`Self::signed_phase`] is zero-mean when the phase cancels, which is
    /// what [`phase_amplification`] measures.
    pub fn signed_phase(&self) -> C64 {
        self.phase.scale(self.parity)
    }
}

/// Variance amplification of a phase-quenched estimator.
///
/// A coupled run samples `|w|` and carries the phase (and permutation parity)
/// separately, so the reweighted mean `sum_i s_i O_i / sum_i s_i` costs
/// `1/|<s>|^2` times the variance of the same estimator on the modulus
/// distribution. `modulus` is `|<s>|`, the magnitude of
/// [`CoupledWorldlineSampler::average_phase`]; a vanishing average phase gives
/// an infinite amplification.
pub fn phase_amplification(modulus: f64) -> f64 {
    if modulus <= 0.0 {
        f64::INFINITY
    } else {
        1.0 / (modulus * modulus)
    }
}

/// Raw sweeps a reweighted run needs to resolve a relative signal at a given
/// confidence.
///
/// With `N` raw samples the reweighted estimator has relative standard error
/// `1 / (|<s>| sqrt(N))` against the intrinsic spread of the observable, so
/// reaching a relative signal `relative_signal` at `sigma` standard errors
/// costs
///
/// ```text
/// N = sigma^2 / (|<s>|^2 relative_signal^2).
/// ```
///
/// This is the cost formula F3-W1 reports: everything the sampler can do is
/// already in `|<s>|`, and `|<s>|` is a property of the Matsubara
/// cancellation, not of the arithmetic. See `tests/fermion_fft_coupled.rs` for
/// the measured scaling of `ln|<s>|`.
pub fn samples_for_sigma(modulus: f64, relative_signal: f64, sigma: f64) -> f64 {
    if modulus <= 0.0 || relative_signal <= 0.0 || sigma <= 0.0 {
        f64::INFINITY
    } else {
        sigma * sigma / (modulus * modulus * relative_signal * relative_signal)
    }
}

/// [`samples_for_sigma`] at three standard errors and a unit relative signal.
pub fn samples_for_three_sigma(modulus: f64) -> f64 {
    samples_for_sigma(modulus, 1.0, 3.0)
}

/// Counters of one [`CoupledWorldlineSampler::sweep`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CoupledSweepReport {
    /// Permutation cycles whose worldlines were resampled.
    pub cycles: u64,
    /// Field flips accepted.
    pub field_accepted: u64,
    /// Field flips proposed.
    pub field_proposed: u64,
    /// Closure-permutation moves accepted.
    pub permutation_accepted: u64,
    /// Closure-permutation moves proposed.
    pub permutation_proposed: u64,
    /// Whole-loop momentum shifts accepted.
    pub shift_accepted: u64,
    /// Whole-loop momentum shifts proposed.
    pub shift_proposed: u64,
}

/// Draw one index from an unnormalised non-negative weight table.
fn draw_weighted(weights: &[f64], total: f64, rng: &mut impl Rng) -> usize {
    let target = rng.random::<f64>() * total;
    let mut cumulative = 0.0;
    for (index, weight) in weights.iter().enumerate() {
        cumulative += weight;
        if cumulative > target {
            return index;
        }
    }
    weights
        .iter()
        .rposition(|&w| w > 0.0)
        .unwrap_or(weights.len() - 1)
}

/// Determinant-free worldline sampler for the *canonical* sector, with the
/// permutation cycles of the antisymmetrised weight resolved explicitly.
///
/// # Permutation sectors and the modulus target
///
/// The canonical weight of `N` particles is the cycle expansion
///
/// ```text
/// e_N(T) = (1/N!) sum_{sigma in S_N} (-1)^(N - c(sigma)) prod_{cycles c} tr(T^|c|)
/// ```
///
/// a sum over permutation sectors. [`WorldlineSampler`] keeps `N` *labelled*
/// worldlines with the identity closure only, so it sums the identity term
/// alone: per spin its target is `(tr T)^N` instead of `e_N`. On the four-site
/// ring at half filling the transposition sector carries the `-tr(T^2)` piece,
/// so this is not a small correction.
///
/// Two further differences matter for correctness:
///
/// * the cycle update uses dense forward-backward messages of the entrywise
///   modulus kernel with the same numerical link floor as the closure moves.
///   [`FourierKernel::sample_segment`] uses FFTs for identity-closure segments.
/// * the fermionic sign is never folded into an acceptance ratio. The chain
///   samples `|w|`; the sign rides on [`CoupledWeight::parity`] and the phase on
///   [`CoupledWeight::phase`], and observables are estimated by the ratio
///   `sum O w / sum w`. That keeps the sampler exact and puts the sign problem
///   where it belongs: in the variance, not in a biased acceptance test.
///
/// # Sampling scheme
///
/// * *Worldlines*: each permutation cycle is a single closed loop threading
///   `cycle.len() * slices` nodes. One node is held fixed and the rest are
///   resampled by forward-backward sampling against `prod_l |T_l|`, i.e. an
///   exact Gibbs step for the modulus target. The fixed node rotates by one
///   slice per sweep so that every slice moves.
/// * *Fields*: single-site Metropolis on the same modulus target. A flip only
///   changes the transform of its own slice, so the ratio costs `O(N)` links
///   plus one slice refresh.
/// * *Permutation*: transposition Metropolis. Only the two closure links of the
///   swapped particles change.
///
/// # Cost
///
/// `O(L V^2)` per worldline cycle and sweep, `O(L V^2)` for the field sweep
/// (dominated by slice refreshes), with `V` momenta and `L` slices. No
/// determinant and no matrix inverse is ever formed.
#[derive(Debug, Clone)]
pub struct CoupledWorldlineSampler {
    kernel: FourierKernel,
    fields: Vec<i8>,
    /// `momenta[(spin * particles + particle) * slices + slice]`.
    momenta: Vec<Vec<usize>>,
    /// `image[spin * particles + particle]` is the particle whose slice-zero
    /// value the closing link of `particle` lands on.
    image: Vec<usize>,
    particles: usize,
    field_update: FieldUpdate,
    /// Chain nodes `(particle, slice)` of the cycle being resampled.
    nodes: Vec<(usize, usize)>,
    block_links: Option<usize>,
    // Reuse momentum differences across slices in the dense conditional.
    differences: Vec<usize>,
    sweeps: u64,
    phase_sum: C64,
    phase_count: u64,
}

mod mc;
mod strict;
pub use mc::{resolved_ratio, try_resolved_ratio, RatioError, RingRun};

impl CoupledWorldlineSampler {
    /// Build a sampler with random fields, random momenta and the identity
    /// closure permutation. A kernel cloned from a strict sampler starts
    /// with one random constant momentum per line to stay on support.
    pub fn new(
        kernel: FourierKernel,
        particles: usize,
        field_update: FieldUpdate,
        rng: &mut impl Rng,
    ) -> Result<Self, FftError> {
        let sites = kernel.site_count();
        if particles == 0 || particles > sites {
            return Err(FftError::InvalidParameter {
                reason: format!("particle number {particles} must lie in 1..={sites}"),
            });
        }
        let slices = kernel.slices();
        let fields: Vec<i8> = (0..slices * sites)
            .map(|_| if rng.random::<bool>() { 1 } else { -1 })
            .collect();
        let momenta: Vec<Vec<usize>> = (0..SPINS * particles)
            .map(|_| {
                if kernel.support.is_some() {
                    vec![rng.random_range(0..sites); slices]
                } else {
                    (0..slices).map(|_| rng.random_range(0..sites)).collect()
                }
            })
            .collect();
        let image: Vec<usize> = (0..SPINS)
            .flat_map(|_| (0..particles).collect::<Vec<_>>())
            .collect();
        let mut kernel = kernel;
        kernel.set_fields(&fields)?;
        Ok(Self {
            kernel,
            fields,
            momenta,
            image,
            particles,
            field_update,
            nodes: Vec::new(),
            block_links: None,
            differences: Vec::new(),
            sweeps: 0,
            phase_sum: C64::default(),
            phase_count: 0,
        })
    }

    /// Underlying kernel.
    pub const fn kernel(&self) -> &FourierKernel {
        &self.kernel
    }

    /// Mutable access, e.g. to change the temperature or the potential.
    pub const fn kernel_mut(&mut self) -> &mut FourierKernel {
        &mut self.kernel
    }

    /// Auxiliary fields, row-major `slice * sites + site`.
    pub fn fields(&self) -> &[i8] {
        &self.fields
    }

    /// Worldlines of one spin: `momenta()[particle][slice]`.
    pub fn momenta(&self, spin: usize) -> &[Vec<usize>] {
        let base = spin * self.particles;
        &self.momenta[base..base + self.particles]
    }

    /// Closure permutation of one spin: particle `p` closes onto
    /// `momenta()[image()[p]][0]`.
    pub fn image(&self, spin: usize) -> &[usize] {
        let base = spin * self.particles;
        &self.image[base..base + self.particles]
    }

    /// Particles per spin.
    pub const fn particles(&self) -> usize {
        self.particles
    }

    /// Active field update strategy.
    pub const fn field_update(&self) -> FieldUpdate {
        self.field_update
    }

    /// Number of sweeps that contributed to [`Self::average_phase`].
    pub const fn phase_samples(&self) -> u64 {
        self.phase_count
    }

    /// Mean sampled `parity * phase`. Its modulus is the fraction of
    /// configurations that survive sign and phase cancellation, i.e. the
    /// reweighting efficiency of the estimator.
    pub fn average_phase(&self) -> C64 {
        if self.phase_count == 0 {
            C64::default()
        } else {
            self.phase_sum.scale(1.0 / self.phase_count as f64)
        }
    }

    /// Momentum occupation `n_k` of one spin on the *modulus* measure: the
    /// fraction of imaginary time each worldline spends in each momentum
    /// state. Inserting `n_k` is the same on every slice by cyclicity, so
    /// averaging over slices is exact and costs nothing beyond the
    /// configuration itself.
    ///
    /// Like [`WorldlineSampler::momentum_histogram`] the entries sum to
    /// `particles` and are not Pauli bounded. This is the numerator of the
    /// reweighted estimator: average it with [`CoupledWeight::signed_phase`]
    /// and divide by the mean phase. Only that reweighted result estimates the
    /// canonical `n_k` of Kong et al. Eq. (22).
    pub fn momentum_histogram(&self, spin: usize) -> Vec<f64> {
        let sites = self.kernel.site_count();
        let mut histogram = vec![0.0; sites];
        for particle in 0..self.particles {
            for &momentum in &self.momenta[spin * self.particles + particle] {
                histogram[momentum] += 1.0;
            }
        }
        let samples = self.kernel.slices() as f64;
        for value in &mut histogram {
            *value /= samples;
        }
        histogram
    }

    /// Samples of Kong et al. Eq. (23) for the repulsive Hirsch decomposition.
    ///
    /// Average over the joint field/worldline ensemble with
    /// [`CoupledWeight::signed_phase`]. The auxiliary-field identity requires
    /// summation over the fields, so repeated measurements at a single fixed
    /// field do not give its equal-time spin correlations.
    ///
    /// At distinct sites on the same potential slice, `s_i s_j / tanh(lambda)^2`
    /// represents `(n_up - n_down)_i (n_up - n_down)_j` after summing the fields.
    /// The contact term instead differentiates the potential slice in `lambda`,
    /// because `m tanh(lambda m) = m^2 tanh(lambda)` for `m = n_up - n_down`.
    /// The derivative acts on the Hirsch kernel with the field-independent
    /// prefactor omitted, as in the sampler's configuration weight.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::InvalidParameter`] at vanishing Hirsch coupling.
    pub fn spin_correlations(&self) -> Result<SpinCorrelations, FftError> {
        let mut structure_factor = vec![0.0; self.kernel.site_count()];
        self.fill_spin_structure_factors(0, &mut structure_factor)?;
        let mut spatial: Vec<_> = structure_factor.iter().copied().map(C64::real).collect();
        self.kernel.grid().inverse_transform(&mut spatial);
        Ok(SpinCorrelations {
            real_space: spatial.into_iter().map(|value| value.re).collect(),
            structure_factor,
        })
    }

    /// Sample the longitudinal structure factor at one momentum grid index.
    ///
    /// Uses the same reweighting and joint Hirsch ensemble as
    /// [`Self::spin_correlations`], with no inverse spatial transform.
    ///
    /// # Errors
    ///
    /// Returns [`FftError::InvalidParameter`] for a momentum outside the grid
    /// or at vanishing Hirsch coupling.
    pub fn spin_structure_factor_z(&self, momentum: usize) -> Result<f64, FftError> {
        if momentum >= self.kernel.site_count() {
            return Err(FftError::InvalidParameter {
                reason: format!("spin structure factor momentum {momentum} is outside the grid"),
            });
        }
        let mut factor = [0.0];
        self.fill_spin_structure_factors(momentum, &mut factor)?;
        Ok(factor[0])
    }

    fn fill_spin_structure_factors(
        &self,
        first: usize,
        factors: &mut [f64],
    ) -> Result<(), FftError> {
        let lambda = self.kernel.lambda();
        let tanh = lambda.tanh();
        if tanh == 0.0 {
            return Err(FftError::InvalidParameter {
                reason: "Hirsch spin correlations require positive interaction".to_owned(),
            });
        }

        let sites = self.kernel.site_count();
        let slices = self.kernel.slices();
        let inverse_sinh = lambda.sinh().recip();
        let off_diagonal_rate = tanh.recip();
        let mut contact = 0.0;
        for (slice, fields) in self.fields.chunks_exact(sites).enumerate() {
            let field_sum: f64 = fields.iter().map(|&field| f64::from(field)).sum();
            // For q != 0, W_hat(up, q) = sinh(lambda) s_hat(q). Reuse the
            // slice's potential transform and omit its uniform component.
            let potential = self.kernel.potential_transform(slice, SPIN_UP);
            for (offset, power) in factors.iter_mut().enumerate() {
                let momentum = first + offset;
                let magnitude = if momentum == 0 {
                    field_sum
                } else {
                    potential[momentum].scale(inverse_sinh).abs()
                };
                *power += magnitude * magnitude;
            }

            for spin in 0..SPINS {
                let sigma = if spin == SPIN_UP { 1.0 } else { -1.0 };
                let mean = sigma * field_sum / sites as f64;
                // d_lambda T / T. Off diagonal, T and its derivative both
                // vanish on the same links; this form avoids division by T.
                // A uniform field gives exactly +/-1 even when tanh rounds
                // to one and the general expression would divide by zero.
                let diagonal_rate = if field_sum.abs() == sites as f64 {
                    mean
                } else {
                    (tanh + mean) / (1.0 + tanh * mean)
                };
                for particle in 0..self.particles {
                    contact += if self.link_destination(spin, particle, slice)
                        == self.momentum_at(spin, particle, slice)
                    {
                        diagonal_rate
                    } else {
                        off_diagonal_rate
                    };
                }
            }
        }

        let volume = sites as f64 * slices as f64;
        let onsite = contact / (4.0 * volume * tanh);
        // Remove the field self-correlation s_i^2 = 1 and insert the physical
        // contact term, whose Fourier transform is constant in momentum.
        for factor in factors {
            *factor = (*factor / volume - 1.0) / (4.0 * tanh * tanh) + onsite;
        }
        Ok(())
    }

    /// Momentum at `(particle, slice)` of `spin`.
    fn momentum_at(&self, spin: usize, particle: usize, slice: usize) -> usize {
        self.momenta[spin * self.particles + particle][slice]
    }

    fn set_momentum(&mut self, spin: usize, particle: usize, slice: usize, value: usize) {
        self.momenta[spin * self.particles + particle][slice] = value;
    }

    /// Slice-zero value of the particle that the closing link of `particle`
    /// lands on.
    fn closure_target(&self, spin: usize, particle: usize) -> usize {
        let landing = self.image[spin * self.particles + particle];
        self.momenta[spin * self.particles + landing][0]
    }

    /// The next momentum, taking the sampled permutation at the closing link.
    fn link_destination(&self, spin: usize, particle: usize, slice: usize) -> usize {
        if slice + 1 == self.kernel.slices() {
            self.closure_target(spin, particle)
        } else {
            self.momentum_at(spin, particle, slice + 1)
        }
    }

    /// Modulus of the transfer element leaving `(particle, slice)`.
    fn link_modulus(&self, spin: usize, particle: usize, slice: usize) -> f64 {
        let source = self.momentum_at(spin, particle, slice);
        let destination = self.link_destination(spin, particle, slice);
        self.kernel
            .modulus_element(slice, spin, destination, source)
            .max(if self.kernel.support.is_some() {
                0.0
            } else {
                WEIGHT_FLOOR
            })
    }

    /// Complex transfer element leaving `(particle, slice)`.
    fn link_element(&self, spin: usize, particle: usize, slice: usize) -> C64 {
        let source = self.momentum_at(spin, particle, slice);
        let destination = self.link_destination(spin, particle, slice);
        self.kernel.element(slice, spin, destination, source)
    }

    /// `sum_l ln |T_l|` over the links that leave `slice`, both spins.
    fn slice_log_modulus(&self, slice: usize) -> f64 {
        let mut total = 0.0;
        for spin in 0..SPINS {
            for particle in 0..self.particles {
                total += self.link_modulus(spin, particle, slice).ln();
            }
        }
        total
    }

    /// log modulus of the full configuration weight.
    pub fn log_modulus(&self) -> f64 {
        let mut total = 0.0;
        for slice in 0..self.kernel.slices() {
            total += self.slice_log_modulus(slice);
        }
        total
    }

    /// `(-1)^(N - c(sigma))` of the sampled closure permutation, both spins.
    pub fn parity(&self) -> f64 {
        let mut parity = 1.0;
        for spin in 0..SPINS {
            let mut seen = vec![false; self.particles];
            let mut cycles = 0;
            for start in 0..self.particles {
                if seen[start] {
                    continue;
                }
                cycles += 1;
                let mut node = start;
                while !seen[node] {
                    seen[node] = true;
                    node = self.image[spin * self.particles + node];
                }
            }
            if (self.particles - cycles) % 2 == 1 {
                parity = -parity;
            }
        }
        parity
    }

    /// Phase and parity of the sampled configuration.
    pub fn configuration_weight(&self) -> CoupledWeight {
        let mut log_modulus = 0.0;
        let mut phase = C64::real(1.0);
        for spin in 0..SPINS {
            for particle in 0..self.particles {
                for slice in 0..self.kernel.slices() {
                    let element = self.link_element(spin, particle, slice);
                    let sampled = if self.kernel.support.is_some() {
                        element.abs()
                    } else {
                        element.abs().max(WEIGHT_FLOOR)
                    };
                    log_modulus += sampled.ln();
                    phase = phase * element.scale(sampled.recip());
                }
            }
        }
        CoupledWeight {
            log_modulus,
            phase,
            parity: self.parity(),
        }
    }

    /// Reweighting factor after exact cancellation at same-spin coincidences.
    ///
    /// At the earliest slice with equal momenta, choose the first colliding
    /// pair in label order. Exchange the two tails after that slice, including
    /// their closure images. This involution preserves the first collision and
    /// the multiset of links on every slice, but reverses permutation parity.
    /// Thus the pair contributes zero to both sums for link-symmetric
    /// observables such as momentum histograms and the Hirsch spin estimator.
    ///
    /// Use this factor in **both** sums, never for tagged-line observables or
    /// fixed permutations. A run with no surviving samples is unresolved.
    pub fn exchange_paired_phase(&self) -> C64 {
        let mut seen = vec![false; self.kernel.site_count()];
        for slice in 0..self.kernel.slices() {
            for spin in 0..SPINS {
                seen.fill(false);
                for path in self.momenta(spin) {
                    if seen[path[slice]] {
                        return C64::default();
                    }
                    seen[path[slice]] = true;
                }
            }
        }
        self.configuration_weight().signed_phase()
    }

    /// Replace the sampled state wholesale: auxiliary fields, worldlines of both
    /// spins and the closure permutation.
    ///
    /// This is the hook validation needs: it lets a caller put the sampler on an
    /// explicitly enumerated configuration and read back
    /// [`Self::configuration_weight`], so the weight formula can be checked
    /// against an exact enumeration instead of against another Monte Carlo.
    pub fn set_configuration(
        &mut self,
        fields: &[i8],
        momenta: &[Vec<usize>],
        image: &[usize],
    ) -> Result<(), FftError> {
        let sites = self.kernel.site_count();
        let slices = self.kernel.slices();
        if fields.len() != slices * sites {
            return Err(FftError::InvalidParameter {
                reason: format!(
                    "expected {} field values, got {}",
                    slices * sites,
                    fields.len()
                ),
            });
        }
        if momenta.len() != SPINS * self.particles {
            return Err(FftError::InvalidParameter {
                reason: format!(
                    "expected {} worldlines, got {}",
                    SPINS * self.particles,
                    momenta.len()
                ),
            });
        }
        for worldline in momenta {
            if worldline.len() != slices {
                return Err(FftError::InvalidParameter {
                    reason: format!("expected {slices} slice values, got {}", worldline.len()),
                });
            }
            if let Some(momentum) = worldline.iter().find(|value| **value >= sites) {
                return Err(FftError::InvalidParameter {
                    reason: format!("momentum {momentum} is outside 0..{sites}"),
                });
            }
        }
        if image.len() != SPINS * self.particles {
            return Err(FftError::InvalidParameter {
                reason: format!(
                    "expected {} closure entries, got {}",
                    SPINS * self.particles,
                    image.len()
                ),
            });
        }
        let mut seen = vec![false; self.particles];
        for spin in 0..SPINS {
            seen.iter_mut().for_each(|flag| *flag = false);
            for particle in 0..self.particles {
                let target = image[spin * self.particles + particle];
                if target >= self.particles || seen[target] {
                    return Err(FftError::InvalidParameter {
                        reason: "the closure must be a permutation of the particles".to_string(),
                    });
                }
                seen[target] = true;
            }
        }
        if let Some(support) = &self.kernel.support {
            support.check(self.kernel.grid(), fields, momenta, image)?;
        }
        if self.fields != fields {
            self.kernel.set_fields(fields)?;
            self.fields.clear();
            self.fields.extend_from_slice(fields);
        }
        self.momenta = momenta.to_vec();
        self.image = image.to_vec();
        Ok(())
    }

    /// Split permutation loops into fixed-endpoint bridges of this many links.
    /// Boundaries rotate with the sweep anchor. `None` restores whole cycles.
    /// Require equal blocks per line so no short remainder stays pinned.
    pub fn set_block_links(&mut self, links: Option<usize>) -> Result<(), FftError> {
        if links.is_some_and(|n| n < 2 || !self.kernel.slices().is_multiple_of(n)) {
            return Err(FftError::InvalidParameter {
                reason: "FFBS block length must be at least two and divide the slice count".into(),
            });
        }
        self.block_links = links;
        Ok(())
    }

    /// One sweep: field pass, one Gibbs pass over every permutation cycle, then
    /// the closure-permutation pass.
    pub fn sweep(&mut self, rng: &mut impl Rng) -> CoupledSweepReport {
        let mut report = CoupledSweepReport::default();
        match self.field_update {
            FieldUpdate::Fixed => {}
            FieldUpdate::Metropolis => self.metropolis_field_sweep(rng, &mut report),
            FieldUpdate::Gibbs => {
                let sites = self.kernel.site_count();
                report.field_proposed = (self.kernel.slices() * sites) as u64;
                report.field_accepted = self.gibbs_field_sweep(rng);
            }
        }
        let anchor = (self.sweeps as usize) % self.kernel.slices();
        let mut cycle = Vec::new();
        for spin in 0..SPINS {
            let mut seen = vec![false; self.particles];
            for start in 0..self.particles {
                if seen[start] {
                    continue;
                }
                cycle.clear();
                let mut node = start;
                while !seen[node] {
                    seen[node] = true;
                    cycle.push(node);
                    node = self.image[spin * self.particles + node];
                }
                self.resample_cycle(spin, &cycle, anchor, rng);
                self.metropolis_cycle_shift(spin, &cycle, rng, &mut report);
                report.cycles += 1;
            }
        }
        self.metropolis_permutation_sweep(rng, &mut report);
        self.sweeps += 1;
        let weight = self.configuration_weight();
        self.phase_sum += weight.signed_phase();
        self.phase_count += 1;
        report
    }

    /// Exact Gibbs step for the modulus target on one closed worldline loop.
    ///
    /// `cycle` lists the particles of one permutation cycle in loop order; the
    /// loop runs `(p0, anchor..L-1), (p1, 0..L-1), ..., (p0, 0..anchor-1)`, so
    /// the link leaving the last slice of a particle is the closing link onto
    /// the next particle's slice zero. Node zero is held fixed.
    fn resample_cycle(&mut self, spin: usize, cycle: &[usize], anchor: usize, rng: &mut impl Rng) {
        let slices = self.kernel.slices();
        let sites = self.kernel.grid().site_count();
        let length = cycle.len() * slices;
        self.nodes.clear();
        for (index, particle) in cycle.iter().enumerate() {
            let first = if index == 0 { anchor } else { 0 };
            let count = if index == 0 { slices - anchor } else { slices };
            for offset in 0..count {
                self.nodes.push((*particle, (first + offset) % slices));
            }
        }
        for offset in 0..anchor {
            self.nodes.push((cycle[0], offset));
        }
        debug_assert_eq!(self.nodes.len(), length);
        if length == 1 {
            return;
        }
        // Cap the lookup at the largest paper lattice (8 MiB on 64-bit).
        if sites <= 1024 && self.differences.is_empty() {
            self.differences = (0..sites * sites)
                .map(|i| self.kernel.grid().difference(i / sites, i % sites))
                .collect();
        }
        self.nodes.push(self.nodes[0]);
        let links = self.block_links.unwrap_or(length);
        let mut forward = vec![0.0; links * sites];
        let mut weights = vec![0.0; sites];
        for start in (0..length).step_by(links) {
            if self.kernel.support.is_some() {
                self.strict_bridge(spin, start, &mut forward, &mut weights, rng);
            } else {
                self.resample_bridge(spin, start, &mut forward, &mut weights, rng);
            }
        }
    }

    fn resample_bridge(
        &mut self,
        spin: usize,
        start: usize,
        forward: &mut [f64],
        weights: &mut [f64],
        rng: &mut impl Rng,
    ) {
        let sites = weights.len();
        let length = forward.len() / sites;
        let (particle, slice) = self.nodes[start];
        forward[..sites].fill(0.0);
        forward[self.momentum_at(spin, particle, slice)] = 1.0;
        for step in 1..length {
            let slice = self.nodes[start + step - 1].1;
            let (past, remaining) = forward.split_at_mut(step * sites);
            let previous = &past[(step - 1) * sites..];
            let next = &mut remaining[..sites];
            let transform = self.kernel.potential_transform(slice, spin);
            for (magnitude, element) in weights.iter_mut().zip(transform) {
                *magnitude = element.abs();
            }
            let half = &self.kernel.half_kinetic;
            for (destination, weight) in next.iter_mut().enumerate() {
                *weight = previous
                    .iter()
                    .enumerate()
                    .map(|(momentum, message)| {
                        let q = if self.differences.is_empty() {
                            self.kernel.grid().difference(destination, momentum)
                        } else {
                            self.differences[destination * sites + momentum]
                        };
                        let link = weights[q] * half[destination] * half[momentum] / sites as f64;
                        link.max(WEIGHT_FLOOR) * message
                    })
                    .sum();
            }
            // A common scale cancels in each backward conditional. Without
            // rescaling, an entire cycle can overflow or underflow even when
            // every individual link is well-conditioned.
            let scale = next.iter().copied().fold(0.0, f64::max);
            for weight in next {
                *weight /= scale;
            }
        }
        // The right endpoint may be on a different particle after closure.
        let (right, end) = self.nodes[start + length];
        let mut next_value = self.momentum_at(spin, right, end);
        for step in (1..length).rev() {
            let (particle, slice) = self.nodes[start + step];
            let mut total = 0.0;
            for (momentum, weight) in weights.iter_mut().enumerate() {
                *weight = forward[step * sites + momentum]
                    * self
                        .kernel
                        .modulus_element(slice, spin, next_value, momentum)
                        .max(WEIGHT_FLOOR);
                total += *weight;
            }
            next_value = draw_weighted(weights, total, rng);
            self.set_momentum(spin, particle, slice, next_value);
        }
    }

    /// Gibbs pass over the auxiliary fields of the permutation-resolved
    /// momentum-space modulus target.
    ///
    /// The closing link of the last slice lands on the closure target, so the
    /// links handed to [`FourierKernel::field_gibbs_probability`] follow the
    /// permutation. Returns the number of fields that changed.
    pub fn gibbs_field_sweep(&mut self, rng: &mut impl Rng) -> u64 {
        let slices = self.kernel.slices();
        let sites = self.kernel.site_count();
        let mut links: Vec<(usize, usize, usize)> = Vec::with_capacity(SPINS * self.particles);
        let mut changed = 0;
        for slice in 0..slices {
            for site in 0..sites {
                links.clear();
                for spin in 0..SPINS {
                    for particle in 0..self.particles {
                        let source = self.momentum_at(spin, particle, slice);
                        let destination = if slice + 1 == slices {
                            self.closure_target(spin, particle)
                        } else {
                            self.momentum_at(spin, particle, slice + 1)
                        };
                        links.push((spin, destination, source));
                    }
                }
                let probability = self.kernel.field_gibbs_probability(slice, site, &links);
                let value: i8 = if rng.random::<f64>() < probability {
                    1
                } else {
                    -1
                };
                let index = slice * sites + site;
                if self.fields[index] != value {
                    self.fields[index] = value;
                    self.kernel.refresh_slice(slice, &self.fields);
                    changed += 1;
                }
            }
        }
        changed
    }

    /// Single-site Metropolis pass on the modulus target.
    fn metropolis_field_sweep(&mut self, rng: &mut impl Rng, report: &mut CoupledSweepReport) {
        let slices = self.kernel.slices();
        let sites = self.kernel.grid().site_count();
        for slice in 0..slices {
            for site in 0..sites {
                let index = slice * sites + site;
                let current = self.fields[index];
                let before = self.slice_log_modulus(slice);
                self.fields[index] = -current;
                self.kernel.refresh_slice(slice, &self.fields);
                let after = self.slice_log_modulus(slice);
                report.field_proposed += 1;
                if (after - before).min(0.0).exp() > rng.random::<f64>() {
                    report.field_accepted += 1;
                } else {
                    self.fields[index] = current;
                    self.kernel.refresh_slice(slice, &self.fields);
                }
            }
        }
    }

    /// Uniform momentum shift of every worldline in one permutation cycle.
    ///
    /// A single-site Gibbs step cannot leave a momentum sector when the kernel is
    /// (nearly) diagonal: at `U = 0` the kernel *is* diagonal, so every
    /// conditional collapses to a delta and the worldlines would stay frozen at
    /// their initial momenta forever. Shifting a whole closed loop at once is a
    /// symmetric proposal, so the Metropolis ratio is just the modulus ratio of
    /// the moved links, and it restores ergodicity in the free limit.
    fn metropolis_cycle_shift(
        &mut self,
        spin: usize,
        cycle: &[usize],
        rng: &mut impl Rng,
        report: &mut CoupledSweepReport,
    ) {
        let sites = self.kernel.site_count();
        if sites < 2 {
            return;
        }
        let shift = rng.random_range(1..sites);
        let before = self.log_modulus();
        for particle in cycle {
            let index = spin * self.particles + particle;
            for momentum in &mut self.momenta[index] {
                *momentum = (*momentum + shift) % sites;
            }
        }
        let after = self.log_modulus();
        report.shift_proposed += 1;
        if (after - before).min(0.0).exp() > rng.random::<f64>() {
            report.shift_accepted += 1;
            return;
        }
        for particle in cycle {
            let index = spin * self.particles + particle;
            for momentum in &mut self.momenta[index] {
                *momentum = (*momentum + sites - shift) % sites;
            }
        }
    }

    /// Transposition Metropolis on the closure permutation. Only the two closing
    /// links of the swapped particles change, so the ratio is `O(1)`.
    fn metropolis_permutation_sweep(
        &mut self,
        rng: &mut impl Rng,
        report: &mut CoupledSweepReport,
    ) {
        let slices = self.kernel.slices();
        if self.particles < 2 {
            return;
        }
        for spin in 0..SPINS {
            for particle in 0..self.particles {
                let other = rng.random_range(0..self.particles);
                if other == particle {
                    continue;
                }
                let base = spin * self.particles;
                let before = self.link_modulus(spin, particle, slices - 1).ln()
                    + self.link_modulus(spin, other, slices - 1).ln();
                self.image.swap(base + particle, base + other);
                let after = self.link_modulus(spin, particle, slices - 1).ln()
                    + self.link_modulus(spin, other, slices - 1).ln();
                report.permutation_proposed += 1;
                if (after - before).min(0.0).exp() > rng.random::<f64>() {
                    report.permutation_accepted += 1;
                } else {
                    self.image.swap(base + particle, base + other);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::CsrGraph;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    fn sigma(spin: usize) -> f64 {
        if spin == SPIN_UP {
            1.0
        } else {
            -1.0
        }
    }

    fn chain_model(
        sites: usize,
        interaction: f64,
        mu: f64,
        beta: f64,
        slices: usize,
    ) -> HubbardModel {
        HubbardModel::new(
            CsrGraph::chain(sites, true).expect("graph"),
            1.0,
            interaction,
            mu,
            beta,
            slices,
        )
        .expect("model")
    }

    fn square_model(
        width: usize,
        interaction: f64,
        mu: f64,
        beta: f64,
        slices: usize,
    ) -> HubbardModel {
        HubbardModel::new(
            CsrGraph::square(width, width, true).expect("graph"),
            1.0,
            interaction,
            mu,
            beta,
            slices,
        )
        .expect("model")
    }

    /// Direct `O(N^2)` DFT with the same convention as [`MomentumGrid`].
    fn direct_transform(grid: &MomentumGrid, data: &[C64], inverse: bool) -> Vec<C64> {
        let sites = grid.site_count();
        let sign = if inverse { 1.0 } else { -1.0 };
        let scale = if inverse { 1.0 / sites as f64 } else { 1.0 };
        (0..sites)
            .map(|quantum| {
                let mut sum = C64::default();
                for (position, value) in data.iter().enumerate() {
                    let mut angle = 0.0;
                    for axis in 0..grid.dims().len() {
                        let length = grid.dims()[axis];
                        let stride = grid.stride(axis);
                        let q = (quantum / stride) % length;
                        let p = (position / stride) % length;
                        angle += TAU * (q * p) as f64 / length as f64;
                    }
                    sum += *value * C64::exp_i(sign * angle);
                }
                sum.scale(scale)
            })
            .collect()
    }

    fn sample_data(grid: &MomentumGrid, seed: u64) -> Vec<C64> {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
        (0..grid.site_count())
            .map(|_| C64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect()
    }

    #[test]
    fn blocked_long_cycle_crosses_both_permutation_seams() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(219);
        let kernel =
            FourierKernel::new(MomentumGrid::chain(4).unwrap(), 0.0, 0.0, 20.0, 32.0, 1024)
                .unwrap();
        let mut sampler =
            CoupledWorldlineSampler::new(kernel, 2, FieldUpdate::Fixed, &mut rng).unwrap();
        let mut fields = vec![1; 4096];
        for slice in [0, 1023] {
            fields[4 * slice + 1] = -1;
            fields[4 * slice + 3] = -1;
        }
        let paths = vec![vec![0; 1024], vec![2; 1024], vec![0; 1024], vec![2; 1024]];
        sampler
            .set_configuration(&fields, &paths, &[1, 0, 1, 0])
            .unwrap();
        for invalid in [0, 1, 33] {
            assert!(sampler.set_block_links(Some(invalid)).is_err());
        }
        // Every bridge crossing the seam has different endpoints. Exactly one
        // of its two nonuniform links must switch, both with weight cosh*sinh.
        for links in [32, 64] {
            sampler.set_block_links(Some(links)).unwrap();
            for spin in 0..2 {
                let mut visits = [0; 2];
                for _ in 0..512 {
                    sampler.resample_cycle(spin, &[0, 1], 13, &mut rng);
                    for (i, path) in sampler.momenta(spin).iter().enumerate() {
                        assert_eq!(path[1..], paths[i][1..]);
                        assert!(matches!(path[0], 0 | 2));
                        visits[i] += usize::from(path[0] == 2);
                    }
                }
                println!("links={links} spin={spin} visits={visits:?}/512");
                for count in visits {
                    assert!((count as f64 - 256.0).abs() < 3.0 * 128.0_f64.sqrt());
                }
            }
        }
    }

    #[test]
    fn floored_forbidden_links_have_no_signed_contribution() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(218);
        let kernel =
            FourierKernel::new(MomentumGrid::chain(4).unwrap(), 1.0, 0.0, 0.0, 1.0, 2).unwrap();
        let mut sampler =
            CoupledWorldlineSampler::new(kernel, 1, FieldUpdate::Fixed, &mut rng).unwrap();
        sampler
            .set_configuration(&[1; 8], &[vec![0, 2], vec![0, 0]], &[0, 0])
            .unwrap();
        assert_eq!(sampler.configuration_weight().signed_phase().abs(), 0.0);
    }

    #[test]
    fn long_modulus_cycle_matches_the_two_link_conditional() {
        let sites = 4;
        let slices = 1024;
        let beta = 32.0;
        let interaction = 20.0;
        let kernel = FourierKernel::new(
            MomentumGrid::chain(sites).unwrap(),
            0.0,
            0.0,
            interaction,
            beta,
            slices,
        )
        .unwrap();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xae16);
        let mut sampler = CoupledWorldlineSampler::new(kernel, 1, FieldUpdate::Fixed, &mut rng)
            .expect("valid sampler");
        let mut fields = vec![1; slices * sites];
        for slice in [slices - 2, slices - 1] {
            for site in [1, 3] {
                fields[slice * sites + site] = -1;
            }
        }
        sampler
            .set_configuration(&fields, &vec![vec![0; slices]; SPINS], &[0, 0])
            .unwrap();

        // Uniform fields make all other links diagonal. On the last two
        // links the field alternates, giving weights cosh² λ for staying at
        // k=0 and sinh² λ for visiting k=π and coming back. The common
        // factors on the other 1022 links overflow for up and underflow for
        // down without the forward row rescaling.
        let cosh_squared = (beta * interaction / slices as f64).exp();
        let probability = (cosh_squared - 1.0) / (2.0 * cosh_squared - 1.0);
        let draws = 256;
        for spin in [SPIN_UP, SPIN_DOWN] {
            let mut visits = 0;
            for _ in 0..draws {
                sampler.resample_cycle(spin, &[0], 13, &mut rng);
                let path = &sampler.momenta(spin)[0];
                assert!(path[..slices - 1].iter().all(|&momentum| momentum == 0));
                match path[slices - 1] {
                    0 => {}
                    2 => visits += 1,
                    momentum => panic!("spurious momentum {momentum} for spin {spin}"),
                }
            }
            let frequency = f64::from(visits) / f64::from(draws);
            eprintln!("spin={spin} frequency={frequency} expected={probability}");
            assert!(
                (frequency - probability).abs() < 0.12,
                "spin={spin} frequency={frequency} expected={probability}"
            );
        }
    }

    #[test]
    fn transforms_match_the_direct_dft() {
        for grid in [
            MomentumGrid::chain(4).expect("chain"),
            MomentumGrid::chain(5).expect("odd chain"),
            MomentumGrid::chain(8).expect("chain"),
            MomentumGrid::square(4, 4).expect("square"),
            MomentumGrid::square(3, 4).expect("rectangle"),
        ] {
            let data = sample_data(&grid, 0xA11CE);
            for inverse in [false, true] {
                let mut work = data.clone();
                if inverse {
                    grid.inverse_transform(&mut work);
                } else {
                    grid.transform(&mut work);
                }
                let reference = direct_transform(&grid, &data, inverse);
                for (site, (value, expected)) in work.iter().zip(&reference).enumerate() {
                    assert!(
                        (value.re - expected.re).abs() < 1e-12
                            && (value.im - expected.im).abs() < 1e-12,
                        "{} dims {:?} inverse {inverse} site {site}: {value:?} vs {expected:?}",
                        grid.site_count(),
                        grid.dims()
                    );
                }
            }
        }
    }

    #[test]
    fn transforms_round_trip() {
        let grid = MomentumGrid::square(4, 4).expect("square");
        let data = sample_data(&grid, 7);
        let mut work = data.clone();
        grid.transform(&mut work);
        grid.inverse_transform(&mut work);
        for (value, expected) in work.iter().zip(&data) {
            assert!((value.re - expected.re).abs() < 1e-12);
            assert!((value.im - expected.im).abs() < 1e-12);
        }
    }

    /// The kernel rebuilt from `MomentumGrid` must reproduce the real-space
    /// slice propagator of the validated [`HubbardModel`]. This pins the
    /// dispersion, the sign of every plane wave, the `1/V`, and the weight
    /// convention in one shot.
    #[test]
    fn kernel_reproduces_the_model_slice_matrix() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x51CE);
        for (model, grid) in [
            (
                chain_model(4, 0.0, 0.0, 2.0, 4),
                MomentumGrid::chain(4).expect("chain"),
            ),
            (
                chain_model(4, 4.0, 0.3, 2.0, 4),
                MomentumGrid::chain(4).expect("chain"),
            ),
            (
                chain_model(8, 2.0, -0.2, 3.0, 5),
                MomentumGrid::chain(8).expect("chain"),
            ),
            (
                square_model(4, 4.0, 0.0, 2.0, 4),
                MomentumGrid::square(4, 4).expect("square"),
            ),
            (
                square_model(4, 0.0, 0.4, 2.0, 6),
                MomentumGrid::square(4, 4).expect("square"),
            ),
        ] {
            let mut kernel = FourierKernel::from_hubbard(&model, grid).expect("kernel");
            let fields: Vec<i8> = (0..model.field_count())
                .map(|_| if rng.random::<bool>() { 1 } else { -1 })
                .collect();
            kernel.set_fields(&fields).expect("fields");
            let sites = model.site_count();
            for slice in 0..model.slices() {
                for spin in 0..SPINS {
                    let expected = model.slice_matrix(sigma(spin), slice, &fields);
                    let actual = kernel.real_space_matrix(slice, spin);
                    for row in 0..sites {
                        for column in 0..sites {
                            let value = actual[row * sites + column];
                            let reference = expected[(row, column)];
                            assert!(
                                (value - reference).abs() < 1e-11,
                                "slice {slice} spin {spin} ({row},{column}): \
                                 {value} vs {reference} ({} sites)",
                                model.site_count()
                            );
                        }
                    }
                }
            }
        }
    }

    /// A graph that is not the matching torus must be rejected rather than
    /// silently describing a different model.
    #[test]
    fn non_matching_grid_is_rejected() {
        // `CsrGraph::chain(2, true)` puts weight 2 on its single bond but
        // `HubbardModel` ignores edge weights, so the model is a dimer while a
        // two-site momentum grid assumes eps = +-2t.
        let model = chain_model(2, 0.0, 0.0, 2.0, 4);
        let error = FourierKernel::from_hubbard(&model, MomentumGrid::chain(2).expect("grid"))
            .expect_err("the dimer must not match a two-site torus");
        assert!(matches!(error, FftError::GridModelMismatch { .. }));
        // `CsrGraph::square(2, 2, true)` is a four-cycle in the label order
        // 0-1-3-2, which is *not* a four-site ring in index order, so neither
        // tensor grid nor the ring grid may be accepted.
        let square = square_model(2, 1.0, 0.0, 2.0, 4);
        for grid in [
            MomentumGrid::square(2, 2).expect("square"),
            MomentumGrid::chain(4).expect("ring"),
        ] {
            assert!(
                FourierKernel::from_hubbard(&square, grid.clone()).is_err(),
                "a 2x2 periodic square must not match {:?}",
                grid.dims()
            );
        }
        // The matching graphs are the tensor tori of size 3 and larger.
        for (model, grid) in [
            (
                chain_model(4, 1.0, 0.0, 2.0, 4),
                MomentumGrid::chain(4).expect("ring"),
            ),
            (
                square_model(3, 1.0, 0.0, 2.0, 4),
                MomentumGrid::square(3, 3).expect("square"),
            ),
        ] {
            FourierKernel::from_hubbard(&model, grid).expect("matching torus");
        }
    }

    #[test]
    fn convolution_matches_the_dense_convolution() {
        let model = chain_model(8, 3.0, 0.1, 2.0, 5);
        let mut kernel =
            FourierKernel::from_hubbard(&model, MomentumGrid::chain(8).expect("chain"))
                .expect("kernel");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xC0DE);
        let fields: Vec<i8> = (0..model.field_count())
            .map(|_| if rng.random::<bool>() { 1 } else { -1 })
            .collect();
        kernel.set_fields(&fields).expect("fields");
        let sites = kernel.site_count();
        let input: Vec<C64> = (0..sites)
            .map(|_| C64::new(rng.random::<f64>(), rng.random::<f64>()))
            .collect();
        for slice in 0..kernel.slices() {
            for spin in 0..SPINS {
                let mut output = vec![C64::default(); sites];
                kernel.convolve(slice, spin, &input, &mut output);
                let reference = kernel.convolve_direct(slice, spin, &input);
                for (site, (value, expected)) in output.iter().zip(&reference).enumerate() {
                    assert!(
                        (value.re - expected.re).abs() < 1e-12
                            && (value.im - expected.im).abs() < 1e-12,
                        "slice {slice} spin {spin} site {site}: {value:?} vs {expected:?}"
                    );
                }
            }
        }
    }

    /// FFT path sums must equal the dense product of the kernel matrices.
    #[test]
    fn segment_propagator_matches_the_dense_product() {
        let model = chain_model(4, 4.0, 0.0, 2.0, 4);
        let mut kernel =
            FourierKernel::from_hubbard(&model, MomentumGrid::chain(4).expect("chain"))
                .expect("kernel");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xF00D);
        let fields: Vec<i8> = (0..model.field_count())
            .map(|_| if rng.random::<bool>() { 1 } else { -1 })
            .collect();
        kernel.set_fields(&fields).expect("fields");
        let sites = kernel.site_count();
        let slices = kernel.slices();
        let mut scratch = MessageScratch::new(sites, slices + 1);
        for spin in 0..SPINS {
            let mut product = vec![C64::default(); sites * sites];
            for site in 0..sites {
                product[site * sites + site] = C64::real(1.0);
            }
            for slice in 0..slices {
                let factor = kernel.matrix(slice, spin);
                let mut next = vec![C64::default(); sites * sites];
                for row in 0..sites {
                    for column in 0..sites {
                        let mut sum = C64::default();
                        for inner in 0..sites {
                            sum += factor[row * sites + inner] * product[inner * sites + column];
                        }
                        next[row * sites + column] = sum;
                    }
                }
                product = next;
            }
            let actual = kernel.propagator(spin, &mut scratch).expect("propagator");
            for row in 0..sites {
                for column in 0..sites {
                    let value = actual[row * sites + column];
                    let expected = product[row * sites + column];
                    assert!(
                        (value.re - expected.re).abs() < 1e-11
                            && (value.im - expected.im).abs() < 1e-11,
                        "spin {spin} ({row},{column}): {value:?} vs {expected:?}"
                    );
                }
            }
        }
    }

    /// The cycle expansion must reproduce the free-fermion canonical weight
    /// `sum_{k1<...<kN} prod e^{-beta eps}` exactly.
    #[test]
    fn free_sector_weight_matches_the_analytic_sum() {
        let beta = 2.0;
        let slices = 4;
        let model = chain_model(4, 0.0, 0.0, beta, slices);
        let mut kernel =
            FourierKernel::from_hubbard(&model, MomentumGrid::chain(4).expect("chain"))
                .expect("kernel");
        let fields = vec![1i8; model.field_count()];
        kernel.set_fields(&fields).expect("fields");
        let sites = kernel.site_count();
        let mut scratch = MessageScratch::new(sites, slices + 1);
        for particles in 1..=sites {
            let propagator = kernel
                .propagator(SPIN_UP, &mut scratch)
                .expect("propagator");
            let weight = canonical_sector_weight(&propagator, sites, particles).expect("weight");
            // Analytic canonical free-fermion weight: choose `particles` of the
            // site momenta and multiply exp(-beta eps).
            let energies: Vec<f64> = (0..sites)
                .map(|momentum| kernel.grid().dispersion(momentum, 1.0, 0.0))
                .collect();
            let mut expected = 0.0;
            for mask in 0u32..(1 << sites) {
                if mask.count_ones() as usize != particles {
                    continue;
                }
                let mut term = 1.0;
                for (momentum, energy) in energies.iter().enumerate() {
                    if mask >> momentum & 1 == 1 {
                        term *= (-beta * energy).exp();
                    }
                }
                expected += term;
            }
            // The cycle sum cancels catastrophically (see the printed
            // efficiency), so the tolerance is set relative to the summed
            // magnitude of the terms, which is the natural error scale.
            let tolerance = 1e-11 * weight.absolute.max(1.0);
            assert!(
                (weight.signed.re - expected).abs() <= tolerance
                    && weight.signed.im.abs() <= tolerance,
                "particles {particles}: {:?} vs {expected} (tolerance {tolerance:e})",
                weight.signed
            );
            // The canonical weight is the sum of cycle products with the
            // fermionic parity; for a single spin species at `U = 0` the
            // identity and swap sectors nearly cancel. Record, do not assert,
            // the cancellation: it is exactly the price the determinant-free
            // cycle sum pays.
            println!(
                "free sector particles {particles}: weight {expected:.6e}, \
                 cycle-expansion sign efficiency {:.4}",
                weight.sign_efficiency()
            );
        }
    }

    /// The half-filled two-particle sector weight must equal the sum of the
    /// `2x2` principal minors of the propagator, which is an independent
    /// evaluation of `e_2` (and must be positive, because it is the trace of a
    /// product of positive many-body operators in that sector).
    #[test]
    fn half_filled_sector_weight_matches_the_closed_form() {
        let beta = 2.0;
        let slices = 4;
        for (model, grid) in [
            (
                chain_model(4, 4.0, 0.0, beta, slices),
                MomentumGrid::chain(4).expect("chain"),
            ),
            (
                square_model(4, 4.0, 0.0, beta, slices),
                MomentumGrid::square(4, 4).expect("square"),
            ),
        ] {
            let mut kernel = FourierKernel::from_hubbard(&model, grid).expect("kernel");
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xBEEF);
            let fields: Vec<i8> = (0..model.field_count())
                .map(|_| if rng.random::<bool>() { 1 } else { -1 })
                .collect();
            kernel.set_fields(&fields).expect("fields");
            let sites = kernel.site_count();
            let mut scratch = MessageScratch::new(sites, slices + 1);
            let propagator = kernel
                .propagator(SPIN_UP, &mut scratch)
                .expect("propagator");
            let weight = canonical_sector_weight(&propagator, sites, 2).expect("weight");
            // `e_2 = sum_{i<j} (T_ii T_jj - T_ij T_ji)`: the definition, with no
            // permutation enumeration involved.
            let mut expected = C64::default();
            for first in 0..sites {
                for second in (first + 1)..sites {
                    let diagonal =
                        propagator[first * sites + first] * propagator[second * sites + second];
                    let exchange =
                        propagator[first * sites + second] * propagator[second * sites + first];
                    expected += diagonal - exchange;
                }
            }
            let scale = expected.re.abs().max(1.0);
            assert!(
                (weight.signed.re - expected.re).abs() <= 1e-9 * scale
                    && (weight.signed.im - expected.im).abs() <= 1e-9 * scale,
                "{} sites: {:?} vs {expected:?}",
                sites,
                weight.signed
            );
            assert!(
                weight.signed.re > 0.0,
                "the half-filled sector weight must be positive, got {:?}",
                weight.signed
            );
            println!(
                "{} sites, U = 4, beta = 2: e_2 = {:.6e}, \
                 cycle-expansion sign efficiency {:.4}",
                sites,
                weight.signed.re,
                weight.sign_efficiency()
            );
        }
    }

    /// Injected non-negative potential: `W(r) = 1 + 0.5 cos(2 pi r / L)` has a
    /// non-negative transform, so every kernel entry is non-negative and
    /// `sample_segment` must be an exact Gibbs step. Check the sampled block
    /// distribution against brute-force enumeration.
    #[test]
    fn block_sampling_is_exact_for_a_non_negative_kernel() {
        let slices = 3;
        let sites = 4;
        let model = chain_model(sites, 0.0, 0.0, 2.0, slices);
        let mut kernel =
            FourierKernel::from_hubbard(&model, MomentumGrid::chain(sites).expect("chain"))
                .expect("kernel");
        let weights: Vec<f64> = (0..sites)
            .map(|site| 1.0 + 0.5 * (TAU * site as f64 / sites as f64).cos())
            .collect();
        for slice in 0..slices {
            for spin in 0..SPINS {
                kernel
                    .set_potential_weight(slice, spin, &weights)
                    .expect("weights");
            }
        }
        // Every entry must be non-negative for the exactness claim.
        for slice in 0..slices {
            for spin in 0..SPINS {
                for value in kernel.matrix(slice, spin) {
                    assert!(value.re >= 0.0 && value.im.abs() < 1e-12);
                }
            }
        }
        let mut scratch = MessageScratch::new(sites, slices + 1);
        // One interior slice (indices [0, 1, 2]) with both endpoints fixed.
        let indices = [0usize, 1, 2];
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x1234);
        for (start, end) in [(0usize, 0usize), (1, 3), (2, 2)] {
            let mut exact = vec![0.0; sites];
            for (interior, value) in exact.iter_mut().enumerate() {
                let first = kernel.element(0, SPIN_UP, interior, start).re;
                let second = kernel.element(1, SPIN_UP, end, interior).re;
                *value = first * second;
            }
            let total: f64 = exact.iter().sum();
            let mut counts = vec![0.0; sites];
            let draws = 20_000;
            for _ in 0..draws {
                let mut momenta = vec![start, 1, end, 0];
                let mut path = momenta.clone();
                kernel
                    .sample_segment(SPIN_UP, &indices, &mut path, &mut scratch, &mut rng)
                    .expect("segment");
                counts[path[1]] += 1.0;
                momenta.clear();
            }
            for (momentum, count) in counts.iter().enumerate() {
                let observed = count / draws as f64;
                let expected = exact[momentum] / total;
                assert!(
                    (observed - expected).abs() < 0.02,
                    "start {start} end {end} momentum {momentum}: \
                     observed {observed} vs exact {expected}"
                );
            }
        }
    }

    /// Three links are needed to see interference in the forward message
    /// used for the first backward draw. Enumerate every pair of interior
    /// momenta using the modulus of each individual link.
    #[test]
    fn block_sampling_matches_exhaustive_complex_link_weights() {
        let sites = 4;
        let slices = 3;
        let model = chain_model(sites, 2.0, 0.0, 0.75, slices);
        let mut kernel =
            FourierKernel::from_hubbard(&model, MomentumGrid::chain(sites).expect("chain"))
                .expect("kernel");
        kernel
            .set_fields(&[-1, 1, 1, 1, 1, 1, -1, 1, 1, -1, 1, 1])
            .expect("asymmetric fields");
        let spin = SPIN_DOWN;
        let (start, end) = (2, 1);
        assert!(kernel.element(2, spin, end, start).im.abs() > 0.1);

        let mut exact = [[0.0; 4]; 4];
        for (first, row) in exact.iter_mut().enumerate() {
            for (second, weight) in row.iter_mut().enumerate() {
                *weight = kernel.element(0, spin, first, start).abs()
                    * kernel.element(1, spin, second, first).abs()
                    * kernel.element(2, spin, end, second).abs();
            }
        }
        let exact_total: f64 = exact.iter().flatten().sum();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x1234);
        let mut scratch = MessageScratch::new(sites, slices + 1);
        let mut counts = [[0; 4]; 4];
        let draws = 20_000;
        for _ in 0..draws {
            let mut path = [start, 0, 0, end];
            let log_change = kernel
                .sample_segment(spin, &[0, 1, 2, 3], &mut path, &mut scratch, &mut rng)
                .expect("segment");
            assert_eq!((path[0], path[3]), (start, end));
            let exact_log_change = (exact[path[1]][path[2]] / exact[0][0]).ln();
            assert!((log_change - exact_log_change).abs() < 1e-12);
            counts[path[1]][path[2]] += 1;
        }
        let max_error = counts
            .iter()
            .flatten()
            .zip(exact.iter().flatten())
            .map(|(count, weight)| (*count as f64 / f64::from(draws) - weight / exact_total).abs())
            .fold(0.0, f64::max);
        println!("complex links: maximum joint probability error {max_error:.6}");
        assert!(max_error < 0.02);
    }

    /// Gibbs conditional: the closed form, the limits, and the Bernoulli
    /// sampling of [`gibbs_field_sweep`].
    #[test]
    fn gibbs_conditional_matches_its_definition() {
        assert!((gibbs_probability_plus(0.0, 3) - 0.5).abs() < 1e-15);
        assert!((gibbs_probability_plus(0.7, 0) - 0.5).abs() < 1e-15);
        assert!(
            (gibbs_probability_plus(0.7, 2) - gibbs_probability_plus(0.7, -2) - 0.0).abs() > 0.1
        );
        for lambda in [0.3, 0.8, 1.5] {
            for imbalance in -3..=3 {
                let probability = gibbs_probability_plus(lambda, imbalance);
                // `P(+) / P(-) = exp(2 lambda m)` because the field couples as
                // `exp(lambda s (n_up - n_down))` to both spin species.
                let ratio = (2.0 * lambda * f64::from(imbalance)).exp();
                let expected = ratio / (1.0 + ratio);
                assert!((probability - expected).abs() < 1e-12);
            }
        }
        // An exact Gibbs sweep must reproduce the conditional frequency.
        let model = chain_model(4, 4.0, 0.0, 2.0, 4);
        let mut kernel =
            FourierKernel::from_hubbard(&model, MomentumGrid::chain(4).expect("chain"))
                .expect("kernel");
        let mut fields = vec![1i8; model.field_count()];
        kernel.set_fields(&fields).expect("fields");
        let imbalance = vec![1i32; model.field_count()];
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(99);
        let mut plus = 0.0;
        let draws = 4_000;
        for _ in 0..draws {
            gibbs_field_sweep(&mut kernel, &mut fields, &imbalance, &mut rng).expect("sweep");
            plus += fields.iter().map(|&field| f64::from(field)).sum::<f64>();
        }
        let observed = 0.5 * (1.0 + plus / (draws as f64 * fields.len() as f64));
        let expected = gibbs_probability_plus(kernel.lambda(), 1);
        assert!(
            (observed - expected).abs() < 0.02,
            "observed {observed} vs {expected}"
        );
    }

    /// The FFT convolution must actually be cheaper than the dense one for the
    /// lattice sizes this prototype targets. The counters are deterministic, so
    /// this is a measured operation count rather than a wall-clock claim.
    #[test]
    fn fft_convolution_costs_less_than_the_dense_convolution() {
        for (model, grid) in [
            (
                chain_model(4, 4.0, 0.0, 2.0, 4),
                MomentumGrid::chain(4).expect("chain"),
            ),
            (
                square_model(3, 4.0, 0.0, 2.0, 4),
                MomentumGrid::square(3, 3).expect("square"),
            ),
            (
                square_model(4, 4.0, 0.0, 2.0, 4),
                MomentumGrid::square(4, 4).expect("square"),
            ),
        ] {
            let mut kernel = FourierKernel::from_hubbard(&model, grid).expect("kernel");
            kernel
                .set_fields(&vec![1i8; model.field_count()])
                .expect("fields");
            kernel.reset_counters();
            let input = vec![C64::real(1.0); kernel.site_count()];
            let mut output = vec![C64::default(); kernel.site_count()];
            kernel.convolve(0, SPIN_UP, &input, &mut output);
            let counters = kernel.counters();
            assert!(
                counters.multiplies < counters.direct_multiplies,
                "{} sites: {} pointwise products vs {} dense ones",
                kernel.site_count(),
                counters.multiplies,
                counters.direct_multiplies
            );
            println!(
                "{} sites: {} transforms of length {}, {} pointwise products, \
                 {} dense products",
                kernel.site_count(),
                counters.transforms,
                counters.transform_length,
                counters.multiplies,
                counters.direct_multiplies
            );
        }
    }

    /// The worldline sampler must be bitwise reproducible for a fixed seed, and
    /// the free (`U = 0`) kernel must freeze the momenta (it is diagonal).
    #[test]
    fn sampler_is_reproducible_and_the_free_kernel_is_diagonal() {
        let model = chain_model(4, 0.0, 0.0, 2.0, 4);
        let build = |seed: u64| {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            let kernel =
                FourierKernel::from_hubbard(&model, MomentumGrid::chain(4).expect("chain"))
                    .expect("kernel");
            let mut sampler = WorldlineSampler::new(kernel, 2, FieldUpdate::Metropolis, &mut rng)
                .expect("sampler");
            let mut reports = Vec::new();
            for _ in 0..5 {
                reports.push(sampler.sweep(&mut rng));
            }
            (sampler.momenta().to_vec(), reports)
        };
        let (first_momenta, first_reports) = build(0x515EED);
        let (second_momenta, second_reports) = build(0x515EED);
        assert_eq!(first_momenta, second_momenta);
        for (left, right) in first_reports.iter().zip(&second_reports) {
            assert_eq!(left.segments, right.segments);
            assert_eq!(left.field_accepted, right.field_accepted);
            assert_eq!(left.log_weight.to_bits(), right.log_weight.to_bits());
        }
        // `U = 0` gives `What(q) = V delta_{q,0}`, so the kernel is diagonal.
        let kernel = FourierKernel::from_hubbard(&model, MomentumGrid::chain(4).expect("chain"))
            .expect("kernel");
        for slice in 0..kernel.slices() {
            let matrix = kernel.matrix(slice, SPIN_UP);
            for row in 0..4 {
                for column in 0..4 {
                    let value = matrix[row * 4 + column];
                    if row == column {
                        assert!(value.re > 0.0);
                    } else {
                        assert!(value.abs() < 1e-12, "off-diagonal {value:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn invalid_parameters_are_rejected() {
        assert!(matches!(
            MomentumGrid::new(&[]),
            Err(FftError::InvalidGrid { .. })
        ));
        assert!(matches!(
            MomentumGrid::new(&[0, 2]),
            Err(FftError::InvalidGrid { .. })
        ));
        let grid = MomentumGrid::chain(4).expect("grid");
        assert!(matches!(
            FourierKernel::new(grid.clone(), 1.0, 0.0, -1.0, 2.0, 4),
            Err(FftError::InvalidParameter { .. })
        ));
        assert!(matches!(
            FourierKernel::new(grid.clone(), 1.0, 0.0, 1.0, -2.0, 4),
            Err(FftError::InvalidParameter { .. })
        ));
        assert!(matches!(
            FourierKernel::new(grid.clone(), 1.0, 0.0, 1.0, 2.0, 1),
            Err(FftError::InvalidParameter { .. })
        ));
        let kernel = FourierKernel::new(grid, 1.0, 0.0, 1.0, 2.0, 4).expect("kernel");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(1);
        assert!(matches!(
            WorldlineSampler::new(kernel.clone(), 0, FieldUpdate::Fixed, &mut rng),
            Err(FftError::InvalidParameter { .. })
        ));
        assert!(matches!(
            WorldlineSampler::new(kernel, 9, FieldUpdate::Fixed, &mut rng),
            Err(FftError::InvalidParameter { .. })
        ));
    }
}
