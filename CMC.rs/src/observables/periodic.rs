//! Full periodic spin grids, in the site order of `build_hypercubic`.

use carlo_rs::compute::adaptive::{AdaptiveReport, RetryPolicy};
use carlo_rs::compute::fft::{FftDirection, FftNormalization};
use carlo_rs::compute::fleet::DevicePool;
use carlo_rs::compute::resident::{ComplexSlot, ResidentBackend, ResidentSession, ResidentStats};
use carlo_rs::compute::{Complex64, ComputeContext, ComputeError};
use ComputeError::{InvalidInput, ShapeOverflow};

/// Static structure factor of each configuration, with no mean subtraction.
///
/// `spins` is row-major `[B, N, spin_dim]` for `B` complete configurations,
/// `N = product(dims)`. Supply one to three positive periods, **axis 0 fastest**:
/// `site = x + Lx * (y + Ly * z)`. The result is `[B, N]` with the same indexing
/// for integer modes `k`, zero frequency first, no shift, padding or folding.
/// With `q_a = 2π k_a / dims[a]`, each configuration gives
/// `S(k) = sum_c |sum_x s_c(x) exp(-i q·x)|² / N`.
/// Components are summed after squaring; configurations are never averaged.
///
/// Uses [`PeriodicSpinPlan`] with the context limit as the FFT workspace cap.
/// See [`PeriodicSpinPlan::new`] for budgets and errors. An empty or incomplete
/// batch is invalid; non-finite spins or results return `ComputeError::NonFinite`.
pub fn spin_structure_factor_with_backend(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    spins: &[f64],
    spin_dim: usize,
    dims: &[usize],
) -> Result<Vec<f64>, ComputeError> {
    let mut plan = plan_for_spins(ctx, backend, spins, spin_dim, dims)?;
    plan.spectrum(spins)?.structure_factor()
}

// Same grid and normalization as spin_structure_factor_with_backend. Split only
// the configuration axis: each output row is a complete periodic S(k) in input
// order, not a spatial tile, disorder average or connected structure factor.
pub fn spin_structure_factor_with_pool(
    pool: &DevicePool,
    policy: RetryPolicy,
    spins: &[f64],
    spin_dim: usize,
    dims: &[usize],
) -> Result<(Vec<Vec<f64>>, AdaptiveReport), ComputeError> {
    let len = checked_spin_batch(spins, spin_dim, dims)?;
    let sites = len / spin_dim;
    pool.map(spins.len() / len, policy, |ctx, backend, range| {
        let shard = &spins[range.start * len..range.end * len];
        let mut plan = PeriodicSpinPlan::new(
            ctx,
            backend,
            range.len(),
            spin_dim,
            dims,
            ctx.memory_limit_bytes(),
        )?;
        let values = plan.spectrum(shard)?.structure_factor()?;
        drop(plan);
        let _staging = ctx.reserve::<f64>(values.len())?;
        Ok(values.chunks_exact(sites).map(<[f64]>::to_vec).collect())
    })
}

/// Full periodic real-space spin correlations, with the same input, indexing,
/// budget and errors as [`spin_structure_factor_with_backend`].
///
/// Returns `[B, N]` with `G(r) = sum_x s(x) · s((x + r) mod dims) / N` for
/// **every** displacement, not radial bins or just the first half of a chain.
/// The inverse FFT contributes `1/N` to recover the circular **sum** from raw
/// power; another `1/N` averages over origins. Thus `G = IFFT(S)` and
/// `G(0) = sum_k S(k) / N`. Only the inverse result is downloaded.
pub fn spin_correlation_with_backend(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    spins: &[f64],
    spin_dim: usize,
    dims: &[usize],
) -> Result<Vec<f64>, ComputeError> {
    let mut plan = plan_for_spins(ctx, backend, spins, spin_dim, dims)?;
    plan.spectrum(spins)?.correlation()
}

fn configuration_len(spin_dim: usize, dims: &[usize]) -> Result<usize, ComputeError> {
    if spin_dim == 0 || !(1..=3).contains(&dims.len()) || dims.contains(&0) {
        return Err(InvalidInput("invalid periodic spin dimensions"));
    }
    dims.iter().try_fold(spin_dim, |n, &length| {
        n.checked_mul(length).ok_or(ShapeOverflow)
    })
}

fn checked_spin_batch(
    spins: &[f64],
    spin_dim: usize,
    dims: &[usize],
) -> Result<usize, ComputeError> {
    let len = configuration_len(spin_dim, dims)?;
    if spins.is_empty() || !spins.len().is_multiple_of(len) {
        return Err(InvalidInput(
            "expected complete periodic spin configurations",
        ));
    }
    if spins.iter().any(|s| !s.is_finite()) {
        return Err(ComputeError::NonFinite("spins"));
    }
    Ok(len)
}

fn plan_for_spins(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    spins: &[f64],
    spin_dim: usize,
    dims: &[usize],
) -> Result<PeriodicSpinPlan, ComputeError> {
    let len = checked_spin_batch(spins, spin_dim, dims)?;
    PeriodicSpinPlan::new(
        ctx,
        backend,
        spins.len() / len,
        spin_dim,
        dims,
        ctx.memory_limit_bytes(),
    )
}

/// Fixed-size resident batch. All `B * spin_dim` fields share one plan and
/// scratch per FFT. CUDA also caches them across directions and calls on this
/// session; Carlo's CPU resident FFT replans per transform, not per field.
#[derive(Debug)]
pub struct PeriodicSpinPlan {
    ctx: ComputeContext,
    session: ResidentSession,
    input: ComplexSlot,
    power: ComplexSlot,
    shape: Vec<usize>,
    spin_dim: usize,
    sites: usize,
    elements: usize,
    workspace_limit_bytes: usize,
}

impl PeriodicSpinPlan {
    /// Prepare two distinct complex slots for `M = configurations * spin_dim * N`
    /// elements each. The arena costs `4*M` f64 words, plus Carlo's CUDA staging
    /// (`min(4*M, 8192)` words). Each upload or download temporarily reserves
    /// `M` complex numbers; readback additionally reserves `B*N` f64 values
    /// (`M` for component output) until returned to the caller, where `B` is
    /// `configurations`. Caller inputs and returned vectors are not charged.
    ///
    /// `workspace_limit_bytes` caps only the FFT (CPU tables, complex copy and
    /// scratch, or cuFFT work area). This is not extra memory: all reservations
    /// share `ctx`. Planning is lazy and can fail during measurement.
    ///
    /// Zero dimensions/batch or rank outside 1..=3 give `InvalidInput`, checked
    /// size overflow or `4*M > i32::MAX` gives `ShapeOverflow`. Budget failures
    /// give `BudgetExceeded`; backend and allocation errors propagate without
    /// switching backend. Non-power-of-two periods use their exact lengths.
    pub fn new(
        ctx: &ComputeContext,
        backend: ResidentBackend,
        configurations: usize,
        spin_dim: usize,
        dims: &[usize],
        workspace_limit_bytes: usize,
    ) -> Result<Self, ComputeError> {
        if configurations == 0 {
            return Err(InvalidInput("empty periodic spin batch"));
        }
        let len = configuration_len(spin_dim, dims)?;
        let elements = configurations.checked_mul(len).ok_or(ShapeOverflow)?;
        let capacity = elements.checked_mul(4).ok_or(ShapeOverflow)?;
        let mut session = ctx.resident(backend, capacity)?;
        Ok(Self {
            ctx: ctx.clone(),
            input: session.allocate_complex(elements)?,
            power: session.allocate_complex(elements)?,
            session,
            // Carlo's contiguous spatial axis is the last, not the first.
            shape: dims.iter().rev().copied().collect(),
            spin_dim,
            sites: len / spin_dim,
            elements,
            workspace_limit_bytes,
        })
    }

    /// Cumulative resident operations and logical transfers over all batches.
    pub fn stats(&self) -> ResidentStats {
        self.session.stats()
    }

    /// Upload `[B, N, spin_dim]` once and leave independent component powers
    /// resident. A wrong length gives `InvalidInput`; the upload rejects non-finite
    /// spins. To get both observables, read the structure factor first, then
    /// consume the same spectrum for the correlation without another forward FFT.
    pub fn spectrum(&mut self, spins: &[f64]) -> Result<PeriodicSpinSpectrum<'_>, ComputeError> {
        if spins.len() != self.elements {
            return Err(InvalidInput(
                "spin buffer length does not match periodic plan",
            ));
        }
        {
            let _packing = self.ctx.reserve::<Complex64>(self.elements)?;
            let mut packed = Vec::new();
            packed
                .try_reserve_exact(self.elements)
                .map_err(|e| ComputeError::Execution(e.to_string()))?;
            for config in spins.chunks_exact(self.sites * self.spin_dim) {
                for c in 0..self.spin_dim {
                    packed.extend(
                        config
                            .chunks_exact(self.spin_dim)
                            .map(|site| Complex64::new(site[c], 0.0)),
                    );
                }
            }
            self.session.upload_complex(self.input, &packed)?;
        }
        self.transform(self.input, FftDirection::Forward)?;
        self.session.power_spectrum(self.power, self.input)?;
        Ok(PeriodicSpinSpectrum { plan: self })
    }

    fn transform(
        &mut self,
        slot: ComplexSlot,
        direction: FftDirection,
    ) -> Result<(), ComputeError> {
        self.session.fft(
            slot,
            &self.shape,
            self.elements / self.sites,
            direction,
            FftNormalization::Inverse,
            self.workspace_limit_bytes,
        )
    }

    fn read(&mut self, separate: bool) -> Result<Vec<f64>, ComputeError> {
        let width = if separate { self.spin_dim } else { 1 };
        let len = self.elements / self.spin_dim * width;
        let _result = self.ctx.reserve::<f64>(len)?;
        let _readback = self.ctx.reserve::<Complex64>(self.elements)?;
        // download_complex checks both parts for finiteness before we discard
        // the inverse transform's imaginary round-off.
        let fields = self.session.download_complex(self.power)?;
        let mut result = Vec::new();
        result
            .try_reserve_exact(len)
            .map_err(|e| ComputeError::Execution(e.to_string()))?;
        result.resize(len, 0.0_f64);
        let scale = 1.0 / self.sites as f64;
        for (config, out) in fields
            .chunks_exact(self.sites * self.spin_dim)
            .zip(result.chunks_exact_mut(self.sites * width))
        {
            for (c, field) in config.chunks_exact(self.sites).enumerate() {
                let component = if separate { c } else { 0 };
                for (site, z) in out.chunks_exact_mut(width).zip(field) {
                    site[component] += z.re * scale;
                }
            }
        }
        if result.iter().any(|value| !value.is_finite()) {
            return Err(ComputeError::NonFinite("periodic spin observable"));
        }
        Ok(result)
    }
}

/// Exclusive access to resident power. Each requested grid downloads `M`
/// complex values. Non-finite readback or component sums give `NonFinite`.
/// The inverse overwrites the power slot, so correlation consumes this handle.
#[derive(Debug)]
pub struct PeriodicSpinSpectrum<'a> {
    plan: &'a mut PeriodicSpinPlan,
}

impl PeriodicSpinSpectrum<'_> {
    /// Sum over components as in [`spin_structure_factor_with_backend`].
    pub fn structure_factor(&mut self) -> Result<Vec<f64>, ComputeError> {
        self.plan.read(false)
    }

    /// Return `[B, N, spin_dim]` with `|F_c(k)|² / N` for each component.
    pub fn structure_factor_components(&mut self) -> Result<Vec<f64>, ComputeError> {
        self.plan.read(true)
    }

    /// Dot-product correlation as in [`spin_correlation_with_backend`].
    pub fn correlation(self) -> Result<Vec<f64>, ComputeError> {
        self.inverse(false)
    }

    /// Return `[B, N, spin_dim]` with `sum_x s_c(x) s_c(x+r) / N` per component.
    pub fn correlation_components(self) -> Result<Vec<f64>, ComputeError> {
        self.inverse(true)
    }

    fn inverse(self, separate: bool) -> Result<Vec<f64>, ComputeError> {
        self.plan
            .transform(self.plan.power, FftDirection::Inverse)?;
        self.plan.read(separate)
    }
}
