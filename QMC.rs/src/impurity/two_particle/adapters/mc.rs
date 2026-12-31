//! Independent continuous-time integration for finite Fock Hamiltonians.
use super::{particle_hole, C};
use crate::impurity::{
    fermionic::{
        local_matrix_trace::{
            LocalOperator,
            LocalOperatorKind::{Annihilate, Create},
        },
        LocalMatrixTrace,
    },
    two_particle::atomic_four_point,
    ImpurityError,
};
use carlo_rs::{Accumulator, CarloError, Context, MonteCarlo, Run};
use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;

fn invalid(reason: &str) -> CarloError {
    CarloError::InvalidConfig {
        field: "G4".into(),
        reason: reason.into(),
    }
}

/// One particle-hole frequency tuple. Include any finite bath explicitly in
/// the Hamiltonian. Amputation requires diagonal external Green functions.
#[derive(Clone)]
pub struct G4Sampler {
    atom: LocalMatrixTrace,
    legs: [(usize, i32); 4],
    transfer: i32,
    failure: Option<String>,
}

/// Joint estimates in order Re, Im for G4/beta, connected and full vertex.
pub struct VertexEstimate {
    /// Bias-corrected means and standard errors across independent runs.
    pub components: carlo_rs::ArrayEstimate,
    /// Covariance of the estimates, not of individual sweeps.
    pub covariance: [[f64; 6]; 6],
}

impl G4Sampler {
    /// Frequencies on c_a, c†_a, c_b, c†_b are n, -(n+w), m+w, -m
    /// (signs act on frequencies). The last creation time is fixed to zero.
    pub fn new(
        atom: LocalMatrixTrace,
        left: (usize, i32),
        right: (usize, i32),
        transfer: i32,
    ) -> Result<Self, CarloError> {
        let shift = |(f, n): (usize, i32)| {
            if f >= atom.flavours() {
                return Err(invalid("unknown flavour"));
            }
            Ok((
                f,
                n.checked_add(transfer)
                    .ok_or_else(|| invalid("frequency overflow"))?,
            ))
        };
        let legs = [left, shift(left)?, shift(right)?, right];
        let scale = atom.beta().powi(2);
        if !scale.is_normal() {
            return Err(invalid("beta squared outside normal range"));
        }
        Ok(Self {
            atom,
            legs,
            transfer,
            failure: None,
        })
    }

    fn sample(&self, times: [f64; 3]) -> Result<[f64; 10], ImpurityError> {
        let beta = self.atom.beta();
        let omega = self
            .legs
            .map(|(_, n)| (2. * f64::from(n) + 1.) * std::f64::consts::PI / beta);
        let ops = std::array::from_fn(|i| LocalOperator {
            tau: times.get(i).copied().unwrap_or(0.),
            flavour: self.legs[i].0,
            kind: if i % 2 == 0 { Annihilate } else { Create },
        });
        // Three uniform times give beta^3, and the stored G4 is divided by beta.
        let phase = omega[0] * times[0] - omega[1] * times[1] + omega[2] * times[2];
        let four = C::from_polar(beta * beta * atomic_four_point(&self.atom, ops)?, phase);
        let mut out = [0.; 10];
        out[..2].copy_from_slice(&[four.re, four.im]);
        // Common time for all legs preserves repeated frequencies exactly.
        for (i, &(f, _)) in self.legs.iter().enumerate() {
            let g = if let Some(j) = self.legs[..i].iter().position(|&(a, _)| a == f) {
                out[2 + j * 2]
            } else {
                beta * self.atom.atomic_green(f, times[0])?
            };
            out[2 + i * 2] = g;
        }
        for (pair, w) in out[2..].as_chunks_mut::<2>().0.iter_mut().zip(omega) {
            let g = C::from_polar(pair[0], w * times[0]);
            pair.copy_from_slice(&[g.re, g.im]);
        }
        Ok(out)
    }

    fn evaluate(&self, x: &[f64; 10]) -> Result<[f64; 6], CarloError> {
        let z = |i: usize| C::new(x[2 * i], x[2 * i + 1]);
        let ph = particle_hole(
            self.atom.beta(),
            self.legs[0],
            self.legs[3],
            self.transfer,
            z(0),
            |f, n| {
                self.legs
                    .iter()
                    .position(|&k| k == (f, n))
                    .map(|i| z(i + 1))
            },
        )
        .map_err(|e| invalid(&e.to_string()))?;
        Ok([
            x[0],
            x[1],
            ph.connected.re,
            ph.connected.im,
            ph.vertex.re,
            ph.vertex.im,
        ])
    }

    /// Use each completed equal-length Carlo run as one independent bin.
    /// Seed independently and choose the same internal binsize dividing the
    /// measurement count. Validate the actual per-observable bin layout.
    /// Delete the same run in all legs. Raw MatsubaraG4 stores ten physical
    /// components. The optional v2 indicator is never used to infer weights.
    pub fn analyze(runs: &[Run<Self, Xoshiro256PlusPlus>]) -> Result<VertexEstimate, CarloError> {
        if runs.len() < 3 {
            return Err(invalid("need at least three independent runs"));
        }
        let model = runs[0].mc();
        let mut bins = Vec::with_capacity(runs.len());
        let mut sum = [0.; 10];
        let mut internal_width = None;
        for run in runs {
            model.validate_run(run, &runs[0])?;
            let values = Self::run_means(run, &mut internal_width)?;
            for (s, v) in sum.iter_mut().zip(values) {
                *s += v;
            }
            bins.push(values);
        }
        for i in (2..10).step_by(2) {
            super::require_resolved(bins.iter().map(|row| C::new(row[i], row[i + 1])))?;
        }
        let n = bins.len() as f64;
        let full = model.evaluate(&sum.map(|s| s / n))?;
        // Carlo's scalar jackknife omits cross terms. The mean of correlated
        // pseudovalues has covariance (N-1)/N times the deletion scatter.
        let mut pseudo = Accumulator::with_shape(1, &[6]);
        for bin in bins {
            let deleted = model.evaluate(&std::array::from_fn(|i| (sum[i] - bin[i]) / (n - 1.)))?;
            let row: [f64; 6] = std::array::from_fn(|i| n * full[i] - (n - 1.) * deleted[i]);
            pseudo.try_add_array(&row)?;
        }
        let cov = pseudo
            .covariance()
            .ok_or_else(|| invalid("missing covariance"))?
            / n;
        if cov.iter().any(|x| !x.is_finite()) {
            return Err(invalid("nonfinite covariance"));
        }
        Ok(VertexEstimate {
            components: pseudo
                .finalize_array()
                .ok_or_else(|| invalid("missing estimates"))?,
            covariance: std::array::from_fn(|i| std::array::from_fn(|j| cov[[i, j]])),
        })
    }

    fn run_means(
        run: &Run<Self, Xoshiro256PlusPlus>,
        internal_width: &mut Option<usize>,
    ) -> Result<[f64; 10], CarloError> {
        let samples = run
            .context()
            .measurements()
            .observables()
            .get("MatsubaraG4")
            .ok_or_else(|| invalid("missing samples"))?;
        let width = samples.bin_capacity();
        let count = samples.num_bins();
        if internal_width.replace(width).is_some_and(|n| n != width)
            || count == 0
            || width == 0
            || width.checked_mul(count) != Some(samples.total_count())
            || samples.total_count() as u64 != run.sweeps_done()
        {
            return Err(invalid("partial or mismatched bins"));
        }
        let raw = samples
            .finalize_array()
            .ok_or_else(|| invalid("missing samples"))?;
        if !matches!(samples.shape(), [10] | [11])
            || raw
                .elements
                .iter()
                .any(|e| !e.mean.is_finite() || e.n_bins != count)
        {
            return Err(invalid("invalid measurements"));
        }
        Ok(std::array::from_fn(|i| raw.elements[i].mean))
    }

    fn validate_run(
        &self,
        run: &Run<Self, Xoshiro256PlusPlus>,
        first: &Run<Self, Xoshiro256PlusPlus>,
    ) -> Result<(), CarloError> {
        let mc = run.mc();
        if let Some(reason) = &mc.failure {
            return Err(invalid(reason));
        }
        if !run.is_complete()
            || run.sweeps_done() != first.sweeps_done()
            || mc.legs != self.legs
            || mc.atom.beta() != self.atom.beta()
            || mc.atom.hamiltonian() != self.atom.hamiltonian()
        {
            return Err(invalid("incomplete or incompatible runs"));
        }
        Ok(())
    }
}

impl MonteCarlo for G4Sampler {
    type Rng = Xoshiro256PlusPlus;

    fn check_runtime(&self) -> Result<(), CarloError> {
        self.failure
            .as_deref()
            .map_or(Ok(()), |reason| Err(invalid(reason)))
    }

    fn name(&self) -> &'static str {
        "MatsubaraG4"
    }
    fn sweep(&mut self, _ctx: &mut Context<Self::Rng>) {}
    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        if self.failure.is_some() {
            return;
        }
        // Keep the eleventh component for v2 checkpoint compatibility.
        let first = ctx.sweep_count().checked_sub(ctx.thermalization_sweeps()) == Some(1);
        let times = loop {
            let [a, b, c] = std::array::from_fn(|_| ctx.rng.random_range(0.0..self.atom.beta()));
            if a > 0. && b > 0. && c > 0. && a != b && a != c && b != c {
                break [a, b, c];
            }
        };
        let result = self
            .sample(times)
            .map_err(|e| invalid(&e.to_string()))
            .and_then(|row| {
                // Preserve v1 bins and partial sums in place across repeated resumes.
                if ctx
                    .measurements()
                    .observables()
                    .get("MatsubaraG4")
                    .is_some_and(|acc| acc.shape() == [10])
                {
                    return ctx.try_measure_array("MatsubaraG4", &row);
                }
                let mut measured = [0.; 11];
                measured[..10].copy_from_slice(&row);
                measured[10] = f64::from(first);
                ctx.try_measure_array("MatsubaraG4", &measured)
            });
        if let Err(e) = result {
            self.failure = Some(e.to_string());
        }
    }
    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some("qmc/matsubara-g4/v2")
    }
    #[cfg(feature = "hdf5")]
    fn accepts_checkpoint(schema: &[u8], _payload: &[u8]) -> bool {
        matches!(schema, b"qmc/matsubara-g4/v1" | b"qmc/matsubara-g4/v2")
    }
    #[cfg(feature = "hdf5")]
    fn checkpoint_context_tag(&self, ctx: &Context<Self::Rng>) -> Result<Option<u64>, CarloError> {
        // Both schemas have the same model bytes and no integrity tag. A v1
        // run saved again under v2 retains its original ten-column accumulator.
        let measured = ctx
            .sweep_count()
            .saturating_sub(ctx.thermalization_sweeps());
        let valid = match ctx.measurements().observables().get("MatsubaraG4") {
            None => measured == 0,
            Some(acc) => matches!(acc.shape(), [10] | [11]) && acc.total_count() as u64 == measured,
        };
        if !valid {
            return Err(CarloError::CheckpointCorrupted {
                detail: "incompatible G4 measurement shape or sample count".into(),
            });
        }
        Ok(None)
    }
    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        self.check_runtime()?;
        let mut bytes = self.atom.beta().to_le_bytes().to_vec();
        for (f, k) in self.legs {
            bytes.extend((f as u64).to_le_bytes());
            bytes.extend(k.to_le_bytes());
        }
        for x in self.atom.hamiltonian().iter() {
            bytes.extend(x.to_le_bytes());
        }
        Ok(bytes)
    }
    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        if self.checkpoint_bytes()? != bytes {
            return Err(invalid("incompatible G4 checkpoint"));
        }
        Ok(())
    }
}
