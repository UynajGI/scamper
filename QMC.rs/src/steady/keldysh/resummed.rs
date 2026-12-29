use super::{
    annihilate_bit, c, KeldyshConfig, KeldyshProbe, KeldyshResult, KeldyshSampler,
    RatioAccumulator, SteadyError, C,
};
use nalgebra::DMatrix;

struct ThermalTrace {
    energies: Vec<f64>,
    reflection: DMatrix<f64>,
    pairs: Vec<(usize, usize)>,
    observables: Vec<Vec<C>>,
}

pub(super) struct ContourEstimator {
    trace: ThermalTrace,
    vacuum: Vec<C>,
    proposal: f64,
    commuting: bool,
    rng: super::Xoshiro256PlusPlus,
    work: Vec<C>,
}

impl ContourEstimator {
    pub(super) fn new(
        sampler: &KeldyshSampler,
        offsets: &[f64],
        cap: usize,
    ) -> Result<Self, SteadyError> {
        let trace = ThermalTrace::new(sampler, offsets)?;
        let mut vacuum = vec![C::default(); 1 + 3 * offsets.len()];
        let beta = sampler.contour().beta();
        let z0 = trace.measure(&[], beta, &mut vacuum);
        for v in &mut vacuum {
            *v /= z0;
        }
        let proposal = z0 * (-sampler.interaction.abs() * 0.25 * beta).exp();
        if !proposal.is_normal() {
            return Err(SteadyError::parameter(
                "weight",
                "thermal proposal underflow",
            ));
        }
        let mut rng = sampler.rng.clone();
        rng.jump();
        let mut work = vec![C::default(); vacuum.len()];
        let commuting = trace.reflection.iter().enumerate().all(|(i, &x)| {
            let n = trace.energies.len();
            x == 0. || trace.energies[i % n] == trace.energies[i / n]
        });
        if commuting {
            // R²=1. In the commuting limit each ordered simplex depends only
            // on parity. Sum both sectors with the same cap as the chain.
            let z1 = trace.measure(&[0.], beta, &mut work);
            let lambda = -sampler.interaction * 0.25 * beta;
            let mut parity = [1., 0.];
            let mut term = 1.;
            for k in 1..=cap {
                term *= lambda / k as f64;
                if term == 0. {
                    break;
                }
                parity[k % 2] += term;
            }
            let ratio = parity[1] / parity[0];
            let z = z0 + ratio * z1;
            if !z.is_finite() || z <= 0. {
                return Err(SteadyError::parameter(
                    "weight",
                    "unresolved commuting trace",
                ));
            }
            for (v, &odd) in vacuum.iter_mut().zip(&work) {
                *v = (*v * z0 + odd * ratio) / z;
            }
        }
        Ok(Self {
            commuting,
            trace,
            vacuum,
            proposal,
            rng,
            work,
        })
    }

    pub(super) fn on_contour(
        &mut self,
        sampler: &KeldyshSampler,
        cap: usize,
        buffer: &mut [C],
    ) -> bool {
        use rand::RngExt;
        let contour = sampler.contour();
        let start = 2. * contour.max_time();
        if sampler.parameters.iter().any(|&x| x <= start) {
            buffer.fill(C::default());
            return true;
        }
        if self.commuting {
            buffer.copy_from_slice(&self.vacuum);
            return false;
        }
        let beta = contour.beta();
        let mut times: Vec<_> = sampler.parameters.iter().map(|x| x - start).collect();
        times.sort_unstable_by(f64::total_cmp);
        // Relative to (|U|/4)^k dt on the ordered simplex, pure thermal visits
        // have density Z(t). One Poisson draw per empty visit adds Z0 exp(-lambda).
        // Their sum covers odd orders even when Z(t)=0. Estimate N - G0 Z
        // with that mixture, adding G0 times the original paired denominator.
        let z = self.trace.measure(&times, beta, buffer);
        for (v, &g0) in buffer.iter_mut().zip(&self.vacuum) {
            *v = g0 + (*v - g0 * z) / (z + self.proposal);
        }
        if !times.is_empty() || sampler.interaction == 0. {
            return false;
        }
        let rate = sampler.interaction.abs() * 0.25;
        let mut time = 0.;
        loop {
            time -= (-self.rng.random::<f64>()).ln_1p() / rate;
            if time >= beta {
                break;
            }
            if times.len() == cap {
                return false;
            }
            times.push(time);
        }
        if times.is_empty() {
            return false;
        }
        let z = self.trace.measure(&times, beta, &mut self.work);
        let sign = if sampler.interaction > 0. && times.len() % 2 == 1 {
            -1.
        } else {
            1.
        };
        for ((v, &n), &g0) in buffer.iter_mut().zip(&self.work).zip(&self.vacuum) {
            *v += (n - g0 * z) * (sign / (z + self.proposal));
        }
        false
    }
}

impl ThermalTrace {
    fn new(sampler: &KeldyshSampler, offsets: &[f64]) -> Result<Self, SteadyError> {
        let free = &sampler.propagator;
        let n = 1usize << free.energies.len();
        let identity = DMatrix::<f64>::identity(n, n);
        let mut destroy = DMatrix::<f64>::zeros(n, n);
        let mut energies = vec![0.; n];
        for state in 0..n {
            for (bit, &energy) in free.energies.iter().enumerate() {
                // Shift the spin ground energy to zero before imaginary-time evolution.
                let occupied = state & (1 << bit) != 0;
                if occupied != (energy < 0.) {
                    energies[state] += energy.abs();
                }
                if let Some((row, sign)) = annihilate_bit(state, bit) {
                    destroy[(row, state)] = sign * free.weights[bit].sqrt();
                }
            }
        }
        let reflection = destroy.transpose() * &destroy * 2. - &identity;
        let mut h = reflection.kronecker(&reflection) * (sampler.interaction * 0.25);
        for i in 0..n * n {
            h[(i, i)] += energies[i / n] + energies[i % n];
        }
        let d = destroy.kronecker(&identity).map(|x| c(x, 0.));
        let create = d.adjoint();
        let mut pairs = Vec::new();
        let mut entries = Vec::new();
        for row in 0..n * n {
            for col in 0..n * n {
                if (row / n).count_ones() == (col / n).count_ones()
                    && (row % n).count_ones() == (col % n).count_ones()
                {
                    pairs.push((row / n + n * (col / n), row % n + n * (col % n)));
                    entries.push((col, row));
                }
            }
        }
        let flatten = |matrix: DMatrix<C>| entries.iter().map(|&i| matrix[i]).collect::<Vec<_>>();
        let count = offsets.len();
        let mut observables = vec![Vec::new(); 1 + 2 * count];
        observables[0] = flatten(&create * &d);
        for (i, &time) in offsets.iter().enumerate() {
            let generator = h.map(|x| c(0., -time * x));
            if !generator.norm().is_finite() {
                return Err(SteadyError::parameter(
                    "time",
                    "nonfinite real-time generator",
                ));
            }
            let u = generator.exp();
            let residual = (u.adjoint() * &u - DMatrix::identity(n * n, n * n)).norm();
            if !residual.is_finite() || residual > 1e-9 {
                return Err(SteadyError::parameter(
                    "time",
                    "loss of real-time unitarity",
                ));
            }
            let evolved = u.adjoint() * &d * u;
            observables[1 + i] = flatten(&create * &evolved * C::i());
            observables[1 + count + i] = flatten(evolved * &create * -C::i());
        }
        Ok(Self {
            energies,
            reflection,
            pairs,
            observables,
        })
    }

    fn measure(&self, times: &[f64], beta: f64, buffer: &mut [C]) -> f64 {
        let n = self.energies.len();
        let mut spin = DMatrix::<f64>::identity(n, n);
        let mut previous = 0.;
        for (index, &time) in times.iter().chain([&beta]).enumerate() {
            if index > 0 {
                spin = &self.reflection * spin;
            }
            for (i, &energy) in self.energies.iter().enumerate() {
                spin.row_mut(i)
                    .scale_mut((-(time - previous) * energy).exp());
            }
            previous = time;
        }
        let weights: Vec<_> = self.pairs.iter().map(|&(i, j)| spin[i] * spin[j]).collect();
        for (value, operator) in buffer.iter_mut().zip(&self.observables) {
            *value = operator.iter().zip(&weights).map(|(&x, &w)| x * w).sum();
        }
        let count = (self.observables.len() - 1) / 2;
        for i in 0..count {
            buffer[1 + 2 * count + i] = buffer[1 + count + i] - buffer[1 + i];
        }
        spin.trace().powi(2)
    }
}

impl KeldyshSampler {
    /// Sum both real branches by matrix exponentiation for at most two bath levels.
    /// Sample the centered imaginary-time expansion at Poisson rate `|U|/4`.
    /// Each spin contributes the same sequence of reflections `2 n_d - 1`.
    /// Keep the numerator even on paths with zero partition trace. Equilibrium
    /// translation invariance places the earlier external operator at time zero.
    /// `max_order` truncates only the thermal series. The phase is the signed
    /// partition sum divided by its absolute sum. Draws are independent.
    ///
    /// # Errors
    /// Rejects uncentered samplers, unsupported sizes, inadequate order budgets,
    /// invalid probes and numerically unresolved propagation or partition sums.
    pub fn run_resummed(
        &mut self,
        config: &KeldyshConfig,
        probe: &KeldyshProbe,
    ) -> Result<KeldyshResult, SteadyError> {
        config.validate_budget()?;
        if !self.centered || self.propagator.energies.len() > 3 {
            return Err(SteadyError::parameter(
                "bath",
                "requires centered vertices and at most two bath levels",
            ));
        }
        let contour = self.contour();
        if probe
            .offsets()
            .iter()
            .any(|t| probe.origin() + t > contour.max_time())
        {
            return Err(SteadyError::parameter(
                "offsets",
                "probe exceeds real-time contour",
            ));
        }
        let beta = contour.beta();
        let rate = self.interaction.abs() * 0.25;
        if rate * beta > config.max_order as f64 {
            return Err(SteadyError::parameter(
                "max_order",
                "below the thermal Poisson mean",
            ));
        }
        let trace = ThermalTrace::new(self, probe.offsets())?;
        let count = probe.offsets().len();
        let mut buffer = vec![C::default(); 1 + 3 * count];
        let mut accumulator = RatioAccumulator::new(buffer.len(), config);
        let mut times = Vec::new();
        let mut signed = 0.;
        let mut absolute = 0.;
        let mut peak = 0;
        let mut total = 0.;
        let mut draws = 0.;
        let mut retained = 0;
        let budget = config
            .thermalization
            .checked_add(config.measurements)
            .ok_or_else(|| SteadyError::parameter("measurements", "budget overflow"))?;
        while retained < budget {
            draws += 1.;
            times.clear();
            if rate > 0. {
                let mut time = 0.;
                while times.len() <= config.max_order {
                    time -= (-self.uniform()).ln_1p() / rate;
                    if time >= beta {
                        break;
                    }
                    times.push(time);
                }
            }
            if times.len() > config.max_order {
                continue;
            }
            retained += 1;
            if retained <= config.thermalization {
                continue;
            }
            let sign = if self.interaction > 0. && times.len() % 2 == 1 {
                -1.
            } else {
                1.
            };
            let weight = trace.measure(&times, beta, &mut buffer);
            accumulator.record(&buffer, c(sign, 0.), c(sign * weight, 0.));
            signed += sign * weight;
            absolute += weight;
            peak = peak.max(times.len());
            total += times.len() as f64;
        }
        let mut estimates = accumulator.estimates()?;
        let phase = c(signed / absolute, 0.);
        if !phase.is_finite() || phase.re <= 0. {
            return Err(SteadyError::parameter(
                "phase",
                "unresolved thermal partition sum",
            ));
        }
        let retarded = estimates.split_off(1 + 2 * count);
        let greater = estimates.split_off(1 + count);
        Ok(KeldyshResult {
            offsets: probe.offsets().to_vec(),
            occupation: estimates[0],
            lesser: estimates.split_off(1),
            greater,
            retarded,
            mean_phase: phase.re,
            raw_phase: phase,
            paired_phase: phase,
            peak_order: peak,
            mean_order: total / config.measurements as f64,
            acceptance: retained as f64 / draws,
        })
    }
}
