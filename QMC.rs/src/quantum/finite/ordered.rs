use super::{finite, Matrix, Model, C};

type ScaledTrace = (f64, f64, f64);

struct Product {
    matrix: Matrix,
    log_scale: f64,
    log_min_bound: f64,
}

#[derive(Clone, Default)]
struct Sum {
    value: f64,
    correction: f64,
}

impl Sum {
    fn add(&mut self, x: f64) {
        let next = self.value + x;
        self.correction += if self.value.abs() >= x.abs() {
            (self.value - next) + x
        } else {
            (x - next) + self.value
        };
        self.value = next;
    }

    fn total(&self) -> f64 {
        self.value + self.correction
    }
}

fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = Sum::default();
    for x in values {
        sum.add(x);
    }
    sum.total()
}

fn compensated_trace(matrix: &Matrix) -> C {
    let indices = 0..matrix.nrows();
    C::new(
        compensated_sum(indices.clone().map(|i| matrix[(i, i)].re)),
        compensated_sum(indices.map(|i| matrix[(i, i)].im)),
    )
}

impl Product {
    fn trace(&self) -> Result<C, String> {
        let z = compensated_trace(&self.matrix);
        if finite(&z) {
            return Ok(z);
        }
        Err(Model::trace_error(
            "non-finite ordered trace",
            Some((z.re, z.im, self.log_scale)),
        ))
    }

    fn set_diagonal(&mut self, logs: &[Sum]) -> Result<(), String> {
        if logs.iter().any(|x| !x.total().is_finite()) {
            return Err("non-finite diagonal propagator exponent".into());
        }
        self.log_scale = logs
            .iter()
            .map(Sum::total)
            .fold(f64::NEG_INFINITY, f64::max);
        for (i, log) in logs.iter().enumerate() {
            let exponent = log.total() - self.log_scale;
            self.log_min_bound = self.log_min_bound.min(exponent);
            self.matrix[(i, i)] = C::new(exponent.exp(), 0.0);
        }
        Ok(())
    }

    fn push(&mut self, factor: &Matrix, shift: f64) -> Result<(), String> {
        self.matrix = factor * &self.matrix;
        let scale = self.matrix.iter().map(|z| z.norm()).fold(0.0, f64::max);
        if !scale.is_finite() || !self.matrix.iter().all(finite) {
            return Err("non-finite ordered propagator".into());
        }
        if scale == 0.0 {
            return Err("ordered propagator underflow or loss of numerical rank".into());
        }
        // A lost component can dominate later even when the final trace is positive.
        let log_scale = scale.ln();
        if self.log_min_bound - log_scale.max(0.0) < f64::MIN_POSITIVE.ln() {
            return Err("ordered propagator underflow risk before or after normalization".into());
        }
        self.log_min_bound -= log_scale;
        self.matrix.apply(|z| *z /= scale);
        self.log_scale += shift + log_scale;
        if !self.log_scale.is_finite() {
            return Err("ordered propagator scale overflow".into());
        }
        Ok(())
    }
}

impl Model {
    pub(in crate::quantum) const PHASE_TOLERANCE: f64 = 1e-12;

    // The physical trace is (re + i im) * exp(log_scale). Never exponentiate
    // the scale for diagnostics, even when the physical trace is out of range.
    pub(in crate::quantum) fn trace_error(reason: &str, trace: Option<ScaledTrace>) -> String {
        let data = match trace {
            Some((re, im, scale)) => {
                format!("scaled trace re={re:e} im={im:e} log_scale={scale:e}")
            }
            None => {
                "trace unavailable (re=unavailable im=unavailable log_scale=unavailable)".into()
            }
        };
        format!(
            "{reason}; {data} phase_tolerance={:e}",
            Self::PHASE_TOLERANCE
        )
    }

    pub fn path_rejections(&self, limit: usize) -> Vec<String> {
        let mut errors = Vec::new();
        self.inspect(limit, &mut errors);
        if self.axes.is_empty() {
            errors.push("matrix paths require a continuous axis".into());
        }
        errors
    }

    fn accumulate_diagonal(h: &Matrix, dt: f64, logs: &mut [Sum]) -> bool {
        let size = logs.len();
        if !(0..size).all(|i| (0..size).all(|j| i == j || h[(i, j)] == C::default())) {
            return false;
        }
        for (i, log) in logs.iter_mut().enumerate() {
            log.add(-dt * h[(i, i)].re);
        }
        true
    }

    fn push_propagator(product: &mut Product, h: Matrix, dt: f64) -> Result<(), String> {
        let (energies, vectors) = Self::diagonalize(h)?;
        let ground = energies.iter().copied().fold(f64::INFINITY, f64::min);
        let mut weighted = vectors.clone();
        let mut min_exponent = 0.0_f64;
        for (mut v, e) in weighted.column_iter_mut().zip(energies) {
            let gap = e - ground;
            let exponent = if gap.is_finite() {
                -dt * gap
            } else {
                dt * ground - dt * e
            };
            if !e.is_finite() || !exponent.is_finite() {
                return Err("non-finite energy or propagator exponent".into());
            }
            min_exponent = min_exponent.min(exponent);
            v.scale_mut(exponent.exp());
        }
        if min_exponent < f64::MIN_POSITIVE.ln() {
            return Err("ordered propagator exponent underflow".into());
        }
        product.log_min_bound += min_exponent;
        product.push(&(weighted * vectors.adjoint()), -dt * ground)
    }

    fn ordered_product(&self, path: &[f64], beta: f64, limit: usize) -> Result<Product, String> {
        let d = self.axes.len();
        if d == 0 || path.is_empty() || !path.chunks_exact(d).remainder().is_empty() {
            return Err("expected one or more complete coordinate slices".into());
        }
        let dt = beta / (path.len() / d) as f64;
        if !dt.is_finite() || dt <= 0.0 {
            return Err("invalid imaginary-time step".into());
        }
        let mut errors = Vec::new();
        let basis = self.inspect(limit, &mut errors);
        if !errors.is_empty() {
            return Err(errors.join("; "));
        }
        let mut product = Product {
            matrix: Matrix::identity(basis.size, basis.size),
            log_scale: 0.0,
            log_min_bound: 0.0,
        };
        let mut diagonal = Some(vec![Sum::default(); basis.size]);
        for (t, x) in path.chunks_exact(d).enumerate() {
            if !x.iter().all(|v| v.is_finite()) {
                return Err(format!("slice {t}: non-finite coordinate"));
            }
            let h = self
                .matrix(x, limit)
                .map_err(|e| format!("slice {t}: {e}"))?;
            if let Some(logs) = &mut diagonal {
                if Self::accumulate_diagonal(&h, dt, logs) {
                    continue;
                }
                product
                    .set_diagonal(logs)
                    .map_err(|e| format!("slice {t}: {e}"))?;
                diagonal = None;
            }
            Self::push_propagator(&mut product, h, dt).map_err(|e| format!("slice {t}: {e}"))?;
        }
        if let Some(logs) = diagonal {
            product.set_diagonal(&logs)?;
        }
        Ok(product)
    }

    /// Tr[exp(-dt V_last) ... exp(-dt V_first)] without the free kinetic links.
    pub fn ordered_trace(&self, path: &[f64], beta: f64, limit: usize) -> Result<C, String> {
        let p = self
            .ordered_product(path, beta, limit)
            .map_err(|e| Self::trace_error(&e, None))?;
        let trace = p.trace()?;
        let magnitude = trace.norm();
        if magnitude == 0.0 {
            return Ok(C::default());
        }
        let result = (trace / magnitude) * (p.log_scale + magnitude.ln()).exp();
        if !finite(&result) || result.norm() == 0.0 {
            return Err(Self::trace_error(
                "trace outside floating point range (overflow or underflow)",
                Some((trace.re, trace.im, p.log_scale)),
            ));
        }
        Ok(result)
    }

    /// Positive real weights only. A phase or sign error aborts the entire update.
    pub fn ordered_log_weight(&self, path: &[f64], beta: f64, limit: usize) -> Result<f64, String> {
        let (weight, trace) = self.path_log_weight(path, beta, limit)?;
        weight.ok_or_else(|| Self::trace_error("zero ordered trace", Some(trace)))
    }

    // None denotes an exact zero of the scaled trace, never exp(log_weight) == 0.
    pub(in crate::quantum) fn path_log_weight(
        &self,
        path: &[f64],
        beta: f64,
        limit: usize,
    ) -> Result<(Option<f64>, ScaledTrace), String> {
        let p = self
            .ordered_product(path, beta, limit)
            .map_err(|e| Self::trace_error(&e, None))?;
        let z = p.trace()?;
        let trace = (z.re, z.im, p.log_scale);
        if z == C::default() {
            return Ok((None, trace));
        }
        if z.im.abs() / z.re.abs() > Self::PHASE_TOLERANCE {
            return Err(Self::trace_error(
                "complex phase in ordered trace",
                Some(trace),
            ));
        }
        if z.re < 0.0 {
            return Err(Self::trace_error("negative ordered trace", Some(trace)));
        }
        let log_weight = p.log_scale + z.re.ln();
        if !log_weight.is_finite() {
            return Err(Self::trace_error(
                "non-finite ordered log weight",
                Some(trace),
            ));
        }
        Ok((Some(log_weight), trace))
    }

    // The first bead is a fixed time origin on a translation-invariant thermal loop.
    pub(in crate::quantum) fn insertions(
        &self,
        path: &[f64],
        beta: f64,
        limit: usize,
        out: &mut Vec<f64>,
    ) -> Result<(), String> {
        if self.observables.is_empty() {
            return Ok(());
        }
        let p = self
            .ordered_product(path, beta, limit)
            .map_err(|e| Self::trace_error(&e, None))?;
        let z = p.trace()?;
        let trace = Some((z.re, z.im, p.log_scale));
        if z == C::default() {
            return Err(Self::trace_error("zero ordered trace at insertion", trace));
        }
        // Normalize the denominator before complex division to avoid squaring a tiny trace.
        let scale = z.norm();
        for (name, op) in &self.observables {
            let a = self.operator_matrix(op, &path[..self.axes.len()], limit)?;
            let mean = (compensated_trace(&(&p.matrix * a)) / scale) / (z / scale);
            if !finite(&mean) {
                return Err(Self::trace_error(
                    &format!("non-finite insertion {name}"),
                    trace,
                ));
            }
            out.extend([mean.re, mean.im]);
        }
        Ok(())
    }
}
