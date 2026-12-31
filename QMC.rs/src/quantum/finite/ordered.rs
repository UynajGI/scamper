use super::{finite, Matrix, Model, C};

struct Product {
    matrix: Matrix,
    log_scale: f64,
}

impl Product {
    fn push(&mut self, factor: &Matrix, shift: f64) -> Result<(), String> {
        self.matrix = factor * &self.matrix;
        let scale = self.matrix.iter().map(|z| z.norm()).fold(0.0, f64::max);
        if !scale.is_finite() || scale <= 0.0 || !self.matrix.iter().all(finite) {
            return Err("ordered propagator lost numerical rank or overflowed".into());
        }
        self.matrix.apply(|z| *z /= scale);
        self.log_scale += shift + scale.ln();
        if !self.log_scale.is_finite() {
            return Err("ordered propagator scale overflow".into());
        }
        Ok(())
    }
}

impl Model {
    pub fn path_rejections(&self, limit: usize) -> Vec<String> {
        let mut errors = Vec::new();
        self.inspect(limit, &mut errors);
        if self.axes.is_empty() {
            errors.push("matrix paths require a continuous axis".into());
        }
        errors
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
        };
        for (t, x) in path.chunks_exact(d).enumerate() {
            let (energies, vectors) = self
                .eigensystem(x, limit)
                .map_err(|e| format!("slice {t}: {e}"))?;
            let ground = energies.iter().copied().fold(f64::INFINITY, f64::min);
            let mut weighted = vectors.clone();
            for (mut v, e) in weighted.column_iter_mut().zip(energies) {
                let gap = e - ground;
                let exponent = if gap.is_finite() {
                    -dt * gap
                } else {
                    dt * ground - dt * e
                };
                v.scale_mut(exponent.exp());
            }
            product.push(&(weighted * vectors.adjoint()), -dt * ground)?;
        }
        Ok(product)
    }

    /// Tr[exp(-dt V_last) ... exp(-dt V_first)] without the free kinetic links.
    pub fn ordered_trace(&self, path: &[f64], beta: f64, limit: usize) -> Result<C, String> {
        let p = self.ordered_product(path, beta, limit)?;
        let trace = p.matrix.trace();
        let magnitude = trace.norm();
        if magnitude == 0.0 {
            return Ok(C::default());
        }
        let result = (trace / magnitude) * (p.log_scale + magnitude.ln()).exp();
        if !finite(&result) || result.norm() == 0.0 {
            return Err("trace outside floating point range".into());
        }
        Ok(result)
    }

    /// Positive real weights only. A phase or sign error aborts the entire update.
    pub fn ordered_log_weight(&self, path: &[f64], beta: f64, limit: usize) -> Result<f64, String> {
        let p = self.ordered_product(path, beta, limit)?;
        let trace = p.matrix.trace();
        if !finite(&trace) || trace.im.abs() > 1e-12 * trace.re.abs() {
            return Err("complex phase in ordered trace".into());
        }
        if trace.re <= 0.0 {
            return Err("negative or zero ordered trace".into());
        }
        let log_weight = p.log_scale + trace.re.ln();
        if !log_weight.is_finite() {
            return Err("non-finite ordered log weight".into());
        }
        Ok(log_weight)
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
        let p = self.ordered_product(path, beta, limit)?;
        let z = p.matrix.trace();
        for (name, op) in &self.observables {
            let a = self.operator_matrix(op, &path[..self.axes.len()], limit)?;
            let mean = (&p.matrix * a).trace() / z;
            if !finite(&mean) {
                return Err(format!("non-finite insertion {name}"));
            }
            out.extend([mean.re, mean.im]);
        }
        Ok(())
    }
}
