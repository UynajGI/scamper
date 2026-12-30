//! Finite-size scaling for square Ising lattices and correlated observations.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalingError {
    InvalidSamples,
    InvalidCurve,
    InvalidSpec,
    InvalidCovariance,
    RankDeficient,
}

impl std::fmt::Display for ScalingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "finite-size scaling error: {self:?}")
    }
}

impl std::error::Error for ScalingError {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point {
    pub l: usize,
    pub beta: f64,
    pub value: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IsingRow {
    pub l: usize,
    pub beta: f64,
    pub count: usize,
    pub mean: f64,
    pub abs_mean: f64,
    pub m2: f64,
    pub m4: f64,
    pub binder: f64,
}

impl IsingRow {
    pub fn binder_point(&self) -> Point {
        Point {
            l: self.l,
            beta: self.beta,
            value: self.binder,
        }
    }
}

/// Compute moments per spin from signed total magnetizations of ±1 spins.
pub fn ising_row(l: usize, beta: f64, samples: &[i64]) -> Result<IsingRow, ScalingError> {
    let sites = l.checked_mul(l).ok_or(ScalingError::InvalidSamples)? as u64;
    if sites == 0 || !beta.is_finite() || samples.is_empty() {
        return Err(ScalingError::InvalidSamples);
    }
    let mut sums = [0.0; 4];
    for &m in samples {
        let magnitude = m.unsigned_abs();
        if magnitude > sites || !(sites - magnitude).is_multiple_of(2) {
            return Err(ScalingError::InvalidSamples);
        }
        let m = m as f64;
        sums[0] += m;
        sums[1] += m.abs();
        sums[2] += m * m;
        sums[3] += m.powi(4);
    }
    if sums[2] == 0.0 {
        return Err(ScalingError::InvalidSamples);
    }
    let moment = |i: usize, k| sums[i] / (samples.len() as f64 * (sites as f64).powi(k));
    let m2 = moment(2, 2);
    let m4 = moment(3, 4);
    Ok(IsingRow {
        l,
        beta,
        count: samples.len(),
        mean: moment(0, 1),
        abs_mean: moment(1, 1),
        m2,
        m4,
        binder: 1.0 - m4 / (3.0 * m2 * m2),
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crossing {
    pub bracket: [f64; 2],
    /// None denotes a coincident interval with no unique root.
    pub beta: Option<f64>,
}

fn valid_point(p: &Point) -> bool {
    p.l > 0 && p.beta.is_finite() && p.value.is_finite()
}

/// Find all piecewise-linear intersections on a common increasing beta grid.
pub fn crossings(a: &[Point], b: &[Point]) -> Result<Vec<Crossing>, ScalingError> {
    if a.len() < 2 || a.len() != b.len() || a[0].l == b[0].l {
        return Err(ScalingError::InvalidCurve);
    }
    let mut delta = Vec::with_capacity(a.len());
    for (i, (p, q)) in a.iter().zip(b).enumerate() {
        let d = p.value - q.value;
        if !valid_point(p)
            || !valid_point(q)
            || !d.is_finite()
            || p.l != a[0].l
            || q.l != b[0].l
            || p.beta != q.beta
            || (i > 0 && a[i - 1].beta >= p.beta)
        {
            return Err(ScalingError::InvalidCurve);
        }
        delta.push(d);
    }
    let mut roots = Vec::new();
    let mut i = 0;
    while i < a.len() {
        let left = a[i].beta;
        if delta[i] == 0.0 {
            while delta.get(i + 1) == Some(&0.0) {
                i += 1;
            }
            roots.push(Crossing {
                bracket: [left, a[i].beta],
                beta: (left == a[i].beta).then_some(left),
            });
        } else if i + 1 < a.len()
            && delta[i].signum() != delta[i + 1].signum()
            && delta[i + 1] != 0.0
        {
            let right = a[i + 1].beta;
            let scale = delta[i].abs().max(delta[i + 1].abs());
            let t = (delta[i] / scale) / (delta[i] / scale - delta[i + 1] / scale);
            roots.push(Crossing {
                bracket: [left, right],
                beta: Some((1.0 - t) * left + t * right),
            });
        }
        i += 1;
    }
    Ok(roots)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Model {
    Constant,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Correction {
    None,
    Additive { omega: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitSpec {
    pub beta_window: [f64; 2],
    pub beta_c: f64,
    pub nu: f64,
    pub power: f64,
    pub model: Model,
    pub correction: Correction,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FitResult {
    pub spec: FitSpec,
    pub indices: Vec<usize>,
    /// Intercept, optional slope, then optional correction amplitude.
    pub coefficients: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
    pub chi2: f64,
    pub dof: usize,
    pub collapsed: Vec<[f64; 2]>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// Factor the selected principal submatrix as L Lᵀ, solving L z = v
// for each design column and the observations as each row becomes available.
fn whiten(
    cov: &[Vec<f64>],
    indices: &[usize],
    columns: &mut [Vec<f64>],
) -> Result<(), ScalingError> {
    let mut lower: Vec<Vec<f64>> = Vec::with_capacity(indices.len());
    for (i, &source) in indices.iter().enumerate() {
        let mut row = Vec::with_capacity(i + 1);
        for (j, prev) in lower.iter().enumerate() {
            row.push((cov[source][indices[j]] - dot(&row, &prev[..j])) / prev[j]);
        }
        let pivot = cov[source][source] - dot(&row, &row);
        if !pivot.is_finite() || pivot <= 0.0 {
            return Err(ScalingError::InvalidCovariance);
        }
        let diag = pivot.sqrt();
        for v in columns.iter_mut() {
            v[i] = (v[i] - dot(&row, &v[..i])) / diag;
        }
        row.push(diag);
        lower.push(row);
    }
    Ok(())
}

fn validate_fit(data: &[Point], cov: &[Vec<f64>], spec: FitSpec) -> Result<(), ScalingError> {
    let [lo, hi] = spec.beta_window;
    if ![lo, hi, spec.beta_c, spec.nu, spec.power]
        .iter()
        .all(|x| x.is_finite())
        || lo > hi
        || spec.nu <= 0.0
        || matches!(spec.correction, Correction::Additive { omega } if !omega.is_finite() || omega <= 0.0)
    {
        return Err(ScalingError::InvalidSpec);
    }
    if !data.iter().all(valid_point) {
        return Err(ScalingError::InvalidCurve);
    }
    if cov.len() != data.len() || cov.iter().any(|row| row.len() != data.len()) {
        return Err(ScalingError::InvalidCovariance);
    }
    for (i, row) in cov.iter().enumerate() {
        if row
            .iter()
            .enumerate()
            .any(|(j, &v)| !v.is_finite() || v != cov[j][i])
        {
            return Err(ScalingError::InvalidCovariance);
        }
    }
    Ok(())
}

// Reorthogonalized Gram-Schmidt. Apply the same column operations
// to the identity to obtain R^-1 without forming normal equations.
fn orthonormalize(
    v: &mut [f64],
    basis: &[Vec<f64>],
    weights: &mut [f64],
    inverse: &[Vec<f64>],
) -> Result<(), ScalingError> {
    let original = dot(v, v).sqrt();
    for _ in 0..2 {
        for (q, w) in basis.iter().zip(inverse) {
            let projection = dot(v, q);
            for (a, b) in v.iter_mut().zip(q) {
                *a -= projection * b;
            }
            for (a, b) in weights.iter_mut().zip(w) {
                *a -= projection * b;
            }
        }
    }
    let norm = dot(v, v).sqrt();
    if !norm.is_finite() || norm <= f64::EPSILON * v.len() as f64 * original {
        return Err(ScalingError::RankDeficient);
    }
    for a in v.iter_mut().chain(weights) {
        *a /= norm;
    }
    Ok(())
}

/// Fit y L^power = a + b x + c L^(-omega), x = (beta - beta_c) L^(1/nu).
/// The window is inclusive and covariance is supplied in the original y units.
pub fn fit(data: &[Point], cov: &[Vec<f64>], spec: FitSpec) -> Result<FitResult, ScalingError> {
    validate_fit(data, cov, spec)?;
    let [lo, hi] = spec.beta_window;
    let indices: Vec<_> = data
        .iter()
        .enumerate()
        .filter_map(|(i, p)| (lo..=hi).contains(&p.beta).then_some(i))
        .collect();
    let linear = spec.model == Model::Linear;
    let corrected = spec.correction != Correction::None;
    let k = 1 + usize::from(linear) + usize::from(corrected);
    if indices.len() < k {
        return Err(ScalingError::RankDeficient);
    }
    let mut columns = vec![Vec::with_capacity(indices.len()); k + 1];
    let mut collapsed = Vec::with_capacity(indices.len());
    let mut corrections = Vec::with_capacity(indices.len());
    for &i in &indices {
        let p = data[i];
        let l = p.l as f64;
        let x = (p.beta - spec.beta_c) * l.powf(spec.nu.recip());
        let scale = l.powf(spec.power);
        let y = p.value * scale;
        if !x.is_finite() || !y.is_finite() || !scale.recip().is_finite() {
            return Err(ScalingError::InvalidSpec);
        }
        collapsed.push([x, y]);
        columns[0].push(scale.recip());
        if linear {
            columns[1].push(x / scale);
        }
        if let Correction::Additive { omega } = spec.correction {
            let term = l.powf(-omega);
            columns[k - 1].push(term / scale);
            corrections.push(term);
        }
        columns[k].push(p.value);
    }
    whiten(cov, &indices, &mut columns)?;
    let mut residual = columns.pop().expect("observation column");
    let mut coefficients = vec![0.0; k];
    let mut covariance = vec![vec![0.0; k]; k];
    let mut inverse: Vec<Vec<f64>> = Vec::with_capacity(k);
    for j in 0..k {
        let (basis, rest) = columns.split_at_mut(j);
        let v = &mut rest[0];
        let mut weights = vec![0.0; k];
        weights[j] = 1.0;
        orthonormalize(v, basis, &mut weights, &inverse)?;
        let amplitude = dot(v, &residual);
        for (r, q) in residual.iter_mut().zip(v) {
            *r -= amplitude * *q;
        }
        for (i, &w) in weights.iter().enumerate() {
            coefficients[i] += w * amplitude;
            for (entry, other) in covariance[i].iter_mut().zip(&weights) {
                *entry += w * other;
            }
        }
        inverse.push(weights);
    }
    for (point, term) in collapsed.iter_mut().zip(corrections) {
        point[1] -= coefficients[k - 1] * term;
    }
    Ok(FitResult {
        spec,
        dof: indices.len() - k,
        indices,
        coefficients,
        covariance,
        chi2: dot(&residual, &residual),
        collapsed,
    })
}
