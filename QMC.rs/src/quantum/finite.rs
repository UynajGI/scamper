//! Dense finite bases. Site zero is the most significant tensor index.
use super::{Axis, Identity};
use nalgebra::{Complex, DMatrix, SymmetricEigen};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::{Add, Mul},
    sync::Arc,
};

mod grid;
mod ordered;
pub use grid::AxisGrid;

type C = Complex<f64>;
type Matrix = DMatrix<C>;
type Callback = dyn Fn(&[f64]) -> Result<C, String> + Send + Sync;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum Site {
    Fermion { id: String },
    Boson { id: String, max_occupation: usize },
    Finite { id: String, dimension: usize },
}

impl Site {
    pub fn fermion(id: impl Into<String>) -> Self {
        Self::Fermion { id: id.into() }
    }
    /// Occupations run from zero through `max_occupation`, inclusive.
    pub fn boson(id: impl Into<String>, max_occupation: usize) -> Self {
        Self::Boson {
            id: id.into(),
            max_occupation,
        }
    }
    pub fn finite(id: impl Into<String>, dimension: usize) -> Self {
        Self::Finite {
            id: id.into(),
            dimension,
        }
    }
    pub fn id(&self) -> &str {
        match self {
            Self::Fermion { id } | Self::Boson { id, .. } | Self::Finite { id, .. } => id,
        }
    }
    pub fn dimension(&self) -> Result<usize, String> {
        match self {
            Self::Fermion { .. } => Ok(2),
            Self::Boson { max_occupation, .. } => max_occupation
                .checked_add(1)
                .ok_or_else(|| "occupation dimension overflow".into()),
            Self::Finite { dimension: 0, .. } => Err("zero dimension".into()),
            Self::Finite { dimension, .. } => Ok(*dimension),
        }
    }
}

#[derive(Clone, Copy, Serialize)]
enum Kind {
    Annihilate,
    Create,
    Number,
    Position,
    ProjectedPositionSquared,
}

#[derive(Clone)]
enum Expr {
    Scalar(C),
    Coefficient(Identity, Arc<Callback>, bool),
    Mode(usize, Kind),
    Local(usize, Matrix),
    Unit(usize, usize, usize),
    Sum(Operator, Operator),
    Product(Operator, Operator),
    Annotated(Operator, Value),
}

/// Products act on kets from right to left. Local matrices and matrix units
/// are ordinary tensor factors. Use create/annihilate for odd fermionic fields.
#[derive(Clone)]
pub struct Operator(Arc<Expr>);

impl Operator {
    fn new(expr: Expr) -> Self {
        Self(Arc::new(expr))
    }
    pub fn scalar(value: impl Into<C>) -> Self {
        Self::new(Expr::Scalar(value.into()))
    }
    pub fn identity() -> Self {
        Self::scalar(1.0)
    }
    /// A deterministic scalar function of coordinates in model axis order.
    pub fn coefficient(
        identity: Identity,
        f: impl Fn(&[f64]) -> Result<C, String> + Send + Sync + 'static,
    ) -> Self {
        Self::new(Expr::Coefficient(identity, Arc::new(f), false))
    }
    pub fn local(site: usize, matrix: Matrix) -> Self {
        Self::new(Expr::Local(site, matrix))
    }
    /// The local matrix unit |row><column|.
    pub fn matrix_unit(site: usize, row: usize, column: usize) -> Self {
        Self::new(Expr::Unit(site, row, column))
    }
    pub fn annihilate(site: usize) -> Self {
        Self::new(Expr::Mode(site, Kind::Annihilate))
    }
    pub fn create(site: usize) -> Self {
        Self::new(Expr::Mode(site, Kind::Create))
    }
    pub fn number(site: usize) -> Self {
        Self::new(Expr::Mode(site, Kind::Number))
    }
    /// Dimensionless P x P, x = (a + a†)/sqrt(2).
    pub fn position(site: usize) -> Self {
        Self::new(Expr::Mode(site, Kind::Position))
    }
    /// P x² P includes the excursion above the cutoff. For (P x P)²
    /// multiply two `position` operators explicitly.
    pub fn projected_position_squared(site: usize) -> Self {
        Self::new(Expr::Mode(site, Kind::ProjectedPositionSquared))
    }
    /// Supply P D² P independently of the projected dipole P D P.
    /// For (P D P)², use the product of two projected dipoles.
    pub fn projected_square(square: Operator) -> Self {
        Self::new(Expr::Annotated(
            square,
            json!({"projection":"project_after_square"}),
        ))
    }
    pub fn dagger(&self) -> Self {
        match self.0.as_ref() {
            Expr::Annotated(a, info) => Self::new(Expr::Annotated(a.dagger(), info.clone())),
            Expr::Scalar(c) => Self::scalar(c.conj()),
            Expr::Coefficient(id, f, conj) => {
                Self::new(Expr::Coefficient(id.clone(), f.clone(), !*conj))
            }
            Expr::Mode(s, Kind::Annihilate) => Self::create(*s),
            Expr::Mode(s, Kind::Create) => Self::annihilate(*s),
            Expr::Mode(..) => self.clone(),
            Expr::Local(s, m) => Self::local(*s, m.adjoint()),
            Expr::Unit(s, i, j) => Self::matrix_unit(*s, *j, *i),
            Expr::Sum(a, b) => a.dagger() + b.dagger(),
            Expr::Product(a, b) => b.dagger() * a.dagger(),
        }
    }
    fn metadata(&self) -> Value {
        match self.0.as_ref() {
            Expr::Annotated(a, info) => json!({"operator":a.metadata(),"convention":info}),
            Expr::Scalar(c) => json!({"scalar":[c.re,c.im]}),
            Expr::Coefficient(id, _, conj) => json!({"coefficient":id,"conjugate":conj}),
            Expr::Mode(s, k) => json!({"mode":k,"site":s}),
            Expr::Local(s, m) => {
                json!({"site":s,"dimension":m.nrows(),"column_major":m.iter().map(|c| [c.re,c.im]).collect::<Vec<_>>()})
            }
            Expr::Unit(s, i, j) => json!({"matrix_unit":[s,i,j]}),
            Expr::Sum(a, b) => json!({"sum":[a.metadata(),b.metadata()]}),
            Expr::Product(a, b) => json!({"product":[a.metadata(),b.metadata()]}),
        }
    }
}
impl Add for Operator {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(Expr::Sum(self, rhs))
    }
}
impl Mul for Operator {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(Expr::Product(self, rhs))
    }
}
macro_rules! scale {
    ($t:ty) => {
        impl Mul<$t> for Operator {
            type Output = Operator;
            fn mul(self, rhs: $t) -> Operator {
                self * Operator::scalar(rhs)
            }
        }
        impl Mul<Operator> for $t {
            type Output = Operator;
            fn mul(self, rhs: Operator) -> Operator {
                Operator::scalar(self) * rhs
            }
        }
    };
}
scale!(f64);
scale!(C);

#[derive(Clone)]
pub struct Model {
    pub axes: Vec<Axis>,
    pub sites: Vec<Site>,
    pub hamiltonian: Operator,
    pub observables: Vec<(String, Operator)>,
}

fn finite(c: &C) -> bool {
    c.re.is_finite() && c.im.is_finite()
}

impl Operator {
    fn diagnose(&self, sites: &[Site], path: &str, errors: &mut Vec<String>) {
        let problem = match self.0.as_ref() {
            Expr::Annotated(a, _) => return a.diagnose(sites, path, errors),
            Expr::Sum(a, b) | Expr::Product(a, b) => {
                a.diagnose(sites, &format!("{path}.left"), errors);
                b.diagnose(sites, &format!("{path}.right"), errors);
                return;
            }
            Expr::Scalar(c) => (!finite(c)).then(|| "non-finite scalar".into()),
            Expr::Coefficient(id, _, _) => id.validate().err(),
            Expr::Mode(s, _) | Expr::Local(s, _) | Expr::Unit(s, _, _) => {
                let Some(site) = sites.get(*s) else {
                    errors.push(format!("{path}: unknown site {s}"));
                    return;
                };
                let Ok(d) = site.dimension() else {
                    errors.push(format!("{path}: invalid dimension at site {s}"));
                    return;
                };
                match self.0.as_ref() {
                    Expr::Mode(_, Kind::Position | Kind::ProjectedPositionSquared)
                        if !matches!(site, Site::Boson { .. }) =>
                    {
                        Some(format!("site {s} requires a boson"))
                    }
                    Expr::Mode(..) if matches!(site, Site::Finite { .. }) => {
                        Some(format!("site {s} has no Fock basis"))
                    }
                    Expr::Local(_, m) if m.shape() != (d, d) => {
                        Some(format!("site {s} requires a {d} by {d} matrix"))
                    }
                    Expr::Local(_, m) if !m.iter().all(finite) => {
                        Some(format!("non-finite matrix at site {s}"))
                    }
                    Expr::Unit(_, i, j) if *i >= d || *j >= d => {
                        Some(format!("matrix unit ({i},{j}) outside site {s}"))
                    }
                    _ => None,
                }
            }
        };
        if let Some(reason) = problem {
            errors.push(format!("{path}: {reason}"));
        }
    }
}

struct Basis<'a> {
    sites: &'a [Site],
    dims: Vec<usize>,
    size: usize,
}
impl Basis<'_> {
    fn jordan_wigner_sign(&self, s: usize, mut left: usize) -> f64 {
        let mut sign = 1.0;
        for k in (0..s).rev() {
            if matches!(self.sites[k], Site::Fermion { .. }) && left % 2 == 1 {
                sign = -sign;
            }
            left /= self.dims[k];
        }
        sign
    }

    fn fill_local_column(op: &Expr, n: usize, d: usize, sign: f64, mut put: impl FnMut(usize, C)) {
        let v = n as f64;
        match op {
            Expr::Local(_, a) => {
                for i in 0..d {
                    put(i, a[(i, n)]);
                }
            }
            Expr::Unit(_, i, j) => {
                if n == *j {
                    put(*i, 1.0.into());
                }
            }
            Expr::Mode(_, Kind::Number) => put(n, v.into()),
            Expr::Mode(_, Kind::Annihilate) => {
                if n > 0 {
                    put(n - 1, (sign * v.sqrt()).into());
                }
            }
            Expr::Mode(_, Kind::Create) => {
                if n + 1 < d {
                    put(n + 1, (sign * (v + 1.0).sqrt()).into());
                }
            }
            Expr::Mode(_, Kind::Position) => {
                if n > 0 {
                    put(n - 1, (v / 2.0).sqrt().into());
                }
                if n + 1 < d {
                    put(n + 1, ((v + 1.0) / 2.0).sqrt().into());
                }
            }
            Expr::Mode(_, Kind::ProjectedPositionSquared) => {
                put(n, (v + 0.5).into());
                if n > 1 {
                    put(n - 2, (0.5 * (v * (v - 1.0)).sqrt()).into());
                }
                if n + 2 < d {
                    put(n + 2, (0.5 * ((v + 1.0) * (v + 2.0)).sqrt()).into());
                }
            }
            _ => unreachable!("only local factors are embedded"),
        }
    }

    // Fill one tensor column at a time, with the JW string evaluated on the ket.
    fn embed(&self, s: usize, op: &Expr) -> Matrix {
        let d = self.dims[s];
        let stride: usize = self.dims[s + 1..].iter().product();
        let odd = matches!(op, Expr::Mode(_, Kind::Create | Kind::Annihilate))
            && matches!(self.sites[s], Site::Fermion { .. });
        let mut m = Matrix::zeros(self.size, self.size);
        for col in 0..self.size {
            let n = (col / stride) % d;
            let base = col - n * stride;
            let sign = if odd {
                self.jordan_wigner_sign(s, col / stride / d)
            } else {
                1.0
            };
            Self::fill_local_column(op, n, d, sign, |i, c| m[(base + i * stride, col)] = c);
        }
        m
    }
    fn eval(&self, op: &Operator, x: &[f64]) -> Result<Matrix, String> {
        let m = match op.0.as_ref() {
            Expr::Annotated(a, _) => self.eval(a, x)?,
            Expr::Scalar(c) => Matrix::from_diagonal_element(self.size, self.size, *c),
            Expr::Coefficient(id, f, conj) => {
                let c = f(x).map_err(|e| format!("{}: {e}", id.name))?;
                if !finite(&c) {
                    return Err(format!("{}: non-finite coefficient", id.name));
                }
                Matrix::from_diagonal_element(
                    self.size,
                    self.size,
                    if *conj { c.conj() } else { c },
                )
            }
            Expr::Mode(s, _) | Expr::Local(s, _) | Expr::Unit(s, _, _) => {
                self.embed(*s, op.0.as_ref())
            }
            Expr::Sum(a, b) => self.eval(a, x)? + self.eval(b, x)?,
            Expr::Product(a, b) => self.eval(a, x)? * self.eval(b, x)?,
        };
        if !m.iter().all(finite) {
            return Err("non-finite operator matrix".into());
        }
        Ok(m)
    }
}

impl Model {
    fn inspect(&self, limit: usize, errors: &mut Vec<String>) -> Basis<'_> {
        let mut ids = BTreeSet::new();
        for (i, axis) in self.axes.iter().enumerate() {
            if let Err(e) = axis.validate() {
                errors.push(format!("axis {i}: {e}"));
            }
            if !ids.insert(axis.id.as_str()) {
                errors.push(format!("duplicate id {}", axis.id));
            }
        }
        let mut dims = Vec::with_capacity(self.sites.len());
        let mut size = Some(1usize);
        for (i, site) in self.sites.iter().enumerate() {
            if site.id().trim().is_empty() || !ids.insert(site.id()) {
                errors.push(format!("site {i}: empty or duplicate id {}", site.id()));
            }
            match site.dimension() {
                Err(e) => errors.push(format!("site {i}: {e}")),
                Ok(d) => {
                    dims.push(d);
                    size = size.and_then(|n| n.checked_mul(d));
                }
            }
        }
        match size {
            None => errors.push("tensor dimension overflow".into()),
            Some(n) => {
                if n > limit {
                    errors.push(format!("dimension {n} exceeds limit {limit}"));
                }
                if n > (isize::MAX as usize / std::mem::size_of::<C>()) / n {
                    errors.push("dense matrix byte size overflow".into());
                }
            }
        }
        self.hamiltonian
            .diagnose(&self.sites, "hamiltonian", errors);
        let mut names = BTreeSet::new();
        for (i, (name, op)) in self.observables.iter().enumerate() {
            if name.trim().is_empty() || !names.insert(name) {
                errors.push(format!("observable {i}: empty or duplicate name {name}"));
            }
            op.diagnose(&self.sites, &format!("observable[{i}] {name}"), errors);
        }
        Basis {
            sites: &self.sites,
            dims,
            size: size.unwrap_or(0),
        }
    }
    fn coordinates(&self, x: &[f64], errors: &mut Vec<String>) {
        if x.len() != self.axes.len() {
            errors.push(format!(
                "expected {} coordinates, got {}",
                self.axes.len(),
                x.len()
            ));
        }
        for (axis, &v) in self.axes.iter().zip(x) {
            if !v.is_finite() || !axis.contains(v) {
                errors.push(format!("{}: invalid coordinate {v}", axis.id));
            }
        }
    }
    /// Static diagnostics only. No callback execution or dense allocation.
    pub fn matrix_rejections(&self, x: &[f64], limit: usize) -> Vec<String> {
        let mut errors = Vec::new();
        self.inspect(limit, &mut errors);
        self.coordinates(x, &mut errors);
        errors
    }
    /// Thermal diagonalization traces over finite sites only.
    pub fn thermal_rejections(&self, beta: f64, limit: usize) -> Vec<String> {
        let mut errors = Vec::new();
        self.inspect(limit, &mut errors);
        if !beta.is_finite() || beta <= 0.0 {
            errors.push("beta must be finite and positive".into());
        }
        for axis in &self.axes {
            errors.push(format!("axis {} requires continuous integration", axis.id));
        }
        errors
    }
    pub fn metadata(&self) -> Result<Value, String> {
        let mut errors = Vec::new();
        self.inspect(usize::MAX, &mut errors);
        if !errors.is_empty() {
            return Err(errors.join("; "));
        }
        Ok(json!({
            "schema":"finite-v1", "axes":self.axes, "sites":self.sites,
            "basis":"site-zero-most-significant", "fermions":"Jordan-Wigner-left",
            "bosons":"inclusive-max-occupation", "position":"(a+a_dagger)/sqrt(2)",
            "hamiltonian":self.hamiltonian.metadata(),
            "observables":self.observables.iter().map(|(name,op)| json!({"name":name,"operator":op.metadata()})).collect::<Vec<_>>()
        }))
    }
    /// Evaluate any operator, including non-Hermitian transitions.
    pub fn operator_matrix(
        &self,
        op: &Operator,
        x: &[f64],
        limit: usize,
    ) -> Result<Matrix, String> {
        let mut errors = Vec::new();
        let basis = self.inspect(limit, &mut errors);
        self.coordinates(x, &mut errors);
        op.diagnose(&self.sites, "operator", &mut errors);
        if !errors.is_empty() {
            return Err(errors.join("; "));
        }
        basis.eval(op, x)
    }
    /// Evaluate H at fixed coordinates. Check both triangles before diagonalization.
    pub fn matrix(&self, x: &[f64], limit: usize) -> Result<Matrix, String> {
        let mut errors = Vec::new();
        let basis = self.inspect(limit, &mut errors);
        self.coordinates(x, &mut errors);
        if !errors.is_empty() {
            return Err(errors.join("; "));
        }
        let h = basis.eval(&self.hamiltonian, x)?;
        for i in 0..basis.size {
            for j in 0..=i {
                let a = h[(i, j)];
                let b = h[(j, i)].conj();
                let scale =
                    a.re.abs()
                        .max(a.im.abs())
                        .max(b.re.abs())
                        .max(b.im.abs())
                        .max(1.0);
                if (a - b).norm() > 1e-12 * scale {
                    return Err(format!("non-Hermitian Hamiltonian at ({i},{j})"));
                }
            }
        }
        Ok(h)
    }
    pub fn matrix_element(
        &self,
        op: &Operator,
        row: usize,
        column: usize,
        x: &[f64],
        limit: usize,
    ) -> Result<C, String> {
        self.operator_matrix(op, x, limit)?
            .get((row, column))
            .copied()
            .ok_or_else(|| format!("matrix element ({row},{column}) out of bounds"))
    }
    pub fn thermal(&self, beta: f64, limit: usize) -> Result<ThermalResult, String> {
        let errors = self.thermal_rejections(beta, limit);
        if !errors.is_empty() {
            return Err(errors.join("; "));
        }
        self.thermal_at(&[], beta, limit)
    }
    fn eigensystem(&self, x: &[f64], limit: usize) -> Result<(Vec<f64>, Matrix), String> {
        Self::diagonalize(self.matrix(x, limit)?)
    }
    fn diagonalize(h: Matrix) -> Result<(Vec<f64>, Matrix), String> {
        let n = h.nrows();
        let (values, vectors) = if n == 1 {
            (vec![h[(0, 0)].re], Matrix::identity(1, 1))
        } else {
            let eig = SymmetricEigen::try_new(h, f64::EPSILON, 1000usize.saturating_mul(n))
                .ok_or_else(|| "Hermitian eigensolver did not converge".to_string())?;
            (eig.eigenvalues.as_slice().to_vec(), eig.eigenvectors)
        };
        if !values.iter().all(|v| v.is_finite()) || !vectors.iter().all(finite) {
            return Err("non-finite eigensystem".into());
        }
        Ok((values, vectors))
    }
    /// Trace over the finite sites at fixed continuous coordinates.
    pub fn thermal_at(&self, x: &[f64], beta: f64, limit: usize) -> Result<ThermalResult, String> {
        if !beta.is_finite() || beta <= 0.0 {
            return Err("beta must be finite and positive".into());
        }
        let (values, vectors) = self.eigensystem(x, limit)?;
        let n = values.len();
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
        let eigenvalues: Vec<_> = order.iter().map(|&i| values[i]).collect();
        let ground = eigenvalues[0];
        let mut probabilities: Vec<_> = eigenvalues
            .iter()
            .map(|&e| {
                let gap = e - ground;
                let exponent = if gap.is_finite() {
                    -beta * gap
                } else {
                    beta * ground - beta * e
                };
                exponent.exp()
            })
            .collect();
        let z: f64 = probabilities.iter().sum();
        for p in &mut probabilities {
            *p /= z;
        }
        let log_partition = z.ln() - beta * ground;
        let energy: f64 = eigenvalues
            .iter()
            .zip(&probabilities)
            .map(|(e, p)| e * p)
            .sum();
        if !energy.is_finite() || !log_partition.is_finite() {
            return Err("thermal result overflow".into());
        }
        let mut observables = BTreeMap::new();
        for (name, op) in &self.observables {
            let a = self
                .operator_matrix(op, x, limit)
                .map_err(|e| format!("observable {name}: {e}"))?;
            let mut mean = C::default();
            for (&i, &p) in order.iter().zip(&probabilities) {
                let v = vectors.column(i);
                mean += v.dotc(&(&a * v)) * p;
            }
            if !finite(&mean) {
                return Err(format!("observable {name}: non-finite expectation"));
            }
            observables.insert(name.clone(), mean);
        }
        Ok(ThermalResult {
            beta,
            eigenvalues,
            probabilities,
            log_partition,
            energy,
            observables,
        })
    }
}

/// Probabilities follow the ascending spectrum, including multiplicities.
/// Complex expectations serialize as [real, imaginary].
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ThermalResult {
    pub beta: f64,
    pub eigenvalues: Vec<f64>,
    pub probabilities: Vec<f64>,
    pub log_partition: f64,
    pub energy: f64,
    #[serde(with = "complex_map")]
    pub observables: BTreeMap<String, C>,
}

mod complex_map {
    use super::*;
    pub fn serialize<S: serde::Serializer>(
        map: &BTreeMap<String, C>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        map.iter()
            .map(|(name, c)| (name, [c.re, c.im]))
            .collect::<BTreeMap<_, _>>()
            .serialize(s)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> Result<BTreeMap<String, C>, D::Error> {
        Ok(BTreeMap::<String, [f64; 2]>::deserialize(d)?
            .into_iter()
            .map(|(name, [re, im])| (name, C::new(re, im)))
            .collect())
    }
}
