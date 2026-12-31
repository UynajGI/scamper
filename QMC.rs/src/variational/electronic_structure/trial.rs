use super::*;
use crate::variational::wavefunction::GtoOrbital;
use nalgebra::DMatrix;

/// One term of an unnormalized molecular orbital. Fourier indices are in
/// reciprocal cell units. The phase offset is in radians.
#[derive(Clone, Debug)]
pub enum Primitive {
    Slater1s { center: Point, exponent: f64 },
    Gaussian { center: Point, orbital: GtoOrbital },
    Cosine { index: [i32; 3], phase: f64 },
}
/// Linear combination, including any desired normalization in the coefficients.
pub type Orbital = Vec<(f64, Primitive)>;

#[derive(Clone, Debug)]
pub struct Configuration {
    pub coefficient: f64,
    /// Zero-based orbital indices in each spin determinant.
    pub occupied: [Vec<usize>; 2],
}

#[derive(Clone, Debug)]
pub enum Expansion {
    Slater(Vec<Configuration>),
    /// Singlet pair coefficients in the spatial basis (symmetric).
    Agp(DMatrix<f64>),
    /// Skew pair coefficients in the doubled (up then down) orbital basis.
    Pfaffian(DMatrix<f64>),
}

/// Trial state for a fixed spin sector.
#[derive(Clone, Debug)]
pub struct Trial {
    pub spins: [usize; 2],
    pub orbitals: Vec<Orbital>,
    pub expansion: Expansion,
}

/// Value, logarithmic drift and total Laplacian divided by amplitude.
#[derive(Debug)]
pub struct Derivatives {
    pub value: f64,
    pub drift: Vec<Point>,
    pub laplacian_ratio: f64,
}

// Each determinant or Pfaffian term is linear in each particle's orbital
// vector. Replacing a single row also works at a node of an individual term.
impl Trial {
    pub(crate) fn validate(&self, periodic: bool) -> Result<()> {
        let [u, d] = self.spins;
        let m = self.orbitals.len();
        check(
            m > 0 && u <= m && d <= m && u + d > 0,
            "invalid spin sector",
        )?;
        self.validate_orbitals(periodic)?;
        self.validate_expansion()
    }

    fn validate_orbitals(&self, periodic: bool) -> Result<()> {
        for orbital in &self.orbitals {
            check(!orbital.is_empty(), "empty orbital")?;
            for (c, p) in orbital {
                let valid = match p {
                    Primitive::Cosine { phase, .. } => periodic && phase.is_finite(),
                    Primitive::Gaussian { center, .. } => {
                        !periodic && center.iter().all(|v| v.is_finite())
                    }
                    Primitive::Slater1s { center, exponent } => {
                        !periodic
                            && center.iter().all(|v| v.is_finite())
                            && exponent.is_finite()
                            && *exponent > 0.0
                    }
                };
                check(
                    c.is_finite() && valid,
                    "orbital incompatible with boundary or nonfinite",
                )?;
            }
        }
        Ok(())
    }

    fn validate_expansion(&self) -> Result<()> {
        let [u, d] = self.spins;
        let m = self.orbitals.len();
        match &self.expansion {
            Expansion::Slater(terms) => {
                check(terms.iter().any(|t| t.coefficient != 0.0), "zero expansion")?;
                for t in terms {
                    check(t.coefficient.is_finite(), "invalid CI coefficient")?;
                    for (occ, n) in t.occupied.iter().zip(self.spins) {
                        check(
                            occ.len() == n
                                && occ
                                    .iter()
                                    .enumerate()
                                    .all(|(i, &j)| j < m && !occ[..i].contains(&j)),
                            "invalid occupation",
                        )?;
                    }
                }
            }
            Expansion::Agp(a) => check(
                u == d
                    && a.shape() == (m, m)
                    && a.iter().all(|x| x.is_finite())
                    && *a == a.transpose(),
                "AGP requires balanced spins and symmetric pairs",
            )?,
            Expansion::Pfaffian(a) => check(
                (u + d).is_multiple_of(2)
                    && a.shape() == (2 * m, 2 * m)
                    && a.iter().all(|x| x.is_finite())
                    && *a == -a.transpose(),
                "even particle count and skew pair matrix required",
            )?,
        }
        Ok(())
    }

    fn contract(&self, b: &DMatrix<f64>) -> f64 {
        let [u, d] = self.spins;
        match &self.expansion {
            Expansion::Slater(terms) => terms
                .iter()
                .map(|t| {
                    let mut value = t.coefficient;
                    for (occ, start) in t.occupied.iter().zip([0, u]) {
                        if !occ.is_empty() {
                            value *= DMatrix::from_fn(occ.len(), occ.len(), |i, j| {
                                b[(start + i, occ[j])]
                            })
                            .determinant();
                        }
                    }
                    value
                })
                .sum(),
            Expansion::Agp(a) => (b.rows(0, u) * a * b.rows(u, d).transpose()).determinant(),
            Expansion::Pfaffian(a) => {
                let m = b.ncols();
                let spin = DMatrix::from_fn(u + d, 2 * m, |i, j| {
                    if (i < u) == (j < m) {
                        b[(i, j % m)]
                    } else {
                        0.0
                    }
                });
                eliminate(&spin * a * spin.transpose())
            }
        }
    }

    fn rows(&self, x: &Positions, cell: Option<&Cell>) -> Result<DMatrix<[f64; 5]>> {
        let n = x.n_particles();
        check(
            n == self.spins.iter().sum::<usize>() && x.as_slice().iter().all(|v| v.is_finite()),
            "invalid electron positions",
        )?;
        Ok(DMatrix::from_fn(n, self.orbitals.len(), |i, j| {
            let r = x.particle(i);
            let mut row = [0.0; 5];
            for (c, p) in &self.orbitals[j] {
                let (v, g, l) = match p {
                    Primitive::Slater1s {
                        center,
                        exponent: z,
                    } => {
                        let dr = sub(r, *center);
                        let radius = dot(dr, dr).sqrt();
                        let v = (-z * radius).exp();
                        (
                            v,
                            dr.map(|s| -z * s * v / radius),
                            v * z * (z - 2.0 / radius),
                        )
                    }
                    Primitive::Gaussian { center, orbital } => {
                        let a = orbital.evaluate(&sub(r, *center));
                        (a.value, a.grad, (0..3).map(|k| a.hessian[k][k]).sum())
                    }
                    Primitive::Cosine { index, phase } => {
                        let k = cell.map_or([f64::NAN; 3], |cell| cell.reciprocal(*index));
                        let (s, v) = (dot(k, r) + phase).sin_cos();
                        (v, k.map(|q| -q * s), -dot(k, k) * v)
                    }
                };
                for (out, val) in row.iter_mut().zip([v, g[0], g[1], g[2], l]) {
                    *out += c * val;
                }
            }
            row
        }))
    }
    pub(crate) fn amplitude(&self, x: &Positions, cell: Option<&Cell>) -> Result<f64> {
        let value = self.contract(&self.rows(x, cell)?.map(|a| a[0]));
        check(value.is_finite(), "nonfinite amplitude")?;
        Ok(value)
    }
    pub(crate) fn evaluate(&self, x: &Positions, cell: Option<&Cell>) -> Result<Derivatives> {
        let rows = self.rows(x, cell)?;
        let mut b = rows.map(|a| a[0]);
        let value = self.contract(&b);
        check(
            value.is_normal(),
            "trial node or amplitude overflow/underflow",
        )?;
        let mut drift = Vec::with_capacity(b.nrows());
        let mut laplacian_ratio = 0.0;
        for i in 0..b.nrows() {
            let mut ratios = [0.0; 4];
            for (k, v) in ratios.iter_mut().enumerate() {
                for j in 0..b.ncols() {
                    b[(i, j)] = rows[(i, j)][k + 1];
                }
                *v = self.contract(&b) / value;
                check(v.is_finite(), "singular derivative")?;
            }
            for j in 0..b.ncols() {
                b[(i, j)] = rows[(i, j)][0];
            }
            drift.push([ratios[0], ratios[1], ratios[2]]);
            laplacian_ratio += ratios[3];
        }
        check(laplacian_ratio.is_finite(), "invalid kinetic energy")?;
        Ok(Derivatives {
            value,
            drift,
            laplacian_ratio,
        })
    }
}

/// Pivoted skew elimination. The Pfaffian of the empty matrix is one.
pub fn pfaffian(a: &DMatrix<f64>) -> Result<f64> {
    check(
        a.is_square()
            && a.nrows().is_multiple_of(2)
            && a.iter().all(|x| x.is_finite())
            && *a == -a.transpose(),
        "expected an even skew matrix",
    )?;
    let value = eliminate(a.clone());
    check(value.is_finite(), "Pfaffian overflow")?;
    Ok(value)
}
fn eliminate(mut a: DMatrix<f64>) -> f64 {
    let n = a.nrows();
    let mut pf = 1.0;
    for k in (0..n).step_by(2) {
        let mut p = k + 1;
        for j in k + 2..n {
            if a[(k, j)].abs() > a[(k, p)].abs() {
                p = j;
            }
        }
        if a[(k, p)] == 0.0 {
            return 0.0;
        }
        if p != k + 1 {
            a.swap_rows(k + 1, p);
            a.swap_columns(k + 1, p);
            pf = -pf;
        }
        let pivot = a[(k, k + 1)];
        pf *= pivot;
        for i in k + 2..n {
            for j in i + 1..n {
                let delta = (a[(k, i)] * a[(k + 1, j)] - a[(k, j)] * a[(k + 1, i)]) / pivot;
                a[(i, j)] -= delta;
                a[(j, i)] = -a[(i, j)];
            }
        }
    }
    pf
}
