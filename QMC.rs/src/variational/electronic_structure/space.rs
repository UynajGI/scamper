use super::*;
use nalgebra::{Matrix3, Vector3};

/// Tin-foil 3D Ewald sum. A uniform compensating background is included for
/// nonneutral cells. Coordinates are Cartesian, twist is in turns per vector.
#[derive(Clone, Debug)]
pub struct Cell {
    lattice: Matrix3<f64>,
    inverse: Matrix3<f64>,
    alpha: f64,
    cutoff: i32,
    twist: Point,
}
impl Cell {
    /// `vectors[i]` is the i-th direct lattice vector. The two integer sums
    /// both use the cube `[-cutoff, cutoff]^3`. Check convergence for each cell.
    pub fn new(vectors: [Point; 3], alpha: f64, cutoff: i32, twist: Point) -> Result<Self> {
        Error::require_positive("alpha", alpha)?;
        check(
            (1..=128).contains(&cutoff)
                && twist
                    .iter()
                    .chain(vectors.iter().flatten())
                    .all(|v| v.is_finite()),
            "invalid cutoff or cell",
        )?;
        let lattice = Matrix3::from_fn(|i, j| vectors[j][i]);
        let inverse = lattice
            .try_inverse()
            .ok_or_else(|| Error::invalid("cell", "singular lattice"))?;
        check(
            inverse.iter().all(|v| v.is_finite()) && lattice.determinant().is_normal(),
            "invalid lattice",
        )?;
        Ok(Self {
            lattice,
            inverse,
            alpha,
            cutoff,
            twist,
        })
    }
    pub(crate) fn reciprocal(&self, index: [i32; 3]) -> Point {
        (self.inverse.transpose() * Vector3::from(index.map(f64::from)) * TAU).into()
    }
    pub fn wave_vector(&self) -> Point {
        (self.inverse.transpose() * Vector3::from(self.twist) * TAU).into()
    }
    fn reduce(&self, r: Point) -> Point {
        let f = self.inverse * Vector3::from(r);
        (self.lattice * f.map(|v| v - v.round())).into()
    }
    pub fn ewald(&self, charges: &[(Point, f64)]) -> Result<f64> {
        let volume = self.lattice.determinant().abs();
        let a = self.alpha;
        let total: f64 = charges.iter().map(|p| p.1).sum();
        let mut energy = -a / PI.sqrt() * charges.iter().map(|p| p.1 * p.1).sum::<f64>()
            - PI * total * total / (2.0 * a * a * volume);
        let c = self.cutoff;
        for i in -c..=c {
            for j in -c..=c {
                for k in -c..=c {
                    let idx = [i, j, k];
                    let origin = idx == [0; 3];
                    let t: Point = (self.lattice * Vector3::from(idx.map(f64::from))).into();
                    let g = self.reciprocal(idx);
                    let mut s = [0.0; 2];
                    for (p, &(r, q)) in charges.iter().enumerate() {
                        let (sin, cos) = dot(g, r).sin_cos();
                        s[0] += q * sin;
                        s[1] += q * cos;
                        for (l, &(y, z)) in charges[..=p].iter().enumerate() {
                            if p == l && origin {
                                continue;
                            }
                            let dr = sub(self.reduce(sub(r, y)), t);
                            let d = dot(dr, dr).sqrt();
                            check(d > 1e-13, "coincident charges")?;
                            energy += if p == l { 0.5 } else { 1.0 } * q * z * erfc(a * d) / d;
                        }
                    }
                    if !origin {
                        let g2 = dot(g, g);
                        energy += TAU / volume * (-g2 / (4.0 * a * a)).exp() / g2
                            * (s[0] * s[0] + s[1] * s[1]);
                    }
                }
            }
        }
        check(energy.is_finite(), "invalid Ewald energy")?;
        Ok(energy)
    }
}

// Q(1/2,x²), power series below the crossover and Lentz continued fraction above.
fn erfc(x: f64) -> f64 {
    if x > 27.0 {
        return 0.0;
    }
    let z = x * x;
    let scale = x * (-z).exp() / PI.sqrt();
    if z < 1.5 {
        let mut term = 2.0;
        let mut sum = term;
        for i in 1..64 {
            term *= z / (i as f64 + 0.5);
            sum += term;
            if term < 1e-16 {
                break;
            }
        }
        return 1.0 - scale * sum;
    }
    let mut b = z + 0.5;
    let mut c = 1e300;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..128 {
        let n = i as f64;
        let a = n * (0.5 - n);
        b += 2.0;
        d = 1.0 / (a * d + b);
        c = b + a / c;
        h *= c * d;
        if (c * d - 1.0).abs() < 3e-16 {
            break;
        }
    }
    scale * h
}

/// Gaussian radial expansion in (coefficient, exponent) pairs, Hartree and bohr^-2.
pub type Radial = Vec<(f64, f64)>;
/// Replaces -Z/r with -Z erf(width*r)/r plus `local`. Each channel is
/// V_l - V_local, starting at l=0. Supported through d waves in open space.
#[derive(Clone, Debug)]
pub struct Ecp {
    pub width: f64,
    pub local: Radial,
    pub channels: Vec<Radial>,
}
#[derive(Clone, Debug)]
pub struct Ion {
    pub center: Point,
    pub charge: f64,
    pub ecp: Option<Ecp>,
}

/// One importance-sampled off-diagonal matrix element, including angular weight.
#[derive(Clone, Debug)]
pub struct Transition {
    pub electron: usize,
    pub target: Point,
    pub element: f64,
}
#[derive(Debug)]
pub struct Local {
    pub derivatives: Derivatives,
    pub kinetic: f64,
    pub potential: f64,
    /// Imaginary part of the local kinetic energy for a uniform twist.
    pub imaginary: f64,
    pub nonlocal: Vec<Transition>,
}
impl Local {
    pub fn energy(&self) -> f64 {
        self.kinetic + self.potential + self.nonlocal.iter().map(|t| t.element).sum::<f64>()
    }
    /// Diagonal after transferring sign-violating nonlocal elements.
    pub fn t_diagonal(&self) -> f64 {
        self.kinetic
            + self.potential
            + self
                .nonlocal
                .iter()
                .map(|t| t.element.max(0.0))
                .sum::<f64>()
    }
}

#[derive(Clone, Debug)]
pub struct Molecule {
    trial: Trial,
    pub(super) ions: Vec<Ion>,
    pub(super) cell: Option<Cell>,
}
impl Molecule {
    pub fn new(trial: Trial, ions: Vec<Ion>, cell: Option<Cell>) -> Result<Self> {
        trial.validate(cell.is_some())?;
        for ion in &ions {
            Error::require_positive("ionic charge", ion.charge)?;
            check(
                ion.center.iter().all(|v| v.is_finite()),
                "invalid ion center",
            )?;
            if let Some(ecp) = &ion.ecp {
                Error::require_positive("ECP width", ecp.width)?;
                check(
                    cell.is_none() && ecp.channels.len() <= 3,
                    "ECP requires open boundaries and l <= 2",
                )?;
                for &(c, a) in ecp.local.iter().chain(ecp.channels.iter().flatten()) {
                    check(c.is_finite(), "nonfinite ECP coefficient")?;
                    Error::require_positive("ECP exponent", a)?;
                }
            }
        }
        Ok(Self { trial, ions, cell })
    }
    /// Signed real amplitude, excluding the uniform Bloch phase.
    pub fn amplitude(&self, x: &Positions) -> Result<f64> {
        self.trial.amplitude(x, self.cell.as_ref())
    }
    pub fn phase(&self, x: &Positions) -> Result<f64> {
        self.amplitude(x)?;
        let k = self.cell.as_ref().map_or([0.0; 3], Cell::wave_vector);
        Ok((0..x.n_particles()).map(|i| dot(k, x.particle(i))).sum())
    }
    pub fn derivatives(&self, x: &Positions) -> Result<Derivatives> {
        self.trial.evaluate(x, self.cell.as_ref())
    }
    /// Deterministic Lebedev quadrature for diagnostics.
    pub fn local(&self, x: &Positions) -> Result<Local> {
        self.rotated_local(x, &Matrix3::identity())
    }
    pub(crate) fn rotated_local(&self, x: &Positions, rotation: &Matrix3<f64>) -> Result<Local> {
        let derivatives = self.derivatives(x)?;
        let n = x.n_particles();
        let k = self.cell.as_ref().map_or([0.0; 3], Cell::wave_vector);
        let kinetic = 0.5 * (n as f64 * dot(k, k) - derivatives.laplacian_ratio);
        let imaginary = -derivatives.drift.iter().map(|&g| dot(g, k)).sum::<f64>();
        let mut nonlocal = Vec::new();
        let mut potential = 0.0;
        if let Some(cell) = &self.cell {
            let charges: Vec<_> = self
                .ions
                .iter()
                .map(|a| (a.center, a.charge))
                .chain((0..n).map(|i| (x.particle(i), -1.0)))
                .collect();
            potential = cell.ewald(&charges)?;
        } else {
            for (a, ion) in self.ions.iter().enumerate() {
                for b in &self.ions[..a] {
                    let d = sub(ion.center, b.center);
                    potential += ion.charge * b.charge / dot(d, d).sqrt();
                }
            }
            for i in 0..n {
                let r = x.particle(i);
                for j in 0..i {
                    let d = sub(r, x.particle(j));
                    potential += 1.0 / dot(d, d).sqrt();
                }
                for ion in &self.ions {
                    let d = sub(r, ion.center);
                    let r2 = dot(d, d);
                    let radius = r2.sqrt();
                    if let Some(ecp) = &ion.ecp {
                        let radial = |terms: &Radial| {
                            terms.iter().map(|(c, a)| c * (-a * r2).exp()).sum::<f64>()
                        };
                        let u = radius * ecp.width;
                        let screened = if u < 1e-6 {
                            2.0 * ecp.width * (1.0 - u * u / 3.0) / PI.sqrt()
                        } else {
                            (1.0 - erfc(u)) / radius
                        };
                        potential += radial(&ecp.local) - ion.charge * screened;
                        if ecp.channels.is_empty() {
                            continue;
                        }
                        if radius == 0.0 {
                            // Every target coincides with the electron. Only the
                            // spherical average survives, as a diagonal term.
                            potential += radial(&ecp.channels[0]);
                            continue;
                        }
                        let coefficients: Vec<_> = ecp.channels.iter().map(radial).collect();
                        let mut moved = x.clone();
                        for (dir, w) in sphere(rotation) {
                            let t = dot(dir, d) / radius;
                            let kernel: f64 = coefficients
                                .iter()
                                .zip([1.0, 3.0 * t, 2.5 * (3.0 * t * t - 1.0)])
                                .map(|(c, p)| c * p)
                                .sum();
                            let target = std::array::from_fn(|j| ion.center[j] + radius * dir[j]);
                            moved.set_particle(i, target);
                            let element = w * kernel * self.amplitude(&moved)? / derivatives.value;
                            nonlocal.push(Transition {
                                electron: i,
                                target,
                                element,
                            });
                        }
                    } else {
                        potential -= ion.charge / radius;
                    }
                }
            }
        }
        let result = Local {
            derivatives,
            kinetic,
            potential,
            imaginary,
            nonlocal,
        };
        check(
            result.energy().is_finite() && imaginary.is_finite(),
            "collision or divergent local energy",
        )?;
        Ok(result)
    }
}

// Degree-five rule normalized to the spherical average.
fn sphere(rotation: &Matrix3<f64>) -> impl Iterator<Item = (Point, f64)> + '_ {
    (0..14).map(move |i| {
        let (r, w) = if i < 6 {
            let mut v = [0.0; 3];
            v[i / 2] = if i % 2 == 0 { 1.0 } else { -1.0 };
            (v, 1.0 / 15.0)
        } else {
            (
                std::array::from_fn(|j| {
                    if (i - 6) & (1 << j) == 0 {
                        1.0 / 3f64.sqrt()
                    } else {
                        -1.0 / 3f64.sqrt()
                    }
                }),
                0.075,
            )
        };
        ((rotation * Vector3::from(r)).into(), w)
    })
}
