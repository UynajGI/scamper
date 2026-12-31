use super::*;
use nalgebra::{Complex, DMatrix, SymmetricEigen};
use sampling::{branch, weights};

mod terminal;
pub use terminal::{TerminalEstimate, TerminalProjection};

type C = Complex<f64>;
type Matrix = DMatrix<C>;
fn real(x: f64) -> C {
    C::new(x, 0.0)
}
fn finite(x: C) -> bool {
    x.re.is_finite() && x.im.is_finite()
}

/// Real spatial integrals in an orthonormal basis. Chemists' ERIs are
/// factorized as (pq|rs) = sum_g L_g[p,q] L_g[r,s].
#[derive(Clone, Debug)]
pub struct Integrals {
    spins: [usize; 2],
    core: f64,
    h: Matrix,
    factors: Vec<Matrix>,
}
impl Integrals {
    pub fn spins(&self) -> [usize; 2] {
        self.spins
    }
    pub fn rank(&self) -> usize {
        self.factors.len()
    }
    pub fn size(&self) -> usize {
        self.h.nrows()
    }
    /// Import real symmetric Cholesky vectors in spatial-orbital order.
    /// Each factor has the same square shape as the one-body matrix.
    pub fn from_cholesky(
        spins: [usize; 2],
        core: f64,
        h: DMatrix<f64>,
        factors: Vec<DMatrix<f64>>,
    ) -> Result<Self> {
        let n = h.nrows();
        check(
            core.is_finite() && spins != [0, 0] && spins.iter().all(|&s| s <= n),
            "invalid core energy or spin sector",
        )?;
        let symmetric = |a: DMatrix<f64>| -> Result<Matrix> {
            check(
                a.shape() == (n, n)
                    && a.iter().all(|x| x.is_finite())
                    && (&a - a.transpose()).amax() < 1e-10,
                "expected real symmetric spatial matrix",
            )?;
            Ok(Matrix::from_fn(n, n, |i, j| {
                real(0.5 * a[(i, j)] + 0.5 * a[(j, i)])
            }))
        };
        Ok(Self {
            spins,
            core,
            h: symmetric(h)?,
            factors: factors.into_iter().map(symmetric).collect::<Result<_>>()?,
        })
    }
    /// Restricted real FCIDUMP, one-based indices, eightfold symmetry. Dense
    /// spectral decomposition is limited to 24 spatial orbitals.
    pub fn fcidump(text: &str) -> Result<Self> {
        let upper = text.to_ascii_uppercase();
        let (head, body) = upper
            .split_once("&END")
            .or_else(|| upper.split_once('/'))
            .ok_or_else(|| Error::invalid("FCIDUMP", "unterminated header"))?;
        let (n, spins) = Self::fcidump_sector(head)?;
        let mut h = DMatrix::from_element(n, n, f64::NAN);
        let mut eri = DMatrix::from_element(n * n, n * n, f64::NAN);
        let mut core = f64::NAN;
        for line in body.lines() {
            let Some((v, index)) = Self::fcidump_record(line, n)? else {
                continue;
            };
            Self::store_integral(&mut core, &mut h, &mut eri, v, index, line)?;
        }
        check(
            core.is_finite() && h.iter().any(|x| x.is_finite()),
            "missing core or one-body records",
        )?;
        for x in h.iter_mut().chain(eri.iter_mut()) {
            if x.is_nan() {
                *x = 0.0;
            }
        }
        let eig = SymmetricEigen::try_new(eri, 1e-14, 100_000)
            .ok_or_else(|| Error::invalid("ERI", "diagonalization failed"))?;
        let mut factors = Vec::new();
        for (g, &v) in eig.eigenvalues.iter().enumerate() {
            check(v >= -1e-10, "indefinite Coulomb matrix")?;
            if v > 1e-12 {
                factors.push(Matrix::from_fn(n, n, |i, j| {
                    real(
                        0.5 * v.sqrt()
                            * (eig.eigenvectors[(i * n + j, g)] + eig.eigenvectors[(j * n + i, g)]),
                    )
                }));
            }
        }
        Ok(Self {
            spins,
            core,
            h: h.map(real),
            factors,
        })
    }
    fn fcidump_sector(head: &str) -> Result<(usize, [usize; 2])> {
        check(head.trim_start().starts_with("&FCI"), "missing &FCI")?;
        let fields: Vec<_> = head
            .split(|c: char| c.is_whitespace() || c == ',' || c == '=')
            .filter(|s| !s.is_empty())
            .collect();
        let number = |key: &str| {
            fields
                .windows(2)
                .find(|w| w[0] == key)
                .and_then(|w| w[1].parse::<i32>().ok())
                .ok_or_else(|| Error::invalid("FCIDUMP", format!("invalid {key}")))
        };
        for flag in ["IUHF", "UHF", "IGENERAL", "ITGENERAL", "COMPLEX"] {
            if let Some(w) = fields.windows(2).find(|w| w[0] == flag) {
                check(
                    matches!(w[1], "0" | ".FALSE." | "F"),
                    "unsupported integral convention",
                )?;
            }
        }
        let (n, e, m) = (number("NORB")?, number("NELEC")?, number("MS2")?);
        check(
            (1..=24).contains(&n)
                && (1..=2 * n).contains(&e)
                && (-e..=e).contains(&m)
                && (e + m) % 2 == 0
                && e + m.abs() <= 2 * n,
            "invalid dimension or spin",
        )?;
        let spins = [((e + m) / 2) as usize, ((e - m) / 2) as usize];
        let n = n as usize;
        Ok((n, spins))
    }

    fn fcidump_record(line: &str, n: usize) -> Result<Option<(f64, [usize; 4])>> {
        let mut words = line
            .split(['!', '#'])
            .next()
            .unwrap_or_default()
            .split_whitespace();
        let Some(token) = words.next() else {
            return Ok(None);
        };
        let bad = || Error::invalid("FCIDUMP", format!("invalid record {line}"));
        let v = token.replace('D', "E").parse::<f64>().map_err(|_| bad())?;
        let mut index = [0; 4];
        for x in &mut index {
            *x = words
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|&i| i <= n)
                .ok_or_else(bad)?;
        }
        check(
            words.next().is_none() && v.is_finite(),
            "malformed integral",
        )?;
        Ok(Some((v, index)))
    }

    fn store_integral(
        core: &mut f64,
        h: &mut DMatrix<f64>,
        eri: &mut DMatrix<f64>,
        v: f64,
        index: [usize; 4],
        line: &str,
    ) -> Result<()> {
        let n = h.nrows();
        let bad = || Error::invalid("FCIDUMP", format!("invalid record {line}"));
        let assign = |slot: &mut f64, v: f64| -> Result<()> {
            check(
                slot.is_nan() || (*slot - v).abs() < 1e-11,
                "inconsistent duplicate integral",
            )?;
            *slot = v;
            Ok(())
        };
        match index {
            [0, 0, 0, 0] => assign(core, v)?,
            // Optional orbital eigenvalues in Molpro/HANDE dumps are
            // metadata, already accounted for by the Hamiltonian.
            [_, 0, 0, 0] => (),
            [i, j, 0, 0] if i * j != 0 => {
                assign(&mut h[(i - 1, j - 1)], v)?;
                assign(&mut h[(j - 1, i - 1)], v)?;
            }
            [i, j, k, l] if i * j * k * l != 0 => {
                let pair = |a, b| (a - 1) * n + b - 1;
                for p in [pair(i, j), pair(j, i)] {
                    for q in [pair(k, l), pair(l, k)] {
                        assign(&mut eri[(p, q)], v)?;
                        assign(&mut eri[(q, p)], v)?;
                    }
                }
            }
            _ => return Err(bad()),
        }
        Ok(())
    }

    /// Orthonormal columns for the first occupied orbitals of each spin.
    pub fn reference(&self) -> Determinant {
        self.spins.map(|count| Matrix::identity(self.size(), count))
    }
    /// Build a trial from zero-based occupied spatial orbitals in each spin.
    /// Symmetry-blocked FCIDUMPs need not list occupied orbitals first.
    pub fn occupied_reference(&self, occupied: [&[usize]; 2]) -> Result<Determinant> {
        let mut trial = self.reference();
        for (w, indices) in trial.iter_mut().zip(occupied) {
            check(indices.len() == w.ncols(), "incorrect occupation count")?;
            w.fill(real(0.));
            for (column, &row) in indices.iter().enumerate() {
                check(
                    row < self.size() && !indices[..column].contains(&row),
                    "invalid occupied orbital",
                )?;
                w[(row, column)] = real(1.);
            }
        }
        Ok(trial)
    }
    fn greens(&self, trial: &Determinant, walker: &Determinant) -> Result<(C, Determinant)> {
        let mut overlap = real(1.0);
        let mut g = std::array::from_fn(|_| Matrix::zeros(self.size(), self.size()));
        for (s, &count) in self.spins.iter().enumerate() {
            let (t, w) = (&trial[s], &walker[s]);
            check(
                t.shape() == (self.size(), count)
                    && w.shape() == t.shape()
                    && t.iter().chain(w.iter()).all(|&v| finite(v)),
                "invalid Slater matrix",
            )?;
            if count == 0 {
                continue;
            }
            let a = t.adjoint() * w;
            overlap *= a.determinant();
            check(
                finite(overlap) && overlap.norm() > 1e-13,
                "near-zero trial overlap",
            )?;
            let inverse = a
                .try_inverse()
                .ok_or_else(|| Error::invalid("overlap", "singular trial"))?;
            g[s] = w * inverse * t.adjoint();
        }
        Ok((overlap, g))
    }
    /// <trial|H|walker>/<trial|walker>, including the scalar core term.
    pub fn mixed(&self, trial: &Determinant, walker: &Determinant) -> Result<C> {
        let [one, two] = self.mixed_components(trial, walker)?;
        Ok(one + two)
    }
    /// One-body (including core) and two-body energy in ipie order.
    pub fn mixed_components(&self, trial: &Determinant, walker: &Determinant) -> Result<[C; 2]> {
        let (_, g) = self.greens(trial, walker)?;
        let total = &g[0] + &g[1];
        let one = real(self.core) + self.h.tr_dot(&total);
        let mut e = real(0.0);
        for l in &self.factors {
            let [a, b] = g.each_ref().map(|s| l * s);
            let tr = a.trace() + b.trace();
            e += (tr * tr - a.tr_dot(&a) - b.tr_dot(&b)) * 0.5;
        }
        check(finite(one + e), "divergent mixed energy")?;
        Ok([one, e])
    }
}

/// Complex Slater matrices [up, down], shape (n_orbitals, n_occupied).
pub type Determinant = [DMatrix<Complex<f64>>; 2];
#[derive(Clone, Debug)]
pub struct Propagator {
    integrals: Integrals,
    trial: Determinant,
    dt: f64,
    half: Matrix,
    means: Vec<f64>,
    constant: f64,
}
#[derive(Debug)]
pub struct Propagation {
    pub walker: Determinant,
    pub log_weight: f64,
    pub phase: f64,
    pub overlap: f64,
}
impl Propagator {
    /// Charge decomposition with trial mean-field subtraction, complex force
    /// bias, symmetric one-body split and a phaseless cosine projection.
    pub fn new(integrals: Integrals, trial: Determinant, dt: f64) -> Result<Self> {
        Error::require_positive("dt", dt)?;
        let (_, g) = integrals.greens(&trial, &trial)?;
        let total = &g[0] + &g[1];
        let mut modified = integrals.h.clone();
        let mut constant = integrals.core;
        let mut means = Vec::new();
        for l in &integrals.factors {
            let mean = l.tr_dot(&total).re;
            means.push(mean);
            modified += l * real(mean) - (l * l) * real(0.5);
            constant -= 0.5 * mean * mean;
        }
        let half = exponential(modified * real(-0.5 * dt))?;
        Ok(Self {
            integrals,
            trial,
            dt,
            half,
            means,
            constant,
        })
    }
    pub fn mixed(&self, walker: &Determinant) -> Result<C> {
        self.integrals.mixed(&self.trial, walker)
    }
    /// Fixed standard-normal fields in spectral factor order. The weight
    /// uses the pre-QR overlap ratio. A killed walker has log weight -infinity.
    pub fn propagate(&self, walker: &Determinant, fields: &[f64]) -> Result<Propagation> {
        check(
            fields.len() == self.means.len() && fields.iter().all(|x| x.is_finite()),
            "invalid auxiliary fields",
        )?;
        let (old, g) = self.integrals.greens(&self.trial, walker)?;
        let total = &g[0] + &g[1];
        let mut v = Matrix::zeros(total.nrows(), total.ncols());
        let isqrt = C::new(0.0, self.dt.sqrt());
        let mut shift = real(0.0);
        let mut mean_field = real(0.0);
        for ((l, &mu), &x) in self.integrals.factors.iter().zip(&self.means).zip(fields) {
            let bias = -isqrt * (l.tr_dot(&total) - mu);
            let y = isqrt * (real(x) - bias);
            v += l * y;
            shift += bias * x - bias * bias * 0.5;
            mean_field -= y * mu;
        }
        let b = &self.half * exponential(v)? * &self.half;
        let mut out = walker.each_ref().map(|w| &b * w);
        let (new, _) = self.integrals.greens(&self.trial, &out)?;
        let ratio = new / old;
        let phase = ratio.arg() + mean_field.im;
        let base = ratio.norm().ln() + shift.re + mean_field.re - self.dt * self.constant;
        check(
            base.is_finite() && phase.is_finite(),
            "divergent importance function",
        )?;
        let log_weight = base + phase.cos().max(0.0).ln();
        for w in &mut out {
            if w.ncols() > 0 {
                *w = w.clone().qr().q();
            }
        }
        Ok(Propagation {
            walker: out,
            log_weight,
            phase,
            overlap: old.norm(),
        })
    }
}
fn exponential(m: Matrix) -> Result<Matrix> {
    check(
        m.iter().all(|&x| finite(x)) && m.norm() < 700.0,
        "unsafe propagator norm",
    )?;
    let result = m.exp();
    check(result.iter().all(|&x| finite(x)), "nonfinite exponential")?;
    Ok(result)
}

#[derive(Debug, Clone, Default)]
pub struct BasisStatistics {
    pub energy: C,
    pub effective_population: f64,
    pub killed: usize,
    pub minimum_overlap: f64,
    pub mean_cosine: f64,
}
#[derive(Clone, Debug)]
pub struct Afqmc {
    pub(super) propagator: Propagator,
    walkers: Vec<Determinant>,
}
impl Afqmc {
    pub fn new(propagator: Propagator, walkers: Vec<Determinant>) -> Result<Self> {
        check(!walkers.is_empty(), "empty AFQMC population")?;
        for w in &walkers {
            propagator.mixed(w)?;
        }
        Ok(Self {
            propagator,
            walkers,
        })
    }
    pub fn walkers(&self) -> &[Determinant] {
        &self.walkers
    }
    pub fn step(&mut self, rng: &mut impl Rng) -> Result<BasisStatistics> {
        self.step_measured(rng, |_, _| Ok(()))
            .map(|(stats, ())| stats)
    }
    fn step_measured<T>(
        &mut self,
        rng: &mut impl Rng,
        measure: impl FnOnce(&[Determinant], &[f64]) -> Result<T>,
    ) -> Result<(BasisStatistics, T)> {
        let mut stats = BasisStatistics {
            minimum_overlap: f64::INFINITY,
            ..Default::default()
        };
        let mut logs = Vec::new();
        let mut next = Vec::new();
        for w in &self.walkers {
            let fields: Vec<_> = (0..self.propagator.means.len())
                .map(|_| normal(rng))
                .collect();
            let p = self.propagator.propagate(w, &fields)?;
            stats.minimum_overlap = stats.minimum_overlap.min(p.overlap);
            stats.mean_cosine += p.phase.cos() / self.walkers.len() as f64;
            if p.log_weight == f64::NEG_INFINITY {
                stats.killed += 1;
            }
            logs.push(p.log_weight);
            next.push(p.walker);
        }
        let (w, ess) = weights(&logs)?;
        stats.effective_population = ess;
        for (walker, &p) in next.iter().zip(&w) {
            if p > 0.0 {
                stats.energy += self.propagator.mixed(walker)? * p;
            }
        }
        let measurement = measure(&next, &w)?;
        self.walkers = branch(&next, &w, rng);
        Ok((stats, measurement))
    }
}
