use super::*;

/// Correlated contributions. Sum both fields before dividing. For a real
/// trial with conjugate sampling, take real parts before forming the ratio.
#[derive(Clone, Copy, Debug, Default)]
pub struct TerminalEstimate {
    pub numerator: C,
    pub denominator: C,
}

/// Left trial evolved in the full fixed-spin determinant sector. Stored
/// independently of the walker population and of the propagation time step.
pub struct TerminalProjection {
    integrals: Integrals,
    trial: Determinant,
    space: Space,
    initial: Vec<C>,
    left: Vec<C>,
    energy: Vec<C>,
}

struct Space {
    n: usize,
    masks: [Vec<usize>; 2],
}

impl Space {
    fn new(f: &Integrals) -> Result<Self> {
        let n = f.size();
        check(
            n <= 8 && f.rank() <= 128,
            "terminal orbital or factor limit exceeded",
        )?;
        let masks = f.spins.map(|count| {
            (0usize..1 << n)
                .filter(|m| m.count_ones() as usize == count)
                .collect::<Vec<_>>()
        });
        check(
            masks[0].len() * masks[1].len() <= 3136,
            "terminal dimension exceeds 3136",
        )?;
        Ok(Self { n, masks })
    }

    // Exterior product column by column. Entries of degree k are all minors
    // of the first k columns. Appending a row crosses the larger row indices.
    fn minors(&self, m: &Matrix) -> [C; 256] {
        let mut a = [real(0.); 256];
        a[0] = real(1.);
        for mask in 0usize..1 << self.n {
            let k = mask.count_ones() as usize;
            if k >= m.ncols() {
                continue;
            }
            let mut free = ((1usize << self.n) - 1) ^ mask;
            while free != 0 {
                let i = free.trailing_zeros() as usize;
                free &= free - 1;
                let v = a[mask] * m[(i, k)];
                a[mask | (1 << i)] += if (mask >> (i + 1)).count_ones().is_multiple_of(2) {
                    v
                } else {
                    -v
                };
            }
        }
        a
    }

    fn coefficients(&self, w: &Determinant, mut emit: impl FnMut(usize, C)) {
        let up = self.minors(&w[0]);
        let down = self.minors(&w[1]);
        let mut i = 0;
        for &a in &self.masks[0] {
            for &b in &self.masks[1] {
                emit(i, up[a] * down[b]);
                i += 1;
            }
        }
    }

    // Spin-conserving a†_p a_q links, including diagonal occupations.
    fn hamiltonian(&self, f: &Integrals) -> Result<Sparse> {
        let n = self.n;
        let bits: Vec<_> = self.masks[0]
            .iter()
            .flat_map(|&a| self.masks[1].iter().map(move |&b| a | (b << n)))
            .collect();
        let mut index = vec![0; 1 << (2 * n)];
        for (i, &b) in bits.iter().enumerate() {
            index[b] = i;
        }
        let mut links = vec![Vec::new(); bits.len()];
        for (i, &b) in bits.iter().enumerate() {
            for q in 0..2 * n {
                if b & (1usize << q) == 0 {
                    continue;
                }
                let rest = b ^ (1usize << q);
                for p in 0..n {
                    let dest = 1usize << (p + q / n * n);
                    if rest & dest != 0 {
                        continue;
                    }
                    let parity = (rest & (((1usize << q) - 1) ^ (dest - 1))).count_ones();
                    links[i].push((
                        index[rest | dest],
                        p * n + q % n,
                        if parity.is_multiple_of(2) { 1. } else { -1. },
                    ));
                }
            }
        }
        // H = core + (h - sum L²/2) E + sum (L E)²/2.
        let eri = DMatrix::from_fn(n * n, n * n, |i, j| {
            f.factors
                .iter()
                .map(|l| l[(i / n, i % n)].re * l[(j / n, j % n)].re)
                .sum::<f64>()
                * 0.5
        });
        let one: Vec<_> = (0..n * n)
            .map(|i| {
                f.h[(i / n, i % n)].re
                    - (0..n)
                        .map(|k| eri[(i / n * n + k, k * n + i % n)])
                        .sum::<f64>()
            })
            .collect();
        let mut rows = Vec::with_capacity(bits.len());
        let mut row = vec![0.; bits.len()];
        for (i, first) in links.iter().enumerate() {
            row.fill(0.);
            row[i] = f.core;
            for &(j, p, x) in first {
                row[j] += x * one[p];
                for &(k, q, y) in &links[j] {
                    row[k] += x * y * eri[(p, q)];
                }
            }
            check(
                row.iter().all(|x| x.is_finite()),
                "nonfinite terminal Hamiltonian",
            )?;
            rows.push(
                row.iter()
                    .copied()
                    .enumerate()
                    .filter(|&(j, v)| i == j || v != 0.)
                    .collect(),
            );
        }
        Ok(Sparse(rows))
    }
}

struct Sparse(Vec<Vec<(usize, f64)>>);
impl Sparse {
    fn apply(&self, v: &[C], out: &mut [C]) {
        for (r, y) in self.0.iter().zip(out) {
            *y = r.iter().map(|&(j, h)| v[j] * h).sum();
        }
    }

    fn shift_diagonal(&mut self, shift: f64, capacity: usize) -> (Vec<f64>, f64) {
        let mut diagonal = Vec::with_capacity(capacity);
        let mut bound = 0_f64;
        for (i, row) in self.0.iter_mut().enumerate() {
            let mut sum = 0.;
            for (j, h) in row {
                if i == *j {
                    diagonal.push(*h);
                    *h -= shift;
                }
                sum += h.abs();
            }
            bound = bound.max(sum);
        }
        (diagonal, bound)
    }

    fn evolve(&mut self, trial: &[C], shift: f64, time: f64, step: f64) -> Result<Vec<C>> {
        let mut v = trial.to_vec();
        if time == 0. {
            return Ok(v);
        }
        let (diagonal, bound) = self.shift_diagonal(shift, v.len());
        let steps = (time / step).max(time * bound / 2.).ceil().max(1.);
        check(
            steps <= 4096. && bound.is_finite(),
            "terminal step budget exceeded",
        )?;
        let dt = time / steps;
        let x = dt * bound;
        check(dt > 0. && x.is_finite(), "invalid terminal substep")?;
        // For symmetric H the maximum absolute row sum bounds the spectral
        // radius. Relative scalar Taylor remainder <= exp(2x) x^k/k! for
        // every eigenmode, hence the product has < 1e-13 truncation error
        // before normalization (excluding floating-point roundoff).
        let mut tail = (2. * x).exp();
        let mut degree = 0;
        while tail > 5e-14 / steps {
            tail *= x / (degree + 1) as f64;
            degree += 1;
            check(degree <= 48, "terminal Taylor bound failed")?;
        }
        let norm = inner(trial, trial).re;
        let mut term = v.clone();
        let mut work = v.clone();
        for _ in 0..steps as usize {
            term.copy_from_slice(&v);
            for k in 1..degree {
                self.apply(&term, &mut work);
                for ((t, w), a) in term.iter_mut().zip(&work).zip(&mut v) {
                    *t = *w * (-dt / k as f64);
                    *a += *t;
                }
            }
            let scale = inner(trial, &v) / norm;
            check(
                finite(scale) && scale.re > 1e-13,
                "degenerate terminal normalization",
            )?;
            for a in &mut v {
                *a /= scale;
            }
            check(
                inner(&v, &v).re <= 1e24 * norm,
                "unstable terminal projection",
            )?;
        }
        for (i, row) in self.0.iter_mut().enumerate() {
            for (j, h) in row {
                if *j == i {
                    *h = diagonal[i];
                }
            }
        }
        Ok(v)
    }
}

fn inner(a: &[C], b: &[C]) -> C {
    a.iter().zip(b).map(|(x, y)| x.conj() * *y).sum()
}

impl Propagator {
    /// Build exp(-time H)|trial>, rescaled to preserve its overlap with trial.
    /// `step` is a maximum in inverse Hartree. At most 4096 equal substeps,
    /// 8 orbitals, 128 factors and 3136 determinants. No walker evolution.
    pub fn terminal_projection(&self, time: f64, step: f64) -> Result<TerminalProjection> {
        check(
            time.is_finite() && time >= 0. && step.is_finite() && step > 0. && time / step <= 4096.,
            "invalid terminal time or step",
        )?;
        let f = &self.integrals;
        let space = Space::new(f)?;
        let mut initial = Vec::new();
        space.coefficients(&self.trial, |_, c| initial.push(c));
        let norm = inner(&initial, &initial).re;
        check(
            norm.is_finite() && norm > 1e-26,
            "degenerate terminal trial",
        )?;
        let mut h = space.hamiltonian(f)?;
        let mut energy = initial.clone();
        h.apply(&initial, &mut energy);
        let shift = inner(&initial, &energy).re / norm;
        check(shift.is_finite(), "invalid terminal shift")?;
        let left = h.evolve(&initial, shift, time, step)?;
        h.apply(&left, &mut energy);
        check(energy.iter().all(|&z| finite(z)), "invalid terminal energy")?;
        Ok(TerminalProjection {
            integrals: f.clone(),
            trial: self.trial.clone(),
            space,
            initial,
            left,
            energy,
        })
    }
}

impl TerminalProjection {
    /// Return <left|H|w> and <left|w>, each divided by <trial|w>.
    /// A zero projected contribution is valid within a population.
    pub fn measure(&self, w: &Determinant) -> Result<TerminalEstimate> {
        check(
            w.iter()
                .zip(&self.trial)
                .all(|(a, b)| a.shape() == b.shape() && a.iter().all(|&z| finite(z))),
            "invalid terminal walker",
        )?;
        let mut overlap = real(0.);
        let mut num = real(0.);
        let mut den = real(0.);
        self.space.coefficients(w, |i, c| {
            overlap += self.initial[i].conj() * c;
            num += self.energy[i].conj() * c;
            den += self.left[i].conj() * c;
        });
        check(
            finite(overlap) && overlap.norm() > 1e-13,
            "zero terminal trial overlap",
        )?;
        num /= overlap;
        den /= overlap;
        check(finite(num) && finite(den), "nonfinite terminal estimate")?;
        Ok(TerminalEstimate {
            numerator: num,
            denominator: den,
        })
    }
}

impl Afqmc {
    /// Same propagation and branching as `step`, measuring the normalized
    /// importance-weighted pair before resampling. No additional random draws.
    pub fn step_with_terminal(
        &mut self,
        rng: &mut impl Rng,
        left: &TerminalProjection,
    ) -> Result<(BasisStatistics, TerminalEstimate)> {
        let f = &self.propagator.integrals;
        let g = &left.integrals;
        check(
            self.propagator.trial == left.trial
                && f.core == g.core
                && f.h == g.h
                && f.factors == g.factors,
            "terminal trial or Hamiltonian mismatch",
        )?;
        self.step_measured(rng, |walkers, weights| {
            let mut pair = TerminalEstimate::default();
            for (w, &p) in walkers.iter().zip(weights) {
                if p > 0. {
                    let a = left.measure(w)?;
                    pair.numerator += a.numerator * p;
                    pair.denominator += a.denominator * p;
                }
            }
            check(
                finite(pair.numerator) && finite(pair.denominator),
                "nonfinite terminal population",
            )?;
            Ok(pair)
        })
    }
}
