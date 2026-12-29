//! Support of binary Hirsch fields on grids with eighth-root characters.
use super::*;

#[derive(Clone, Debug)]
pub(super) struct HirschSupport {
    roots: Vec<[u64; 8]>,
    plus: Vec<u64>,
    high: f64,
    low: f64,
    jump: f64,
}

impl HirschSupport {
    fn new(kernel: &FourierKernel) -> Result<Self, FftError> {
        let grid = kernel.grid();
        let sites = grid.site_count();
        let lambda = kernel.lambda();
        // Keep nonzero one-link products and their squared moduli in range.
        if sites > 64
            || grid.dims.iter().any(|&n| 8 % n != 0)
            || !(0.0..=50.0).contains(&lambda)
            || (kernel.interaction > 0.0 && lambda < 1e-12)
            || kernel
                .half_kinetic
                .iter()
                .any(|&d| !(1e-40..=1e40).contains(&d))
        {
            return Err(FftError::InvalidParameter { reason: "strict Hirsch sampling needs <=64 sites, axes dividing 8 and moderate link scales".into() });
        }
        let mut roots = vec![[0; 8]; sites];
        for (q, bins) in roots.iter_mut().enumerate() {
            for r in 0..sites {
                let exponent: usize = grid
                    .dims
                    .iter()
                    .zip(&grid.strides)
                    .map(|(&n, &s)| (q / s % n) * (r / s % n) * (8 / n))
                    .sum();
                bins[exponent % 8] |= 1 << r;
            }
        }
        Ok(Self {
            roots,
            plus: vec![0; kernel.slices()],
            high: lambda.exp(),
            low: (-lambda).exp(),
            jump: 2.0 * lambda.sinh(),
        })
    }

    fn mask(fields: &[i8]) -> u64 {
        fields
            .iter()
            .enumerate()
            .fold(0, |mask, (i, &s)| mask | (u64::from(s > 0) << i))
    }

    pub(super) fn refresh(&mut self, slice: usize, fields: &[i8]) {
        self.plus[slice] = Self::mask(fields);
    }

    // For q != 0 the uniform background cancels. Reduce the remaining
    // polynomial modulo x^4 + 1 BEFORE conversion to floating point. The
    // four integer coefficients vanish iff the character sum vanishes.
    fn coefficient(&self, plus: u64, spin: usize, q: usize) -> C64 {
        if q == 0 {
            let n = plus.count_ones() as usize;
            let high = if spin == SPIN_UP {
                n
            } else {
                self.roots.len() - n
            };
            return C64::real(
                high as f64 * self.high + (self.roots.len() - high) as f64 * self.low,
            );
        }
        let bins = &self.roots[q];
        let count = |i: usize| {
            f64::from((bins[i] & plus).count_ones()) - f64::from((bins[i + 4] & plus).count_ones())
        };
        let c = std::f64::consts::FRAC_1_SQRT_2;
        C64::new(
            count(0) + c * (count(1) - count(3)),
            count(2) + c * (count(1) + count(3)),
        )
        .scale(if spin == SPIN_UP {
            self.jump
        } else {
            -self.jump
        })
    }

    pub(super) fn current(&self, slice: usize, spin: usize, q: usize) -> C64 {
        self.coefficient(self.plus[slice], spin, q)
    }

    pub(super) fn candidates(
        &self,
        slice: usize,
        site: usize,
        spin: usize,
        q: usize,
    ) -> (f64, f64) {
        let mask = self.plus[slice];
        (
            self.coefficient(mask | (1 << site), spin, q).abs(),
            self.coefficient(mask & !(1 << site), spin, q).abs(),
        )
    }

    pub(super) fn check(
        &self,
        grid: &MomentumGrid,
        fields: &[i8],
        paths: &[Vec<usize>],
        image: &[usize],
    ) -> Result<(), FftError> {
        let particles = paths.len() / SPINS;
        for (slice, row) in fields.chunks_exact(self.roots.len()).enumerate() {
            if row.iter().any(|&s| !matches!(s, -1 | 1)) {
                return Err(FftError::InvalidState {
                    reason: "expected binary Hirsch fields".into(),
                });
            }
            let mask = Self::mask(row);
            for (p, path) in paths.iter().enumerate() {
                let next = path
                    .get(slice + 1)
                    .copied()
                    .unwrap_or_else(|| paths[p / particles * particles + image[p]][0]);
                let q = grid.difference(next, path[slice]);
                if q != 0 && self.coefficient(mask, p / particles, q).abs() == 0.0 {
                    return Err(FftError::InvalidState {
                        reason: format!("forbidden transfer at slice {slice}, line {p}"),
                    });
                }
            }
        }
        Ok(())
    }
}

impl CoupledWorldlineSampler {
    /// Switch to the unfloored Eq. (21) modulus and clear the phase history.
    /// Start with supported paths (constant paths and identity closure suffice).
    /// Only binary Hirsch fields on <=64 sites with each axis dividing 8 are
    /// supported. Do not mutate the kernel separately from the configuration.
    /// Zero support is exact, nonzero amplitudes still use f64. This does not
    /// guarantee mixing between support components or resolve a small sign.
    pub fn enable_strict_modulus(&mut self) -> Result<(), FftError> {
        let support = HirschSupport::new(&self.kernel)?;
        support.check(self.kernel.grid(), &self.fields, &self.momenta, &self.image)?;
        self.kernel.support = Some(support);
        self.kernel.set_fields(&self.fields)?;
        self.phase_count = 0;
        self.phase_sum = C64::default();
        Ok(())
    }

    pub(super) fn strict_bridge(
        &mut self,
        spin: usize,
        start: usize,
        forward: &mut [f64],
        weights: &mut [f64],
        rng: &mut impl Rng,
    ) {
        let sites = weights.len();
        let length = forward.len() / sites;
        let (particle, slice) = self.nodes[start];
        forward[..sites].fill(f64::NEG_INFINITY);
        forward[self.momentum_at(spin, particle, slice)] = 0.0;
        // A common 1/V per link cancels. Log messages retain a rare branch
        // even when only that branch can reach the pinned right endpoint.
        let mut half = [0.0; 64];
        for (h, d) in half.iter_mut().zip(&self.kernel.half_kinetic) {
            *h = d.ln();
        }
        let mut terms = [0.0; 64];
        for step in 1..length {
            let slice = self.nodes[start + step - 1].1;
            let (past, remaining) = forward.split_at_mut(step * sites);
            let previous = &past[(step - 1) * sites..];
            for (w, t) in weights
                .iter_mut()
                .zip(self.kernel.potential_transform(slice, spin))
            {
                *w = t.abs().ln();
            }
            for (dest, message) in remaining[..sites].iter_mut().enumerate() {
                let mut max = f64::NEG_INFINITY;
                for k in 0..sites {
                    terms[k] = previous[k] + half[k] + weights[self.differences[dest * sites + k]];
                    max = max.max(terms[k]);
                }
                *message = if max.is_finite() {
                    half[dest]
                        + max
                        + terms[..sites]
                            .iter()
                            .map(|x| (x - max).exp())
                            .sum::<f64>()
                            .ln()
                } else {
                    max
                };
            }
            let row = &mut remaining[..sites];
            let offset = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for message in row {
                *message -= offset;
            }
        }
        let (right, end) = self.nodes[start + length];
        let mut next = self.momentum_at(spin, right, end);
        for step in (1..length).rev() {
            let (particle, slice) = self.nodes[start + step];
            let mut max = f64::NEG_INFINITY;
            for (k, w) in weights.iter_mut().enumerate() {
                *w = forward[step * sites + k]
                    + self.kernel.modulus_element(slice, spin, next, k).ln();
                max = max.max(*w);
            }
            assert!(max.is_finite(), "strict bridge has no supported path");
            for w in weights.iter_mut() {
                *w = (*w - max).exp();
            }
            next = draw_weighted(weights, weights.iter().sum(), rng);
            self.set_momentum(spin, particle, slice, next);
        }
    }
}
