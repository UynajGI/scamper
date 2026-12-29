//! Wick contractions on a single directed particle line without closed loops.
//! Each chord joins two ordered vertices. Line names and orientations have
//! already been summed out, so each matching occurs once.

use super::DiagrammaticError as Error;
use nalgebra::Complex;

type C = Complex<f64>;

/// An amputated diagram. Chords are sorted by their first endpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChordDiagram {
    chords: Vec<(usize, usize)>,
}

impl ChordDiagram {
    /// Enumerate all (2n-1)!! matchings, with a bounded allocation.
    pub fn enumerate(order: usize) -> Result<Vec<Self>, Error> {
        if !(1..=6).contains(&order) {
            return Err(Error::parameter("order", "expected 1..=6"));
        }
        fn visit(free: u32, path: &mut Vec<(usize, usize)>, out: &mut Vec<ChordDiagram>) {
            if free == 0 {
                out.push(ChordDiagram {
                    chords: path.clone(),
                });
                return;
            }
            let a = free.trailing_zeros();
            let rest = free & (free - 1);
            let mut choices = rest;
            while choices != 0 {
                let b = choices.trailing_zeros();
                path.push((a as usize, b as usize));
                visit(rest ^ (1 << b), path, out);
                path.pop();
                choices &= choices - 1;
            }
        }
        let mut out = Vec::new();
        visit((1 << (2 * order)) - 1, &mut Vec::new(), &mut out);
        Ok(out)
    }

    /// Zero-based ordered vertex pairs.
    pub fn chords(&self) -> &[(usize, usize)] {
        &self.chords
    }

    /// A cut between consecutive vertices must cross a boson line.
    pub fn is_irreducible(&self) -> bool {
        (1..2 * self.chords.len()).all(|cut| self.chords.iter().any(|&(a, b)| a < cut && b >= cut))
    }

    /// Connected intersection graph. A disconnected component would give
    /// a proper closed interval of vertices (self-energy insertion or chain).
    pub fn is_skeleton(&self) -> bool {
        let mut seen = 1usize;
        loop {
            let old = seen;
            for (i, &(a, b)) in self.chords.iter().enumerate() {
                if seen & (1 << i) == 0 {
                    continue;
                }
                for (j, &(c, d)) in self.chords.iter().enumerate() {
                    if (a < c && c < b) != (a < d && d < b) {
                        seen |= 1 << j;
                    }
                }
            }
            if seen == old {
                return seen.count_ones() as usize == self.chords.len();
            }
        }
    }

    /// Multiply one interaction per chord and one propagator per internal
    /// segment. The propagator receives the segment index and the indices
    /// of chords carrying transfer through that segment.
    pub fn weight(
        &self,
        mut interaction: impl FnMut(usize) -> C,
        mut line: impl FnMut(usize, &[usize]) -> C,
    ) -> C {
        let mut product = C::new(1., 0.);
        let mut active = [0; 6];
        for i in 0..self.chords.len() {
            product *= interaction(i);
        }
        for s in 0..2 * self.chords.len() - 1 {
            let mut count = 0;
            for (i, &(a, b)) in self.chords.iter().enumerate() {
                if a <= s && s < b {
                    active[count] = i;
                    count += 1;
                }
            }
            product *= line(s, &active[..count]);
        }
        product
    }
}

/// Uniform joint sampler over skeletons of a fixed order and unit-cube
/// transfers. The estimate sums over topologies and integrates over momenta.
#[derive(Debug, Clone)]
pub struct SkeletonSampler {
    diagrams: Vec<ChordDiagram>,
    order: usize,
}

impl SkeletonSampler {
    /// Precompute all eligible matchings for orders one through six.
    pub fn new(order: usize) -> Result<Self, Error> {
        let mut diagrams = ChordDiagram::enumerate(order)?;
        diagrams.retain(ChordDiagram::is_skeleton);
        Ok(Self { diagrams, order })
    }

    /// One independent sample, including the inverse topology probability.
    pub fn draw(
        &self,
        rng: &mut impl rand::Rng,
        integrand: impl FnOnce(&ChordDiagram, &[f64]) -> C,
    ) -> C {
        use rand::RngExt;
        let mut transfers = [0.; 6];
        let coordinates = &mut transfers[..self.order];
        for x in coordinates.iter_mut() {
            *x = rng.random();
        }
        let count = self.diagrams.len();
        integrand(&self.diagrams[rng.random_range(0..count)], coordinates) * count as f64
    }
}

/// Tensor midpoint cubature. Each axis is (lower, upper, panels).
/// Cost is the product of panel counts. The caller controls refinement.
pub fn integrate_box(
    axes: &[(f64, f64, usize)],
    mut f: impl FnMut(&[f64]) -> C,
) -> Result<C, Error> {
    let mut points = 1usize;
    let mut volume = 1.;
    if axes.is_empty() {
        return Err(Error::parameter("axes", "empty box"));
    }
    for &(lo, hi, n) in axes {
        if !(lo < hi && (hi - lo).is_finite() && n > 0) {
            return Err(Error::parameter(
                "axes",
                "expected finite positive lengths and panel counts",
            ));
        }
        points = points
            .checked_mul(n)
            .ok_or_else(|| Error::parameter("axes", "panel product overflow"))?;
        volume *= (hi - lo) / n as f64;
    }
    if !volume.is_finite() || volume == 0. {
        return Err(Error::parameter("axes", "cell volume out of range"));
    }
    let mut x = vec![0.; axes.len()];
    let mut sum = C::default();
    let mut correction = C::default();
    for mut index in 0..points {
        for (slot, &(lo, hi, n)) in x.iter_mut().zip(axes) {
            *slot = lo + (hi - lo) * ((index % n) as f64 + 0.5) / n as f64;
            index /= n;
        }
        let term = f(&x) * volume - correction;
        let next = sum + term;
        correction = (next - sum) - term;
        sum = next;
    }
    if !sum.is_finite() {
        return Err(Error::parameter("integral", "nonfinite result"));
    }
    Ok(sum)
}

/// Causal solution of the truncated skeleton Dyson equation.
#[derive(Debug, Clone, Copy)]
pub struct BoldSolution {
    /// Dressed resolvent.
    pub green: C,
    /// Self-energy evaluated at `green`.
    pub sigma: C,
    /// Absolute undamped fixed-point defect.
    pub residual: f64,
    /// Number of evaluations.
    pub iterations: usize,
}

/// Static real Gaussian potential of zero mean. `z` includes the bare
/// level shift. Truncation is asymptotic, even for converged iterations.
pub fn gaussian_bold(
    z: C,
    variance: f64,
    order: usize,
    tolerance: f64,
    max_iterations: usize,
) -> Result<BoldSolution, Error> {
    if !(z.is_finite()
        && z.im > 0.
        && variance.is_finite()
        && variance >= 0.
        && tolerance.is_finite()
        && tolerance > 0.
        && max_iterations > 0
        && (1..=7).contains(&order))
    {
        return Err(Error::parameter("bold", "expected upper half-plane, nonnegative variance, order 1..=7 and positive tolerance and budget"));
    }
    // Connected chord recurrence from Gaussian integration by parts.
    // Keep the explicit graph enumerator independent for cross-checks.
    let mut counts = vec![1.0];
    for n in 2..=order {
        let convolution: f64 = (1..n).map(|k| counts[k - 1] * counts[n - k - 1]).sum();
        counts.push((n - 1) as f64 * convolution);
    }
    let mut green = z.inv();
    for iterations in 1..=max_iterations {
        let x = green * green * variance;
        let sigma = green * variance * counts.iter().rev().fold(C::default(), |p, &c| p * x + c);
        let next = (z - sigma).inv();
        let residual = (next - green).norm();
        if !residual.is_finite() || next.im >= 0. || sigma.im > 0. {
            return Err(Error::parameter("bold", "nonfinite or noncausal iterate"));
        }
        if residual <= tolerance {
            return Ok(BoldSolution {
                green,
                sigma,
                residual,
                iterations,
            });
        }
        green = (green + next) * 0.5;
    }
    Err(Error::parameter("bold", "iteration budget exhausted"))
}
