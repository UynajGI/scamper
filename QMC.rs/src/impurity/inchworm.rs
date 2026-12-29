//! Differential imaginary-time inchworm for small finite-bath impurities.
//! Advance one interval at a time, storing dressed propagators on completed
//! intervals. The memory kernel contains only crossing-connected chord diagrams
//! (otherwise a dressed internal segment already includes the diagram).
//! Integration is deterministic. Neither order differences nor time-step
//! differences are statistical error bars.
use super::{BathLevel, ImpurityError};

/// Finite diagonal baths, one list per spin-orbital (Fock bit, least first).
/// Energies include chemical potentials and interactions in bit-mask order.
#[derive(Debug)]
pub struct DiagonalImpurity<'a> {
    /// Exactly 2^flavors grand-canonical many-body energies.
    pub energies: &'a [f64],
    /// Independent bath channels. Empty channels are allowed.
    pub baths: &'a [Vec<BathLevel>],
    /// Imaginary-time circumference.
    pub beta: f64,
}

/// Dressed propagators and thermodynamics relative to the free bath.
#[derive(Debug)]
pub struct Propagation {
    /// P[time index][Fock mask] with the atomic ground energy subtracted.
    pub propagators: Vec<Vec<f64>>,
    /// Normalized diagonal of the reduced density matrix.
    pub probabilities: Vec<f64>,
    /// Log(Z/Z_bath) with the energy shift restored.
    pub log_partition: f64,
}

// Pairs in ascending order of their first endpoint. Four of the fifteen
// matchings on six points have a connected intersection graph.
const SKELETONS: &[&[(usize, usize)]] = &[
    &[(0, 1)],
    &[(0, 2), (1, 3)],
    &[(0, 2), (1, 4), (3, 5)],
    &[(0, 3), (1, 4), (2, 5)],
    &[(0, 3), (1, 5), (2, 4)],
    &[(0, 4), (1, 3), (2, 5)],
];

mod grid;
mod matrix;
pub use grid::{GridDifference, GridExtrapolation};
pub use matrix::{MatrixImpurity, MatrixPropagation};
fn bath_lines(baths: &[Vec<BathLevel>], beta: f64, steps: usize) -> Vec<Vec<f64>> {
    let flavors = baths.len();
    let h = beta / steps as f64;
    let mut lines = vec![vec![0.0; steps + 1]; 2 * flavors];
    for (f, bath) in baths.iter().enumerate() {
        for level in bath {
            let e = level.energy.abs();
            let scale = level.coupling.powi(2) / (1.0 + (-beta * e).exp());
            for i in 0..=steps {
                let value = scale * (-e * (h * i as f64)).exp();
                let j = if level.energy >= 0.0 { i } else { steps - i };
                lines[2 * f + 1][j] += value;
                lines[2 * f][steps - j] += value;
            }
        }
    }
    lines
}
fn wick_sign(arcs: &[(usize, usize)]) -> f64 {
    let mut sign = 1.0;
    for &(a, b) in arcs {
        for &(c, d) in arcs {
            if a < c && c < b && b < d {
                sign = -sign;
            }
        }
    }
    sign
}
#[derive(Clone, Copy)]
struct Path {
    output: usize,
    states: [usize; 5],
    channels: [usize; 3],
    sign: f64,
}

// Fixing the initial mask and one flavor per arc fixes every arrow.
fn paths(arcs: &[(usize, usize)], flavors: usize) -> Vec<Path> {
    let sign = wick_sign(arcs);
    let mut paths = Vec::new();
    for initial in 0..1usize << flavors {
        'assignment: for mut code in 0..flavors.pow(arcs.len() as u32) {
            let mut path = Path {
                output: initial,
                states: [0; 5],
                channels: [0; 3],
                sign,
            };
            let mut mask = initial;
            for t in 0..2 * arcs.len() {
                for (i, &(a, b)) in arcs.iter().enumerate() {
                    let f = if a == t {
                        let f = code % flavors;
                        code /= flavors;
                        path.channels[i] = 2 * f + ((mask >> f) & 1);
                        f
                    } else if b == t {
                        let f = path.channels[i] / 2;
                        if (mask >> f) & 1 == path.channels[i] % 2 {
                            continue 'assignment;
                        }
                        f
                    } else {
                        continue;
                    };
                    let bit = 1usize << f;
                    if (mask & (bit - 1)).count_ones() % 2 == 1 {
                        path.sign = -path.sign;
                    }
                    mask ^= bit;
                }
                if t + 1 < 2 * arcs.len() {
                    path.states[t] = mask;
                }
            }
            paths.push(path);
        }
    }
    paths
}

struct Diagram {
    arcs: &'static [(usize, usize)],
    paths: Vec<Path>,
}

impl Diagram {
    // Ordered simplex via sorted product trapezoid nodes. A run of m tied
    // interior integration variables has weight 1/m!, including at boundaries.
    fn integrate(&self, n: usize, h: f64, lines: &[Vec<f64>], p: &[Vec<f64>], kernel: &mut [f64]) {
        let last = 2 * self.arcs.len() - 1;
        if n == 0 && last > 1 {
            return;
        }
        let mut time = [0usize; 6];
        time[last] = n;
        loop {
            let mut weight = 1.0;
            let mut run = 1;
            for j in 1..last {
                run = if j > 1 && time[j] == time[j - 1] {
                    run + 1
                } else {
                    1
                };
                weight *= h / run as f64;
                if time[j] == 0 || time[j] == n {
                    weight *= 0.5;
                }
            }
            for path in &self.paths {
                let mut value = weight * path.sign;
                for (i, &(a, b)) in self.arcs.iter().enumerate() {
                    value *= lines[path.channels[i]][time[b] - time[a]];
                }
                for j in 0..last {
                    value *= p[time[j + 1] - time[j]][path.states[j]];
                }
                kernel[path.output] += value;
            }
            let Some(j) = (1..last).rev().find(|&j| time[j] < n) else {
                break;
            };
            let next = time[j] + 1;
            time[j..last].fill(next);
        }
    }
}

impl DiagonalImpurity<'_> {
    /// `order` counts hybridization lines per irreducible kernel (0 atomic,
    /// 1 NCA, 2 OCA, 3 all six-endpoint skeletons). One to four flavors.
    /// The third-order time cost grows as steps^5. Use grid refinement and
    /// independent order scans before interpreting a finite-grid result.
    pub fn propagate(&self, steps: usize, order: usize) -> Result<Propagation, ImpurityError> {
        let flavors = self.baths.len();
        if !(1..=4).contains(&flavors)
            || self.energies.len() != 1 << flavors
            || !self.beta.is_finite()
            || self.beta <= 0.0
            || self.energies.iter().any(|e| !e.is_finite())
            || self
                .baths
                .iter()
                .flatten()
                .any(|l| !l.energy.is_finite() || !l.coupling.is_finite())
        {
            return Err(ImpurityError::parameter(
                "impurity",
                "expected 1..=4 diagonal flavors, finite energies and positive beta",
            ));
        }
        if order > 3 || !(1..=4096).contains(&steps) {
            return Err(ImpurityError::parameter(
                "grid",
                "expected order 0..=3 and steps 1..=4096",
            ));
        }
        let h = self.beta / steps as f64;
        let ground = self.energies.iter().copied().fold(f64::INFINITY, f64::min);
        let bare: Vec<_> = self
            .energies
            .iter()
            .map(|e| (-(e - ground) * h).exp())
            .collect();
        let size = bare.len();
        let lines = bath_lines(self.baths, self.beta, steps);
        let diagrams: Vec<_> = SKELETONS
            .iter()
            .filter(|a| a.len() <= order)
            .map(|&arcs| Diagram {
                arcs,
                paths: paths(arcs, flavors)
                    .into_iter()
                    .filter(|path| {
                        path.channels[..arcs.len()]
                            .iter()
                            .all(|&c| !self.baths[c / 2].is_empty())
                    })
                    .collect(),
            })
            .filter(|d| !d.paths.is_empty())
            .collect();
        let mut p = vec![vec![1.0; size]];
        let mut kernels = vec![vec![0.0; size]; steps + 1];
        let mut source = vec![0.0; size];
        for n in 0..=steps {
            // Exponential predictor for endpoint factors, then trapezoidal
            // corrector for P' = -(E-E_min)P + integral K(u) P(t-u) du.
            if n > 0 {
                p.push(
                    (0..size)
                        .map(|s| bare[s] * (p[n - 1][s] + h * source[s]))
                        .collect(),
                );
            }
            for diagram in &diagrams {
                diagram.integrate(n, h, &lines, &p, &mut kernels[n]);
            }
            if n == 0 {
                continue;
            }
            for s in 0..size {
                let mut sum = 0.5 * (kernels[n][s] + kernels[0][s] * p[n][s]);
                for i in 1..n {
                    sum += kernels[i][s] * p[n - i][s];
                }
                let next = h * sum;
                p[n][s] = bare[s] * (p[n - 1][s] + 0.5 * h * source[s]) + 0.5 * h * next;
                if !p[n][s].is_finite() || p[n][s] < 0.0 {
                    return Err(ImpurityError::InvalidConfiguration(
                        "unstable pseudo-particle propagation".into(),
                    ));
                }
                source[s] = next;
            }
        }
        let z: f64 = p[steps].iter().sum();
        let log_partition = z.ln() - self.beta * ground;
        if !log_partition.is_finite() {
            return Err(ImpurityError::InvalidConfiguration(
                "invalid partition function".into(),
            ));
        }
        let probabilities = p[steps].iter().map(|v| v / z).collect();
        Ok(Propagation {
            propagators: p,
            probabilities,
            log_partition,
        })
    }
}
