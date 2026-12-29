//! Fock-space matrix Dyson equation with independent flavor baths.
use super::{bath_lines, wick_sign, BathLevel, Diagram, ImpurityError, Path, SKELETONS};
use crate::impurity::fermionic::LocalMatrixTrace;
use nalgebra::{DMatrix, DMatrixView};

/// One or two spinful orbitals conserving spin populations and orbital parity.
/// Includes Kanamori spin exchange and pair transfer.
pub struct MatrixImpurity<'a> {
    /// Source of the local Hamiltonian, temperature and energy shift.
    pub atom: &'a LocalMatrixTrace,
    /// One independent bath per Fock bit, in the atom's flavor order.
    pub baths: &'a [Vec<BathLevel>],
}

/// Thermal state after tracing out the noninteracting bath.
#[derive(Debug)]
pub struct MatrixPropagation {
    /// Normalized P(beta) in the original Fock basis.
    pub density: DMatrix<f64>,
    /// Log(Z/Z_bath), including the local energy offset.
    pub log_partition: f64,
}

// In four modes, exchange and pair hopping flip all four bits. A bath
// contraction toggles the same bit twice. Thus every dressed interval can
// exit only in its initial state or its spin-population-preserving complement.
fn exits(mask: usize, dim: usize) -> impl Iterator<Item = usize> {
    std::iter::once(mask).chain((dim == 16 && matches!(mask, 3 | 6 | 9 | 12)).then_some(mask ^ 15))
}

fn matrix_paths(arcs: &[(usize, usize)], baths: &[Vec<BathLevel>]) -> Vec<Path> {
    let dim = 1usize << baths.len();
    let sign = wick_sign(arcs);
    let mut paths = Vec::new();
    for initial in 0..dim {
        let mut partial = vec![(
            initial,
            Path {
                output: initial,
                states: [0; 5],
                channels: [0; 3],
                sign,
            },
        )];
        for t in 0..2 * arcs.len() {
            let mut next = Vec::new();
            for (i, &(a, b)) in arcs.iter().enumerate() {
                if a != t && b != t {
                    continue;
                }
                for &(mask, path) in &partial {
                    for (f, bath) in baths.iter().enumerate() {
                        let channel = 2 * f + ((mask >> f) & 1);
                        if bath.is_empty() || (b == t && channel != (path.channels[i] ^ 1)) {
                            continue;
                        }
                        let mut step = path;
                        if a == t {
                            step.channels[i] = channel;
                        }
                        let bit = 1usize << f;
                        if (mask & (bit - 1)).count_ones() % 2 == 1 {
                            step.sign = -step.sign;
                        }
                        let entry = mask ^ bit;
                        if t + 1 == 2 * arcs.len() {
                            step.output = initial * dim + entry;
                            paths.push(step);
                        } else {
                            for exit in exits(entry, dim) {
                                step.states[t] = entry * dim + exit;
                                next.push((exit, step));
                            }
                        }
                    }
                }
            }
            partial = next;
        }
    }
    paths
}

impl MatrixImpurity<'_> {
    /// Deterministic skeleton orders 0 through 3. Refine time and order
    /// independently. Third order scales as steps^5 times allowed Fock paths.
    pub fn propagate(
        &self,
        steps: usize,
        order: usize,
    ) -> Result<MatrixPropagation, ImpurityError> {
        let beta = self.atom.beta();
        let local = self.atom.hamiltonian();
        let dim = local.nrows();
        if !matches!(self.atom.flavours(), 2 | 4)
            || self.baths.len() != self.atom.flavours()
            || self
                .baths
                .iter()
                .flatten()
                .any(|l| !l.energy.is_finite() || !l.coupling.is_finite())
            || order > 3
            || !(1..=4096).contains(&steps)
            || (0..dim)
                .any(|i| (0..dim).any(|j| local[(i, j)] != 0. && !exits(i, dim).any(|s| s == j)))
        {
            return Err(ImpurityError::parameter("matrix inchworm","expected 2 or 4 flavors, orbital parity conservation, finite baths, steps 1..=4096 and order 0..=3"));
        }
        let h = beta / steps as f64;
        let ground = self.atom.energy_origin();
        let identity = DMatrix::identity(dim, dim);
        let bare = ((&identity * ground - local) * h).exp();
        let lines = bath_lines(self.baths, beta, steps);
        let diagrams: Vec<_> = SKELETONS
            .iter()
            .filter(|a| a.len() <= order)
            .map(|&arcs| Diagram {
                arcs,
                paths: matrix_paths(arcs, self.baths),
            })
            .filter(|d| !d.paths.is_empty())
            .collect();
        let mut p = vec![identity.as_slice().to_vec()];
        let mut kernels = vec![DMatrix::zeros(dim, dim); steps + 1];
        let mut source = DMatrix::zeros(dim, dim);
        let view =
            |i: usize, history: &[Vec<f64>]| DMatrix::from_column_slice(dim, dim, &history[i]);
        for n in 0..=steps {
            if n > 0 {
                let prediction = &bare * (view(n - 1, &p) + &source * h);
                p.push(prediction.as_slice().to_vec());
            }
            for diagram in &diagrams {
                diagram.integrate(n, h, &lines, &p, kernels[n].as_mut_slice());
            }
            if n == 0 {
                continue;
            }
            // K acts from the left. Keep matrix order even for split levels.
            let mut next = DMatrix::zeros(dim, dim);
            for i in 0..=n {
                let w = if i == 0 || i == n { 0.5 * h } else { h };
                next.gemm(
                    w,
                    &kernels[i],
                    &DMatrixView::from_slice(&p[n - i], dim, dim),
                    1.,
                );
            }
            let corrected = &bare * (view(n - 1, &p) + source * (0.5 * h)) + &next * (0.5 * h);
            // Project out the antisymmetric time-discretization error.
            let state = (&corrected + corrected.transpose()) * 0.5;
            if state.iter().any(|v| !v.is_finite()) || state.diagonal().min() < 0. {
                return Err(ImpurityError::InvalidConfiguration(
                    "unstable matrix propagation".into(),
                ));
            }
            p[n].copy_from_slice(state.as_slice());
            source = next;
        }
        let end = view(steps, &p);
        let z = end.trace();
        let log_partition = z.ln() - beta * ground;
        if !log_partition.is_finite()
            || end.clone().symmetric_eigen().eigenvalues.min() < -1e-12 * z
        {
            return Err(ImpurityError::InvalidConfiguration(
                "invalid thermal state".into(),
            ));
        }
        Ok(MatrixPropagation {
            density: end / z,
            log_partition,
        })
    }
}
