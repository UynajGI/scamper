//! Local Fock-space matrix traces for CT-HYB.
//!
//! The state index uses bits `2 * orbital + spin`, with spin up first. Blocks
//! conserve both spin populations. A creation or annihilation operator maps
//! between blocks and contributes the parity of all occupied lower bits.
//! Propagation uses the block eigensystems and carries an explicit log scale.

use nalgebra::{DMatrix, DVector, SymmetricEigen};

use crate::impurity::ImpurityError;

use super::interaction::KanamoriInteraction;

const MAX_FLAVOURS: usize = 8;

/// Kind of a single-fermion insertion in the local trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalOperatorKind {
    /// Create one fermion.
    Create,
    /// Annihilate one fermion.
    Annihilate,
}

/// A single fermion operator on the imaginary-time circle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalOperator {
    /// Time in `[0, beta)`.
    pub tau: f64,
    /// Fock bit index `2 * orbital + spin`.
    pub flavour: usize,
    /// Particle creation or annihilation.
    pub kind: LocalOperatorKind,
}

/// A real trace represented by its sign and the logarithm of its magnitude.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalTraceValue {
    /// `-1`, `0` or `1`.
    pub sign: f64,
    /// Natural logarithm of the magnitude, or negative infinity for zero.
    pub log_abs: f64,
}

impl LocalTraceValue {
    pub(super) const ZERO: Self = Self {
        sign: 0.0,
        log_abs: f64::NEG_INFINITY,
    };

    fn add(&mut self, amplitude: f64, log_scale: f64) {
        if amplitude == 0.0 || log_scale == f64::NEG_INFINITY {
            return;
        }
        let log_abs = amplitude.abs().ln() + log_scale;
        let scale = self.log_abs.max(log_abs);
        let sum =
            self.sign * (self.log_abs - scale).exp() + amplitude.signum() * (log_abs - scale).exp();
        *self = if sum == 0.0 {
            Self::ZERO
        } else {
            Self {
                sign: sum.signum(),
                log_abs: scale + sum.abs().ln(),
            }
        };
    }

    pub(super) fn divided_by(self, denominator: Self) -> f64 {
        self.sign * denominator.sign * (self.log_abs - denominator.log_abs).exp()
    }
}

#[derive(Debug, Clone)]
struct Transition {
    block: usize,
    matrix: DMatrix<f64>,
}

#[derive(Debug, Clone)]
struct Block {
    energies: DVector<f64>,
    number: Vec<DMatrix<f64>>,
    double: Vec<DMatrix<f64>>,
    create: Vec<Option<Transition>>,
    annihilate: Vec<Option<Transition>>,
}

/// Finite local Hamiltonian in a real, spin-population-conserving Fock basis.
///
/// Use [`Self::kanamori`] for the full rotationally invariant interaction, or
/// [`Self::new`] to supply another Hamiltonian in the same bit basis. The
/// implementation supports one to four spinful orbitals. Energies include the
/// chemical potential as part of the local one-body energies supplied by the
/// caller.
#[derive(Debug, Clone)]
pub struct LocalMatrixTrace {
    beta: f64,
    flavours: usize,
    energy_origin: f64,
    hamiltonian: DMatrix<f64>,
    blocks: Vec<Block>,
}

impl LocalMatrixTrace {
    fn validate_hamiltonian(
        hamiltonian: &DMatrix<f64>,
        block_of: &[usize],
    ) -> Result<(), ImpurityError> {
        let dimension = block_of.len();
        for column in 0..dimension {
            for row in column..dimension {
                let value = hamiltonian[(row, column)];
                if !value.is_finite() || value != hamiltonian[(column, row)] {
                    return Err(ImpurityError::parameter(
                        "hamiltonian",
                        "must be finite and symmetric",
                    ));
                }
                if block_of[row] != block_of[column] && value != 0.0 {
                    return Err(ImpurityError::parameter(
                        "hamiltonian",
                        "must conserve both spin populations",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Diagonalize the blocks of a finite real symmetric Hamiltonian in the
    /// Fock basis. Matrix element `(bra, ket)` uses the corresponding state
    /// bit masks as row and column indices.
    ///
    /// # Errors
    ///
    /// Returns an error for unsupported dimensions, a nonpositive or invalid
    /// temperature, a nonfinite/asymmetric matrix, or coupling between blocks
    /// with different spin populations.
    pub fn new(
        beta: f64,
        flavours: usize,
        hamiltonian: DMatrix<f64>,
    ) -> Result<Self, ImpurityError> {
        validate_flavours(flavours)?;
        if !beta.is_finite() || beta <= 0.0 {
            return Err(ImpurityError::parameter(
                "beta",
                "must be finite and positive",
            ));
        }
        let dimension = 1_usize << flavours;
        if hamiltonian.shape() != (dimension, dimension) {
            return Err(ImpurityError::parameter(
                "hamiltonian",
                format!("must have shape ({dimension}, {dimension})"),
            ));
        }

        let orbitals = flavours / 2;
        let block_count = (orbitals + 1).pow(2);
        let mut states = vec![Vec::new(); block_count];
        let mut block_of = Vec::with_capacity(dimension);
        let mut position = Vec::with_capacity(dimension);
        for state in 0..dimension {
            let up = (state & 0x55).count_ones() as usize;
            let down = (state & 0xaa).count_ones() as usize;
            let block = up * (orbitals + 1) + down;
            block_of.push(block);
            position.push(states[block].len());
            states[block].push(state);
        }
        Self::validate_hamiltonian(&hamiltonian, &block_of)?;

        let mut spectra = Vec::with_capacity(block_count);
        for basis in &states {
            let size = basis.len();
            let matrix = DMatrix::from_fn(size, size, |row, column| {
                hamiltonian[(basis[row], basis[column])]
            });
            let spectrum =
                SymmetricEigen::try_new(matrix, f64::EPSILON, 1000).ok_or_else(|| {
                    ImpurityError::parameter("hamiltonian", "local diagonalization failed")
                })?;
            spectra.push(spectrum);
        }
        let energy_origin = spectra
            .iter()
            .flat_map(|spectrum| spectrum.eigenvalues.iter().copied())
            .fold(f64::INFINITY, f64::min);
        if !energy_origin.is_finite()
            || spectra.iter().any(|spectrum| {
                spectrum
                    .eigenvalues
                    .iter()
                    .any(|energy| !((energy - energy_origin) * beta).is_finite())
            })
        {
            return Err(ImpurityError::parameter(
                "hamiltonian",
                "local spectral range exceeds floating-point range",
            ));
        }

        let blocks = states
            .iter()
            .zip(&spectra)
            .map(|(basis, spectrum)| {
                let vectors = &spectrum.eigenvectors;
                let observable = |mask: usize| {
                    let occupied = DMatrix::from_fn(basis.len(), basis.len(), |row, column| {
                        if basis[row] & mask == mask {
                            vectors[(row, column)]
                        } else {
                            0.0
                        }
                    });
                    vectors.transpose() * occupied
                };
                let transitions = |kind| {
                    (0..flavours)
                        .map(|flavour| {
                            let (destination, _) = basis
                                .iter()
                                .find_map(|&state| apply(state, flavour, kind))?;
                            let block = block_of[destination];
                            let mut acted = DMatrix::zeros(states[block].len(), basis.len());
                            for (column, &state) in basis.iter().enumerate() {
                                if let Some((destination, sign)) = apply(state, flavour, kind) {
                                    acted[(position[destination], column)] = sign;
                                }
                            }
                            Some(Transition {
                                block,
                                matrix: spectra[block].eigenvectors.transpose() * acted * vectors,
                            })
                        })
                        .collect()
                };
                Block {
                    energies: spectrum.eigenvalues.map(|energy| energy - energy_origin),
                    number: (0..flavours)
                        .map(|flavour| observable(1 << flavour))
                        .collect(),
                    double: (0..orbitals)
                        .map(|orbital| observable(3 << (2 * orbital)))
                        .collect(),
                    create: transitions(LocalOperatorKind::Create),
                    annihilate: transitions(LocalOperatorKind::Annihilate),
                }
            })
            .collect();
        Ok(Self {
            beta,
            flavours,
            energy_origin,
            hamiltonian,
            blocks,
        })
    }

    /// Build the full Kanamori Hamiltonian with orbital energies `epsilon`.
    ///
    /// # Errors
    ///
    /// Returns an error for unsupported orbital count, invalid temperature,
    /// or nonfinite local energies.
    pub fn kanamori(
        beta: f64,
        epsilon: &[f64],
        interaction: KanamoriInteraction,
    ) -> Result<Self, ImpurityError> {
        let flavours = epsilon.len().saturating_mul(2);
        validate_flavours(flavours)?;
        let dimension = 1_usize << flavours;
        let mut hamiltonian = DMatrix::zeros(dimension, dimension);
        let pairs: Vec<_> = (0..flavours)
            .flat_map(|first| (first + 1..flavours).map(move |second| (first, second)))
            .collect();
        for state in 0..dimension {
            hamiltonian[(state, state)] = (0..flavours)
                .filter(|&flavour| state & (1 << flavour) != 0)
                .map(|flavour| epsilon[flavour / 2])
                .sum();
        }
        for &(a, b) in &pairs {
            for &(c, d) in &pairs {
                let coefficient = interaction.matrix_element(a, b, c, d);
                if coefficient == 0.0 {
                    continue;
                }
                use LocalOperatorKind::{Annihilate, Create};
                for initial in 0..dimension {
                    let result = [(c, Annihilate), (d, Annihilate), (b, Create), (a, Create)]
                        .into_iter()
                        .try_fold(
                            (initial, coefficient),
                            |(state, weight), (flavour, kind)| {
                                apply(state, flavour, kind)
                                    .map(|(next, sign)| (next, weight * sign))
                            },
                        );
                    if let Some((destination, weight)) = result {
                        hamiltonian[(destination, initial)] += weight;
                    }
                }
            }
        }
        Self::new(beta, flavours, hamiltonian)
    }

    /// Inverse temperature.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Number of physical fermion modes.
    pub fn flavours(&self) -> usize {
        self.flavours
    }

    /// Hamiltonian in the original Fock basis.
    pub fn hamiltonian(&self) -> &DMatrix<f64> {
        &self.hamiltonian
    }

    /// Local ground-state energy used as the propagation energy origin.
    pub fn energy_origin(&self) -> f64 {
        self.energy_origin
    }

    /// Natural logarithm of the physical atomic partition function.
    pub fn log_partition(&self) -> f64 {
        self.trace_sorted(&[]).log_abs - self.beta * self.energy_origin
    }

    /// Evaluate the local trace in the shifted Hamiltonian `H - E_min`.
    ///
    /// Operators must be given in strictly increasing time order, so the
    /// earliest operator acts on the state first. The result includes Fock
    /// space signs but no extra permutation for the bath Wick contractions.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid flavours or invalid/unordered times.
    pub fn operator_trace(
        &self,
        operators: &[LocalOperator],
    ) -> Result<LocalTraceValue, ImpurityError> {
        let mut previous = None;
        for op in operators {
            if op.flavour >= self.flavours
                || !(0.0..self.beta).contains(&op.tau)
                || previous.is_some_and(|tau| tau >= op.tau)
            {
                return Err(ImpurityError::InvalidConfiguration(
                    "local operators require valid flavours and distinct increasing times in [0, beta)".into(),
                ));
            }
            previous = Some(op.tau);
        }
        Ok(self.trace_sorted(operators))
    }

    pub(super) fn trace_sorted(&self, operators: &[LocalOperator]) -> LocalTraceValue {
        let mut trace = LocalTraceValue::ZERO;
        self.for_each_closed_path(operators, |_, start, vector, log_scale| {
            trace.add(vector[start], log_scale);
        });
        trace
    }

    pub(super) fn occupations(
        &self,
        operators: &[LocalOperator],
        trace: LocalTraceValue,
    ) -> Vec<f64> {
        let mut numerators = vec![LocalTraceValue::ZERO; self.flavours + self.flavours / 2];
        self.for_each_closed_path(operators, |block, start, vector, log_scale| {
            for (sum, observable) in numerators
                .iter_mut()
                .zip(block.number.iter().chain(&block.double))
            {
                sum.add(observable.column(start).dot(vector), log_scale);
            }
        });
        numerators
            .into_iter()
            .map(|value| value.divided_by(trace))
            .collect()
    }

    /// Atomic occupancies followed by intra-orbital double occupancies.
    ///
    /// The first `flavours()` values are `<n_f>` and the last
    /// `flavours() / 2` values are `<n_{m,up} n_{m,down}>`.
    pub fn atomic_occupations(&self) -> Vec<f64> {
        self.occupations(&[], self.trace_sorted(&[]))
    }

    /// Atomic diagonal `G(tau) = -<c(tau)c†(0)>` on `[0, beta]`, with the
    /// right-hand limit at zero and the left-hand limit at beta.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid flavour or a time outside `[0, beta]`.
    pub fn atomic_green(&self, flavour: usize, tau: f64) -> Result<f64, ImpurityError> {
        if flavour >= self.flavours || !(0.0..=self.beta).contains(&tau) {
            return Err(ImpurityError::InvalidConfiguration(
                "invalid atomic Green function time or flavour".into(),
            ));
        }
        let operators = [
            LocalOperator {
                tau: 0.0,
                flavour,
                kind: LocalOperatorKind::Create,
            },
            LocalOperator {
                tau,
                flavour,
                kind: LocalOperatorKind::Annihilate,
            },
        ];
        Ok(-self
            .trace_sorted(&operators)
            .divided_by(self.trace_sorted(&[])))
    }

    /// Exact mean of the atomic Green function on `[left, right]`.
    pub fn atomic_green_bin(
        &self,
        flavour: usize,
        left: f64,
        right: f64,
    ) -> Result<f64, ImpurityError> {
        if flavour >= self.flavours || !(0.0..right).contains(&left) || right > self.beta {
            return Err(ImpurityError::InvalidConfiguration(
                "invalid atomic Green function bin or flavour".into(),
            ));
        }
        let mut numerator = 0.0;
        for block in &self.blocks {
            let Some(transition) = &block.create[flavour] else {
                continue;
            };
            let destination = &self.blocks[transition.block];
            for (start, &initial) in block.energies.iter().enumerate() {
                for (end, &final_energy) in destination.energies.iter().enumerate() {
                    let left_log = -initial * (self.beta - left) - final_energy * left;
                    let right_log = -initial * (self.beta - right) - final_energy * right;
                    let gap = (initial - final_energy).abs() * (right - left);
                    let mean = if gap == 0.0 {
                        1.0
                    } else {
                        -(-gap).exp_m1() / gap
                    };
                    numerator += transition.matrix[(end, start)].powi(2)
                        * left_log.max(right_log).exp()
                        * mean;
                }
            }
        }
        Ok(-numerator * (-self.trace_sorted(&[]).log_abs).exp())
    }

    fn for_each_closed_path(
        &self,
        operators: &[LocalOperator],
        mut accumulate: impl FnMut(&Block, usize, &DVector<f64>, f64),
    ) {
        let mut path = Vec::with_capacity(operators.len());
        for (start_block, block) in self.blocks.iter().enumerate() {
            path.clear();
            let mut current = start_block;
            let mut time = 0.0;
            for op in operators {
                let source = &self.blocks[current];
                let transition = match op.kind {
                    LocalOperatorKind::Create => &source.create[op.flavour],
                    LocalOperatorKind::Annihilate => &source.annihilate[op.flavour],
                };
                let Some(transition) = transition else {
                    break;
                };
                path.push((&source.energies, op.tau - time, &transition.matrix));
                current = transition.block;
                time = op.tau;
            }
            if current != start_block || path.len() != operators.len() {
                continue;
            }
            'basis: for start in 0..block.energies.len() {
                let mut vector = DVector::zeros(block.energies.len());
                vector[start] = 1.0;
                let mut log_scale = 0.0;
                for (energies, duration, matrix) in &path {
                    propagate(&mut vector, energies, *duration, &mut log_scale);
                    if log_scale == f64::NEG_INFINITY {
                        continue 'basis;
                    }
                    vector = *matrix * vector;
                }
                propagate(
                    &mut vector,
                    &block.energies,
                    self.beta - time,
                    &mut log_scale,
                );
                accumulate(block, start, &vector, log_scale);
            }
        }
    }
}

fn validate_flavours(flavours: usize) -> Result<(), ImpurityError> {
    if (2..=MAX_FLAVOURS).contains(&flavours) && flavours.is_multiple_of(2) {
        Ok(())
    } else {
        Err(ImpurityError::parameter(
            "flavours",
            "requires one to four spinful orbitals",
        ))
    }
}

fn apply(state: usize, flavour: usize, kind: LocalOperatorKind) -> Option<(usize, f64)> {
    let bit = 1 << flavour;
    let occupied = state & bit != 0;
    if occupied == (kind == LocalOperatorKind::Create) {
        return None;
    }
    let sign = if (state & (bit - 1)).count_ones().is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    Some((state ^ bit, sign))
}

fn propagate(
    vector: &mut DVector<f64>,
    energies: &DVector<f64>,
    duration: f64,
    log_scale: &mut f64,
) {
    let largest = vector
        .iter()
        .zip(energies)
        .filter(|(value, _)| **value != 0.0)
        .map(|(value, energy)| value.abs().ln() - energy * duration)
        .fold(f64::NEG_INFINITY, f64::max);
    if largest == f64::NEG_INFINITY {
        *log_scale = f64::NEG_INFINITY;
        return;
    }
    for (value, energy) in vector.iter_mut().zip(energies) {
        if *value != 0.0 {
            *value = value.signum() * (value.abs().ln() - energy * duration - largest).exp();
        }
    }
    *log_scale += largest;
}
