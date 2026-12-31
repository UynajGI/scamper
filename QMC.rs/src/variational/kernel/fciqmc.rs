//! Integer-walker full configuration interaction quantum Monte Carlo.
//!
//! A sweep stochastically applies `I + dt * (shift * I - H)` to the
//! signed walker vector. The basis consists of real fermionic determinants,
//! and Hamiltonian columns are supplied on demand by the model.
//!
//! Algorithm references: Booth, Thom & Alavi, JCP 131, 054106 (2009),
//! HANDE 9b7bf35e6c `src/fciqmc.f90` (spawn, stochastic death, annihilation),
//! Rimu.jl a4c1f1a7ba `src/strategies_and_params/{shiftstrategy,poststepstrategy}.jl`
//! (`DoubleLogUpdate`, `ProjectedEnergy`). Here each parent rounds its own
//! diagonal contribution. Rimu's integer style rounds the whole determinant's
//! diagonal contribution once. Their conditional means agree, variances differ.
//! Finite populations can bias the energy even with resolved sampling errors.
//! See `cargo test -p qmc-rs --test fciqmc -- --nocapture` for two ED checks.

mod mc;

use std::collections::BTreeMap;

use rand::{Rng, RngExt};
use thiserror::Error;

pub const FCIQMC_CHECKPOINT_FORMAT: &str = "qmc-rs-fciqmc-v1";
pub const PROJECTED_NUMERATOR: &str = "FciqmcProjectedNumerator";
pub const PROJECTED_DENOMINATOR: &str = "FciqmcProjectedDenominator";
pub const POPULATION: &str = "FciqmcPopulation";
pub const SHIFT: &str = "FciqmcShift";

/// Occupied orbitals in the canonical order up 0–63, then down 0–63.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct FockState {
    pub up: u64,
    pub down: u64,
}

impl FockState {
    /// Apply `c†_to c_from`, returning the determinant and its phase (±1).
    /// Returns `None` for an out-of-range index or a Pauli-forbidden action.
    /// Applying the number operator at an occupied orbital gives phase +1.
    pub fn one_body(self, from: u8, to: u8) -> Option<(Self, i8)> {
        if from >= 128 || to >= 128 {
            return None;
        }
        let bits = (u128::from(self.down) << 64) | u128::from(self.up);
        let source = 1_u128 << from;
        let destination = 1_u128 << to;
        if bits & source == 0 {
            return None;
        }
        let removed = bits ^ source;
        if removed & destination != 0 {
            return None;
        }
        let parity =
            (bits & (source - 1)).count_ones() + (removed & (destination - 1)).count_ones();
        let occupied = removed | destination;
        let phase = if parity.is_multiple_of(2) { 1 } else { -1 };
        Some((
            Self {
                up: occupied as u64,
                down: (occupied >> 64) as u64,
            },
            phase,
        ))
    }
}

/// A real symmetric Hamiltonian in an orthonormal determinant basis.
///
/// Given a source determinant, return the signed *column* elements
/// `H[target, source]`. Append each finite nonzero off-diagonal element once,
/// in a reproducible order. The caller supplies an empty buffer. All targets
/// must be in the model's basis, and their reverse elements must agree.
/// Matrix elements and the population-control shift use the same energy units.
/// For a given determinant the basis membership and column must remain fixed.
pub trait FockHamiltonian {
    /// Stable identity including basis, boundaries and couplings for Carlo HDF5.
    /// An empty identity disables checkpoint writes and restores for this model.
    fn checkpoint_id(&self) -> String {
        String::new()
    }

    fn contains(&self, state: FockState) -> bool;
    fn diagonal(&self, state: FockState) -> f64;
    fn off_diagonal(&self, state: FockState, targets: &mut Vec<(FockState, f64)>);
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShiftControl {
    Fixed,
    /// Apply the growth and target-population feedback once per sweep.
    DoubleLog {
        target_walkers: u64,
        damping: f64,
        restoring: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FciqmcOptions {
    /// Imaginary-time step in inverse energy units.
    pub time_step: f64,
    pub initial_shift: f64,
    pub shift_control: ShiftControl,
}

#[derive(Clone, Debug, Error, PartialEq)]
pub enum FciqmcError {
    #[error("invalid FCIQMC options: {0}")]
    InvalidOptions(&'static str),
    #[error("determinant {0:?} is outside the Hamiltonian basis")]
    InvalidState(FockState),
    #[error("invalid Hamiltonian column at {0:?}")]
    InvalidColumn(FockState),
    #[error("diagonal death probability {probability} exceeds one at {state:?}")]
    UnstableTimeStep { state: FockState, probability: f64 },
    #[error("FCIQMC walker population is empty")]
    Extinction,
    #[error("FCIQMC walker count overflow")]
    PopulationOverflow,
    #[error("non-finite FCIQMC {0}")]
    NonFinite(&'static str),
    #[error("invalid FCIQMC physical checkpoint: {0}")]
    InvalidCheckpoint(&'static str),
}

/// Event counts for one synchronous sweep. One annihilation removes two walkers.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct FciqmcStep {
    pub spawn_attempts: u64,
    pub spawned: u64,
    pub deaths: u64,
    pub clones: u64,
    pub annihilated_pairs: u64,
}

/// Projected-energy ingredients `⟨reference|H|walkers⟩` and `⟨reference|walkers⟩`.
/// Accumulate them together and divide their means. A zero sample denominator
/// may occur and should remain in the accumulation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectedEnergy {
    pub numerator: f64,
    pub denominator: f64,
}

/// A signed walker population and the state needed to advance it by one step.
///
/// The `MonteCarlo` implementation uses the RNG and measurements owned by a
/// Carlo `Run`. `status` exposes a failed Carlo sweep. Subsequent Carlo sweeps
/// and measurements leave that failed run's physical state and data untouched.
#[derive(Debug)]
pub struct FciqmcKernel<H> {
    hamiltonian: H,
    reference: FockState,
    reference_column: Vec<(FockState, f64)>,
    options: FciqmcOptions,
    walkers: BTreeMap<FockState, i64>,
    population: u64,
    shift: f64,
    projected: ProjectedEnergy,
    failure: Option<FciqmcError>,
}

impl<H: FockHamiltonian> FciqmcKernel<H> {
    pub fn new(
        hamiltonian: H,
        reference: FockState,
        options: FciqmcOptions,
        walkers: BTreeMap<FockState, i64>,
    ) -> Result<Self, FciqmcError> {
        validate_options(options)?;
        let mut reference_column = Vec::new();
        let diagonal = column(&hamiltonian, reference, &mut reference_column)?;
        reference_column.push((reference, diagonal));
        let mut walkers = walkers;
        walkers.retain(|_, count| *count != 0);
        for &state in walkers.keys() {
            if !hamiltonian.contains(state) {
                return Err(FciqmcError::InvalidState(state));
            }
        }
        let population = walkers
            .values()
            .try_fold(0_u64, |total, count| {
                total.checked_add(count.unsigned_abs())
            })
            .ok_or(FciqmcError::PopulationOverflow)?;
        if population == 0 {
            return Err(FciqmcError::Extinction);
        }
        let projected = project(reference, &reference_column, &walkers)?;
        Ok(Self {
            hamiltonian,
            reference,
            reference_column,
            options,
            walkers,
            population,
            shift: options.initial_shift,
            projected,
            failure: None,
        })
    }

    fn checkpoint_config(&self, model_id: &str) -> serde_json::Value {
        use serde_json::json;
        let control = match self.options.shift_control {
            ShiftControl::Fixed => json!("fixed"),
            ShiftControl::DoubleLog {
                target_walkers,
                damping,
                restoring,
            } => {
                json!([target_walkers, damping.to_bits(), restoring.to_bits()])
            }
        };
        json!({
            "format": FCIQMC_CHECKPOINT_FORMAT,
            "model": model_id,
            "reference": [self.reference.up, self.reference.down],
            "dt_bits": self.options.time_step.to_bits(),
            "initial_shift_bits": self.options.initial_shift.to_bits(),
            "control": control,
        })
    }

    /// Save physical state only. Use a stable ID including all model parameters.
    /// Preserve the Carlo context and RNG separately at the same sweep boundary.
    pub fn checkpoint(&self, model_id: &str) -> Result<serde_json::Value, FciqmcError> {
        self.status().map_err(Clone::clone)?;
        if model_id.is_empty() {
            return Err(FciqmcError::InvalidCheckpoint("empty model ID"));
        }
        let entries: Vec<_> = self
            .walkers
            .iter()
            .map(|(s, n)| (s.up, s.down, *n))
            .collect();
        Ok(serde_json::json!({
            "config": self.checkpoint_config(model_id),
            "shift_bits": self.shift.to_bits(),
            "population": self.population,
            "walkers": entries,
        }))
    }

    /// Restore into an identically configured kernel. Validate before replacing
    /// the live state and recompute cached observables from the signed counts.
    pub fn restore(&mut self, model_id: &str, data: &serde_json::Value) -> Result<(), FciqmcError> {
        use FciqmcError::InvalidCheckpoint;
        if model_id.is_empty() || data["config"] != self.checkpoint_config(model_id) {
            return Err(InvalidCheckpoint("configuration mismatch"));
        }
        let shift = f64::from_bits(
            data["shift_bits"]
                .as_u64()
                .ok_or(InvalidCheckpoint("missing shift"))?,
        );
        if !shift.is_finite()
            || (self.options.shift_control == ShiftControl::Fixed
                && shift != self.options.initial_shift)
        {
            return Err(InvalidCheckpoint("invalid shift"));
        }
        let mut walkers = BTreeMap::new();
        let mut population = 0;
        let mut targets = Vec::new();
        for entry in data["walkers"]
            .as_array()
            .ok_or(InvalidCheckpoint("missing walkers"))?
        {
            let (up, down, count): (u64, u64, i64) = serde_json::from_value(entry.clone())
                .map_err(|_| InvalidCheckpoint("invalid walker entry"))?;
            let state = FockState { up, down };
            if count == 0 || walkers.insert(state, count).is_some() {
                return Err(InvalidCheckpoint("zero or duplicate count"));
            }
            column(&self.hamiltonian, state, &mut targets)?;
            add_count(&mut population, count.unsigned_abs())?;
        }
        if population == 0 || Some(population) != data["population"].as_u64() {
            return Err(InvalidCheckpoint("population mismatch"));
        }
        self.projected = project(self.reference, &self.reference_column, &walkers)?;
        self.walkers = walkers;
        self.population = population;
        self.shift = shift;
        self.failure = None;
        Ok(())
    }

    pub fn walkers(&self) -> &BTreeMap<FockState, i64> {
        &self.walkers
    }

    /// Sum of the absolute signed counts after annihilation.
    pub fn population(&self) -> u64 {
        self.population
    }

    pub fn shift(&self) -> f64 {
        self.shift
    }

    pub fn projected_energy(&self) -> ProjectedEnergy {
        self.projected
    }

    pub fn status(&self) -> Result<(), &FciqmcError> {
        self.failure.as_ref().map_or(Ok(()), Err)
    }

    /// Advance one synchronous sweep. On failure the walker population and
    /// shift retain their values from the last successful sweep. The random
    /// stream may have advanced. A failed step blocks propagation, measurement
    /// and checkpoint writes until a successful restore. Restore the matching
    /// RNG and context as well when replaying a trajectory.
    pub fn step(&mut self, rng: &mut impl Rng) -> Result<FciqmcStep, FciqmcError> {
        self.status().map_err(Clone::clone)?;
        let result = self.step_with_proposals(&mut RandomProposals(rng));
        self.failure = result.as_ref().err().cloned();
        result
    }

    fn step_with_proposals(
        &mut self,
        proposals: &mut impl Proposals,
    ) -> Result<FciqmcStep, FciqmcError> {
        let mut incoming = BTreeMap::new();
        let mut targets = Vec::new();
        let mut stats = FciqmcStep::default();
        let dt = self.options.time_step;

        for (&source, &count) in &self.walkers {
            let diagonal = column(&self.hamiltonian, source, &mut targets)?;
            let death = dt * (diagonal - self.shift);
            if !death.is_finite() {
                return Err(FciqmcError::NonFinite("diagonal propagation"));
            }
            if death > 1.0 {
                return Err(FciqmcError::UnstableTimeStep {
                    state: source,
                    probability: death,
                });
            }

            // One proposal from the old population per parent walker, even
            // when that walker dies in the same step.
            let sign = count.signum();
            let mut survivors = i128::from(count);
            for _ in 0..count.unsigned_abs() {
                if !targets.is_empty() {
                    let (target, element) = targets[proposals.target(targets.len())];
                    let amplitude = -dt * element * targets.len() as f64;
                    let magnitude = stochastic_round(amplitude.abs(), proposals)?;
                    if magnitude > 0 {
                        let spawn_sign = if amplitude < 0.0 { -sign } else { sign };
                        deposit(
                            &mut incoming,
                            target,
                            i128::from(spawn_sign) * i128::from(magnitude),
                            &mut stats,
                        )?;
                    }
                    add_count(&mut stats.spawn_attempts, 1)?;
                    add_count(&mut stats.spawned, magnitude)?;
                }
                let magnitude = stochastic_round(death.abs(), proposals)?;
                if death < 0.0 {
                    survivors += i128::from(sign) * i128::from(magnitude);
                    add_count(&mut stats.clones, magnitude)?;
                } else {
                    survivors -= i128::from(sign) * i128::from(magnitude);
                    add_count(&mut stats.deaths, magnitude)?;
                }
            }
            deposit(&mut incoming, source, survivors, &mut stats)?;
        }

        self.finish_step(incoming, dt)?;
        Ok(stats)
    }

    fn finish_step(
        &mut self,
        incoming: BTreeMap<FockState, i128>,
        dt: f64,
    ) -> Result<(), FciqmcError> {
        let mut population = 0_u64;
        let mut walkers = BTreeMap::new();
        for (state, count) in incoming {
            let count = i64::try_from(count).map_err(|_| FciqmcError::PopulationOverflow)?;
            add_count(&mut population, count.unsigned_abs())?;
            walkers.insert(state, count);
        }
        if population == 0 {
            return Err(FciqmcError::Extinction);
        }
        let shift = match self.options.shift_control {
            ShiftControl::Fixed => self.shift,
            ShiftControl::DoubleLog {
                target_walkers,
                damping,
                restoring,
            } => {
                let current = population as f64;
                self.shift
                    - (damping / dt) * (current / self.population as f64).ln()
                    - (restoring / dt) * (current / target_walkers as f64).ln()
            }
        };
        if !shift.is_finite() {
            return Err(FciqmcError::NonFinite("shift"));
        }
        let projected = project(self.reference, &self.reference_column, &walkers)?;
        self.walkers = walkers;
        self.population = population;
        self.shift = shift;
        self.projected = projected;
        Ok(())
    }
}

fn validate_options(options: FciqmcOptions) -> Result<(), FciqmcError> {
    if !options.time_step.is_finite() || options.time_step <= 0.0 {
        return Err(FciqmcError::InvalidOptions(
            "time step must be finite and positive",
        ));
    }
    if !options.initial_shift.is_finite() {
        return Err(FciqmcError::InvalidOptions("initial shift must be finite"));
    }
    if let ShiftControl::DoubleLog {
        target_walkers,
        damping,
        restoring,
    } = options.shift_control
    {
        if target_walkers == 0
            || !damping.is_finite()
            || damping <= 0.0
            || !restoring.is_finite()
            || restoring <= 0.0
            || !(damping / options.time_step).is_finite()
            || !(restoring / options.time_step).is_finite()
        {
            return Err(FciqmcError::InvalidOptions(
                "double-log coefficients and target population must be positive and finite",
            ));
        }
    }
    Ok(())
}

fn column(
    hamiltonian: &impl FockHamiltonian,
    state: FockState,
    targets: &mut Vec<(FockState, f64)>,
) -> Result<f64, FciqmcError> {
    if !hamiltonian.contains(state) {
        return Err(FciqmcError::InvalidState(state));
    }
    targets.clear();
    hamiltonian.off_diagonal(state, targets);
    // Use a canonical proposal order and reject duplicate matrix elements.
    targets.sort_unstable_by_key(|&(target, _)| target);
    let diagonal = hamiltonian.diagonal(state);
    if !diagonal.is_finite()
        || targets.iter().any(|&(target, element)| {
            target == state
                || !hamiltonian.contains(target)
                || !element.is_finite()
                || element == 0.0
        })
        || targets.windows(2).any(|pair| pair[0].0 == pair[1].0)
    {
        return Err(FciqmcError::InvalidColumn(state));
    }
    Ok(diagonal)
}

fn project(
    reference: FockState,
    reference_column: &[(FockState, f64)],
    walkers: &BTreeMap<FockState, i64>,
) -> Result<ProjectedEnergy, FciqmcError> {
    let count = |state: &FockState| walkers.get(state).copied().unwrap_or_default() as f64;
    let numerator = reference_column
        .iter()
        .map(|(state, element)| count(state) * element)
        .sum::<f64>();
    if !numerator.is_finite() {
        return Err(FciqmcError::NonFinite("projected-energy numerator"));
    }
    Ok(ProjectedEnergy {
        numerator,
        denominator: count(&reference),
    })
}

trait Proposals {
    fn target(&mut self, degree: usize) -> usize;
    fn round_draw(&mut self) -> f64;
}

struct RandomProposals<'a, R>(&'a mut R);

impl<R: Rng> Proposals for RandomProposals<'_, R> {
    fn target(&mut self, degree: usize) -> usize {
        self.0.random_range(0..degree)
    }

    fn round_draw(&mut self) -> f64 {
        self.0.random()
    }
}

fn stochastic_round(value: f64, proposals: &mut impl Proposals) -> Result<u64, FciqmcError> {
    // u64::MAX as f64 rounds to 2^64, the first out-of-range value.
    if !value.is_finite() || value >= u64::MAX as f64 {
        return Err(FciqmcError::PopulationOverflow);
    }
    let fraction = value.fract();
    Ok(value as u64 + u64::from(fraction > 0.0 && proposals.round_draw() < fraction))
}

fn add_count(count: &mut u64, increment: u64) -> Result<(), FciqmcError> {
    *count = count
        .checked_add(increment)
        .ok_or(FciqmcError::PopulationOverflow)?;
    Ok(())
}

fn deposit(
    incoming: &mut BTreeMap<FockState, i128>,
    target: FockState,
    count: i128,
    stats: &mut FciqmcStep,
) -> Result<(), FciqmcError> {
    if count == 0 {
        return Ok(());
    }
    let previous = incoming.get(&target).copied().unwrap_or_default();
    if (previous > 0 && count < 0) || (previous < 0 && count > 0) {
        let pairs = previous.unsigned_abs().min(count.unsigned_abs());
        let pairs = u64::try_from(pairs).map_err(|_| FciqmcError::PopulationOverflow)?;
        add_count(&mut stats.annihilated_pairs, pairs)?;
    }
    let net = previous + count;
    if net == 0 {
        incoming.remove(&target);
    } else {
        incoming.insert(target, net);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    const A: FockState = FockState { up: 1, down: 0 };
    const B: FockState = FockState { up: 2, down: 0 };
    const C: FockState = FockState { up: 4, down: 0 };
    const BASIS: [FockState; 3] = [A, B, C];

    struct ThreeStates([[f64; 3]; 3]);

    impl FockHamiltonian for ThreeStates {
        fn contains(&self, state: FockState) -> bool {
            BASIS.contains(&state)
        }

        fn diagonal(&self, state: FockState) -> f64 {
            let index = BASIS.iter().position(|&basis| basis == state).unwrap();
            self.0[index][index]
        }

        fn off_diagonal(&self, state: FockState, targets: &mut Vec<(FockState, f64)>) {
            let source = BASIS.iter().position(|&basis| basis == state).unwrap();
            for (target, row) in BASIS.into_iter().zip(self.0).rev() {
                if target != state && row[source] != 0.0 {
                    targets.push((target, row[source]));
                }
            }
        }
    }

    struct FixedProposals {
        indices: VecDeque<usize>,
        draws: VecDeque<f64>,
    }

    impl Proposals for FixedProposals {
        fn target(&mut self, degree: usize) -> usize {
            let index = self.indices.pop_front().unwrap();
            assert!(index < degree);
            index
        }

        fn round_draw(&mut self) -> f64 {
            self.draws.pop_front().unwrap()
        }
    }

    #[test]
    fn invalid_inputs_and_extinction_do_not_produce_samples() {
        let options = FciqmcOptions {
            time_step: 1.0,
            initial_shift: 0.0,
            shift_control: ShiftControl::Fixed,
        };
        let mut h = [[0.0; 3]; 3];
        h[0][0] = 1.0;
        let walkers = BTreeMap::from([(A, -1)]);
        let build =
            |matrix, options| FciqmcKernel::new(ThreeStates(matrix), A, options, walkers.clone());
        assert!(matches!(
            build(
                h,
                FciqmcOptions {
                    time_step: f64::NAN,
                    ..options
                }
            ),
            Err(FciqmcError::InvalidOptions(_))
        ));
        assert!(matches!(
            build(
                h,
                FciqmcOptions {
                    shift_control: ShiftControl::DoubleLog {
                        target_walkers: 0,
                        damping: 0.08,
                        restoring: 0.0016
                    },
                    ..options
                }
            ),
            Err(FciqmcError::InvalidOptions(_))
        ));
        let mut kernel = build(h, options).unwrap();
        let mut proposals = FixedProposals {
            indices: VecDeque::new(),
            draws: VecDeque::new(),
        };
        assert_eq!(
            kernel.step_with_proposals(&mut proposals),
            Err(FciqmcError::Extinction)
        );
        assert_eq!(kernel.walkers(), &walkers);
        assert_eq!(kernel.population(), 1);
        h[1][0] = f64::INFINITY;
        assert!(matches!(
            build(h, options),
            Err(FciqmcError::InvalidColumn(A))
        ));
    }

    #[test]
    fn fixed_balanced_proposals_apply_dense_euler_matrix() {
        let h = [[2.0, -1.0, 1.0], [-1.0, 0.0, 1.0], [1.0, 1.0, 0.0]];
        let counts = [2, -2, 2];
        let mut kernel = FciqmcKernel::new(
            ThreeStates(h),
            A,
            FciqmcOptions {
                time_step: 0.5,
                initial_shift: 0.0,
                shift_control: ShiftControl::Fixed,
            },
            BTreeMap::from_iter(BASIS.into_iter().zip(counts)),
        )
        .unwrap();
        let mut proposals = FixedProposals {
            indices: [0, 1, 0, 1, 0, 1].into(),
            draws: VecDeque::new(),
        };
        let stats = kernel.step_with_proposals(&mut proposals).unwrap();
        let expected = std::array::from_fn::<_, 3, _>(|row| {
            counts[row]
                - (h[row]
                    .into_iter()
                    .zip(counts)
                    .map(|(element, count)| element * count as f64)
                    .sum::<f64>()
                    / 2.0) as i64
        });
        assert_eq!(
            kernel.walkers(),
            &BTreeMap::from_iter(BASIS.into_iter().zip(expected))
        );
        assert_eq!(
            stats,
            FciqmcStep {
                spawn_attempts: 6,
                spawned: 6,
                deaths: 2,
                clones: 0,
                annihilated_pairs: 2
            }
        );
        assert_eq!(
            kernel.projected_energy(),
            ProjectedEnergy {
                numerator: 0.0,
                denominator: -2.0
            }
        );
        assert!(proposals.indices.is_empty());
    }

    #[test]
    fn fixed_draws_exercise_stochastic_rounding_and_post_annihilation_shift() {
        let h = [[2.0, -1.0, 1.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 1.0]];
        let mut kernel = FciqmcKernel::new(
            ThreeStates(h),
            A,
            FciqmcOptions {
                time_step: 0.25,
                initial_shift: 1.0,
                shift_control: ShiftControl::DoubleLog {
                    target_walkers: 2,
                    damping: 0.125,
                    restoring: 0.0625,
                },
            },
            BTreeMap::from([(A, 2), (B, -1), (C, 1)]),
        )
        .unwrap();
        let mut proposals = FixedProposals {
            indices: [0, 1, 0, 0].into(),
            draws: [0.0, 0.0, 0.25, 0.5, 0.5, 0.0, 0.0].into(),
        };
        let stats = kernel.step_with_proposals(&mut proposals).unwrap();
        assert_eq!(
            stats,
            FciqmcStep {
                spawn_attempts: 4,
                spawned: 3,
                deaths: 1,
                clones: 1,
                annihilated_pairs: 3
            }
        );
        assert_eq!(kernel.walkers(), &BTreeMap::from([(B, -1)]));
        assert_eq!(kernel.population(), 1);
        assert!((kernel.shift() - (1.0 + 1.25 * 2.0_f64.ln())).abs() < 1e-14);
        assert_eq!(
            kernel.projected_energy(),
            ProjectedEnergy {
                numerator: 1.0,
                denominator: 0.0
            }
        );
        assert!(proposals.indices.is_empty() && proposals.draws.is_empty());
    }
}
