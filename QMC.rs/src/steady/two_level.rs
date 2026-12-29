//! Driven, damped two-level system evolved by quantum-jump Monte Carlo.
//!
//! Conventions: `sigma_z = diag(1, -1)`, so the first basis state is the
//! ground state (`sigma_z = +1`). The Hamiltonian is
//!
//! `H = (Omega/2) sigma_x + (Delta/2) sigma_z`
//!
//! and the Lindblad channels are `sqrt(gamma) sigma_-` (decay) and
//! `sqrt(gamma_phi) sigma_z` (pure dephasing). One step applies the exact
//! no-jump evolution `exp(-i H_eff dt)` with
//! `H_eff = H - i/2 (gamma sigma_+ sigma_- + gamma_phi I)`, then either
//! renormalizes or applies a jump according to the norm-loss survival test.

use nalgebra::Complex;
use rand::{Rng, RngExt};

use super::SteadyError;

type C = Complex<f64>;

/// Validated two-level model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoLevelModel {
    drive: f64,
    detuning: f64,
    decay: f64,
    dephasing: f64,
    time_step: f64,
}

impl TwoLevelModel {
    /// Validate a model. At least one dissipative rate must be positive so
    /// that a unique steady state exists, and `(decay + dephasing) dt <= 0.2`
    /// keeps the one-jump-per-step approximation controlled.
    pub fn new(
        drive: f64,
        detuning: f64,
        decay: f64,
        dephasing: f64,
        time_step: f64,
    ) -> Result<Self, SteadyError> {
        if !drive.is_finite() {
            return Err(SteadyError::parameter("drive", "must be finite"));
        }
        if !detuning.is_finite() {
            return Err(SteadyError::parameter("detuning", "must be finite"));
        }
        if !decay.is_finite() || decay < 0.0 {
            return Err(SteadyError::parameter(
                "decay",
                "must be finite and non-negative",
            ));
        }
        if !dephasing.is_finite() || dephasing < 0.0 {
            return Err(SteadyError::parameter(
                "dephasing",
                "must be finite and non-negative",
            ));
        }
        if decay == 0.0 && dephasing == 0.0 {
            return Err(SteadyError::parameter(
                "dissipation",
                "at least one of decay and dephasing must be positive",
            ));
        }
        if !time_step.is_finite() || time_step <= 0.0 {
            return Err(SteadyError::parameter(
                "time_step",
                "must be finite and positive",
            ));
        }
        if (decay + dephasing) * time_step > 0.2 {
            return Err(SteadyError::parameter(
                "time_step",
                format!(
                    "(decay + dephasing) * time_step = {} exceeds 0.2",
                    (decay + dephasing) * time_step
                ),
            ));
        }
        Ok(Self {
            drive,
            detuning,
            decay,
            dephasing,
            time_step,
        })
    }

    /// Rabi drive `Omega`.
    pub const fn drive(&self) -> f64 {
        self.drive
    }

    /// Detuning `Delta`.
    pub const fn detuning(&self) -> f64 {
        self.detuning
    }

    /// Spontaneous-decay rate `gamma`.
    pub const fn decay(&self) -> f64 {
        self.decay
    }

    /// Pure-dephasing rate `gamma_phi`.
    pub const fn dephasing(&self) -> f64 {
        self.dephasing
    }

    /// Integration step `dt`.
    pub const fn time_step(&self) -> f64 {
        self.time_step
    }

    /// Effective non-Hermitian generator `-i H_eff`.
    fn generator(&self) -> [[C; 2]; 2] {
        let dt = self.time_step;
        let decay_total = self.decay + self.dephasing;
        [
            [
                C::new(-0.5 * self.dephasing * dt, -0.5 * self.detuning * dt),
                C::new(0.0, -0.5 * self.drive * dt),
            ],
            [
                C::new(0.0, -0.5 * self.drive * dt),
                C::new(-0.5 * decay_total * dt, 0.5 * self.detuning * dt),
            ],
        ]
    }

    /// Bloch-equation steady state `(sigma_x, sigma_z)`; the test
    /// reference, not used by the sampler.
    pub fn lindblad_steady_state(&self) -> (f64, f64) {
        // dx = -Delta y - (gamma/2 + 2 gamma_phi) x
        // dy =  Delta x - Omega z - (gamma/2 + 2 gamma_phi) y
        // dz =  Omega y + gamma (1 - z)
        let damping = 0.5 * self.decay + 2.0 * self.dephasing;
        let a = nalgebra::Matrix3::from_row_slice(&[
            -damping,
            -self.detuning,
            0.0,
            self.detuning,
            -damping,
            -self.drive,
            0.0,
            self.drive,
            -self.decay,
        ]);
        let rhs = nalgebra::Vector3::new(0.0, 0.0, -self.decay);
        let solution = a
            .lu()
            .solve(&rhs)
            .expect("dissipation makes the Bloch system nonsingular");
        (solution[0], solution[2])
    }
}

/// Quantum-jump trajectory sampler.
#[derive(Debug, Clone)]
pub struct QuantumJumpSampler {
    model: TwoLevelModel,
    state: [C; 2],
    steps: u64,
    jumps: u64,
}

#[cfg(feature = "hdf5")]
mod checkpoint {
    use super::*;
    use crate::capabilities::snapshot::State;
    impl State for QuantumJumpSampler {
        fn put(&self, out: &mut Vec<u8>) {
            for z in self.state {
                z.re.put(out);
                z.im.put(out);
            }
            self.steps.put(out);
            self.jumps.put(out);
        }
        fn read_state(&mut self, input: &mut &[u8]) -> Option<()> {
            for z in &mut self.state {
                z.re.read_state(input)?;
                z.im.read_state(input)?;
            }
            self.steps.read_state(input)?;
            self.jumps.read_state(input)?;
            // Validate normalization without renormalizing either amplitude.
            (self.jumps <= self.steps && (self.norm() - 1.0).abs() <= 8.0 * f64::EPSILON)
                .then_some(())
        }
    }
    impl QuantumJumpSampler {
        pub(in crate::steady) fn valid_clock(&self, steps: u64) -> bool {
            self.steps == steps
        }
    }
}

impl QuantumJumpSampler {
    /// Start from the ground state.
    pub fn new(model: TwoLevelModel) -> Result<Self, SteadyError> {
        Ok(Self {
            model,
            state: [C::new(1.0, 0.0), C::new(0.0, 0.0)],
            steps: 0,
            jumps: 0,
        })
    }

    /// Model parameters.
    pub const fn model(&self) -> &TwoLevelModel {
        &self.model
    }

    /// Current state norm (1 up to roundoff after renormalization).
    pub fn norm(&self) -> f64 {
        (self.state[0].norm_sqr() + self.state[1].norm_sqr()).sqrt()
    }

    /// `<sigma_z> = |a|^2 - |b|^2`.
    pub fn sigma_z(&self) -> f64 {
        self.state[0].norm_sqr() - self.state[1].norm_sqr()
    }

    /// `<sigma_x> = 2 Re(a^* b)`.
    pub fn sigma_x(&self) -> f64 {
        2.0 * (self.state[0].conj() * self.state[1]).re
    }

    /// `<sigma_y> = 2 Im(a^* b)`.
    pub fn sigma_y(&self) -> f64 {
        2.0 * (self.state[0].conj() * self.state[1]).im
    }

    /// Total steps taken.
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// Jumps applied so far.
    pub const fn jumps(&self) -> u64 {
        self.jumps
    }

    /// Empirical jump rate `jumps / steps`.
    pub fn jump_rate(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.jumps as f64 / self.steps as f64
        }
    }

    /// Advance one time step.
    pub fn step(&mut self, rng: &mut impl Rng) {
        let generator = self.model.generator();
        let evolved = exponential_apply(&generator, &self.state);
        let norm_squared = evolved[0].norm_sqr() + evolved[1].norm_sqr();
        let survival: f64 = rng.random();
        if norm_squared > survival && norm_squared > 0.0 {
            let inverse = 1.0 / norm_squared.sqrt();
            self.state = [evolved[0] * inverse, evolved[1] * inverse];
        } else {
            self.apply_jump(&evolved, rng);
            self.jumps += 1;
        }
        self.steps += 1;
    }

    fn apply_jump(&mut self, evolved: &[C; 2], rng: &mut impl Rng) {
        let decay_weight = self.model.decay * evolved[1].norm_sqr();
        let dephasing_weight =
            self.model.dephasing * (evolved[0].norm_sqr() + evolved[1].norm_sqr());
        let total = decay_weight + dephasing_weight;
        let state = if total > 0.0 && rng.random::<f64>() * total < decay_weight {
            // sigma_- |psi> = (b, 0)
            [evolved[1], C::new(0.0, 0.0)]
        } else {
            // sigma_z |psi> = (a, -b)
            [evolved[0], -evolved[1]]
        };
        let norm_squared = state[0].norm_sqr() + state[1].norm_sqr();
        if norm_squared > 1e-300 {
            let inverse = 1.0 / norm_squared.sqrt();
            self.state = [state[0] * inverse, state[1] * inverse];
        } else {
            self.state = [C::new(1.0, 0.0), C::new(0.0, 0.0)];
        }
    }
}

/// `exp(M) psi` by a Taylor series; `||M|| << 1` for the validated `dt`.
fn exponential_apply(matrix: &[[C; 2]; 2], psi: &[C; 2]) -> [C; 2] {
    let mut result = *psi;
    let mut term = *psi;
    for order in 1..=12 {
        let next = [
            matrix[0][0] * term[0] + matrix[0][1] * term[1],
            matrix[1][0] * term[0] + matrix[1][1] * term[1],
        ];
        let inverse = 1.0 / order as f64;
        term = [next[0] * inverse, next[1] * inverse];
        result[0] += term[0];
        result[1] += term[1];
    }
    result
}
