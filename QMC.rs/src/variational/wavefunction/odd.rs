//! Odd-parity one-body trial state for the harmonic trap.
//!
//! `psi_T = (x - x0) exp(-alpha |r - r0|^2)` is the exact first excited
//! state along `x` of the 3D trap at `alpha = omega/2` (the `y` and `z`
//! factors stay in their ground states), with energy `5 omega / 2`. The node
//! at `x = x0` makes it a zero-variance fixed-node reference: a fixed-node
//! DMC started in this nodal pocket projects onto the lowest odd state and
//! must reproduce `5 omega / 2`.

use super::super::error::VariationalError;
use super::{
    read_particle, write_particle, DeltaLog, GradBuffer, ParamGradBuffer, Point, Positions,
    WaveFunction, WaveFunctionParams, DIM,
};

/// Odd-parity harmonic-trap ansatz.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OddHarmonicTrap {
    alpha: f64,
    center: Point,
}

impl OddHarmonicTrap {
    /// Construct with variational width `alpha` (finite, > 0) and center.
    pub fn new(alpha: f64, center: Point) -> Result<Self, VariationalError> {
        VariationalError::require_positive("alpha", alpha)?;
        if !center.iter().all(|value| value.is_finite()) {
            return Err(VariationalError::invalid(
                "center",
                "trap center must be finite in every coordinate",
            ));
        }
        Ok(Self { alpha, center })
    }

    /// Variational width.
    #[inline]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Trap center.
    #[inline]
    pub const fn center(&self) -> Point {
        self.center
    }

    #[inline]
    fn node_distance(&self, cfg: &Positions) -> f64 {
        read_particle(cfg, 0)[0] - self.center[0]
    }
}

impl WaveFunction for OddHarmonicTrap {
    type Config = Positions;

    fn log_psi(&self, cfg: &Self::Config) -> f64 {
        let node = self.node_distance(cfg);
        if node == 0.0 {
            return f64::NEG_INFINITY;
        }
        let position = read_particle(cfg, 0);
        let mut radius = 0.0;
        for (axis, &value) in position.iter().enumerate().take(DIM) {
            let delta = value - self.center[axis];
            radius += delta * delta;
        }
        node.abs().ln() - self.alpha * radius
    }

    fn sign(&self, cfg: &Self::Config) -> f64 {
        let node = self.node_distance(cfg);
        if node > 0.0 {
            1.0
        } else if node < 0.0 {
            -1.0
        } else {
            0.0
        }
    }

    fn log_grad(&self, cfg: &Self::Config, out: &mut GradBuffer) {
        let position = read_particle(cfg, 0);
        let node = position[0] - self.center[0];
        out.as_mut_slice()[0] += 1.0 / node - 2.0 * self.alpha * node;
        for (axis, &value) in position.iter().enumerate().skip(1) {
            let delta = value - self.center[axis];
            out.as_mut_slice()[axis] += -2.0 * self.alpha * delta;
        }
    }

    fn log_laplacian(&self, cfg: &Self::Config) -> f64 {
        let node = self.node_distance(cfg);
        -6.0 * self.alpha - 1.0 / (node * node)
    }

    fn n_params(&self) -> usize {
        1
    }

    fn log_grad_params(&self, cfg: &Self::Config, out: &mut ParamGradBuffer) {
        let position = read_particle(cfg, 0);
        let mut radius = 0.0;
        for (axis, &value) in position.iter().enumerate().take(DIM) {
            let delta = value - self.center[axis];
            radius += delta * delta;
        }
        out.as_mut_slice()[0] += -radius;
    }

    fn update_params(&mut self, delta: &[f64]) {
        self.alpha += delta[0];
    }

    fn delta_log(&self, cfg: &Self::Config, particle: usize, new_pos: &Point) -> DeltaLog {
        debug_assert_eq!(particle, 0);
        let old = read_particle(cfg, particle);
        let old_node = old[0] - self.center[0];
        let new_node = new_pos[0] - self.center[0];
        if old_node == 0.0 || new_node == 0.0 {
            return DeltaLog {
                log_ratio: f64::NEG_INFINITY,
            };
        }
        let mut old_radius = 0.0;
        let mut new_radius = 0.0;
        for axis in 0..DIM {
            let old_delta = old[axis] - self.center[axis];
            let new_delta = new_pos[axis] - self.center[axis];
            old_radius += old_delta * old_delta;
            new_radius += new_delta * new_delta;
        }
        DeltaLog {
            log_ratio: (new_node.abs().ln() - old_node.abs().ln())
                - self.alpha * (new_radius - old_radius),
        }
    }

    fn commit_move(&mut self, cfg: &mut Self::Config, particle: usize, new_pos: &Point) {
        write_particle(cfg, particle, *new_pos);
    }

    fn rebuild(&mut self, _cfg: &Self::Config) {}
}

impl WaveFunctionParams for OddHarmonicTrap {
    fn param_values(&self) -> Vec<f64> {
        vec![self.alpha]
    }

    fn try_set_params(&mut self, values: &[f64]) -> Result<(), VariationalError> {
        if values.len() != self.n_params() {
            return Err(VariationalError::invalid(
                "params",
                format!("expected {} values, got {}", self.n_params(), values.len()),
            ));
        }
        VariationalError::require_positive("alpha", values[0])?;
        self.alpha = values[0];
        Ok(())
    }
}
