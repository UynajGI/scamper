//! Snapshots only at Carlo sweep boundaries. Floating values use raw bits.
use super::super::{Constraint, PhaseWalker, PopulationControl, Walker, C};
use super::{AfqmcWindows, Pairing};
use nalgebra::DMatrix;

type State = (Vec<u64>, [u64; 6], Vec<Vec<u64>>, Option<[u64; 2]>);
type PhaseState = (State, Option<super::Stream>, Option<[u64; 3]>);
type GrowthState = (u64, Option<u64>);
pub(super) struct InvalidState;

impl super::Growth {
    fn validate(&self, started: bool, measured: bool) -> Result<(), InvalidState> {
        if !self.ket.is_finite()
            || (!started && self.ket != 0.)
            || self.last.is_some() != measured
            || self.last.is_some_and(|value| !value.is_finite())
        {
            return Err(InvalidState);
        }
        Ok(())
    }
}

impl AfqmcWindows {
    fn configuration(&self) -> Vec<u64> {
        let s = &self.sampler;
        let mut config = vec![
            self.depth as u64,
            self.independent as u64,
            s.model.site_count() as u64,
            s.model.beta().to_bits(),
            s.model.slices() as u64,
            s.model.interaction().to_bits(),
            s.model.hopping().to_bits(),
            s.occupied_up as u64,
            s.occupied_down as u64,
            s.population_target as u64,
            s.constraint as u64,
            s.population_control as u64,
            s.free_projection as u64,
            s.absorbing_path as u64,
            s.norm_guided as u64,
        ];
        if s.released_phase {
            config.push(1);
        }
        if let Some(fraction) = self.ket_ess_fraction {
            config.push(fraction.to_bits());
        }
        if let Some(guide) = &self.guide {
            config.extend([u64::MAX, guide.time.to_bits()]);
        }
        if self.growth.is_some() {
            config.push(u64::from_le_bytes(*b"growth01"));
        }
        if self.spin_force_bias {
            config.push(u64::from_le_bytes(*b"spforce1"));
        }
        match self.pairing {
            Pairing::Square => config.push(u64::from_le_bytes(*b"square01")),
            Pairing::Cyclic(n) if n > 1 => {
                config.extend([u64::from_le_bytes(*b"pairrot1"), n as u64])
            }
            Pairing::Cyclic(_) => {}
        }
        if let (Constraint::Phase, Some(field)) = (s.constraint, s.staggered_field) {
            config.extend([u64::from_le_bytes(*b"stagger1"), field.to_bits()]);
        }
        config.extend(
            s.kinetic
                .iter()
                .chain(&s.trial_up)
                .chain(&s.trial_down)
                .map(|x| x.to_bits()),
        );
        config
    }

    pub(super) fn snapshot(&self) -> Result<Vec<u8>, InvalidState> {
        let s = &self.sampler;
        if self.error.is_some() || s.population() == 0 {
            return Err(InvalidState);
        }
        let counters = [
            s.cos_phase_sum.to_bits(),
            s.cos_phase_steps,
            s.effective_sum.to_bits(),
            s.effective_count,
            s.path_attempts,
            s.path_rejections,
        ];
        let mut rows = Vec::with_capacity(s.population());
        for w in &s.walkers {
            let mut row = vec![w.weight.to_bits()];
            row.extend(w.up.iter().chain(&w.down).map(|x| x.to_bits()));
            rows.push(row);
        }
        for w in &s.phase_walkers {
            let mut row = vec![w.weight.to_bits()];
            if s.released_phase {
                row.extend([w.phase.re.to_bits(), w.phase.im.to_bits()]);
            }
            row.extend(
                w.up.iter()
                    .chain(&w.down)
                    .flat_map(|x| [x.re.to_bits(), x.im.to_bits()]),
            );
            rows.push(row);
        }
        let last = self.last.map(|(e, d)| [e.to_bits(), d.to_bits()]);
        let state = (self.configuration(), counters, rows, last);
        if self.is_independent_phase() || self.growth.is_some() {
            let diagnostics = self.phase_diagnostics.map(|row| row.map(f64::to_bits));
            if let Some(growth) = &self.growth {
                let started = if self.is_independent_phase() {
                    self.bra_rng.is_some()
                } else {
                    s.effective_count != 0
                };
                growth.validate(started, last.is_some())?;
                let bits = (growth.ket.to_bits(), growth.last.map(f64::to_bits));
                return serde_json::to_vec(&(state, &self.bra_rng, diagnostics, bits))
                    .map_err(|_| InvalidState);
            }
            return serde_json::to_vec(&(state, &self.bra_rng, diagnostics))
                .map_err(|_| InvalidState);
        }
        serde_json::to_vec(&state).map_err(|_| InvalidState)
    }

    pub(super) fn restore(&mut self, bytes: &[u8]) -> Result<(), InvalidState> {
        let ((state, bra_rng, diagnostics), growth) = self.decode_snapshot(bytes)?;
        let (config, c, rows, last) = state;
        if let Some(g) = &growth {
            let started = if self.is_independent_phase() {
                bra_rng.is_some()
            } else {
                c[3] != 0
            };
            g.validate(started, last.is_some())?;
        }
        let diagnostics = diagnostics.map(|row| row.map(f64::from_bits));
        self.validate_diagnostics(
            growth.is_some(),
            bra_rng.is_some(),
            last.is_some(),
            c[3],
            diagnostics,
        )?;
        let s = &self.sampler;
        let n = s.model.site_count();
        let phase = s.constraint == Constraint::Phase;
        let width = 1
            + 2 * usize::from(s.released_phase)
            + n * (s.occupied_up + s.occupied_down) * if phase { 2 } else { 1 };
        let mid_period = self.validate_population(&config, rows.len(), &c, last.as_ref())?;
        let (real, complex) = self.decode_walkers(rows, n, width, phase, mid_period)?;
        let s = &mut self.sampler;
        s.walkers = real;
        s.phase_walkers = complex;
        s.cos_phase_sum = f64::from_bits(c[0]);
        s.cos_phase_steps = c[1];
        s.effective_sum = f64::from_bits(c[2]);
        s.effective_count = c[3];
        s.path_attempts = c[4];
        s.path_rejections = c[5];
        self.growth = growth;
        self.bra_rng = bra_rng;
        self.phase_diagnostics = diagnostics;
        self.last = last.map(|[e, d]| (f64::from_bits(e), f64::from_bits(d)));
        self.error = None;
        Ok(())
    }

    fn decode_snapshot(
        &self,
        bytes: &[u8],
    ) -> Result<(PhaseState, Option<super::Growth>), InvalidState> {
        let mut growth = None;
        let (state, bra_rng, diagnostics): PhaseState = if self.growth.is_some() {
            // The configuration comparison below distinguishes kinetic selection and tracking.
            if !self.independent {
                return Err(InvalidState);
            }
            let (state, rng, diagnostics, (ket, last)): (_, _, _, GrowthState) =
                serde_json::from_slice(bytes).map_err(|_| InvalidState)?;
            growth = Some(super::Growth {
                ket: f64::from_bits(ket),
                last: last.map(f64::from_bits),
            });
            (state, rng, diagnostics)
        } else if self.is_independent_phase() {
            serde_json::from_slice(bytes).map_err(|_| InvalidState)?
        } else {
            (
                serde_json::from_slice(bytes).map_err(|_| InvalidState)?,
                None,
                None,
            )
        };
        Ok(((state, bra_rng, diagnostics), growth))
    }

    fn validate_diagnostics(
        &self,
        tracking: bool,
        has_rng: bool,
        measured: bool,
        steps: u64,
        diagnostics: Option<[f64; 3]>,
    ) -> Result<(), InvalidState> {
        if !self.is_independent_phase()
            && tracking
            && (has_rng
                || measured != diagnostics.is_some()
                || (measured && steps == 0)
                || diagnostics.is_some_and(|[density, signal, overlap]| {
                    density != 1. || signal != 1. || !overlap.is_finite() || overlap <= 0.
                }))
        {
            return Err(InvalidState);
        }
        self.validate_phase_diagnostics(has_rng, measured, steps, diagnostics)
    }

    fn validate_phase_diagnostics(
        &self,
        has_rng: bool,
        measured: bool,
        steps: u64,
        diagnostics: Option<[f64; 3]>,
    ) -> Result<(), InvalidState> {
        if self.is_independent_phase()
            && (measured != diagnostics.is_some()
                || (!has_rng && (steps != 0 || measured))
                || diagnostics.is_some_and(|row| {
                    !row.iter().all(|x| x.is_finite()) || row[1].abs() > 1. + 1e-12 || row[2] == 0.
                }))
        {
            return Err(InvalidState);
        }
        Ok(())
    }

    fn validate_population(
        &self,
        config: &[u64],
        count: usize,
        c: &[u64; 6],
        last: Option<&[u64; 2]>,
    ) -> Result<bool, InvalidState> {
        let s = &self.sampler;
        let finite = |v: &u64| f64::from_bits(*v).is_finite();
        if config != self.configuration()
            || count == 0
            || (s.population_control == PopulationControl::Resample && count != s.population_target)
            || !finite(&c[0])
            || !finite(&c[2])
            || c[5] > c[4]
            || last.into_iter().flatten().any(|x| !finite(x))
        {
            return Err(InvalidState);
        }
        let square = matches!(self.pairing, Pairing::Square);
        let mid_period = square && !c[3].is_multiple_of(s.model.slices() as u64);
        if square
            && (c[3].checked_mul(s.population_target as u64) != Some(c[4])
                || c[5] != 0
                || (mid_period && last.is_some()))
        {
            return Err(InvalidState);
        }
        Ok(mid_period)
    }

    fn decode_walkers(
        &self,
        rows: Vec<Vec<u64>>,
        n: usize,
        width: usize,
        phase: bool,
        mid_period: bool,
    ) -> Result<(Vec<Walker>, Vec<PhaseWalker>), InvalidState> {
        let s = &self.sampler;
        let finite = |v: &u64| f64::from_bits(*v).is_finite();
        let mut real = Vec::new();
        let mut complex = Vec::new();
        for row in rows {
            if row.len() != width || !row.iter().all(finite) {
                return Err(InvalidState);
            }
            let weight = f64::from_bits(row[0]);
            self.validate_weight(weight, mid_period)?;
            let mut values = row[1..].iter().map(|x| f64::from_bits(*x));
            if phase {
                let mut z = std::iter::from_fn(|| Some(C::new(values.next()?, values.next()?)));
                let phase = if s.released_phase {
                    z.next().ok_or(InvalidState)?
                } else {
                    C::new(1.0, 0.0)
                };
                if (phase.norm() - 1.0).abs() > 1e-8 {
                    return Err(InvalidState);
                }
                complex.push(PhaseWalker {
                    phase,
                    up: DMatrix::from_iterator(
                        n,
                        s.occupied_up,
                        z.by_ref().take(n * s.occupied_up),
                    ),
                    down: DMatrix::from_iterator(n, s.occupied_down, z),
                    weight,
                    back_path: None,
                });
            } else {
                real.push(Walker {
                    up: DMatrix::from_iterator(
                        n,
                        s.occupied_up,
                        values.by_ref().take(n * s.occupied_up),
                    ),
                    down: DMatrix::from_iterator(n, s.occupied_down, values),
                    weight,
                    back_path: None,
                });
            }
        }
        if self.ket_ess_fraction.is_some() || self.guide.is_some() {
            let n = complex.len() as f64;
            let total: f64 = complex.iter().map(|w| w.weight).sum();
            if (total - n).abs() > 1e-10 * n {
                return Err(InvalidState);
            }
        }
        Ok((real, complex))
    }

    fn validate_weight(&self, weight: f64, mid_period: bool) -> Result<(), InvalidState> {
        if mid_period {
            if weight <= 0.0 {
                return Err(InvalidState);
            }
        } else if self.ket_ess_fraction.is_some() || self.guide.is_some() {
            if weight < 0. || !weight.is_finite() {
                return Err(InvalidState);
            }
        } else if weight != 1.0 && !(self.sampler.free_projection && weight == -1.0) {
            return Err(InvalidState);
        }
        Ok(())
    }
}
