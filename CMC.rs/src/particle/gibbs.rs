//! Single-component Gibbs ensemble at fixed total particle number and volume.
//! Both boxes use the same potential (including its cutoff convention), without
//! any additional tail correction. Minimum-image limits restrict both volumes.
//!
//! Equilibrium checks cover a 1D ideal gas and a two-particle square barrier
//! (total length 8, cutoff 1), including independent rejection sampling at
//! beta=1. The 3D Lennard-Jones checks cover cache integrity and replay only.
//! These tests do not establish phase coexistence or mixing in dense fluids.
//! Use finite, representable box and local energies, and proposal widths that
//! resolve the cell scale. Invalid volume patches (including non-finite
//! single-box energy changes) are rejected. Monitor both physical labels and
//! replica round trips before interpreting averages.

use super::{
    GrandCanonicalMove, GrandCanonicalPatch, IsotropicVolumeChange, PairPotential,
    ParticleConfiguration, ParticleDeletion, ParticleEnergyPatch, ParticleError, ParticleInsertion,
    ParticleSystem, SimulationCell, TranslateParticle, VolumeChangePatch,
};
use carlo_rs::{accept_log_probability, ComputeContext, ComputeError};
use rand::{Rng, RngExt};

// Keep the ordinary subtraction first for cancellation and replay. If it
// overflows, the finite operands have opposite signs, so scaling first is safe.
fn weighted_gap(beta: f64, a: f64, b: f64) -> f64 {
    let gap = a - b;
    if gap.is_finite() {
        beta * gap
    } else {
        beta * a - beta * b
    }
}

// Match the cache error budget in ParticleSystem::validate. Near cancellation
// the rounding error of the original energy can dwarf the remaining energy.
fn risks_cancellation(energy: f64, delta: f64) -> bool {
    energy.abs() * f64::EPSILON > 1e-10 * (1. + (energy + delta).abs())
}

// Half the spacing between the two largest finite doubles (rounded down).
const OVERFLOW_MARGIN: f64 = f64::MAX * f64::EPSILON / 4.;

struct RosenbluthSum {
    minimum: f64,
    scaled: f64,
}

impl RosenbluthSum {
    fn new(delta: f64) -> Self {
        Self {
            minimum: delta,
            scaled: 1.,
        }
    }

    // Factoring out the lowest energy keeps the scaled sum in [1, trials]
    // even if the absolute log weight would overflow.
    fn include(&mut self, delta: f64, beta: f64) -> f64 {
        let factor = if beta == 0. {
            1.
        } else {
            (-weighted_gap(beta, delta, self.minimum).abs()).exp()
        };
        let weight = if delta < self.minimum {
            self.scaled *= factor;
            self.minimum = delta;
            1.
        } else {
            factor
        };
        self.scaled += weight;
        weight / self.scaled
    }

    fn log_ratio(&self, reverse: &Self, beta: f64) -> f64 {
        let correction = (self.scaled / reverse.scaled).ln();
        if beta == 0. {
            return correction;
        }
        correction - weighted_gap(beta, self.minimum, reverse.minimum)
    }
}

/// Results of one fixed-order sweep. Empty donor attempts count as rejections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GibbsSweep {
    pub translations_accepted: usize,
    pub transfer_accepted: bool,
    pub volume_accepted: bool,
}

/// Two labelled periodic boxes sharing a bath. The potential and accepted
/// systems are read-only to callers so their caches cannot get out of sync.
#[derive(Debug, Clone)]
pub struct GibbsEnsemble<const D: usize, P> {
    boxes: [ParticleSystem<D>; 2],
    potential: P,
    total_volume: f64,
    translation: TranslateParticle<D>,
    max_log_ratio_step: f64,
    translation_patch: ParticleEnergyPatch,
    transfer_patches: [GrandCanonicalPatch; 2],
    volume_patches: [VolumeChangePatch<D>; 2],
}

impl<const D: usize, P: PairPotential> GibbsEnsemble<D, P> {
    /// Use the initial totals as constraints. Each translation component and
    /// the increment in ln(V1/V2) are uniform about zero with the specified
    /// positive half-widths. Either box may be empty.
    pub fn new(
        configurations: [ParticleConfiguration<D>; 2],
        potential: P,
        beta: f64,
        max_displacement: f64,
        max_log_ratio_step: f64,
    ) -> Result<Self, ParticleError> {
        for (name, width) in [
            ("max_displacement", max_displacement),
            ("max_log_ratio_step", max_log_ratio_step),
        ] {
            if width <= 0. || !(2. * width).is_finite() {
                return Err(ParticleError::InvalidMove(format!(
                    "{name} must be positive with finite full width"
                )));
            }
        }
        let mut labels = configurations.iter().flat_map(|c| c.species());
        if let Some(first) = labels.next() {
            if labels.any(|label| label != first) {
                return Err(ParticleError::InvalidMove(
                    "Gibbs boxes must share a single species".into(),
                ));
            }
        }
        let volumes = configurations.each_ref().map(|c| c.cell().volume());
        let total_volume = volumes[0] + volumes[1];
        if volumes.contains(&0.) || !total_volume.is_finite() {
            return Err(ParticleError::NonFiniteCellVolume);
        }
        let [a, b] = configurations;
        Ok(Self {
            boxes: [
                ParticleSystem::new(a, &potential, beta)?,
                ParticleSystem::new(b, &potential, beta)?,
            ],
            potential,
            total_volume,
            translation: TranslateParticle::new(max_displacement),
            max_log_ratio_step,
            translation_patch: Default::default(),
            transfer_patches: Default::default(),
            volume_patches: Default::default(),
        })
    }

    /// Accepted states in their original label order, independent of density.
    pub fn boxes(&self) -> &[ParticleSystem<D>; 2] {
        &self.boxes
    }

    /// Sample the two equally weighted labelings at measurement time. Use a
    /// separate RNG to preserve the trajectory. Track physical flips via `boxes`.
    pub fn randomized_boxes(&self, rng: &mut impl Rng) -> [&ParticleSystem<D>; 2] {
        let [a, b] = &self.boxes;
        if rng.random::<bool>() {
            [b, a]
        } else {
            [a, b]
        }
    }

    /// Shared pair model for cache checks and measurements.
    pub fn potential(&self) -> &P {
        &self.potential
    }

    /// Translate each particle once, then try one transfer and one volume exchange.
    pub fn sweep(&mut self, rng: &mut impl Rng) -> GibbsSweep {
        GibbsSweep {
            translations_accepted: self.translate(rng),
            transfer_accepted: self.attempt_transfer(rng),
            volume_accepted: self.attempt_volume_exchange(rng),
        }
    }

    fn local_step(&mut self, transfers: usize, trials: std::num::NonZeroUsize, rng: &mut impl Rng) {
        self.translate(rng);
        for _ in 0..transfers {
            self.attempt_biased_transfer(trials, rng);
        }
        self.attempt_volume_exchange(rng);
    }

    /// Visit both boxes in index order with symmetric proposals at fixed scale.
    pub fn translate(&mut self, rng: &mut impl Rng) -> usize {
        let mut accepted = 0;
        for system in &mut self.boxes {
            for particle in 0..system.len() {
                let movement = self
                    .translation
                    .propose(system.configuration(), particle, rng)
                    .movement;
                system.evaluate_translation(
                    &self.potential,
                    &movement,
                    &mut self.translation_patch,
                );
                let delta = self.translation_patch.delta_energy;
                // A large local drop can erase the entire residual in E + dE.
                // Rebuild off-state only when roundoff can exceed the cache
                // tolerance, or a finite pair of energies can overflow dE.
                let residual = system.energy + delta;
                if risks_cancellation(system.energy, delta)
                    || (!delta.is_finite() && system.energy.abs() >= OVERFLOW_MARGIN)
                {
                    let mut configuration = system.configuration().clone();
                    configuration.set_position(particle, movement.position);
                    if let Ok(trial) =
                        ParticleSystem::new(configuration, &self.potential, system.beta)
                    {
                        if accept_log_probability(
                            weighted_gap(system.beta, system.energy, trial.energy),
                            rng,
                        ) {
                            *system = trial;
                            accepted += 1;
                        }
                    }
                    continue;
                }
                if residual.is_finite() && accept_log_probability(-system.beta * delta, rng) {
                    system.commit_translation(&movement, &self.translation_patch);
                    accepted += 1;
                }
            }
        }
        accepted
    }

    /// Choose a direction with probability 1/2 even at an empty boundary.
    /// For indistinguishable particles q_forward = 1/(2 N_d V_r) and
    /// q_reverse = 1/(2 (N_r+1) V_d). Particle storage order is immaterial.
    pub fn attempt_transfer(&mut self, rng: &mut impl Rng) -> bool {
        self.attempt_biased_transfer(std::num::NonZeroUsize::MIN, rng)
    }

    /// Configurational-bias transfer with the old position in the reverse set.
    /// One trial reproduces uniform insertion including its RNG stream.
    pub fn attempt_biased_transfer(
        &mut self,
        trials: std::num::NonZeroUsize,
        rng: &mut impl Rng,
    ) -> bool {
        let [a, b] = &mut self.boxes;
        let (donor, receiver) = if rng.random::<bool>() { (a, b) } else { (b, a) };
        if donor.is_empty() {
            return false;
        }
        let particle = rng.random_range(0..donor.len());
        let cell = receiver.configuration().cell();
        let remove = GrandCanonicalMove::Delete(ParticleDeletion { particle });
        let [outgoing, incoming] = &mut self.transfer_patches;
        donor.evaluate_grand_canonical(&self.potential, &remove, outgoing);
        if !(donor.energy + outgoing.delta_energy).is_finite() {
            return false;
        }
        // Normally both sums use the original donor as reference. If the
        // deletion can move a finite insertion past MAX (half an ulp at MAX),
        // use the depleted donor as the common reference instead. The shift
        // cancels in W_forward/W_reverse, including the old-position trial.
        let depleted = if outgoing.delta_energy.abs() >= OVERFLOW_MARGIN
            || risks_cancellation(donor.energy, outgoing.delta_energy)
        {
            let mut configuration = donor.configuration().clone();
            configuration.swap_remove_particle(particle);
            let Ok(copy) = ParticleSystem::new(configuration, &self.potential, donor.beta) else {
                return false;
            };
            Some(copy)
        } else {
            None
        };
        let offset = if depleted.is_some() {
            0.
        } else {
            outgoing.delta_energy
        };
        let Some((forward, insert)) = Self::select_insertion(
            &self.potential,
            (donor, particle),
            receiver,
            offset,
            incoming,
            trials,
            rng,
        ) else {
            return false;
        };
        let mut reverse = RosenbluthSum::new(offset - outgoing.delta_energy);
        let lengths = donor.configuration().cell().lengths();
        for _ in 1..trials.get() {
            let position = lengths.map(|length| rng.random_range(0.0..length));
            let (delta, base) = if let Some(copy) = &depleted {
                let trial = GrandCanonicalMove::Insert(ParticleInsertion {
                    species: donor.configuration().species_of(particle),
                    position,
                });
                copy.evaluate_grand_canonical(&self.potential, &trial, incoming);
                (incoming.delta_energy, copy.energy)
            } else {
                let trial = super::ParticleTranslation { particle, position };
                donor.evaluate_translation(&self.potential, &trial, &mut self.translation_patch);
                (self.translation_patch.delta_energy, donor.energy)
            };
            // Reverse candidates must pass the same finite-cache check as forward ones.
            if (base + delta).is_finite() {
                reverse.include(delta, donor.beta);
            }
        }
        let log_ratio = (donor.len() as f64).ln() + cell.volume().ln()
            - ((receiver.len() + 1) as f64).ln()
            - donor.configuration().cell().volume().ln();
        if !accept_log_probability(log_ratio + forward.log_ratio(&reverse, donor.beta), rng) {
            return false;
        }
        if trials.get() > 1 {
            receiver.evaluate_grand_canonical(&self.potential, &insert, incoming);
        }
        // Finish any cancellation-sensitive rebuild before committing either box.
        let rebuilt = if risks_cancellation(receiver.energy, incoming.delta_energy) {
            let mut copy = receiver.clone();
            copy.commit_grand_canonical(&insert, incoming);
            copy.energy = super::compute_total_energy(copy.configuration(), &self.potential);
            if !copy.energy.is_finite() {
                return false;
            }
            Some(copy)
        } else {
            None
        };
        if let Some(copy) = depleted {
            *donor = copy;
        } else {
            donor.commit_grand_canonical(&remove, outgoing);
        }
        if let Some(copy) = rebuilt {
            *receiver = copy;
        } else {
            receiver.commit_grand_canonical(&insert, incoming);
        }
        true
    }

    fn select_insertion(
        potential: &P,
        (donor, particle): (&ParticleSystem<D>, usize),
        receiver: &ParticleSystem<D>,
        offset: f64,
        incoming: &mut GrandCanonicalPatch,
        trials: std::num::NonZeroUsize,
        rng: &mut impl Rng,
    ) -> Option<(RosenbluthSum, GrandCanonicalMove<D>)> {
        let cell = receiver.configuration().cell();
        let mut selection: Option<(RosenbluthSum, GrandCanonicalMove<D>)> = None;
        for _ in 0..trials.get() {
            let candidate = GrandCanonicalMove::Insert(ParticleInsertion {
                species: donor.configuration().species_of(particle),
                position: cell.lengths().map(|length| rng.random_range(0.0..length)),
            });
            receiver.evaluate_grand_canonical(potential, &candidate, incoming);
            let delta = offset + incoming.delta_energy;
            if !(receiver.energy + incoming.delta_energy).is_finite() || !delta.is_finite() {
                continue;
            }
            if let Some((sum, chosen)) = &mut selection {
                if rng.random::<f64>() < sum.include(delta, donor.beta) {
                    *chosen = candidate;
                }
            } else {
                selection = Some((RosenbluthSum::new(delta), candidate));
            }
        }
        selection
    }

    /// Symmetric walk in y = ln(V1/V2). Scaled coordinates contribute V_i^N_i
    /// and dV1/dy = V1 V2 / V adds one power of each volume. The reverse move
    /// negates both log ratios and the total energy change.
    pub fn attempt_volume_exchange(&mut self, rng: &mut impl Rng) -> bool {
        let old = self
            .boxes
            .each_ref()
            .map(|s| s.configuration().cell().volume());
        let y = old[0].ln() - old[1].ln()
            + rng.random_range(-self.max_log_ratio_step..self.max_log_ratio_step);
        // Compute the smaller volume without cancellation and anchor the sum
        // to the original total rather than accumulating roundoff across sweeps.
        let ratio = (-y.abs()).exp();
        let small = self.total_volume * (ratio / (1. + ratio));
        if small <= 0. {
            return false;
        }
        let large = self.total_volume - small;
        let new = if y > 0. {
            [large, small]
        } else {
            [small, large]
        };
        let changes = std::array::from_fn::<_, 2, _>(|i| {
            IsotropicVolumeChange::new(new[i].ln() - old[i].ln())
        });
        let mut log_ratio = 0.;
        for ((system, change), patch) in self
            .boxes
            .iter()
            .zip(&changes)
            .zip(&mut self.volume_patches)
        {
            system.evaluate_volume_change(&self.potential, change, patch);
            if !patch.delta_energy.is_finite() {
                return false;
            }
            log_ratio += (system.len() as f64 + 1.) * change.log_volume_ratio;
        }
        let [a, b] = &self.volume_patches;
        let cost = weighted_gap(self.boxes[0].beta, a.delta_energy, -b.delta_energy);
        if !accept_log_probability(log_ratio - cost, rng) {
            return false;
        }
        for ((system, change), patch) in self
            .boxes
            .iter_mut()
            .zip(&changes)
            .zip(&self.volume_patches)
        {
            system.commit_volume_change(change, patch);
        }
        true
    }
}

/// Replica exchange between two-box systems ordered from cold to hot.
#[derive(Debug, Clone)]
pub struct GibbsTempering<const D: usize, P> {
    replicas: Vec<GibbsEnsemble<D, P>>,
    walker_ids: Vec<usize>,
    exchanges: Vec<(u64, u64)>,
    round_trips: Vec<u64>,
    progress: Vec<Trip>,
    first_edge: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Trip {
    WaitingForCold,
    ToHot,
    Returning,
}

impl<const D: usize, P: PairPotential + Clone> GibbsTempering<D, P> {
    /// Clone one accepted state onto a strictly decreasing ladder of finite,
    /// nonnegative inverse temperatures. The template temperature is replaced.
    pub fn new(template: GibbsEnsemble<D, P>, betas: &[f64]) -> Result<Self, ParticleError> {
        let n = betas.len();
        if n < 2 || betas.windows(2).any(|pair| pair[0] <= pair[1]) {
            return Err(ParticleError::InvalidMove(
                "Gibbs tempering requires at least two strictly decreasing betas".into(),
            ));
        }
        let mut replicas = vec![template; n];
        for (replica, &beta) in replicas.iter_mut().zip(betas) {
            for system in &mut replica.boxes {
                system.set_beta(beta)?;
            }
        }
        let mut progress = vec![Trip::WaitingForCold; n];
        progress[0] = Trip::ToHot;
        Ok(Self {
            replicas,
            walker_ids: (0..n).collect(),
            exchanges: vec![(0, 0); n - 1],
            round_trips: vec![0; n],
            progress,
            first_edge: 0,
        })
    }

    /// Current states in fixed temperature order.
    pub fn replicas(&self) -> &[GibbsEnsemble<D, P>] {
        &self.replicas
    }

    /// Original walker index currently occupying each temperature slot.
    pub fn walker_ids(&self) -> &[usize] {
        &self.walker_ids
    }

    /// Attempts and acceptances on each edge (i, i + 1).
    pub fn exchanges(&self) -> &[(u64, u64)] {
        &self.exchanges
    }

    /// Completed cold-to-hot-to-cold journeys by original walker index.
    pub fn round_trips(&self) -> &[u64] {
        &self.round_trips
    }

    /// Update each slot locally, then attempt disjoint neighboring exchanges.
    /// Two slots always attempt their sole edge. With `transfers == 0` each
    /// walker retains its original particle counts. Use this restricted mode
    /// only for diagnostics. Temperature round trips then test exchange alone.
    pub fn sweep(&mut self, transfers: usize, trials: std::num::NonZeroUsize, rng: &mut impl Rng) {
        for replica in &mut self.replicas {
            replica.local_step(transfers, trials, rng);
        }
        self.exchange(rng);
    }

    /// Sweep independent ladders with one RNG per ladder, paired by index.
    /// Unlike [`Self::sweep_with_context`], this reproduces the single-stream
    /// local and exchange draws of [`Self::sweep`] on each ladder. A length
    /// mismatch is rejected before any ladder or RNG is advanced.
    pub fn sweep_independent<R: Rng + Send>(
        ctx: &ComputeContext,
        ladders: &mut [Self],
        transfers: usize,
        trials: std::num::NonZeroUsize,
        rngs: &mut [R],
    ) -> Result<(), ComputeError> {
        ctx.for_each_pair_mut(ladders, rngs, |_, ladder, rng| {
            ladder.sweep(transfers, trials, rng);
        })
    }

    /// Sweep independent temperature slots, then exchange in the order of [`Self::sweep`].
    ///
    /// Supply one independent RNG per slot (not per walker) and a separate exchange
    /// stream. A length mismatch fails before any updates or draws. The same streams
    /// replay across thread counts, not the single stream used by [`Self::sweep`].
    pub fn sweep_with_context<R: Rng + Send>(
        &mut self,
        ctx: &ComputeContext,
        transfers: usize,
        trials: std::num::NonZeroUsize,
        slot_rngs: &mut [R],
        exchange_rng: &mut impl Rng,
    ) -> Result<(), ComputeError> {
        ctx.for_each_pair_mut(&mut self.replicas, slot_rngs, |_, replica, rng| {
            replica.local_step(transfers, trials, rng);
        })?;
        // All local moves must finish before any exchange reads the two energies.
        self.exchange(exchange_rng);
        Ok(())
    }

    fn exchange(&mut self, rng: &mut impl Rng) {
        for i in (self.first_edge..self.exchanges.len()).step_by(2) {
            let (left, right) = self.replicas.split_at_mut(i + 1);
            let cold = &mut left[i].boxes;
            let hot = &mut right[0].boxes;
            let log_ratio = exchange_log_ratio(
                cold[0].beta - hot[0].beta,
                cold.each_ref().map(|s| s.energy),
                hot.each_ref().map(|s| s.energy),
            );
            let (attempts, accepted) = &mut self.exchanges[i];
            *attempts += 1;
            if accept_log_probability(log_ratio, rng) {
                // Move both complete states (including cell lists and caches),
                // leaving temperatures and proposal workspaces in their slots.
                std::mem::swap(cold, hot);
                for (a, b) in cold.iter_mut().zip(hot) {
                    std::mem::swap(&mut a.beta, &mut b.beta);
                }
                self.walker_ids.swap(i, i + 1);
                *accepted += 1;
            }
        }
        if self.exchanges.len() > 1 {
            self.first_edge ^= 1;
        }
        let cold = self.walker_ids[0];
        let hot = self.walker_ids[self.exchanges.len()];
        if self.progress[cold] == Trip::Returning {
            self.round_trips[cold] += 1;
        }
        self.progress[cold] = Trip::ToHot;
        if self.progress[hot] == Trip::ToHot {
            self.progress[hot] = Trip::Returning;
        }
    }
}

// The volume and particle-number factors cancel between slots. Only
// (beta_cold - beta_hot) * (U_cold - U_hot) remains. Compensate cancellation
// before multiplying, and retry in quarter units if a partial sum overflows.
fn exchange_log_ratio(delta_beta: f64, cold: [f64; 2], hot: [f64; 2]) -> f64 {
    let terms = [cold[0], cold[1], -hot[0], -hot[1]];
    let sum = |scale: f64| {
        let mut total = 0.;
        let mut correction = 0.;
        for term in terms {
            let x = term * scale;
            let next = total + x;
            correction += if total.abs() >= x.abs() {
                (total - next) + x
            } else {
                (x - next) + total
            };
            total = next;
        }
        total + correction
    };
    let delta = sum(1.);
    if delta.is_finite() {
        delta_beta * delta
    } else {
        delta_beta * sum(0.25) * 4.
    }
}

#[cfg(test)]
mod tests {
    use super::{exchange_log_ratio, RosenbluthSum};

    #[test]
    fn finite_rosenbluth_odds_survive_overflowing_energy_gaps() {
        let m = f64::MAX;
        let beta = 1. / m;
        let low = RosenbluthSum::new(-m);
        let high = RosenbluthSum::new(m);
        assert!((low.log_ratio(&high, beta) - 2.).abs() < 1e-14);
        assert!((high.log_ratio(&low, beta) + 2.).abs() < 1e-14);
        let p = 1. / (1. + 2_f64.exp());
        assert!((RosenbluthSum::new(-m).include(m, beta) - p).abs() < 1e-14);
        assert!((RosenbluthSum::new(m).include(-m, beta) - (1. - p)).abs() < 1e-14);
    }

    #[test]
    fn exchange_matches_the_joint_boltzmann_ratio_in_both_directions() {
        let cold = [-2.5, 1.25];
        let hot = [0.5, 0.25];
        let weight = |a: [f64; 2], b: [f64; 2]| (-1.75 * (a[0] + a[1]) - 0.5 * (b[0] + b[1])).exp();
        let ratio = weight(hot, cold) / weight(cold, hot);
        assert!((exchange_log_ratio(1.25, cold, hot).exp() - ratio).abs() < 1e-12);
        assert!((exchange_log_ratio(1.25, hot, cold).exp() - ratio.recip()).abs() < 1e-12);
    }

    #[test]
    fn exchange_cancels_large_common_energies_before_weighting() {
        let m = f64::MAX;
        assert_eq!(exchange_log_ratio(m, [m, m], [m, m]), 0.);
        assert_eq!(exchange_log_ratio(2., [m, 1.], [m, 2.]), -2.);
        assert_eq!(exchange_log_ratio(m, [0., 0.], [1., 1.]), f64::NEG_INFINITY);
        assert_eq!(exchange_log_ratio(m, [1., 1.], [0., 0.]), f64::INFINITY);
        let tiny = 1. / m;
        assert!((exchange_log_ratio(tiny, [-m, -m], [m, m]) + 4.).abs() < 1e-14);
    }
}
