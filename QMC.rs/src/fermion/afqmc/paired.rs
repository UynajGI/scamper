//! Independent projections of a particle–hole paired staggered trial.
mod parity;
#[cfg(test)]
mod spin_growth;
mod square;
#[cfg(test)]
mod tests;
use super::{sample_path_fields, slice_matrix, AfqmcSampler, HubbardModel, Walker};
use carlo_rs::{ComputeContext, ComputeError};
use nalgebra::DMatrix;
use rand::{seq::SliceRandom, Rng, RngExt};
use std::mem::size_of;

/// A finite projection window with overlap diagnostics at the insertion.
#[derive(Debug, Clone, Copy)]
pub struct PairedEstimate {
    /// Centered Hubbard energy per site.
    pub energy: f64,
    /// Mean double occupancy per site.
    pub double_occupancy: f64,
    /// Mean two-spin overlap before normalization.
    pub mean_overlap: f64,
    /// Fraction of joins with overlap below 0.01.
    pub small_fraction: f64,
    /// Additive contribution of those joins to the full double occupancy.
    pub small_contribution: f64,
}

#[derive(Clone, Copy)]
pub(super) enum Pairing {
    Cyclic(usize),
    Square,
}

impl Pairing {
    /// Reserve once for both sides before drawing any fields. Independent windows
    /// have a fixed, half-filled population and no replay ancestry. Scratch is
    /// reused across slices, rotations and images, not multiplied by depth.
    pub(super) fn reserve_window(
        self,
        ctx: &ComputeContext,
        sampler: &AfqmcSampler,
        measurement: bool,
    ) -> Result<carlo_rs::compute::MemoryReservation, ComputeError> {
        let n = sampler.walkers.len();
        let sites = sampler.model.site_count();
        let area = sites
            .checked_mul(sites)
            .ok_or(ComputeError::ShapeOverflow)?;
        let population = n.checked_mul(area).ok_or(ComputeError::ShapeOverflow)?;
        let active = n.min(ctx.threads());
        let mut bytes = 0usize;
        let mut add = |count: usize, width: usize| -> Result<(), ComputeError> {
            bytes = count
                .checked_mul(width)
                .and_then(|extra| bytes.checked_add(extra))
                .ok_or(ComputeError::ShapeOverflow)?;
            Ok(())
        };
        // Per-worker slice/QR or contraction scratch. A staged population lets
        // a failed slice stop at the same walker as the serial implementation.
        add(area * active, size_of::<[f64; 8]>())?;
        add(n, size_of::<Walker>())?;
        add(population, size_of::<f64>())?;
        add(n, size_of::<Result<(), &'static str>>())?;
        add(n, size_of::<[f64; 2]>())?; // weights and CDF
        match self {
            Self::Cyclic(_) => add(n * sites, size_of::<i8>())?,
            Self::Square => {
                add(n * sites, size_of::<u64>())?;
                add(area, size_of::<f64>())?; // half hop
            }
        }
        if measurement {
            self.add_measurement_bytes(sampler, n, sites, area, population, add)?;
        }
        ctx.reserve_bytes(bytes)
    }

    fn add_measurement_bytes(
        self,
        sampler: &AfqmcSampler,
        n: usize,
        sites: usize,
        area: usize,
        population: usize,
        mut add: impl FnMut(usize, usize) -> Result<(), ComputeError>,
    ) -> Result<(), ComputeError> {
        // Temporary bra: two Hubbard caches, kinetic and both trials,
        // complex half hop and adjoints (eight real matrix equivalents).
        // Count graph edges separately: multiple bond kinds may coexist.
        add(area, size_of::<[f64; 8]>())?;
        add(sites, size_of::<f64>())?;
        add(sites + 1, size_of::<usize>())?;
        let edges = sampler.model.graph().edges().len();
        add(edges, size_of::<crate::graph::Edge>())?;
        add(edges, size_of::<[crate::graph::Neighbor; 2]>())?;
        // Resampling reuses the staged population budget.
        add(n, size_of::<Walker>())?;
        add(population, size_of::<f64>())?;
        add(n, size_of::<(f64, f64, f64)>())?;
        if matches!(self, Self::Square) {
            add(n, size_of::<[f64; 2]>())?; // endpoint corrections
            add(n, size_of::<[DMatrix<f64>; square::IMAGES]>())?;
            add(population / 2, size_of::<[f64; square::IMAGES]>())?;
        }
        Ok(())
    }

    pub(super) fn advance(
        self,
        sampler: &mut AfqmcSampler,
        steps: usize,
        rng: &mut (impl Rng + Clone),
        track: bool,
        force: bool,
        compute: Option<&ComputeContext>,
    ) -> Result<f64, String> {
        match self {
            Self::Square => sampler.advance_square_window(rng, steps, compute),
            Self::Cyclic(_) => match compute {
                None => sampler.advance_norm_window(steps, rng, track, force),
                Some(ctx) => {
                    if force && !sampler.model.lambda().is_finite() {
                        return Err("nonfinite spin coupling".into());
                    }
                    let mut growth = 0.;
                    let mut fields = vec![0; sampler.walkers.len() * sampler.model.site_count()];
                    for _ in 0..steps {
                        let (step, walkers) = sampler.norm_step();
                        step.advance_batch(ctx, walkers, &mut fields, rng, force)?;
                        sampler.finish_norm_step(rng, track.then_some(&mut growth))?;
                    }
                    Ok(growth)
                }
            },
        }
    }
}

// Parallelize only independent insertions. The caller accumulates each triple
// in the original shift/image/walker order, even for tiny overlaps.
fn ordered_insertions(
    compute: Option<&ComputeContext>,
    count: usize,
    insert: impl Fn(usize) -> (f64, f64, f64) + Sync + Send,
    mut accumulate: impl FnMut(usize, (f64, f64, f64)),
) {
    if let Some(ctx) = compute {
        for (i, values) in ctx.map_indexed(count, insert).into_iter().enumerate() {
            accumulate(i, values);
        }
    } else {
        for i in 0..count {
            accumulate(i, insert(i));
        }
    }
}

struct NormStep<'a> {
    model: &'a HubbardModel,
    parity: Option<parity::Parity<'a>>,
}

impl NormStep<'_> {
    fn sample(
        &self,
        walker: &mut Walker,
        fields: &mut [i8],
        rng: &mut impl Rng,
        force: bool,
    ) -> Result<(), &'static str> {
        if force {
            let coupling = self.model.lambda().tanh();
            for (i, field) in fields.iter_mut().enumerate() {
                let m = walker.up.row(i).norm_squared() - walker.down.row(i).norm_squared();
                let bias = coupling * m;
                let p = 0.5 * (1. + bias);
                if !(p > 0. && p < 1.) {
                    return Err("invalid spin field probability");
                }
                *field = if rng.random::<f64>() < p { 1 } else { -1 };
                // Uniform target divided by the selected field's probability.
                walker.weight /= 1. + f64::from(*field) * bias;
            }
        } else {
            for field in fields {
                *field = if rng.random::<bool>() { 1 } else { -1 };
            }
        }
        Ok(())
    }

    fn advance_serial(
        &self,
        walkers: &mut [Walker],
        fields: &mut [i8],
        rng: &mut impl Rng,
        force: bool,
    ) -> Result<(), &'static str> {
        for walker in walkers {
            let previous = walker.weight;
            self.sample(walker, fields, rng, force)?;
            self.advance(walker, fields, previous)?;
        }
        Ok(())
    }

    fn advance_batch(
        &self,
        ctx: &ComputeContext,
        walkers: &mut [Walker],
        fields: &mut [i8],
        rng: &mut (impl Rng + Clone),
        force: bool,
    ) -> Result<(), &'static str> {
        let sites = self.model.site_count();
        let mut stream = rng.clone();
        let mut next = walkers.to_vec();
        let sampled = next
            .iter_mut()
            .zip(fields.chunks_exact_mut(sites))
            .try_for_each(|(walker, row)| self.sample(walker, row, &mut stream, force));
        if sampled.is_ok() {
            let results = ctx.map_indexed_mut(&mut next, |i, walker| {
                let row = &fields[i * sites..(i + 1) * sites];
                self.advance(walker, row, walkers[i].weight)
            });
            if results.iter().all(Result::is_ok) {
                walkers.swap_with_slice(&mut next);
                *rng = stream;
                return Ok(());
            }
        }
        // A later proposal can fail before an earlier QR has even run. Replay
        // only this failed slice to recover the exact prefix and RNG position.
        self.advance_serial(walkers, &mut fields[..sites], rng, force)
    }

    fn advance(
        &self,
        walker: &mut Walker,
        fields: &[i8],
        previous: f64,
    ) -> Result<(), &'static str> {
        // QR signs are orbital gauges. Pairing fixes the physical
        // orientation of the two-spin Slater state at the join.
        if let Some(parity) = &self.parity {
            for norm in parity.step(fields, &mut walker.up, &mut walker.down) {
                walker.weight *= norm;
            }
        } else {
            for (spin, orbitals) in [(1.0, &mut walker.up), (-1.0, &mut walker.down)] {
                let (q, r) = (slice_matrix(self.model, spin, fields) * &*orbitals)
                    .qr()
                    .unpack();
                walker.weight *= r.diagonal().product().abs();
                *orbitals = q;
            }
        }
        if !walker.weight.is_finite() || walker.weight <= 0.0 {
            return Err("invalid paired Slater norm");
        }
        if let Some(path) = &mut walker.back_path {
            path.log_norm += (walker.weight / previous).ln();
            path.fields.push(fields.into());
        }
        Ok(())
    }
}

impl AfqmcSampler {
    /// Stratified conditional spin proposals and four sublattice-preserving
    /// images of each of 128 cyclic shifts on the open 4×4 square.
    /// Each side uses 512 walkers. Windows must end at multiples of β = 0.1.
    /// The returned overlap includes both endpoint guide corrections.
    ///
    /// # Errors
    /// Rejects incompatible geometry, population, window boundaries or invalid weights.
    pub fn paired_projection_with_square_symmetry(
        model: HubbardModel,
        walkers: usize,
        field: f64,
        left_steps: usize,
        right_steps: &[usize],
        rng: &mut impl Rng,
    ) -> Result<Vec<(PairedEstimate, [f64; 2])>, String> {
        Self::validate_square(&model, walkers, left_steps)?;
        if right_steps
            .iter()
            .any(|t| !t.is_multiple_of(model.slices()))
        {
            return Err("square ket windows must end on resampling boundaries".into());
        }
        Self::project_paired::<true, true, _>(
            model,
            walkers,
            field,
            left_steps,
            right_steps,
            Pairing::Square,
            rng,
            |x, g| (x, g),
        )
    }

    pub(super) fn validate_square(
        model: &HubbardModel,
        walkers: usize,
        depth: usize,
    ) -> Result<(), String> {
        if walkers != 512
            || model.beta() != 0.1
            || !depth.is_multiple_of(model.slices())
            || model.graph()
                != &crate::graph::CsrGraph::square(4, 4, false).map_err(|e| e.to_string())?
        {
            return Err("square symmetry requires an open 4×4 square, 512 walkers, beta 0.1 and aligned depth".into());
        }
        Ok(())
    }

    /// Project both sides of a fresh paired staggered trial by Slater norm.
    /// Each ket time (in slices) uses a fresh independent bra population.
    /// Ket windows share ancestry. Estimate errors over independent full runs.
    /// Systematic resampling and the ratio can retain finite population bias.
    /// Large lattices can have very small mean overlap.
    ///
    /// # Errors
    /// Rejects invalid paired trials, empty or unordered windows, loss of
    /// Slater rank and unnormalizable contractions.
    pub fn paired_projection(
        model: HubbardModel,
        walkers: usize,
        field: f64,
        left_steps: usize,
        right_steps: &[usize],
        rng: &mut impl Rng,
    ) -> Result<Vec<PairedEstimate>, String> {
        Self::project_paired::<false, false, _>(
            model,
            walkers,
            field,
            left_steps,
            right_steps,
            Pairing::Cyclic(1),
            rng,
            |x, _| x,
        )
    }

    /// Same trajectory as `paired_projection`, with `[cumulative ket, fresh bra]`
    /// log growth before resampling. Overlap is separate. Pass independent
    /// rows to [`PairedEstimate::growth_replicas`].
    pub fn paired_projection_with_growth(
        model: HubbardModel,
        walkers: usize,
        field: f64,
        left_steps: usize,
        right_steps: &[usize],
        rng: &mut impl Rng,
    ) -> Result<Vec<(PairedEstimate, [f64; 2])>, String> {
        Self::project_paired::<true, false, _>(
            model,
            walkers,
            field,
            left_steps,
            right_steps,
            Pairing::Cyclic(1),
            rng,
            |x, g| (x, g),
        )
    }

    /// Like [Self::paired_projection_with_growth], proposing fields on both
    /// sides from the local spin density and compensating before resampling.
    ///
    /// # Errors
    /// Also rejects nonfinite couplings and degenerate field probabilities.
    pub fn paired_projection_with_force_bias(
        model: HubbardModel,
        walkers: usize,
        field: f64,
        left_steps: usize,
        right_steps: &[usize],
        rng: &mut impl Rng,
    ) -> Result<Vec<(PairedEstimate, [f64; 2])>, String> {
        Self::paired_projection_with_rotations(
            model,
            walkers,
            field,
            left_steps,
            right_steps,
            1,
            rng,
        )
    }

    /// Like [Self::paired_projection_with_force_bias], pooling equally spaced
    /// cyclic shifts of each shuffled bra before normalization. One shift
    /// preserves the original estimate. Extra shifts consume no random draws.
    ///
    /// # Errors
    /// Also rejects rotation counts that are not positive divisors of `walkers`.
    pub fn paired_projection_with_rotations(
        model: HubbardModel,
        walkers: usize,
        field: f64,
        left_steps: usize,
        right_steps: &[usize],
        rotations: usize,
        rng: &mut impl Rng,
    ) -> Result<Vec<(PairedEstimate, [f64; 2])>, String> {
        Self::validate_pair_rotations(walkers, rotations)?;
        Self::project_paired::<true, true, _>(
            model,
            walkers,
            field,
            left_steps,
            right_steps,
            Pairing::Cyclic(rotations),
            rng,
            |x, g| (x, g),
        )
    }

    pub(super) fn validate_pair_rotations(walkers: usize, rotations: usize) -> Result<(), String> {
        if rotations == 0 || rotations > walkers || !walkers.is_multiple_of(rotations) {
            return Err("pair rotations must be a positive divisor of the walker count".into());
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn project_paired<const TRACK: bool, const FORCE: bool, T>(
        model: HubbardModel,
        walkers: usize,
        field: f64,
        left_steps: usize,
        right_steps: &[usize],
        pairing: Pairing,
        rng: &mut impl Rng,
        output: impl Fn(PairedEstimate, [f64; 2]) -> T,
    ) -> Result<Vec<T>, String> {
        if right_steps.is_empty() || right_steps.windows(2).any(|w| w[1] <= w[0]) {
            return Err("expected strictly increasing ket projection windows".into());
        }
        let mut ket = Self::with_paired_staggered_trial(model.clone(), walkers, field)?;
        let mut bra = Self::with_paired_staggered_trial(model, walkers, field)?;
        let advance = |s: &mut Self, steps, rng: &mut _| match pairing {
            Pairing::Square => s.advance_square_window(rng, steps, None),
            Pairing::Cyclic(_) => s.advance_norm_window(steps, rng, TRACK, FORCE),
        };
        let mut elapsed = 0;
        let mut log_ket = 0.;
        let mut estimates = Vec::with_capacity(right_steps.len());
        for &end in right_steps {
            log_ket += advance(&mut ket, end - elapsed, rng)?;
            elapsed = end;
            for walker in &mut bra.walkers {
                walker.up.clone_from(&bra.trial_up);
                walker.down.clone_from(&bra.trial_down);
            }
            // Symmetric slices and independent fields give the reversed bra law.
            let log_bra = advance(&mut bra, left_steps, rng)?;
            bra.walkers.shuffle(rng);
            estimates.push(output(
                match pairing {
                    Pairing::Cyclic(rotations) => ket.join_paired(&bra, rotations)?,
                    Pairing::Square => ket.join_square(&bra, None)?,
                },
                [log_ket, log_bra],
            ));
        }
        Ok(estimates)
    }

    /// Paired staggered trial with forward QR norm sampling. Uses the same
    /// stored ancestry and reversed fields as `sample_back_propagated`.
    /// Small insertion overlaps can still give heavy replay tails.
    ///
    /// # Errors
    /// Requires a valid paired staggered trial and positive population.
    pub fn with_paired_norm_guide(
        model: HubbardModel,
        walkers: usize,
        field: f64,
    ) -> Result<Self, String> {
        let mut sampler = Self::with_paired_staggered_trial(model, walkers, field)?;
        sampler.norm_guided = true;
        Ok(sampler)
    }

    pub(super) fn paired_observables(
        &self,
        pairs: &[(usize, usize)],
        replay: bool,
    ) -> Result<super::AfqmcObservables, String> {
        let (mut norm, mut kinetic, mut double) = (0.0, 0.0, 0.0);
        let mut correlations = vec![0.0; pairs.len()];
        let parity = parity::Parity::new(
            &self.model,
            self.staggered_field,
            [&self.trial_up, &self.trial_down],
        );
        for walker in &self.walkers {
            let mut left = self.trial_up.clone();
            let mut factor = walker.weight;
            let right = if replay {
                let path = walker.back_path.as_ref().ok_or("missing paired ancestry")?;
                // Forward selection already paid for the ket QR factors.
                // Replace them by the bra factors before contracting the ancestor.
                let mut log = -path.log_norm;
                let mut down = self.trial_down.clone();
                for fields in path.fields.iter().rev() {
                    if let Some(norms) = parity
                        .as_ref()
                        .map(|p| p.step(fields, &mut left, &mut down))
                    {
                        for norm in norms {
                            log += norm.ln();
                        }
                        continue;
                    }
                    for (spin, q) in [(1.0, &mut left), (-1.0, &mut down)] {
                        // H D H is symmetric. Reuse the forward rounding when reversing the slices.
                        let (next, r) = (slice_matrix(&self.model, spin, fields) * &*q)
                            .qr()
                            .unpack();
                        log += r.diagonal().product().abs().ln();
                        *q = next;
                    }
                }
                factor *= log.exp();
                &path.right.0
            } else {
                &walker.up
            };
            let (w, k, d, a) = contraction(&left, right, &self.kinetic);
            #[cfg(test)]
            if replay {
                tests::population::record(
                    std::sync::Arc::as_ptr(&walker.back_path.as_ref().unwrap().right) as usize,
                    factor * w,
                    factor * (k + self.model.interaction() * (d - 0.25 * w)),
                );
            }
            norm += factor * w;
            kinetic += factor * k;
            double += factor * d;
            for (slot, &(i, j)) in correlations.iter_mut().zip(pairs) {
                *slot += factor * (w - 2.0 * a[(i, j)] * a[(j, i)]);
            }
        }
        let double_occupancy = double / norm;
        let energy = kinetic / norm + self.model.interaction() * (double_occupancy - 0.25);
        for slot in &mut correlations {
            *slot /= norm;
        }
        if norm <= 0.0
            || !norm.is_finite()
            || !energy.is_finite()
            || !double_occupancy.is_finite()
            || correlations.iter().any(|x| !x.is_finite())
        {
            return Err("invalid paired contraction".into());
        }
        Ok(super::AfqmcObservables {
            energy: energy * self.model.site_count() as f64,
            double_occupancy,
            density: 1.0,
            correlations,
            cos_phase: self.mean_cos_phase(),
            effective_samples: self.effective_samples(),
        })
    }

    pub(super) fn advance_by_norm(
        &mut self,
        steps: usize,
        rng: &mut impl Rng,
    ) -> Result<(), String> {
        self.advance_norm_window(steps, rng, false, false)
            .map(|_| ())
    }

    fn norm_step(&mut self) -> (NormStep<'_>, &mut [Walker]) {
        let step = NormStep {
            model: &self.model,
            parity: parity::Parity::new(
                &self.model,
                self.staggered_field,
                [&self.trial_up, &self.trial_down],
            ),
        };
        (step, &mut self.walkers)
    }

    /// One norm-guided slice with uniform HS proposals. Only walker propagation
    /// runs in parallel; draws and population control retain their serial order.
    pub(super) fn sweep_norm_with_context(
        &mut self,
        ctx: &ComputeContext,
        rng: &mut impl Rng,
    ) -> Result<(), ComputeError> {
        let sites = self.model.site_count();
        let count = self.walkers.len();
        let field_count = count
            .checked_mul(sites)
            .ok_or(ComputeError::ShapeOverflow)?;
        let active_sites = count
            .min(ctx.threads())
            .checked_mul(sites)
            .and_then(|n| n.checked_mul(sites))
            .ok_or(ComputeError::ShapeOverflow)?;
        // Budget the general slice and QR scratch even for the parity fast path.
        // Weights and CDF are temporary; ancestry and offspring are sampler state.
        let _matrices = ctx.reserve::<[f64; 8]>(active_sites)?;
        let _weights = ctx.reserve::<[f64; 2]>(count)?;
        let _fields = ctx.reserve::<i8>(field_count)?;
        let _results = ctx.reserve::<Result<(), &'static str>>(count)?;

        let fields = sample_path_fields(rng, field_count);
        let (step, walkers) = self.norm_step();
        let results = ctx.map_indexed_mut(walkers, |i, walker| {
            let start = i * sites;
            let previous = walker.weight;
            step.advance(walker, &fields[start..start + sites], previous)
        });
        results
            .into_iter()
            .try_for_each(|result| result)
            .and_then(|()| self.finish_norm_step(rng, None))
            .map_err(|message| {
                self.walkers.clear();
                ComputeError::Execution(message.into())
            })
    }

    fn finish_norm_step(
        &mut self,
        rng: &mut impl Rng,
        growth: Option<&mut f64>,
    ) -> Result<(), &'static str> {
        self.path_attempts += self.walkers.len() as u64;
        self.record_effective(self.effective_samples());
        if let Some(growth) = growth {
            if self.walkers.len() != self.population_target {
                return Err("paired growth requires a fixed population");
            }
            let total = self.walkers.iter().map(|w| w.weight).sum::<f64>();
            *growth += (total / self.population_target as f64).ln();
            if !growth.is_finite() {
                return Err("nonfinite paired log growth");
            }
        }
        self.control_population(rng);
        if self.walkers.is_empty() {
            return Err("lost paired population");
        }
        Ok(())
    }

    pub(super) fn advance_norm_window(
        &mut self,
        steps: usize,
        rng: &mut impl Rng,
        track: bool,
        spin_force_bias: bool,
    ) -> Result<f64, String> {
        if spin_force_bias && !self.model.lambda().is_finite() {
            return Err("nonfinite spin coupling".into());
        }
        let mut growth = 0.;
        let mut fields = vec![0; self.model.site_count()];
        for _ in 0..steps {
            let (step, walkers) = self.norm_step();
            step.advance_serial(walkers, &mut fields, rng, spin_force_bias)?;
            self.finish_norm_step(rng, track.then_some(&mut growth))?;
        }
        Ok(growth)
    }

    pub(super) fn join_paired(
        &self,
        bra: &Self,
        rotations: usize,
    ) -> Result<PairedEstimate, String> {
        self.join_paired_with_compute(bra, rotations, None)
    }

    pub(super) fn join_paired_with_compute(
        &self,
        bra: &Self,
        rotations: usize,
        compute: Option<&ComputeContext>,
    ) -> Result<PairedEstimate, String> {
        let (mut norm, mut kinetic, mut double) = (0.0, 0.0, 0.0);
        let (mut small, mut tail) = (0usize, 0.0);
        let n = self.walkers.len();
        for shift in 0..rotations {
            let offset = shift * (n / rotations);
            ordered_insertions(
                compute,
                n,
                |i| {
                    let left = &bra.walkers[(i + offset) % n];
                    insertion(&left.up, &self.walkers[i].up, &self.kinetic)
                },
                |_, (weight, k, d)| {
                    norm += weight;
                    kinetic += k;
                    double += d;
                    if weight < 0.01 {
                        small += 1;
                        tail += d;
                    }
                },
            );
        }
        let count = (n * rotations) as f64;
        let double_occupancy = double / norm;
        let energy = kinetic / norm + self.model.interaction() * (double_occupancy - 0.25);
        if norm <= 0.0 || !norm.is_finite() || !energy.is_finite() || !double_occupancy.is_finite()
        {
            return Err("invalid paired projection ratio".into());
        }
        Ok(PairedEstimate {
            energy,
            double_occupancy,
            mean_overlap: norm / count,
            small_fraction: small as f64 / count,
            small_contribution: tail / norm,
        })
    }
}

#[test]
fn rotations_pool_continuous_insertions_before_normalizing() {
    use crate::graph::CsrGraph;
    let model = HubbardModel::new(CsrGraph::chain(2, false).unwrap(), 1., 2., 0., 0.1, 4).unwrap();
    let mut ket = AfqmcSampler::with_paired_norm_guide(model, 6, 0.5).unwrap();
    let mut bra = ket.clone();
    for i in 0..6 {
        let orbital = |b| DMatrix::from_column_slice(2, 1, &[1., b]).normalize();
        ket.walkers[i].up = orbital(1. + i as f64);
        bra.walkers[i].up = orbital(-0.95 + i as f64);
    }
    let mut norm = 0.;
    let mut kinetic = 0.;
    let mut double = 0.;
    let mut tail = 0.;
    let mut small = 0;
    for order in [[0, 1, 2, 3, 4, 5], [2, 3, 4, 5, 0, 1], [4, 5, 0, 1, 2, 3]] {
        for (right, left) in ket.walkers.iter().zip(order) {
            let (w, k, d) = insertion(&bra.walkers[left].up, &right.up, &ket.kinetic);
            norm += w;
            kinetic += k;
            double += d;
            if w < 0.01 {
                small += 1;
                tail += d;
            }
        }
    }
    assert_ne!(tail, 0.);
    let x = ket.join_paired(&bra, 3).unwrap();
    assert_eq!(x.mean_overlap, norm / 18.);
    assert_eq!(x.double_occupancy, double / norm);
    assert_eq!(x.energy, kinetic / norm + 2. * (double / norm - 0.25));
    assert_eq!(x.small_fraction, f64::from(small) / 18.);
    assert_eq!(x.small_contribution, tail / norm);
}

// With M=LᵀR, d=det M and A=R adj(M) Lᵀ, G_up=A/d and
// G_down=I-S G_upᵀ S. Since SKS=-K the spin kinetic energies agree.
// Form the continuous numerators directly, including at d=0.
fn insertion(left: &DMatrix<f64>, right: &DMatrix<f64>, kinetic: &DMatrix<f64>) -> (f64, f64, f64) {
    let (w, k, d, _) = contraction(left, right, kinetic);
    (w, k, d)
}

fn insertion_fast(
    left: &DMatrix<f64>,
    right: &DMatrix<f64>,
    kinetic: &DMatrix<f64>,
) -> (f64, f64, f64) {
    let m = left.transpose() * right;
    let d = m.determinant();
    if d.abs() > 1e-9 {
        if let Some(inverse) = m.try_inverse() {
            let (w, k, v, _) = numerators(right * (inverse * d) * left.transpose(), d, kinetic);
            return (w, k, v);
        }
    }
    insertion(left, right, kinetic)
}

fn contraction(
    left: &DMatrix<f64>,
    right: &DMatrix<f64>,
    kinetic: &DMatrix<f64>,
) -> (f64, f64, f64, DMatrix<f64>) {
    let m = left.transpose() * right;
    let d = m.determinant();
    let n = m.nrows();
    let adj = DMatrix::from_fn(n, n, |i, j| {
        if n == 1 {
            return 1.0;
        }
        let minor = m.clone().remove_row(j).remove_column(i).determinant();
        if (i + j) % 2 == 0 {
            minor
        } else {
            -minor
        }
    });
    numerators(right * adj * left.transpose(), d, kinetic)
}

fn numerators(a: DMatrix<f64>, d: f64, kinetic: &DMatrix<f64>) -> (f64, f64, f64, DMatrix<f64>) {
    let sites = a.nrows() as f64;
    let double = a.diagonal().iter().map(|x| x * (d - x)).sum::<f64>();
    (d * d, 2.0 * d * kinetic.dot(&a) / sites, double / sites, a)
}
