//! Quenched Edwards–Anderson samples and two independent replica ladders.
//!
//! Exact equilibrium checks cover a frustrated triangle and a periodic 2³
//! cube, including parallel bonds. Larger samples and colder ladders need
//! separate equilibration, round-trip and block-length checks. Finite log
//! weights do not guarantee mixing: heat-bath probabilities can round to
//! zero or one. Thermal errors refer to one fixed disorder realization.

use crate::core::visit::{SiteOrder, VisitSchedule};
use crate::{Algorithm, ClassicalMC, CsrLattice, HeatBathCore, IsingModel, System};
use carlo_rs::{ComputeContext, ParallelTemperingCompatible};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

/// One immutable realization of H = -J sum_e sign_e s_i s_j.
#[derive(Debug, Clone)]
pub struct EdwardsAnderson {
    graph: CsrLattice,
    j: f64,
}

/// Each sweep updates every replica and attempts one parity of adjacent swaps.
#[derive(Debug, Clone)]
pub struct TemperingConfig {
    /// Strictly increasing inverse temperatures, hottest first.
    pub betas: Vec<f64>,
    pub warmup: usize,
    /// Choose blocks longer than the autocorrelation time.
    pub block_size: usize,
    pub blocks: usize,
    /// Thermal seed. Use independent seeds for independent disorder samples.
    pub seed: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalEstimate {
    pub mean: f64,
    /// Standard error from equal-length block means at fixed disorder.
    pub stderr: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TemperatureResult {
    pub beta: f64,
    /// Total physical energy averaged over both replicas.
    pub energy: ThermalEstimate,
    pub overlap_squared: ThermalEstimate,
    /// Counts at q = 2k/N - 1, indexed by number k of matching spins.
    pub overlap_histogram: Vec<usize>,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Exchange {
    pub attempts: usize,
    pub accepted: usize,
}

impl Exchange {
    /// Returns `None` for zero attempts or more acceptances than attempts.
    pub fn acceptance_rate(&self) -> Option<f64> {
        if self.attempts == 0 || self.accepted > self.attempts {
            return None;
        }
        Some(self.accepted as f64 / self.attempts as f64)
    }
}

/// Diagnostics include warmup. Edge i joins beta slots i and i+1.
#[derive(Debug, Clone, PartialEq)]
pub struct LadderStats {
    pub exchanges: Vec<Exchange>,
    /// Completed hot → cold → hot trips by original walker index.
    pub round_trips: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TemperingResult {
    pub temperatures: Vec<TemperatureResult>,
    pub ladders: [LadderStats; 2],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DisorderEstimate {
    pub mean: f64,
    pub thermal_stderr: f64,
    pub disorder_stderr: f64,
}

/// Equal-weight average of independent samples for one observable at one beta.
/// Subtract the estimated thermal contribution from the between-sample variance
/// of the mean, clipping negative estimates of the disorder variance to zero.
pub fn disorder_average(samples: &[ThermalEstimate]) -> Result<DisorderEstimate, String> {
    if samples.len() < 2
        || samples
            .iter()
            .any(|s| !s.mean.is_finite() || !s.stderr.is_finite() || s.stderr < 0.0)
    {
        return Err("need at least two finite estimates with nonnegative errors".into());
    }
    let n = samples.len() as f64;
    // Normalize the two scales separately so a large common offset does not
    // erase a small thermal error. Never square a dimensional quantity.
    let scale = samples.iter().map(|s| s.mean.abs()).fold(0., f64::max);
    let unit = if scale == 0. { 1. } else { scale };
    let mean = samples.iter().map(|s| s.mean / unit).sum::<f64>() / n;
    let variance = samples
        .iter()
        .map(|s| (s.mean / unit - mean).powi(2))
        .sum::<f64>()
        / (n * (n - 1.));
    let total = variance.sqrt() * unit;
    let thermal_stderr = samples
        .iter()
        .fold(0_f64, |norm, s| norm.hypot(s.stderr / n));
    let disorder_stderr = if total > thermal_stderr {
        let ratio = thermal_stderr / total;
        total * ((1. - ratio) * (1. + ratio)).sqrt()
    } else {
        0.
    };
    Ok(DisorderEstimate {
        mean: mean * unit,
        thermal_stderr,
        disorder_stderr,
    })
}

/// Run independent disorder realizations in input order, retaining per-sample errors.
/// Each pair supplies a fixed graph and its own thermal seed. Use independent seeds;
/// neither the slot updates nor the exchange schedule inside [`EdwardsAnderson::run`]
/// are split between workers.
pub fn run_disorder_samples_with_context(
    ctx: &ComputeContext,
    samples: &[(&EdwardsAnderson, &TemperingConfig)],
) -> Vec<Result<TemperingResult, String>> {
    ctx.map_indexed(samples.len(), |i| {
        let (sample, config) = samples[i];
        sample.run(config)
    })
}

/// As [`run_disorder_samples_with_context`], with the cubic geometry checks and
/// overlap moments of [`EdwardsAnderson::run_cubic`] for each realization.
pub fn run_cubic_disorder_samples_with_context(
    ctx: &ComputeContext,
    samples: &[(&EdwardsAnderson, &TemperingConfig)],
    l: usize,
) -> Vec<Result<(TemperingResult, Vec<CubicEstimate>), String>> {
    ctx.map_indexed(samples.len(), |i| {
        let (sample, config) = samples[i];
        sample.run_cubic(config, l)
    })
}

impl EdwardsAnderson {
    /// The graph's physical bond weights must be exactly ±1.
    pub fn new(graph: CsrLattice, j: f64) -> Result<Self, String> {
        graph.validate()?;
        if graph.edges.is_empty() || graph.edges.iter().any(|edge| edge.weight.abs() != 1.0) {
            return Err("expected a nonempty set of signed unit bonds".into());
        }
        if j <= 0.0 || !(2.0 * j * graph.edges.len() as f64).is_finite() {
            return Err("J must be positive with finite energy differences".into());
        }
        Ok(Self { graph, j })
    }

    /// Replace each physical edge weight once with an independent fair sign.
    pub fn random(mut graph: CsrLattice, j: f64, disorder_seed: u64) -> Result<Self, String> {
        // Validate before replacing weights, which would mask NaN or infinity.
        if graph.edges.iter().any(|e| !e.weight.is_finite()) {
            return Err("expected finite input bond weights".into());
        }
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(disorder_seed);
        // Keep signs independent even if the thermal seed is the same number.
        rng.long_jump();
        for edge in &mut graph.edges {
            edge.weight = if rng.random::<bool>() { 1.0 } else { -1.0 };
        }
        Self::new(graph, j)
    }

    pub fn lattice(&self) -> &CsrLattice {
        &self.graph
    }

    pub fn run(&self, config: &TemperingConfig) -> Result<TemperingResult, String> {
        self.run_with(config, None, None, |_, _, _, _, _| [0.; 2])
    }

    /// Measure additional thermal moments in the same beta order as `temperatures`.
    pub fn run_cubic(
        &self,
        config: &TemperingConfig,
        l: usize,
    ) -> Result<(TemperingResult, Vec<CubicEstimate>), String> {
        self.cubic_impl(config, l, None, None)
    }

    /// As [`Self::run_cubic`], parallelizing only the plane sums of each
    /// post-exchange structure factor. The ladders keep their original RNGs.
    /// For many realizations, [`run_cubic_disorder_samples_with_context`] instead
    /// distributes whole runs without synchronizing workers at each measurement.
    pub fn run_cubic_with_context(
        &self,
        ctx: &ComputeContext,
        config: &TemperingConfig,
        l: usize,
    ) -> Result<(TemperingResult, Vec<CubicEstimate>), String> {
        self.cubic_impl(config, l, None, Some(ctx))
    }

    /// As run_cubic, with post-exchange positions and completed block means.
    pub fn run_cubic_traced(
        &self,
        config: &TemperingConfig,
        l: usize,
        mut record: impl FnMut(CubicTrace<'_>) -> Result<(), String>,
    ) -> Result<(TemperingResult, Vec<CubicEstimate>), String> {
        self.cubic_impl(config, l, Some(&mut record), None)
    }

    fn cubic_impl(
        &self,
        config: &TemperingConfig,
        l: usize,
        trace: Option<&mut Recorder<'_>>,
        ctx: Option<&ComputeContext>,
    ) -> Result<(TemperingResult, Vec<CubicEstimate>), String> {
        let mut modes = CubicModes::new(&self.graph, l)?;
        let mut slabs = CubicSlabs::for_context(ctx, l)?;
        let mut bins: Vec<(Blocks, Blocks)> = (0..config.betas.len())
            .map(|_| Default::default())
            .collect();
        let kernel = (self.j == 1.).then(|| CubicHeatBath::new(&self.graph, &config.betas));
        let run = self.run_with(config, kernel.as_ref(), trace, |i, a, b, q2, end| {
            let q4 = bins[i].0.add(q2 * q2, config.block_size, end);
            let power = modes.measure(a, b, slabs.as_mut());
            let sk = bins[i].1.add(power, config.block_size, end);
            [q4, sk]
        })?;
        let estimates = bins
            .into_iter()
            .map(|(q4, sk)| CubicEstimate {
                q4: q4.estimate(),
                sk: sk.estimate(),
            })
            .collect();
        Ok((run, estimates))
    }

    fn run_with(
        &self,
        config: &TemperingConfig,
        kernel: Option<&CubicHeatBath>,
        mut trace: Option<&mut Recorder<'_>>,
        mut observe: impl FnMut(usize, &[f64], &[f64], f64, bool) -> [f64; 2],
    ) -> Result<TemperingResult, String> {
        let betas = &config.betas;
        if betas.len() < 2
            || betas.windows(2).any(|b| b[0] >= b[1])
            || betas.iter().any(|&b| {
                b < 0.0 || !(2.0 * b * self.j * self.graph.edges.len() as f64).is_finite()
            })
        {
            return Err("need increasing nonnegative betas with finite log weights".into());
        }
        if config.blocks < 2 || config.block_size == 0 {
            return Err("need at least two nonempty measurement blocks".into());
        }
        let sweeps = config
            .blocks
            .checked_mul(config.block_size)
            .and_then(|n| n.checked_add(config.warmup))
            .ok_or("sweep count overflow")?;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(config.seed);
        let mut a = Ladder::new(self, betas, rng.clone());
        rng.jump();
        let mut b = Ladder::new(self, betas, rng);
        let mut bins: Vec<_> = betas
            .iter()
            .map(|_| {
                (
                    Blocks::default(),
                    Blocks::default(),
                    vec![0; self.graph.n_sites + 1],
                )
            })
            .collect();
        // Keep squared block deviations representable without changing
        // the ordinary accumulation path or the physical exchange energies.
        let energy_unit = if (1e-120..=1e120).contains(&self.j) {
            1.
        } else {
            self.j
        };
        let mut positions = trace.as_ref().map(|_| vec![0; 2 * betas.len()]);
        for step in 0..sweeps {
            a.step(step, kernel);
            b.step(step, kernel);
            if let (Some(record), Some(pos)) = (&mut trace, &mut positions) {
                for (row, ladder) in pos.chunks_mut(betas.len()).zip([&a, &b]) {
                    for (slot, walker) in ladder.slots.iter().enumerate() {
                        row[walker.id] = slot;
                    }
                }
                let (x, y) = pos.split_at(betas.len());
                record(CubicTrace::Round(step, [x, y]))?;
            }
            if step < config.warmup {
                continue;
            }
            let end_block = (step - config.warmup + 1).is_multiple_of(config.block_size);
            for (i, (energy, q2, histogram)) in bins.iter_mut().enumerate() {
                let left = &a.slots[i].mc.system;
                let right = &b.slots[i].mc.system;
                debug_assert_eq!((left.beta, right.beta), (betas[i], betas[i]));
                let matches = left
                    .spins
                    .iter()
                    .zip(&right.spins)
                    .filter(|(x, y)| x == y)
                    .count();
                histogram[matches] += 1;
                let q = 2.0 * matches as f64 / self.graph.n_sites as f64 - 1.0;
                let e = energy.add(
                    (left.energy + right.energy) * 0.5 / energy_unit,
                    config.block_size,
                    end_block,
                );
                let second = q2.add(q * q, config.block_size, end_block);
                let [fourth, sk] = observe(i, &left.spins, &right.spins, q * q, end_block);
                if let (true, Some(record)) = (end_block, &mut trace) {
                    record(CubicTrace::Block(
                        (step - config.warmup) / config.block_size,
                        i,
                        [e * energy_unit, second, fourth, sk],
                    ))?;
                }
            }
        }
        let temperatures = bins
            .into_iter()
            .zip(betas)
            .map(|((e, q, overlap_histogram), &beta)| TemperatureResult {
                beta,
                energy: {
                    let e = e.estimate();
                    ThermalEstimate {
                        mean: e.mean * energy_unit,
                        stderr: e.stderr * energy_unit,
                    }
                },
                overlap_squared: q.estimate(),
                overlap_histogram,
            })
            .collect();
        Ok(TemperingResult {
            temperatures,
            ladders: [a.stats, b.stats],
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubicEstimate {
    pub q4: ThermalEstimate,
    /// Mean of the three axial minimum-wavevector structure factors.
    pub sk: ThermalEstimate,
}

/// Zero-based indices. Round includes warmup, Block covers production only.
pub enum CubicTrace<'a> {
    /// Sweep and temperature slot per original walker on each ladder.
    Round(usize, [&'a [usize]; 2]),
    /// Block, temperature slot and [energy, q², q⁴, S(k_min)].
    Block(usize, usize, [f64; 4]),
}

type Recorder<'a> = dyn FnMut(CubicTrace<'_>) -> Result<(), String> + 'a;

fn volume(l: usize) -> Result<usize, String> {
    l.checked_pow(3)
        .filter(|_| l >= 2)
        .ok_or_else(|| "need L >= 2 with representable L³".into())
}

// Allocate once per run, not per temperature or sweep. Each z slab owns a
// complete set of axial plane sums so no worker writes another's x/y totals.
struct CubicSlabs<'a> {
    ctx: &'a ComputeContext,
    partials: Vec<Vec<[f64; 3]>>,
    _reservation: carlo_rs::compute::MemoryReservation,
}

impl<'a> CubicSlabs<'a> {
    fn for_context(ctx: Option<&'a ComputeContext>, l: usize) -> Result<Option<Self>, String> {
        let Some(ctx) = ctx.filter(|ctx| ctx.threads() > 1) else {
            return Ok(None);
        };
        let count = ctx.threads().min(l);
        // L³ has already been checked, and count <= L.
        let reservation = ctx
            .reserve::<[f64; 3]>(count * l)
            .map_err(|error| error.to_string())?;
        Ok(Some(Self {
            ctx,
            partials: vec![vec![[0.; 3]; l]; count],
            _reservation: reservation,
        }))
    }
}

/// Reusable phases and plane sums for site index x + L(y + Lz).
pub struct CubicModes {
    phases: Vec<(f64, f64)>,
    planes: Vec<[f64; 3]>,
}

impl CubicModes {
    /// Check all periodic neighbors, including parallel bonds at L=2.
    pub fn new(graph: &CsrLattice, l: usize) -> Result<Self, String> {
        let n = volume(l)?;
        if graph.n_sites != n {
            return Err("expected L³ sites".into());
        }
        graph.validate()?;
        for i in 0..n {
            let mut expected = [0; 6];
            for (pair, stride) in expected
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip([1, l, l * l])
            {
                let c = i / stride % l;
                let base = i - c * stride;
                pair[0] = base + (c + 1) % l * stride;
                pair[1] = base + (c + l - 1) % l * stride;
            }
            let mut actual: [usize; 6] = graph
                .neighbors(i)
                .try_into()
                .map_err(|_| "expected six neighbors")?;
            actual.sort_unstable();
            expected.sort_unstable();
            if actual != expected {
                return Err("expected periodic cubic neighbors in x-fastest order".into());
            }
        }
        let phases = (0..l)
            .map(|i| (std::f64::consts::TAU * i as f64 / l as f64).sin_cos())
            .collect();
        Ok(Self {
            phases,
            planes: vec![[0.; 3]; l],
        })
    }

    /// S(k_min) = sum_axis |sum_i a_i b_i exp(2πi r_axis/L)|² / (3N).
    pub fn structure_factor(&mut self, a: &[f64], b: &[f64]) -> Result<f64, String> {
        self.validate_spins(a, b)?;
        Ok(self.measure(a, b, None))
    }

    /// As [`Self::structure_factor`], with independent z slabs and a fixed-order
    /// Fourier sum. A serial context needs no additional plane buffers.
    pub fn structure_factor_with_context(
        &mut self,
        ctx: &ComputeContext,
        a: &[f64],
        b: &[f64],
    ) -> Result<f64, String> {
        self.validate_spins(a, b)?;
        let mut slabs = CubicSlabs::for_context(Some(ctx), self.planes.len())?;
        Ok(self.measure(a, b, slabs.as_mut()))
    }

    fn validate_spins(&self, a: &[f64], b: &[f64]) -> Result<(), String> {
        if a.len() != self.planes.len().pow(3)
            || b.len() != a.len()
            || a.iter().chain(b).any(|s| s.abs() != 1.)
        {
            return Err("expected two L³ arrays of Ising spins".into());
        }
        Ok(())
    }

    fn sum_planes(planes: &mut [[f64; 3]], a: &[f64], b: &[f64], first_z: usize) {
        let l = planes.len();
        planes.fill([0.; 3]);
        for (row, (left, right)) in a.chunks_exact(l).zip(b.chunks_exact(l)).enumerate() {
            let mut sum = 0.;
            for (plane, (x, y)) in planes.iter_mut().zip(left.iter().zip(right)) {
                let q = x * y;
                plane[0] += q;
                sum += q;
            }
            planes[row % l][1] += sum;
            planes[first_z + row / l][2] += sum;
        }
    }

    fn measure(&mut self, a: &[f64], b: &[f64], slabs: Option<&mut CubicSlabs<'_>>) -> f64 {
        if let Some(slabs) = slabs {
            let l = self.planes.len();
            let count = slabs.partials.len();
            slabs.ctx.for_each_mut(&mut slabs.partials, |i, planes| {
                let first_z = i * l / count;
                let end_z = (i + 1) * l / count;
                let sites = first_z * l * l..end_z * l * l;
                Self::sum_planes(planes, &a[sites.clone()], &b[sites], first_z);
            });
            // Ising overlaps are ±1: each plane sum is an exact integer of
            // magnitude at most L². Merge before subtracting the uniform mode.
            self.planes.fill([0.; 3]);
            for partial in &slabs.partials {
                for (plane, local) in self.planes.iter_mut().zip(partial) {
                    for axis in 0..3 {
                        plane[axis] += local[axis];
                    }
                }
            }
        } else {
            Self::sum_planes(&mut self.planes, a, b, 0);
        }
        let mut power = 0.;
        for axis in 0..3 {
            let (mut re, mut im) = (0., 0.);
            let (mut re_error, mut im_error) = (0., 0.);
            let mut norm = 0.;
            // Kahan summation keeps the leading error proportional to the
            // absolute input sum even when many planes cancel.
            let accumulate = |sum: &mut f64, error: &mut f64, term: f64| {
                let y = term - *error;
                let next = *sum + y;
                *error = (next - *sum) - y;
                *sum = next;
            };
            for (plane, &(sin, cos)) in self.planes.iter().zip(&self.phases) {
                // A constant has no nonzero mode. Cancel uniform fields exactly.
                let v = plane[axis] - self.planes[0][axis];
                norm += v.abs();
                accumulate(&mut re, &mut re_error, v * cos);
                accumulate(&mut im, &mut im_error, v * sin);
            }
            // Allow for phase, product and summation roundoff per axis,
            // before squaring. Small positive thermal means remain valid.
            let roundoff = 16. * f64::EPSILON * norm;
            let squared = re * re + im * im;
            if squared > roundoff * roundoff {
                power += squared;
            }
        }
        power / (3. * a.len() as f64)
    }
}

/// Thermal means at one beta for one disorder realization.
#[derive(Debug, Clone, Copy, Default)]
pub struct OverlapMoments {
    pub q2: f64,
    pub q4: f64,
    pub sk: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RatioEstimate {
    /// Full-sample estimate, absent for an undefined ratio or negative radicand.
    pub mean: Option<f64>,
    /// Absent if the full estimate or any paired deletion is undefined.
    pub jackknife_stderr: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubicRatios {
    /// (3 - [<q⁴>] / [<q²>]²) / 2.
    pub binder: RatioEstimate,
    /// sqrt(N [<q²>] / [S(k_min)] - 1) / (2 L sin(π/L)).
    pub xi_over_l: RatioEstimate,
}

/// Equal disorder weights. Delete one entire sample at a time for both ratios.
pub fn cubic_ratios(l: usize, samples: &[OverlapMoments]) -> Result<CubicRatios, String> {
    let sites = volume(l)? as f64;
    // Parseval: S(0) = N q² and the distinct minimum modes share total
    // power N with all other modes. Only at L=2 does +k coincide with -k.
    let modes = if l == 2 { 3. } else { 6. };
    if samples.len() < 2
        || samples.iter().any(|m| {
            !m.q2.is_finite()
                || !m.q4.is_finite()
                || !m.sk.is_finite()
                || m.q2 < 0.
                || m.q4 < 0.
                || m.sk < 0.
                || m.q2 > 1. + 1e-10
                || m.q4 > m.q2 + 1e-10
                || m.q4 + 1e-10 < m.q2 * m.q2
                || m.q2 + modes * m.sk / sites > 1. + 1e-10
        })
    {
        return Err("need at least two valid finite overlap samples".into());
    }
    let scale = 2. * l as f64 * (std::f64::consts::PI / l as f64).sin();
    let ratios = |sum: OverlapMoments, n: f64| {
        let q2 = sum.q2 / n;
        let binder = 1.5 - (sum.q4 / sum.q2 * 0.5) / q2;
        let numerator = sites * sum.q2 - sum.sk;
        let xi = numerator.sqrt() / sum.sk.sqrt() / scale;
        [
            binder.is_finite().then_some(binder),
            xi.is_finite().then_some(xi),
        ]
    };
    let add = |a: OverlapMoments, b: OverlapMoments| OverlapMoments {
        q2: a.q2 + b.q2,
        q4: a.q4 + b.q4,
        sk: a.sk + b.sk,
    };
    // Prefix and suffix sums avoid subtracting a dominant sample from the total.
    let mut prefix = Vec::with_capacity(samples.len());
    let mut total = OverlapMoments::default();
    for &sample in samples {
        prefix.push(total);
        total = add(total, sample);
    }
    let n = samples.len() as f64;
    let full = ratios(total, n);
    let mut suffix = OverlapMoments::default();
    let mut errors = [Some(Blocks::default()), Some(Blocks::default())];
    for (&sample, before) in samples.iter().zip(prefix).rev() {
        for (error, value) in errors.iter_mut().zip(ratios(add(before, suffix), n - 1.)) {
            if let Some(v) = value {
                if let Some(blocks) = error {
                    blocks.add(v, 1, true);
                }
            } else {
                *error = None;
            }
        }
        suffix = add(sample, suffix);
    }
    let estimate = |mean: Option<f64>, blocks: Option<Blocks>| RatioEstimate {
        mean,
        jackknife_stderr: mean
            .and(blocks)
            .map(|b| ((n - 1.) / n).sqrt() * b.root_m2)
            .filter(|v| v.is_finite()),
    };
    let [binder, xi] = errors;
    Ok(CubicRatios {
        binder: estimate(full[0], binder),
        xi_over_l: estimate(full[1], xi),
    })
}

#[derive(Default)]
struct Blocks {
    partial: f64,
    count: usize,
    mean: f64,
    root_m2: f64,
}

impl Blocks {
    fn add(&mut self, value: f64, size: usize, end: bool) -> f64 {
        self.partial += value / size as f64;
        let partial = self.partial;
        if end {
            self.count += 1;
            let delta = self.partial - self.mean;
            self.mean += delta / self.count as f64;
            // Welford adds delta² (k-1)/k. Track the square root to avoid
            // overflow for large, but representable, jackknife deletions.
            let k = self.count as f64;
            self.root_m2 = self.root_m2.hypot(delta * ((k - 1.) / k).sqrt());
            self.partial = 0.0;
        }
        partial
    }

    fn estimate(self) -> ThermalEstimate {
        let n = self.count as f64;
        ThermalEstimate {
            mean: self.mean,
            stderr: self.root_m2 / (n * (n - 1.0)).sqrt(),
        }
    }
}

// Unit couplings make all seven local fields and energy increments exact.
struct CubicHeatBath {
    neighbors: Vec<[(usize, f64); 6]>,
    probabilities: Vec<[f64; 7]>,
}

impl CubicHeatBath {
    fn new(graph: &CsrLattice, betas: &[f64]) -> Self {
        let neighbors = (0..graph.n_sites)
            .map(|site| {
                let mut row = [(0, 0.); 6];
                for (entry, (v, edge)) in row.iter_mut().zip(graph.incidences(site)) {
                    *entry = (v, graph.edges[edge].weight);
                }
                row
            })
            .collect();
        let probabilities = betas
            .iter()
            .map(|&beta| {
                std::array::from_fn(|i| {
                    let x = 2. * beta * (2. * i as f64 - 6.);
                    if x >= 0. {
                        1. / (1. + (-x).exp())
                    } else {
                        x.exp() / (1. + x.exp())
                    }
                })
            })
            .collect();
        Self {
            neighbors,
            probabilities,
        }
    }

    fn sweep(&self, slot: usize, walker: &mut Walker, rng: &mut Xoshiro256PlusPlus) {
        let system = &mut walker.mc.system;
        let p = &self.probabilities[slot];
        let sites = walker
            .order
            .prepare(system.spins.len(), VisitSchedule::RandomPermutation, rng);
        for &site in sites {
            let field: f64 = self.neighbors[site]
                .iter()
                .map(|&(v, w)| w * system.spins[v])
                .sum();
            let spin = if rng.random::<f64>() < p[((field + 6.) * 0.5) as usize] {
                1.
            } else {
                -1.
            };
            system.energy += (system.spins[site] - spin) * field;
            system.spins[site] = spin;
        }
    }
}

struct Walker {
    order: SiteOrder,
    mc: ClassicalMC<IsingModel, HeatBathCore>,
    id: usize,
    seen_hot: bool,
    returning: bool,
}

struct Ladder {
    slots: Vec<Walker>,
    rng: Xoshiro256PlusPlus,
    stats: LadderStats,
}

impl Ladder {
    fn new(sample: &EdwardsAnderson, betas: &[f64], mut rng: Xoshiro256PlusPlus) -> Self {
        let slots = betas
            .iter()
            .enumerate()
            .map(|(id, &beta)| {
                let model = IsingModel::new(sample.j);
                let mut system = System::new(sample.graph.clone(), 1, 1.0, beta);
                for spin in &mut system.spins {
                    if rng.random::<bool>() {
                        *spin = -1.0;
                    }
                }
                system.recompute_energy(&model);
                Walker {
                    order: SiteOrder::new(),
                    mc: ClassicalMC::new(system, model, HeatBathCore::new()),
                    id,
                    seen_hot: id == 0,
                    returning: false,
                }
            })
            .collect();
        Self {
            slots,
            rng,
            stats: LadderStats {
                exchanges: vec![Exchange::default(); betas.len() - 1],
                round_trips: vec![0; betas.len()],
            },
        }
    }

    fn step(&mut self, step: usize, kernel: Option<&CubicHeatBath>) {
        for (slot, walker) in self.slots.iter_mut().enumerate() {
            if let Some(k) = kernel {
                k.sweep(slot, walker, &mut self.rng);
                continue;
            }
            let mc = &mut walker.mc;
            mc.algorithm.sweep(&mut mc.system, &mc.model, &mut self.rng);
        }
        let last = self.slots.len() - 1;
        let parity = if last == 1 { 0 } else { step % 2 };
        for i in (parity..last).step_by(2) {
            let edge = &mut self.stats.exchanges[i];
            edge.attempts += 1;
            let (left, right) = self.slots.split_at_mut(i + 1);
            let (a, b) = (&mut left[i].mc, &mut right[0].mc);
            let (hot, cold) = (a.system.beta, b.system.beta);
            let log_ratio = a.log_weight_ratio("beta", cold) + b.log_weight_ratio("beta", hot);
            if self.rng.random::<f64>().ln() < log_ratio {
                edge.accepted += 1;
                a.change_parameter("beta", cold);
                b.change_parameter("beta", hot);
                // Walker identity follows its spins. Slot indices always follow beta.
                self.slots.swap(i, i + 1);
            }
        }
        let hot = &mut self.slots[0];
        if hot.returning {
            self.stats.round_trips[hot.id] += 1;
            hot.returning = false;
        }
        hot.seen_hot = true;
        let cold = &mut self.slots[last];
        cold.returning = cold.seen_hot;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_hypercubic, BondType};

    #[test]
    fn exchange_rate_rejects_impossible_counts() {
        let rate = |attempts, accepted| Exchange { attempts, accepted }.acceptance_rate();
        assert_eq!(rate(1, 2), None);
        assert_eq!(rate(0, 0), None);
        assert_eq!(rate(2, 1), Some(0.5));
        assert_eq!(rate(2, 2), Some(1.0));
    }

    #[test]
    fn cubic_trace_preserves_every_result() {
        let graph = build_hypercubic(
            &[3; 3],
            &[BondType::CubicX, BondType::CubicY, BondType::CubicZ],
            true,
        );
        let sample = EdwardsAnderson::random(graph, 1., 42).unwrap();
        let config = TemperingConfig {
            betas: vec![0., 0.4, 1.],
            warmup: 3,
            blocks: 4,
            block_size: 5,
            seed: 77,
        };
        let plain = sample.run_cubic(&config, 3).unwrap();
        let (mut rounds, mut rows) = (0, 0);
        let traced = sample
            .run_cubic_traced(&config, 3, |event| {
                match event {
                    CubicTrace::Round(step, positions) => {
                        assert_eq!(step, rounds);
                        for ladder in positions {
                            let mut ids = ladder.to_vec();
                            ids.sort_unstable();
                            assert_eq!(ids, [0, 1, 2]);
                        }
                        rounds += 1;
                    }
                    CubicTrace::Block(block, slot, _) => {
                        assert_eq!((block, slot), (rows / 3, rows % 3));
                        assert_eq!(rounds, 3 + (block + 1) * 5);
                        rows += 1;
                    }
                }
                Ok(())
            })
            .unwrap();
        assert_eq!((rounds, rows), (23, 12));
        assert_eq!(plain, traced);
    }

    #[test]
    fn one_step_from_every_cube_state_matches_conditional_weights_and_swap() {
        let graph = build_hypercubic(
            &[2; 3],
            &[BondType::CubicX, BondType::CubicY, BondType::CubicZ],
            true,
        );
        let sample = EdwardsAnderson::random(graph, 1., 724).unwrap();
        let betas = [0.05, 0.4];
        let kernel = CubicHeatBath::new(sample.lattice(), &betas);
        let energy = |s: &[f64]| {
            -sample
                .lattice()
                .edges
                .iter()
                .map(|e| e.weight * s[e.source] * s[e.target])
                .sum::<f64>()
        };
        for fast in [false, true] {
            let mut outcomes = [0; 2];
            for bits in 0..=255u64 {
                let mut ladder = Ladder::new(
                    &sample,
                    &betas,
                    Xoshiro256PlusPlus::seed_from_u64(7000 + bits),
                );
                let mut rng = ladder.rng.clone();
                let mut expected = [[1.; 8]; 2];
                for (i, s) in expected.iter_mut().enumerate() {
                    for (site, x) in s.iter_mut().enumerate() {
                        if bits & (1 << site) != 0 {
                            *x = -1.;
                        }
                    }
                    let system = &mut ladder.slots[i].mc.system;
                    system.spins.copy_from_slice(s);
                    system.energy = energy(s);
                    let mut order = [0usize, 1, 2, 3, 4, 5, 6, 7];
                    for j in (1..8).rev() {
                        order.swap(j, rng.random_range(0..=j));
                    }
                    for site in order {
                        s[site] = 1.;
                        let plus = energy(s);
                        s[site] = -1.;
                        let minus = energy(s);
                        let wp = (-betas[i] * plus).exp();
                        let wm = (-betas[i] * minus).exp();
                        let p = wp / (wp + wm);
                        let index = ((minus - plus + 12.) / 4.) as usize;
                        assert!((kernel.probabilities[i][index] - p).abs() < 1e-12);
                        if rng.random::<f64>() < p {
                            s[site] = 1.;
                        }
                    }
                }
                let [a, b] = expected.map(|s| energy(&s));
                let before = (-betas[0] * a - betas[1] * b).exp();
                let after = (-betas[0] * b - betas[1] * a).exp();
                let swap = rng.random::<f64>() < after / before;
                outcomes[usize::from(swap)] += 1;
                if swap {
                    expected.swap(0, 1);
                }
                ladder.step(0, fast.then_some(&kernel));
                assert_eq!(ladder.stats.exchanges[0].accepted, usize::from(swap));
                for (i, w) in ladder.slots.iter().enumerate() {
                    assert_eq!(w.id, i ^ usize::from(swap));
                    assert_eq!(w.mc.system.beta, betas[i]);
                    assert_eq!(w.mc.system.spins.as_slice(), &expected[i]);
                    assert_eq!(w.mc.system.energy, energy(&expected[i]));
                }
                assert_eq!(ladder.rng.random::<u64>(), rng.random::<u64>());
            }
            assert!(outcomes.iter().all(|&n| n > 0));
        }
    }
}
