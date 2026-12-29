use carlo_rs::{
    AdaptiveRunControl, CarloError, Context, MonteCarlo, Params, RayonBackend, RunConfig,
    RunDecision, RunPhase, Scheduler,
};
use cmc_rs::{
    build_chain,
    postprocess::{
        EnergyChainRecord, EnergyChainSegment, EnergyChainSummary, EnergyMoments, EnergyMomentsMC,
        WithEnergyMoments,
    },
    Bond, ClassicalMC, DefaultObservableSet, FromHamiltonianParams, Hamiltonian, Initializable,
    IsingModel, Measurable, MetropolisCore, PairInteraction, Proposable, Spin, System,
};
use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

// C02 protocol fixed before sampling. One Bernoulli trial is a fresh ensemble,
// never a sweep, task, or leave-one-out estimate. No retries or discarded runs.
const REPEATS: usize = 128;
const CHAINS: usize = 64;
const SEED: u64 = 0xc02_2026_1226;
const BETA: f64 = 0.4;
const Z95: f64 = 1.959_963_984_540_054;

fn wilson99(hits: usize) -> (f64, f64) {
    let z = 2.575_829_303_548_900_4;
    let n = REPEATS as f64;
    let p = hits as f64 / n;
    let d = 1. + z * z / n;
    let center = (p + z * z / (2. * n)) / d;
    let half = z * ((p * (1. - p) + z * z / (4. * n)) / n).sqrt() / d;
    (center - half, center + half)
}

// Periodicity allows only even wall counts w, with multiplicity 2 binom(8,w).
// E = 2w - 8. Use the canonical distribution, independent of both kernels.
fn exact_ring(beta: f64) -> [f64; 3] {
    let levels = [(-8., 2.), (-4., 56.), (0., 140.), (4., 56.), (8., 2.)];
    let weights = levels.map(|(e, g)| (e, g * (-beta * e).exp()));
    let z = weights.iter().map(|x| x.1).sum::<f64>();
    let mean = weights.iter().map(|(e, w)| e * w).sum::<f64>() / z;
    let var = weights
        .iter()
        .map(|(e, w)| w * (e - mean).powi(2))
        .sum::<f64>()
        / z;
    [mean, var, beta * beta * var / 8.]
}

// Each row contains the first two raw moments of one trajectory. Integer
// energies and power-of-two lengths make these sums exact at this scale.
fn raw_ring(rows: &[[f64; 2]], omit: usize) -> [f64; 3] {
    let mut sum = [0.; 2];
    let mut n = 0.;
    for (i, row) in rows.iter().enumerate() {
        if i != omit {
            sum[0] += row[0];
            sum[1] += row[1];
            n += 1.;
        }
    }
    let mean = sum[0] / n;
    let var = sum[1] / n - mean * mean;
    [mean, var, var * BETA * BETA / 8.]
}

#[test]
fn heterogeneous_ring_chain_coverage_and_iid_rejection() {
    use cmc_rs::{Algorithm, HeatBathCore, WolffCore};
    use rand::RngExt;

    assert_eq!(exact_ring(0.), [0., 8., 0.]);
    let truth = exact_ring(BETA);
    let model = IsingModel::new(1.);
    let mut hits = [0; 3];
    let mut iid_hits = 0;
    let mut lag = [0.; 2];
    let mut groups = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut sectors = [0_u8; 4];
    let mut estimates = Vec::new();
    let mut se2 = 0.;
    for rep in 0..REPEATS {
        let mut rows = Vec::new();
        let mut segments = Vec::new();
        let mut iid_variance = 0.;
        for id in 0..CHAINS {
            let kind = id / (CHAINS / 2);
            let length = [128, 256][kind];
            let seed = SEED + (rep * CHAINS + id) as u64;
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            let mut system = System::new(build_chain(8, true), 1, 1., BETA);
            if id % 2 == 1 {
                for s in system.spins.iter_mut().step_by(2) {
                    *s = -1.;
                }
            }
            system.recompute_energy(&model);
            let mut bath = HeatBathCore::new();
            let mut wolff = WolffCore::new();
            let mut samples = Vec::with_capacity(length);
            for step in 0..64 + length {
                if kind == 0 {
                    bath.sweep(&mut system, &model, &mut rng);
                } else if step < 64 || rng.random::<f64>() < 0.25 {
                    // Production uses 3/4 I + 1/4 Wolff. Record holds too.
                    wolff.sweep(&mut system, &model, &mut rng);
                }
                let s = &system.spins;
                let energy = -(0..8).map(|i| s[i] * s[(i + 1) % 8]).sum::<f64>();
                assert_eq!(energy, system.energy, "seed={seed} step={step}");
                if step >= 64 {
                    sectors[2 * kind + id % 2] |= 1 << ((energy as i32 + 8) / 4);
                    samples.push(energy);
                }
            }
            let n = length as f64;
            lag[kind] += samples
                .windows(2)
                .map(|w| (w[0] - truth[0]) * (w[1] - truth[0]))
                .sum::<f64>()
                / ((n - 1.) * truth[1]);
            rows.push([
                samples.iter().sum::<f64>() / n,
                samples.iter().map(|e| e * e).sum::<f64>() / n,
            ]);
            // Negative control: exact influence function, but falsely assume
            // independent observations within each trajectory.
            iid_variance += samples
                .iter()
                .map(|e| ((e - truth[0]).powi(2) - truth[1]).powi(2))
                .sum::<f64>()
                / (n * n);
            for (task, chunk) in samples.chunks(97).enumerate() {
                let mut batch = EnergyMoments::default();
                for &e in chunk {
                    batch.push(e).unwrap();
                }
                let r = EnergyChainRecord::new(id as u64, BETA, 8, batch).unwrap();
                let part = EnergyChainSegment::new(task as u64, (task * 97) as u64, r).unwrap();
                segments.push(EnergyChainSegment::from_json(&part.to_json().unwrap()).unwrap());
            }
        }
        for (g, group) in groups.iter_mut().enumerate() {
            let subset: Vec<_> = rows
                .iter()
                .enumerate()
                .filter(|(i, _)| i / (CHAINS / 2) * 2 + i % 2 == g)
                .map(|(_, row)| *row)
                .collect();
            group.push(raw_ring(&subset, usize::MAX));
        }
        segments.sort_by_key(|s| s.task_id());
        let records = EnergyChainSegment::restore(&segments).unwrap();
        assert_eq!(records.len(), CHAINS);
        for (i, r) in records.iter().enumerate() {
            let m = r.moments();
            assert_eq!(r.chain_id(), i as u64);
            assert_eq!(m.count(), [128, 256][i / (CHAINS / 2)]);
            assert!((m.mean().unwrap() - rows[i][0]).abs() < 1e-12);
            assert!(
                (m.specific_heat(1., 1).unwrap() - (rows[i][1] - rows[i][0].powi(2))).abs() < 1e-12
            );
        }
        let result = EnergyChainSummary::equal_chain_weight(&records).unwrap();
        let point = raw_ring(&rows, usize::MAX);
        assert!((point[2] - result.specific_heat_per_site).abs() < 1e-12);
        let leaves: Vec<_> = (0..CHAINS).map(|i| raw_ring(&rows, i)).collect();
        let k = CHAINS as f64;
        for j in 0..3 {
            let center = leaves.iter().map(|x| x[j]).sum::<f64>() / k;
            let se =
                ((k - 1.) / k * leaves.iter().map(|x| (x[j] - center).powi(2)).sum::<f64>()).sqrt();
            assert!(se > 0. && se.is_finite());
            let (estimate, error) = if j == 2 {
                assert!((se - result.jackknife_se).abs() < 1e-12, "rep={rep}");
                (result.specific_heat_per_site, result.jackknife_se)
            } else {
                (point[j], se)
            };
            hits[j] += usize::from((estimate - truth[j]).abs() <= Z95 * error);
        }
        iid_hits += usize::from((point[1] - truth[1]).abs() <= Z95 * iid_variance.sqrt() / k);
        estimates.push(result.specific_heat_per_site);
        se2 += result.jackknife_se.powi(2);
    }
    let r = REPEATS as f64;
    let rho = lag.map(|x| x / (r * CHAINS as f64 / 2.));
    let mean = estimates.iter().sum::<f64>() / r;
    let sd = (estimates.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (r - 1.)).sqrt();
    let rms = (se2 / r).sqrt();
    eprintln!("C02 seed={SEED} repeats={REPEATS} K={CHAINS} truth={truth:?} rho1={rho:?} hits={hits:?} iid={iid_hits} empirical_sd={sd} rms_se={rms}");
    assert!(rho[1] > rho[0] + 0.3 && rho[1] > 0.65);
    assert_eq!(sectors, [0b11111; 4]);
    // Independent ensemble scatter estimates uncertainty without the production SE.
    for (j, target) in truth.into_iter().enumerate() {
        let stats = groups.each_ref().map(|group| {
            let avg = group.iter().map(|x| x[j]).sum::<f64>() / r;
            let error =
                (group.iter().map(|x| (x[j] - avg).powi(2)).sum::<f64>() / (r * (r - 1.))).sqrt();
            (avg, error)
        });
        for (g, (avg, error)) in stats.into_iter().enumerate() {
            assert!(
                (avg - target).abs() < 4. * error,
                "group={g} observable={j} avg={avg} error={error}"
            );
        }
        // Compare solvers at fixed initialization and starts at fixed solver.
        for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3)] {
            let (left, ea) = stats[a];
            let (right, eb) = stats[b];
            assert!(
                (left - right).abs() < 4. * ea.hypot(eb),
                "groups={a},{b} observable={j}"
            );
        }
    }
    for (j, count) in hits.into_iter().enumerate() {
        let (lo, hi) = wilson99(count);
        assert!(
            lo <= 0.95 && 0.95 <= hi,
            "observable={j} hits={count} Wilson99=[{lo},{hi}]"
        );
    }
    assert!(wilson99(iid_hits).1 < 0.95, "iid hits={iid_hits}");
}

// A constant onsite term changes the energy zero without changing any flip cost.
struct ShiftedIsing {
    model: IsingModel,
    shift: f64,
}

impl FromHamiltonianParams for ShiftedIsing {
    fn from_hamiltonian_params(params: &Params) -> Result<Self, CarloError> {
        Ok(Self {
            model: IsingModel::from_hamiltonian_params(params)?,
            shift: params.get("shift").unwrap(),
        })
    }
}

impl PairInteraction for ShiftedIsing {
    fn spin_dim(&self) -> usize {
        self.model.spin_dim()
    }
    fn coupling(&self) -> f64 {
        self.model.coupling()
    }
    fn bond_energy(&self, left: &[f64], right: &[f64], bond: &Bond) -> f64 {
        self.model.bond_energy(left, right, bond)
    }
    fn onsite_energy(&self, site: usize, _: &[f64]) -> f64 {
        if site == 0 {
            self.shift
        } else {
            0.
        }
    }
}

impl Initializable for ShiftedIsing {
    fn random_spin(&self, rng: &mut impl Rng) -> Spin {
        self.model.random_spin(rng)
    }
    fn ordered_spin(&self) -> Spin {
        self.model.ordered_spin()
    }
}

impl Proposable for ShiftedIsing {
    fn propose(&self, rng: &mut impl Rng) -> Spin {
        self.model.propose(rng)
    }
    fn propose_from(&self, current: &[f64], rng: &mut impl Rng) -> Spin {
        self.model.propose_from(current, rng)
    }
}

impl Measurable for ShiftedIsing {
    fn magnetization(&self, spins: &[f64]) -> f64 {
        self.model.magnetization(spins)
    }
}

type Chain = EnergyMomentsMC<ShiftedIsing, MetropolisCore>;

struct RecordEnergies<'a> {
    config: &'a RunConfig,
    samples: &'a mut Vec<f64>,
}

impl AdaptiveRunControl<Chain> for RecordEnergies<'_> {
    fn initial_phase(&self) -> RunPhase {
        if self.config.thermalization_sweeps == 0 {
            RunPhase::Measurement
        } else {
            RunPhase::Thermalization
        }
    }

    fn after_sweep(&mut self, mc: &Chain, ctx: &Context<Xoshiro256PlusPlus>) -> RunDecision {
        let moments = mc.observables.moments().unwrap();
        if ctx.phase() == RunPhase::Thermalization {
            assert_eq!(moments.count(), 0);
            return if ctx.sweep_count() < self.config.thermalization_sweeps {
                RunDecision::ContinueAdaptation
            } else {
                RunDecision::BeginProduction
            };
        }
        let system = &mc.system;
        let energy =
            mc.model
                .model
                .compute_total_energy(&system.spins, &system.lattice, system.beta);
        assert_eq!(system.energy, energy + mc.model.shift);
        self.samples.push(energy);
        assert_eq!(moments.count(), self.samples.len() as u64);
        if moments.count() >= self.config.measurement_sweeps {
            RunDecision::Stop
        } else {
            RunDecision::ContinueProduction
        }
    }
}

#[test]
fn scheduler_preserves_results_and_measures_shifted_production_including_tail() {
    let mut params = Params::new();
    params.set("L", 8usize);
    params.set("beta", 0.4);
    params.set("J", 1.0);
    for warmup in [0, 31] {
        let config = RunConfig {
            thermalization_sweeps: warmup,
            measurement_sweeps: 259,
            binsize: 16,
            base_seed: 20261226,
            ..Default::default()
        };
        let scheduler = Scheduler::new(RayonBackend::new(1), config.clone());
        let mut baseline = None;
        for shift in [0., 1099511627776., -1099511627776.] {
            params.set("shift", shift);
            let legacy = scheduler.run_one::<ClassicalMC<ShiftedIsing, MetropolisCore>>(&params);
            let mut samples = Vec::new();
            let (mc, results) = scheduler
                .run_controlled_with_state::<Chain, _>(
                    &params,
                    RecordEnergies {
                        config: &config,
                        samples: &mut samples,
                    },
                )
                .unwrap();
            assert_eq!(results.metadata().thermalization_sweeps, warmup);
            assert_eq!(results.metadata().measurement_sweeps, 259);
            for name in ["Energy", "E2", "Magnetization", "M2", "M4"] {
                let old = legacy.get(name).unwrap();
                let new = results.get(name).unwrap();
                assert_eq!(new.mean, old.mean);
                assert_eq!(new.n_bins, old.n_bins);
            }
            if let Some(reference) = &baseline {
                assert_eq!(&samples, reference);
            } else {
                baseline = Some(samples.clone());
            }
            let mean = samples.iter().sum::<f64>() / 259.;
            let variance = samples.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / 259.;
            assert!(variance > 0.);
            let mut merged = EnergyMoments::default();
            for chunk in samples.chunks(config.binsize) {
                let mut batch = EnergyMoments::default();
                for &e in chunk {
                    batch.push(shift + e).unwrap();
                }
                merged.merge(&batch).unwrap();
            }
            for moments in [mc.observables.moments().unwrap(), merged] {
                assert_eq!(moments.count(), 259);
                assert!((moments.mean().unwrap() - (shift + mean)).abs() < 1e-12);
                assert!(
                    (moments.specific_heat(0.4, 8).unwrap() - 0.16 * variance / 8.).abs() < 1e-13
                );
            }
            assert!((mc.specific_heat_per_site().unwrap() - 0.16 * variance / 8.).abs() < 1e-13);
        }
    }
}

#[test]
fn energy_origin_and_unequal_batches_preserve_specific_heat() {
    for offset in [0., 1073741824., -1073741824.] {
        let mut merged = EnergyMoments::default();
        let mut direct = EnergyMoments::default();
        let values = [1., 0., 1., 0., 0., 1., 0., 0., 0., 0.];
        for block in values.chunks(4) {
            let mut batch = EnergyMoments::default();
            for value in block {
                batch.push(offset + value).unwrap();
                direct.push(offset + value).unwrap();
            }
            merged.merge(&batch).unwrap();
        }
        merged.merge(&EnergyMoments::default()).unwrap();
        for result in [direct, merged] {
            assert_eq!(result.count(), 10);
            assert!((result.mean().unwrap() - (offset + 0.3)).abs() <= f64::EPSILON);
            assert!((result.specific_heat(2., 8).unwrap() - 0.105).abs() < 1e-14);
        }
    }
}

fn restored(record: EnergyChainRecord) -> EnergyChainRecord {
    let json = record.to_json().unwrap();
    let copy = EnergyChainRecord::from_json(&json).unwrap();
    assert_eq!(copy, record);
    assert_eq!(copy.to_json().unwrap(), json);
    copy
}

#[test]
fn scheduler_chains_match_delete_one_on_raw_production_samples() {
    for shift in [0., 1099511627776., -1099511627776.] {
        let mut params = Params::new();
        params.set("L", 8usize);
        params.set("beta", 0.4);
        params.set("J", 1.0);
        params.set("shift", shift);
        let mut records = Vec::new();
        let mut raw = Vec::new();
        for id in 0..3u64 {
            let config = RunConfig {
                thermalization_sweeps: 13,
                measurement_sweeps: 131,
                binsize: 16,
                base_seed: 20261226 + id,
                ..Default::default()
            };
            let mut samples = Vec::new();
            let (mc, _) = Scheduler::new(RayonBackend::new(1), config.clone())
                .run_controlled_with_state::<Chain, _>(
                    &params,
                    RecordEnergies {
                        config: &config,
                        samples: &mut samples,
                    },
                )
                .unwrap();
            let record = restored(mc.energy_chain_record(id).unwrap());
            assert_eq!(
                (record.chain_id(), record.beta(), record.n_sites()),
                (id, 0.4, 8)
            );
            assert_eq!(record.moments().count(), 131);
            records.push(record);
            raw.push(samples);
        }
        let heat = |omit: usize| {
            let values: Vec<_> = raw
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != omit)
                .flat_map(|(_, v)| v.iter().copied())
                .collect();
            let n = values.len() as f64;
            let mean = values.iter().sum::<f64>() / n;
            values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n * 0.16 / 8.
        };
        let full = heat(3);
        let leaves: Vec<_> = (0..3).map(heat).collect();
        let center = leaves.iter().sum::<f64>() / 3.;
        let se = (2. / 3. * leaves.iter().map(|x| (x - center).powi(2)).sum::<f64>()).sqrt();
        let result = EnergyChainSummary::from_records(&records).unwrap();
        assert_eq!(result.moments.count(), 393);
        assert!(se > 0.);
        assert!((result.specific_heat_per_site - full).abs() < 1e-13);
        assert!((result.jackknife_se - se).abs() < 1e-13);
    }
}

#[test]
fn persisted_tasks_restore_real_chains_and_equal_weight_delete_one() {
    for shift in [0., 1099511627776., -1099511627776.] {
        let mut raw = Vec::new();
        let mut saved = Vec::new();
        for (id, lengths) in [[11, 23, 1], [37, 3, 61], [1, 73, 129]]
            .into_iter()
            .enumerate()
        {
            let model = ShiftedIsing {
                model: IsingModel::new(1.),
                shift,
            };
            let mut system = System::new(build_chain(8, true), 1, 1., 0.4);
            system.recompute_energy(&model);
            let mut mc = ClassicalMC::with_observables(
                system,
                model,
                MetropolisCore::new(),
                WithEnergyMoments::new(DefaultObservableSet::new()),
            );
            let mut ctx =
                Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(321 + id as u64), 0, 8);
            for _ in 0..32 {
                mc.sweep(&mut ctx);
            }
            let mut samples = Vec::new();
            for (task, length) in lengths.into_iter().enumerate() {
                let start = samples.len() as u64;
                for _ in 0..length {
                    mc.sweep(&mut ctx);
                    mc.measure(&mut ctx);
                    let s = &mc.system;
                    let energy = mc
                        .model
                        .model
                        .compute_total_energy(&s.spins, &s.lattice, s.beta);
                    assert_eq!(s.energy, shift + energy);
                    samples.push(energy);
                }
                let batch = mc.observables.take_batch().unwrap();
                let record =
                    EnergyChainRecord::new(id as u64, mc.system.beta, mc.system.n_sites(), batch)
                        .unwrap();
                let segment = EnergyChainSegment::new(task as u64, start, record).unwrap();
                assert_eq!(
                    (segment.task_id(), segment.start(), segment.end()),
                    (task as u64, start, samples.len() as u64)
                );
                let json = segment.to_json().unwrap();
                assert_eq!(EnergyChainSegment::from_json(&json), Some(segment));
                saved.push(json);
            }
            raw.push(samples);
        }
        let mut segments: Vec<_> = saved
            .iter()
            .map(|s| EnergyChainSegment::from_json(s).unwrap())
            .collect();
        segments.sort_by_key(|s| s.task_id());
        let prefix = EnergyChainSegment::restore(&segments[..3]).unwrap();
        assert_eq!(
            prefix
                .iter()
                .map(|r| r.moments().count())
                .collect::<Vec<_>>(),
            [11, 37, 1]
        );
        let records = EnergyChainSegment::restore(&segments).unwrap();
        assert_eq!(records.len(), raw.len());
        for (record, samples) in records.iter().zip(&raw) {
            let n = samples.len() as f64;
            let mean = samples.iter().sum::<f64>() / n;
            let var = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
            let m = record.moments();
            assert_eq!(m.count(), samples.len() as u64);
            assert!((m.mean().unwrap() - (shift + mean)).abs() < 1e-12);
            assert!((m.specific_heat(0.4, 8).unwrap() - var * 0.16 / 8.).abs() < 1e-13);
        }
        // Independent two-pass calculation giving each retained chain unit mass.
        let heat = |omit: usize| {
            let kept: Vec<_> = raw
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != omit)
                .map(|(_, v)| v)
                .collect();
            let k = kept.len() as f64;
            let mean = kept
                .iter()
                .map(|v| v.iter().sum::<f64>() / v.len() as f64)
                .sum::<f64>()
                / k;
            kept.iter()
                .map(|v| v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64)
                .sum::<f64>()
                / k
                * 0.16
                / 8.
        };
        let full = heat(3);
        let leaves: Vec<_> = (0..3).map(heat).collect();
        let center = leaves.iter().sum::<f64>() / 3.;
        let se = (2. / 3. * leaves.iter().map(|x| (x - center).powi(2)).sum::<f64>()).sqrt();
        let result = EnergyChainSummary::equal_chain_weight(&records).unwrap();
        assert!(se > 0.);
        assert!((result.specific_heat_per_site - full).abs() < 1e-13);
        assert!((result.jackknife_se - se).abs() < 1e-13);
    }
}

#[test]
fn segments_reject_invalid_ranges_parameters_and_false_replicates() {
    let mut m = EnergyMoments::default();
    m.push(1.).unwrap();
    m.push(3.).unwrap();
    let record = EnergyChainRecord::new(7, 1., 8, m).unwrap();
    let a = EnergyChainSegment::new(10, 0, record).unwrap();
    assert!(EnergyChainSegment::new(10, u64::MAX - 1, record).is_none());
    assert!(EnergyChainSegment::restore(&[]).is_none());
    for start in [0, 1, 3] {
        let b = EnergyChainSegment::new(11, start, record).unwrap();
        assert!(EnergyChainSegment::restore(&[a, b]).is_none());
    }
    let b = EnergyChainSegment::new(11, 2, record).unwrap();
    for group in [vec![a, a], vec![b, a], vec![b]] {
        assert!(EnergyChainSegment::restore(&group).is_none());
    }
    let single = EnergyChainSegment::restore(&[a, b]).unwrap();
    assert_eq!(single.len(), 1);
    assert!(EnergyChainSummary::equal_chain_weight(&single).is_none());
    assert!(EnergyChainSummary::equal_chain_weight(&[record, record]).is_none());
    for (beta, sites) in [(1. + f64::EPSILON, 8), (1., 9)] {
        for (chain, start) in [(7, 2), (8, 0)] {
            let other = EnergyChainRecord::new(chain, beta, sites, m).unwrap();
            let bad = EnergyChainSegment::new(11, start, other).unwrap();
            assert!(EnergyChainSegment::restore(&[a, bad]).is_none());
            assert!(EnergyChainSummary::equal_chain_weight(&[record, other]).is_none());
        }
    }
    let data: serde_json::Value = serde_json::from_str(&a.to_json().unwrap()).unwrap();
    for (key, value) in [
        ("version", 2),
        ("end", 0),
        ("end", 3),
        ("start", u64::MAX),
        ("extra", 1),
    ] {
        let mut bad = data.clone();
        bad[key] = value.into();
        assert!(EnergyChainSegment::from_json(&bad.to_string()).is_none());
    }
    let mut bad = data;
    bad["record"]["m2"] = f64::NAN.to_bits().into();
    assert!(EnergyChainSegment::from_json(&bad.to_string()).is_none());
    assert!(EnergyChainSegment::from_json("{}").is_none());
}

#[test]
fn unequal_chains_use_sample_weighted_pseudovalues() {
    for shift in [0., 1099511627776., -1099511627776.] {
        // [0], [1,1], [3,3,3]. beta²/sites = 1. All variance is between chains.
        let records = [(1, 0.), (2, 1.), (3, 3.)].map(|(n, x)| {
            let mut m = EnergyMoments::default();
            for _ in 0..n {
                m.push(shift + x).unwrap();
            }
            restored(EnergyChainRecord::new(n, 2., 4, m).unwrap())
        });
        // Equal mass on 0, 1, 3 gives delete-one variances 1, 9/4, 1/4.
        let equal = EnergyChainSummary::equal_chain_weight(&records).unwrap();
        assert!((equal.specific_heat_per_site - 14. / 9.).abs() < 1e-14);
        assert!((equal.jackknife_se - 7. / 6.).abs() < 1e-14);
        let result = EnergyChainSummary::from_records(&records).unwrap();
        assert_eq!(result.moments.count(), 6);
        assert!((result.moments.mean().unwrap() - (shift + 11. / 6.)).abs() < 1e-14);
        let full: f64 = 53. / 36.;
        let a = 6. * full - 5. * 24. / 25.;
        let b = 3. * full - 2. * 27. / 16.;
        let c = 2. * full - 2. / 9.;
        let center = (a + 2. * b + 3. * c) / 6.;
        let se = (((a - center).powi(2) + 2. * (b - center).powi(2) + 3. * (c - center).powi(2))
            / 12.)
            .sqrt();
        assert!((result.specific_heat_per_site - full).abs() < 1e-14);
        assert!((result.jackknife_se - se).abs() < 1e-14);
    }
}

#[test]
fn chain_records_reject_invalid_snapshots_and_groups() {
    let mut m = EnergyMoments::default();
    assert!(EnergyChainRecord::new(0, 1., 1, m).is_none());
    m.push(-0.).unwrap();
    for beta in [-1., f64::NAN, f64::INFINITY] {
        assert!(EnergyChainRecord::new(0, beta, 1, m).is_none());
    }
    assert!(EnergyChainRecord::new(0, 1., 0, m).is_none());
    let a = restored(EnergyChainRecord::new(0, 1., 1, m).unwrap());
    for group in [
        vec![],
        vec![a],
        vec![a, a],
        vec![
            a,
            EnergyChainRecord::new(1, 1. + f64::EPSILON, 1, m).unwrap(),
        ],
        vec![a, EnergyChainRecord::new(1, 1., 2, m).unwrap()],
    ] {
        assert!(EnergyChainSummary::from_records(&group).is_none());
    }
    let json = a.to_json().unwrap();
    let data: serde_json::Value = serde_json::from_str(&json).unwrap();
    for (field, bits) in [
        ("beta", f64::NAN.to_bits()),
        ("n_sites", 0),
        ("count", 0),
        ("origin", f64::INFINITY.to_bits()),
        ("offset", 1f64.to_bits()),
        ("m2", (-1f64).to_bits()),
        ("m2", 1f64.to_bits()),
        ("m2", f64::NAN.to_bits()),
    ] {
        let mut bad = data.clone();
        bad[field] = bits.into();
        assert!(EnergyChainRecord::from_json(&bad.to_string()).is_none());
    }
    let mut huge = data;
    huge["count"] = u64::MAX.into();
    huge["chain_id"] = 1.into();
    let large = EnergyChainRecord::from_json(&huge.to_string()).unwrap();
    assert!(EnergyChainSummary::from_records(&[a, large]).is_none());
    assert!(EnergyChainRecord::from_json("{}").is_none());
    assert!(EnergyChainRecord::from_json("[").is_none());
}

#[test]
fn reject_ambiguous_or_impossible_persisted_moments() {
    let mut m = EnergyMoments::default();
    m.push(0.).unwrap();
    m.push(2.).unwrap();
    let record = EnergyChainRecord::new(u64::MAX, 1., 1, m).unwrap();
    let json = record.to_json().unwrap();
    let segment = EnergyChainSegment::new(1, 0, record)
        .unwrap()
        .to_json()
        .unwrap();
    assert!(EnergyChainSegment::from_json(&segment.replacen('{', "{\"start\":7,", 1)).is_none());
    // Even escaped duplicates must be caught before a JSON map overwrites them.
    let duplicate = |s: &str| s.replace("\"count\":", r#""cou\u006et":3,"count":"#);
    assert!(EnergyChainRecord::from_json(&duplicate(&json)).is_none());
    assert!(EnergyChainSegment::from_json(&duplicate(&segment)).is_none());
    assert!(EnergyChainRecord::from_json("[1,0,0,1,1,0,0,0]").is_none());
    let data: serde_json::Value = serde_json::from_str(&json).unwrap();
    for (count, m2) in [(2, 0_f64), (2, 1.), (2, 4.), (3, 1.25)] {
        let mut bad = data.clone();
        bad["count"] = count.into();
        bad["m2"] = m2.to_bits().into();
        assert!(EnergyChainRecord::from_json(&bad.to_string()).is_none());
        let mut outer: serde_json::Value = serde_json::from_str(&segment).unwrap();
        outer["record"] = bad;
        outer["end"] = count.into();
        assert!(EnergyChainSegment::from_json(&outer.to_string()).is_none());
    }
}

#[test]
fn reject_rounded_subnormal_spread_atomically_and_on_restore() {
    let beta = 2_f64.powi(537);
    let gap = 1.5 * 2_f64.powi(-537);
    // True M2 is 1.125 units of 2^-1074. Rounding to one gives C = 0.5.
    assert_eq!((gap * beta / 2.).powi(2), 0.5625);
    let singleton = |x| {
        let mut m = EnergyMoments::default();
        m.push(x).unwrap();
        m
    };
    for (x, y) in [(0., gap), (gap, 0.)] {
        let saved = singleton(x);
        let mut batch = saved;
        assert_eq!(batch.push(y), None);
        assert_eq!(batch, saved);
        assert_eq!(batch.merge(&singleton(y)), None);
        assert_eq!(batch, saved);
    }

    let mut exact = singleton(0.);
    exact.merge(&singleton(2_f64.powi(-536))).unwrap();
    assert_eq!(exact.specific_heat(beta, 1), Some(1.));
    let record = EnergyChainRecord::new(1, beta, 1, exact).unwrap();
    let segment = EnergyChainSegment::new(2, 0, record).unwrap();
    let json = segment.to_json().unwrap();
    assert_eq!(EnergyChainSegment::from_json(&json), Some(segment));
    let mut wire: serde_json::Value = serde_json::from_str(&json).unwrap();
    for offset in [gap / 2., 2_f64.powi(-537)] {
        wire["record"]["offset"] = offset.to_bits().into();
        wire["record"]["m2"] = 1_u64.into();
        assert!(EnergyChainRecord::from_json(&wire["record"].to_string()).is_none());
        assert!(EnergyChainSegment::from_json(&wire.to_string()).is_none());
    }
    // Exact additions remain usable in memory. V1 lacks the sample history
    // to verify a subnormal sum for more than two observations.
    let mut doubled = exact;
    doubled.merge(&exact).unwrap();
    assert_eq!(doubled.specific_heat(beta, 1), Some(1.));
    assert!(EnergyChainRecord::new(1, beta, 1, doubled).is_none());
    wire["record"]["count"] = 4.into();
    wire["record"]["m2"] = 4.into();
    wire["end"] = 4.into();
    assert!(EnergyChainSegment::from_json(&wire.to_string()).is_none());
    // A pre-existing nonzero M2 must not mask a lost increment.
    let mut batch = exact;
    assert_eq!(batch.push(0.), None);
    assert_eq!(batch, exact);
    assert_eq!(batch.merge(&singleton(0.)), None);
    assert_eq!(batch, exact);
}

#[test]
fn extreme_scales_do_not_silently_erase_variance_or_uncertainty() {
    let mut m = EnergyMoments::default();
    m.push(0.).unwrap();
    let saved = m;
    assert!(m.push(1e-200).is_none());
    assert_eq!(m, saved);
    // M2 = 2^-1073. Dividing by sites before scaling by beta loses it.
    m.push(2_f64.powi(-536)).unwrap();
    assert_eq!(m.specific_heat(2_f64.powi(538), 4), Some(1.));
    for beta in [1e-100, 1e100] {
        let mut pair = saved;
        pair.push(2.).unwrap();
        let records = [saved, pair].map(|x| EnergyChainRecord::new(x.count(), beta, 1, x).unwrap());
        let equal = EnergyChainSummary::equal_chain_weight(&records).unwrap();
        assert!((equal.jackknife_se / (beta * beta) - 0.5).abs() < 1e-14);
        let pooled = EnergyChainSummary::from_records(&records).unwrap();
        assert!((pooled.jackknife_se / (beta * beta) - 2_f64.sqrt() * 2. / 9.).abs() < 1e-14);
    }
}

#[test]
fn invalid_moments_do_not_change_batch() {
    let mut batch = EnergyMoments::default();
    assert!(batch.specific_heat(1., 1).is_none());
    batch.push(f64::MAX).unwrap();
    let saved = batch;
    for value in [f64::NAN, f64::INFINITY, -f64::MAX] {
        assert!(batch.push(value).is_none());
        assert_eq!(batch, saved);
    }
    assert!(batch.specific_heat(-1., 1).is_none());
    assert!(batch.specific_heat(1., 0).is_none());
    assert_eq!(batch.specific_heat(1., 1), Some(0.));
}

#[test]
fn ising_measurements_match_explicit_energy_variance() {
    let model = IsingModel::new(1.);
    let mut system = System::new(build_chain(6, true), 1, 1., 0.4);
    system.recompute_energy(&model);
    let mut mc = ClassicalMC::with_observables(
        system,
        model,
        MetropolisCore::new(),
        WithEnergyMoments::new(DefaultObservableSet::new()),
    );
    let mut ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(20261226), 0, 8);
    let mut samples = vec![];
    for i in 0..288 {
        mc.sweep(&mut ctx);
        if i >= 32 {
            mc.measure(&mut ctx);
            samples.push(mc.system.energy);
        }
    }
    let mean = samples.iter().sum::<f64>() / 256.;
    let variance = samples.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / 256.;
    let moments = mc.observables.moments().unwrap();
    assert_eq!(moments.count(), 256);
    assert_eq!(mc.observables.take_batch(), Some(moments));
    assert_eq!(mc.observables.moments(), Some(EnergyMoments::default()));
    mc.measure(&mut ctx);
    let last = mc.observables.take_batch().unwrap();
    assert_eq!(last.count(), 1);
    assert_eq!(last.mean(), Some(mc.system.energy));
    assert!(variance > 0.);
    assert!((moments.specific_heat(0.4, 6).unwrap() - 0.16 * variance / 6.).abs() < 1e-13);
}
