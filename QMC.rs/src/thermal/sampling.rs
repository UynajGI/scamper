use super::chain::Chain;
use super::*;
use carlo_rs::evaluable::paired_ratio;
use carlo_rs::{Context, MonteCarlo, RngPhase, RngStreamKey, Run, RunConfig, RunId, TaskId};
use rand_xoshiro::Xoshiro256PlusPlus as Rng;
use std::path::Path;

struct Walker<'a> {
    chain: Chain,
    plan: &'a Plan,
    integration_rng: Rng,
    updates: (u64, u64),
    sample: Option<Outcome<Sample>>,
}

impl MonteCarlo for Walker<'_> {
    type Rng = Rng;
    fn sweep(&mut self, ctx: &mut Context<Rng>) {
        self.updates = self.chain.sweep(&mut ctx.rng);
    }
    fn measure(&mut self, _ctx: &mut Context<Rng>) {
        self.sample = Some(self.chain.measure(self.plan, &mut self.integration_rng));
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    pub version: String,
    pub checkpoint: String,
    pub estimator: String,
    pub rng: String,
    pub update_seed: u64,
    pub integration_seed: u64,
    pub requested_backend: String,
    pub operations: BTreeMap<String, carlo_rs::extension::Implementation>,
    pub ensemble: String,
    pub units: String,
    pub weighting: String,
}

impl Provenance {
    fn new(sampling: Sampling) -> Self {
        let key = RngStreamKey::new(sampling.seed);
        let operations = ["update", "measure", "paired_jackknife"]
            .into_iter()
            .map(|op| {
                (
                    op.to_owned(),
                    carlo_rs::extension::Implementation {
                        name: op.to_owned(),
                        device: "cpu".into(),
                        precision: "f64".into(),
                        workers: 1,
                    },
                )
            })
            .collect();
        Self {
            version: env!("CARGO_PKG_VERSION").into(),
            checkpoint: "thermal-replay-v1".into(),
            estimator: "thermal-v1".into(),
            rng: "Carlo RngStreamKey, Xoshiro256PlusPlus".into(),
            update_seed: key.seed(),
            integration_seed: key.with_phase(RngPhase::Measurement).seed(),
            requested_backend: "cpu".into(),
            operations,
            ensemble: "grand canonical".into(),
            units: "k_B=hbar=1, beta and tau in inverse energy, occupations dimensionless".into(),
            weighting: "sum(sign * estimator) / sum(sign), paired delete-one-bin jackknife".into(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sampling {
    pub seed: u64,
    pub warmup: usize,
    pub bins: usize,
    pub bin_size: usize,
}

impl Sampling {
    fn count(self) -> Outcome<usize> {
        if self.bins < 2 || self.bin_size == 0 {
            return Err("require at least two nonempty bins".into());
        }
        self.bins
            .checked_mul(self.bin_size)
            .filter(|n| self.warmup.checked_add(*n).is_some())
            .ok_or_else(|| "sweep count overflow".into())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub sweep: usize,
    pub accepted: u64,
    pub proposed: u64,
    pub sample: Sample,
    pub custom: BTreeMap<String, f64>,
}

impl Record {
    fn value(&self, name: &str) -> Outcome<f64> {
        let sample = &self.sample;
        let value = match name {
            "density" => Some(sample.density),
            "double_occupancy" => Some(sample.double_occupancy),
            "energy_per_site" => sample.energy_per_site,
            _ => self.custom.get(name).copied().or_else(|| {
                let i = name
                    .strip_prefix("green[")?
                    .strip_suffix(']')?
                    .parse::<usize>()
                    .ok()?;
                sample.green.get(i).copied()
            }),
        };
        value
            .filter(|v| v.is_finite())
            .ok_or_else(|| format!("missing or nonfinite {name} at sweep {}", self.sweep))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Archive {
    pub plan: Plan,
    pub provenance: Provenance,
    pub sampling: Sampling,
    pub records: Vec<Record>,
    pub resumed_at: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Estimate {
    pub mean: f64,
    pub standard_error: f64,
    pub average_sign: f64,
    pub sign_error: f64,
    pub signed_mean: f64,
    pub numerator_sign_covariance: f64,
    pub samples: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Comparison {
    pub model: String,
    pub physical: Hamiltonian,
    pub grid: Option<Grid>,
    pub parameters: [Parameters; 2],
    pub origins: [Origin; 2],
    pub sampling: [Sampling; 2],
    pub sources: [Provenance; 2],
    pub observable: String,
    pub left: Estimate,
    pub right: Estimate,
    pub difference: f64,
    pub independent_error: f64,
    pub delta_tau: [Option<f64>; 2],
}

impl Study {
    pub fn run(&self, solver: Solver, sampling: Sampling) -> Outcome<Archive> {
        self.run_on(solver, solver.update(), "cpu", sampling)
    }

    pub fn run_on(
        &self,
        solver: Solver,
        update: Update,
        backend: &str,
        sampling: Sampling,
    ) -> Outcome<Archive> {
        let plan = self.plan_on(solver, update, backend)?;
        self.execute(plan, sampling, None)
    }

    pub fn scan<'a>(
        points: impl IntoIterator<Item = (&'a Self, Solver, Sampling)>,
    ) -> Outcome<Vec<Archive>> {
        let points: Vec<_> = points.into_iter().collect();
        for (index, (study, solver, sampling)) in points.iter().enumerate() {
            sampling
                .count()
                .and_then(|_| study.compatibility(*solver, solver.update()))
                .map_err(|reason| format!("scan point {index}: {reason}"))?;
        }
        points
            .into_iter()
            .enumerate()
            .map(|(index, (study, solver, sampling))| {
                study
                    .run(solver, sampling)
                    .map_err(|reason| format!("scan point {index}: {reason}"))
            })
            .collect()
    }

    pub fn resume(&self, archive: &Archive, additional_bins: usize) -> Outcome<Archive> {
        self.resume_with(archive, archive.plan.parameters.solver, additional_bins)
    }

    pub fn resume_with(
        &self,
        archive: &Archive,
        solver: Solver,
        additional_bins: usize,
    ) -> Outcome<Archive> {
        let p = &archive.plan.parameters;
        if solver != p.solver {
            return Err(format!(
                "checkpoint requires {:?}, requested {solver:?}",
                p.solver
            ));
        }
        let plan = self.compatibility(p.solver, p.update)?;
        if archive.plan != plan {
            return Err("checkpoint physical inputs, effective parameters, grid or observable definitions changed".into());
        }
        archive.validate()?;
        let mut sampling = archive.sampling;
        sampling.bins = sampling
            .bins
            .checked_add(additional_bins)
            .ok_or("bin count overflow")?;
        self.execute(plan, sampling, Some(archive))
    }

    fn execute(
        &self,
        plan: Plan,
        sampling: Sampling,
        history: Option<&Archive>,
    ) -> Outcome<Archive> {
        let count = sampling.count()?;
        let key = RngStreamKey::new(sampling.seed);
        let mut rng: Rng = key.seeded();
        let walker = Walker {
            chain: Chain::new(&plan, &mut rng)?,
            plan: &plan,
            integration_rng: key.with_phase(RngPhase::Measurement).seeded(),
            updates: (0, 0),
            sample: None,
        };
        let config = RunConfig {
            thermalization_sweeps: sampling.warmup as u64,
            measurement_sweeps: count as u64,
            binsize: sampling.bin_size,
            base_seed: sampling.seed,
            ..RunConfig::default()
        };
        let ctx = Context::new_with_binsize(rng, config.thermalization_sweeps, config.binsize);
        let mut run = Run::from_parts(ctx, walker, TaskId::new(0), RunId::new(0), config);
        run.try_run(sampling.warmup as u64).map_err(text)?;
        let mut records = Vec::new();
        records.try_reserve_exact(count).map_err(text)?;
        // Deterministic replay reconstructs all private solver caches without serializing an ABI.
        for index in 0..count {
            let sweep = sampling.warmup + index + 1;
            run.try_step().map_err(text)?;
            let (accepted, proposed) = run.mc().updates;
            let sample = run
                .mc_mut()
                .sample
                .take()
                .ok_or("missing Carlo measurement")?
                .map_err(|reason| format!("sweep {sweep}: {reason}"))?;
            let mut custom = BTreeMap::new();
            for obs in &self.custom {
                let value = obs
                    .measure(&sample)
                    .map_err(|reason| format!("{} at sweep {sweep}: {reason}", obs.name()))?;
                custom.insert(obs.name().to_owned(), value);
            }
            let row = Record {
                sweep,
                accepted,
                proposed,
                sample,
                custom,
            };
            for name in plan.observables.keys() {
                row.value(name)?;
            }
            if let Some(old) = history.and_then(|a| a.records.get(index)) {
                if old != &row {
                    return Err(format!("checkpoint replay mismatch at sweep {sweep}"));
                }
            }
            records.push(row);
        }
        let mut resumed_at = Vec::new();
        if let Some(old) = history {
            resumed_at.clone_from(&old.resumed_at);
            resumed_at.push(old.records.len());
        }
        Ok(Archive {
            provenance: Provenance::new(sampling),
            plan,
            sampling,
            records,
            resumed_at,
        })
    }
}

impl Archive {
    pub fn save(&self, path: impl AsRef<Path>) -> Outcome<()> {
        self.validate()?;
        let path = path.as_ref();
        let target = if path.parent() == Some(Path::new("")) {
            Path::new(".").join(path)
        } else {
            path.to_owned()
        };
        carlo_rs::job::scan::publish(&target, &serde_json::to_value(self).map_err(text)?)
            .map_err(text)
    }
    pub fn load(path: impl AsRef<Path>) -> Outcome<Self> {
        let archive: Self = serde_json::from_reader(std::io::BufReader::new(
            std::fs::File::open(path).map_err(text)?,
        ))
        .map_err(text)?;
        archive.validate()?;
        Ok(archive)
    }
    pub fn validate(&self) -> Outcome<()> {
        if self.provenance != Provenance::new(self.sampling) {
            return Err("checkpoint schema, version, backend or random stream mismatch".into());
        }
        let p = &self.plan.parameters;
        let mut study = Study::new(self.plan.model.clone(), &self.plan.physical)?;
        study.grid = self.plan.grid.clone();
        let baseline = study.compatibility(p.solver, p.update)?;
        if p != &baseline.parameters
            || baseline.representation != self.plan.representation
            || baseline.error_sources != self.plan.error_sources
            || baseline
                .observables
                .iter()
                .any(|(k, v)| self.plan.observables.get(k) != Some(v))
        {
            return Err("invalid effective parameters or estimator definition".into());
        }

        if self.records.len() != self.sampling.count()?
            || self.records.iter().enumerate().any(|(i, r)| {
                r.sweep != self.sampling.warmup + i + 1
                    || r.sample.sign.abs() != 1.0
                    || r.accepted > r.proposed
                    || r.proposed == 0
                    || r.sample.green.len() != self.plan.grid.as_ref().map_or(0, Grid::len)
            })
        {
            return Err(
                "inconsistent checkpoint coordinates, sign, grid or update counters".into(),
            );
        }
        let custom: Vec<_> = self
            .plan
            .observables
            .keys()
            .filter(|k| !baseline.observables.contains_key(*k))
            .collect();
        for record in &self.records {
            let sample = &record.sample;
            let times = &sample.measurement_times;
            let valid = match &self.plan.grid {
                None => times.is_empty(),
                Some(Grid::Points(x)) => times == x,
                Some(Grid::BinEdges(edges)) => {
                    times.len() == sample.green.len()
                        && times
                            .iter()
                            .zip(edges.windows(2))
                            .all(|(&t, w)| w[0] < t && t < w[1])
                }
            };
            if !valid
                || record.custom.len() != custom.len()
                || custom.iter().any(|k| !record.custom.contains_key(*k))
            {
                return Err(format!(
                    "measurement coordinates or observable set changed at sweep {}",
                    record.sweep
                ));
            }
            if !sample.raw_density.is_finite()
                || !sample.raw_double.is_finite()
                || sample.raw_energy.is_some_and(|x| !x.is_finite())
                || sample.energy_per_site.is_some() != p.effective_mu.is_some()
                || sample.raw_energy.is_some() != p.effective_mu.is_some()
                || sample.order.is_none() != matches!(p.solver, Solver::Dqmc { .. })
            {
                return Err(format!("invalid raw estimator at sweep {}", record.sweep));
            }
            for name in self.plan.observables.keys() {
                record.value(name)?;
            }
        }
        if self.resumed_at.windows(2).any(|v| v[0] > v[1])
            || self
                .resumed_at
                .iter()
                .any(|&v| v > self.records.len() || v % self.sampling.bin_size != 0)
        {
            return Err("invalid checkpoint history boundary".into());
        }
        Ok(())
    }

    pub fn estimate(&self, name: &str) -> Outcome<Estimate> {
        self.validate()?;
        if !self.plan.observables.contains_key(name) {
            return Err(format!("unregistered observable {name}"));
        }
        let mut bins = Vec::with_capacity(self.sampling.bins);
        for chunk in self.records.chunks_exact(self.sampling.bin_size) {
            let mut num = 0.0;
            let mut den = 0.0;
            for row in chunk {
                num += row.sample.sign * row.value(name)?;
                den += row.sample.sign;
            }
            let size = chunk.len() as f64;
            bins.push([num / size, 0.0, den / size, 0.0]);
        }
        let ratio =
            paired_ratio(&bins, 0.0).map_err(|e| format!("{name} sign denominator: {e}"))?;
        let sign = ratio.denominator[0];
        if sign.abs() <= ratio.denominator_error {
            return Err(format!(
                "{name} unresolved average sign {sign} +/- {}",
                ratio.denominator_error
            ));
        }
        let n = bins.len() as f64;
        let signed_mean = bins.iter().map(|x| x[0]).sum::<f64>() / n;
        let covariance = bins
            .iter()
            .map(|x| (x[0] - signed_mean) * (x[2] - sign))
            .sum::<f64>()
            / (n * (n - 1.0));
        let standard_error = ratio.covariance[0][0].sqrt();
        if ![
            ratio.mean[0],
            standard_error,
            sign,
            ratio.denominator_error,
            signed_mean,
            covariance,
        ]
        .iter()
        .all(|x| x.is_finite())
        {
            return Err(format!("nonfinite ratio statistics for {name}"));
        }
        Ok(Estimate {
            mean: ratio.mean[0],
            standard_error,
            average_sign: sign,
            sign_error: ratio.denominator_error,
            signed_mean,
            numerator_sign_covariance: covariance,
            samples: self.records.len(),
        })
    }

    pub fn compare(&self, other: &Self, name: &str) -> Outcome<Comparison> {
        if self.plan.physical != other.plan.physical || self.plan.model != other.plan.model {
            return Err("physical model or parameters differ".into());
        }
        if self.plan.grid != other.plan.grid {
            if let (Some(Grid::BinEdges(a)), Some(Grid::BinEdges(b))) =
                (&self.plan.grid, &other.plan.grid)
            {
                if let Some((i, (x, y))) = a
                    .windows(2)
                    .zip(b.windows(2))
                    .enumerate()
                    .find(|(_, (x, y))| x != y)
                {
                    return Err(format!("Green bin {i} boundaries differ: {x:?} vs {y:?}"));
                }
                return Err("Green bin counts differ".into());
            }
            return Err("Green point coordinates or point/bin definitions differ".into());
        }
        if self.sampling.seed == other.sampling.seed {
            return Err("independent error requires distinct random streams".into());
        }
        if self.plan.parameters.update == other.plan.parameters.update {
            return Err("cross-solver comparison requires independent kernels".into());
        }
        if self
            .records
            .first()
            .is_some_and(|r| r.custom.contains_key(name))
            && self.plan.observables.get(name) != other.plan.observables.get(name)
        {
            return Err(format!("observable definitions differ for {name}"));
        }
        let left = self.estimate(name)?;
        let right = other.estimate(name)?;
        Ok(Comparison {
            model: self.plan.model.clone(),
            physical: self.plan.physical.clone(),
            grid: self.plan.grid.clone(),
            parameters: [self.plan.parameters.clone(), other.plan.parameters.clone()],
            origins: [
                self.plan.observables[name].clone(),
                other.plan.observables[name].clone(),
            ],
            sampling: [self.sampling, other.sampling],
            sources: [self.provenance.clone(), other.provenance.clone()],
            observable: name.to_owned(),
            difference: left.mean - right.mean,
            independent_error: left.standard_error.hypot(right.standard_error),
            left,
            right,
            delta_tau: [
                self.plan.parameters.delta_tau,
                other.plan.parameters.delta_tau,
            ],
        })
    }
}
