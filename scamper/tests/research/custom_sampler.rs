use std::path::Path;

use scamper::carlo_rs::output::archive::{
    append, read, Format, Observable, Retention, Segment, Stream,
};
use scamper::carlo_rs::output::reanalyze::{analyze, Analysis, Config, Method, Tail};
use scamper::carlo_rs::{
    accept_log_probability, AdaptiveRunControl, Backend, CarloError, Context, FromParams,
    MonteCarlo, Params, RayonBackend, RunConfig, RunDecision, Scheduler,
};

use crate::capabilities::CAPS;
use crate::Fallible;

const WARMUP: u64 = 32;
const COUNT: u64 = 4096;
const SEED: u64 = 122933;

fn check_rejections(scheduler: &Scheduler<RayonBackend>, valid: &Params) -> Fallible<()> {
    for (key, value, expected) in [
        ("measurements", "Occupation,Spin,Flux", "Flux"),
        ("resume", "true", "checkpoint"),
    ] {
        let mut request = valid.clone();
        request.set(key, value);
        match scheduler.try_run_one::<TwoLevel>(&request) {
            Err(CarloError::InvalidConfig { field, reason })
                if field == key && reason.contains(expected) => {}
            Err(error) => return Err(error.into()),
            Ok(_) => return Err(format!("accepted unsupported {key}={value}").into()),
        }
    }
    Ok(())
}

fn check_statistics(s: &Segment, a: &Analysis) -> Fallible<()> {
    let x = &s.samples["Occupation"];
    let y = &s.samples["Spin"];
    let meta = s.results.metadata();
    assert_eq!(meta.base_seed, SEED);
    assert_eq!(meta.thermalization_sweeps, WARMUP);
    assert_eq!(meta.measurement_sweeps, COUNT);
    assert_eq!(x.len(), COUNT as usize);
    assert_eq!(y.len(), x.len());
    for (&n, &spin) in x.iter().zip(y) {
        assert!(n == 0.0 || n == 1.0);
        assert_eq!(spin, 2.0 * n - 1.0);
    }
    // Downhill moves always succeed. The Boltzmann weights are 1 and 1/2.
    assert!(x.windows(2).all(|p| p[0] + p[1] <= 1.0));
    let mean = x.iter().sum::<f64>() / COUNT as f64;
    assert!((mean - 1.0 / 3.0).abs() < 0.04);
    for (i, name) in ["Occupation", "Spin"].iter().enumerate() {
        let estimate = s.results.get(name).ok_or("missing scheduled estimate")?;
        assert_eq!(estimate.n_bins, x.len());
        assert!((estimate.mean - a.values[i]).abs() < 1e-12);
    }
    let width = a.config.width as usize;
    let blocks = x.len() / width;
    let ss: f64 = x
        .chunks_exact(width)
        .map(|b| (b.iter().sum::<f64>() / width as f64 - mean).powi(2))
        .sum();
    let error = (ss / (blocks * (blocks - 1)) as f64).sqrt();
    assert_eq!(a.used, COUNT);
    assert_eq!(a.dropped, 0);
    assert_eq!(a.blocks, blocks);
    assert!((a.values[0] - mean).abs() < 1e-12);
    assert!((a.stderr[0] - error).abs() < 1e-12);
    assert!((a.values[3] + 1.0).abs() < 1e-12);
    assert!(a.stderr[3].abs() < 1e-12);
    Ok(())
}

type Rng = <RayonBackend as Backend>::Rng;

struct TwoLevel {
    occupied: bool,
    samples: [Vec<f64>; 2],
}

impl FromParams for TwoLevel {
    fn validate_params(params: &Params) -> Result<(), CarloError> {
        CAPS.validate(params)
    }

    fn from_params(params: &Params, _: &mut Rng) -> Result<Self, CarloError> {
        Self::validate_params(params)?;
        Ok(Self {
            occupied: false,
            samples: Default::default(),
        })
    }
}

impl MonteCarlo for TwoLevel {
    type Rng = Rng;

    fn name(&self) -> &'static str {
        CAPS.model
    }

    fn sweep(&mut self, ctx: &mut Context<Rng>) {
        let gap = std::f64::consts::LN_2;
        let log_ratio = if self.occupied { gap } else { -gap };
        if accept_log_probability(log_ratio, &mut ctx.rng) {
            self.occupied = !self.occupied;
        }
    }

    fn measure(&mut self, ctx: &mut Context<Rng>) {
        let n = f64::from(u8::from(self.occupied));
        for (i, value) in [n, 2.0 * n - 1.0].into_iter().enumerate() {
            ctx.measure(CAPS.measurements[i], value);
            self.samples[i].push(value);
        }
    }
}

struct Budget;

impl AdaptiveRunControl<TwoLevel> for Budget {
    fn after_sweep(&mut self, _: &TwoLevel, ctx: &Context<Rng>) -> RunDecision {
        match ctx.sweep_count() {
            n if n < WARMUP => RunDecision::ContinueAdaptation,
            WARMUP => RunDecision::BeginProduction,
            n if n < WARMUP + COUNT => RunDecision::ContinueProduction,
            _ => RunDecision::Stop,
        }
    }
}

pub fn run(root: &Path) -> Fallible<()> {
    let config = RunConfig {
        thermalization_sweeps: WARMUP,
        measurement_sweeps: COUNT,
        binsize: 1,
        base_seed: SEED,
        ..RunConfig::default()
    };
    let scheduler = Scheduler::new(RayonBackend::new(1), config);
    let request = CAPS.request();
    check_rejections(&scheduler, &request)?;
    let (model, results) = scheduler.run_controlled_with_state::<TwoLevel, _>(&request, Budget)?;
    let stream = Stream {
        task_id: 3,
        chain: 0,
        replica: 0,
        base_seed: SEED,
    };
    let mut segment = Segment::new(stream, WARMUP..WARMUP + COUNT, results);
    segment.retention = Retention::Series;
    segment.thermalization_end = Some(WARMUP);
    for key in request.keys() {
        let value = request.get::<String>(key).ok_or("missing request field")?;
        segment.parameters.insert(key.into(), value.into());
    }
    segment
        .parameters
        .insert("beta_gap".into(), std::f64::consts::LN_2.into());
    for (name, samples) in CAPS.measurements.into_iter().zip(model.samples) {
        segment.observables.insert(
            name.into(),
            Observable {
                unit: "1".into(),
                normalization: "per site".into(),
            },
        );
        segment.samples.insert(name.into(), samples);
    }
    let source = root.join("custom-sampler-raw");
    append(&source, Format::Json, &segment)?;
    let cfg = Config {
        x: "Occupation".into(),
        y: "Spin".into(),
        width: 16,
        tail: Tail::Reject,
        method: Method::Jackknife,
        factor: 2.0,
        min_signal: 1.0,
    };
    let path = root.join("custom-sampler-analysis.json");
    analyze(&source, &cfg)?.save(&path)?;
    let analysis = Analysis::read(&path)?;
    assert_eq!(analysis.config, cfg);
    let loaded = read(&source)?;
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].samples, segment.samples);
    assert_eq!(loaded[0].parameters, segment.parameters);
    check_statistics(&loaded[0], &analysis)?;
    println!(
        "custom_sampler model={} update={} seed={SEED} samples={COUNT} blocks={} occupation={} stderr={} rejected=Flux,resume",
        CAPS.model, CAPS.update, analysis.blocks, analysis.values[0], analysis.stderr[0]
    );
    println!("archive={}", source.display());
    println!("analysis={}", path.display());
    Ok(())
}
