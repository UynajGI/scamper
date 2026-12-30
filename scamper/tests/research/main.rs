mod archive;
mod batch;
mod bond_measure;
mod capabilities;
mod classical;
mod classical_update;
mod compare;
mod cost;
mod custom_classical;
mod custom_quantum;
mod custom_sampler;
mod diagnostics;
mod disorder_example;
mod enumeration;
mod free_energy;
mod legacy;
mod mpi_resume;
mod package;
mod precision;
mod quantum;
mod quantum_analysis;
mod rebin;
mod restart;
mod scaling;
mod scan;
mod trace;
mod weights_example;

use scamper::carlo_rs::diagnostics::chains::Origin;

use std::collections::HashSet;

use scamper::carlo_rs::{Estimate, RngStreamKey, RunConfig};

const SITES: usize = 4;
const BETA: f64 = 0.5;
const J: f64 = 1.0;
const EDGES: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 3), (3, 0)];
type Fallible<T> = Result<T, Box<dyn std::error::Error>>;

struct Budget {
    chains: usize,
    thermalization: u64,
    measurements: u64,
    binsize: usize,
}

fn sample(
    solver: &str,
    observable: &str,
    base: u64,
    run: fn(RunConfig) -> Fallible<(Estimate, Vec<f64>)>,
    budget: &Budget,
    seeds: &mut HashSet<u64>,
) -> Fallible<Vec<f64>> {
    let mut means = Vec::with_capacity(budget.chains);
    let mut traces = Vec::with_capacity(budget.chains);
    let mut origins = Vec::with_capacity(budget.chains);
    for chain in 0..budget.chains {
        let seed = RngStreamKey::new(base).with_chain(chain as u64).seed();
        if !seeds.insert(seed) {
            return Err(format!("duplicate stream {solver} chain={chain} seed={seed}").into());
        }
        let config = RunConfig {
            thermalization_sweeps: budget.thermalization,
            measurement_sweeps: budget.measurements,
            binsize: budget.binsize,
            base_seed: seed,
            progress_interval: 0,
            checkpoint_interval: 0,
        };
        let (estimate, values) =
            run(config).map_err(|e| format!("{solver} chain={chain} seed={seed} failed: {e}"))?;
        let Estimate {
            mean,
            stderr,
            n_bins,
            ..
        } = estimate;
        if !mean.is_finite()
            || !stderr.is_finite()
            || stderr < 0.0
            || n_bins * budget.binsize != budget.measurements as usize
        {
            return Err(format!("{solver} chain={chain} seed={seed} invalid {estimate:?}").into());
        }
        println!(
            "chain solver={solver} base={base} id={chain} seed={seed} bins={n_bins} {observable}={mean} stderr={stderr} EnergyPerSite={} stderr_per_site={}",
            mean / SITES as f64,
            stderr / SITES as f64
        );
        means.push(mean);
        traces.push(values);
        origins.push(Origin::Independent {
            target: solver,
            stream: seed,
        });
    }
    if budget.chains == 64 {
        trace::check(solver, &traces, &origins, budget.measurements as usize)?;
    }
    Ok(means)
}

fn main() -> Fallible<()> {
    let mode = std::env::args().nth(1).ok_or("expected a research mode")?;
    let budget = match mode.as_str() {
        "batch" => return batch::run(std::path::Path::new("batch")),
        "mpi_resume" => return mpi_resume::run(std::path::Path::new("mpi_resume")),
        "cost" => return cost::run(),
        "legacy" => return legacy::run(std::path::Path::new("legacy")),
        "package" => return package::run(std::path::Path::new("package")),
        "free_energy" => return free_energy::run(),
        "scaling" => return scaling::run(),
        "quantum_analysis" => return quantum_analysis::run(),
        "models" => {
            custom_classical::run()?;
            return custom_quantum::run();
        }
        "sampler" => return custom_sampler::run(std::path::Path::new("sampler")),
        "diagnostics" => return diagnostics::run(),
        "precision" => return precision::run(),
        "restart" => return restart::run(std::path::Path::new("restart")),
        "rebin" => return rebin::run(std::path::Path::new(".")),
        "scan" => return scan::run(std::path::Path::new("archive")),
        "smoke" => Budget {
            chains: 2,
            thermalization: 64,
            measurements: 256,
            binsize: 16,
        },
        "calibrate" => Budget {
            chains: 64,
            thermalization: 2048,
            measurements: 16384,
            binsize: 128,
        },
        _ => return Err(format!("unknown mode {mode}").into()),
    };
    let exact = enumeration::exact_energy()?;
    println!(
        "sites={SITES} bonds={} beta={BETA} J={J} h=0 edges={EDGES:?} exact={exact} exact_per_site={}",
        EDGES.len(),
        exact / SITES as f64
    );
    println!(
        "mode={mode} chains={} thermalization={} measurements={} stride=1 binsize={} cmc_initial=++++ cmc_sweep=heat_bath_random_permutation sse_slices={}",
        budget.chains, budget.thermalization, budget.measurements, budget.binsize, quantum::SLICES
    );
    let mut seeds = HashSet::new();
    let cmc = sample("cmc", "Energy", 122901, classical::run, &budget, &mut seeds)?;
    let sse = sample(
        "sse",
        "SseEnergy",
        122902,
        quantum::run,
        &budget,
        &mut seeds,
    )?;
    println!(
        "completed={} missing={} nonfinite=0",
        seeds.len(),
        2 * budget.chains - seeds.len()
    );
    if mode == "calibrate" {
        let report = |solver: &str, means: &[f64]| -> Fallible<(f64, f64)> {
            let (mean, se) = compare::summarize(means, exact)
                .map_err(|e| format!("{solver} calibration: {e}"))?;
            println!(
                "summary solver={solver} mean={mean} se={se} z={} per_site={} se_per_site={}",
                (mean - exact) / se,
                mean / SITES as f64,
                se / SITES as f64
            );
            Ok((mean, se))
        };
        let classical = report("cmc", &cmc);
        let quantum = report("sse", &sse);
        let ((a, sa), (b, sb)) = (classical?, quantum?);
        println!("difference cmc_minus_sse={} se={}", a - b, sa.hypot(sb));
    }
    Ok(())
}
