//! Single-stream research jobs using Carlo's verified checkpoint generations.

use std::env;
use std::error::Error;
use std::fs;
use std::io;
use std::path::Path;
use std::process::ExitCode;

use scamper::carlo_rs::job::resume::{inspect, Action, Session, Spec};
use scamper::carlo_rs::output::archive::{Observable, Stream};
use scamper::carlo_rs::{FromParams, MonteCarlo, Params};
use scamper::cmc_rs::{ClassicalMC, HeatBathCore, IsingModel};
use scamper::qmc_rs::lattice::sse::SseTfim;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

type Fallible<T> = Result<T, Box<dyn Error>>;
type Chain = ClassicalMC<IsingModel, HeatBathCore>;

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Model {
    Cmc,
    Sse,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Config {
    model: Model,
    task_id: u64,
    seed: u64,
    thermalization: u64,
    target: u64,
    interval: u64,
}

impl Config {
    fn spec(&self) -> Fallible<Spec> {
        if self.interval == 0 {
            return Err("interval must be positive".into());
        }
        if self.target == 0 || self.thermalization.checked_add(self.target).is_none() {
            return Err("target must be positive and fit with thermalization in u64".into());
        }
        usize::try_from(self.task_id).map_err(|_| "task_id exceeds platform limit")?;

        // Both reference kernels measure total energy on the same four-site ring.
        let mut params = Params::new();
        params.set("L", 4_usize);
        params.set("pbc", true);
        params.set("J", 1.0);
        params.set("beta", 0.5);
        let (schema, name) = match self.model {
            Model::Cmc => {
                params.set("lattice_type", "chain");
                params.set("initial_state", "cold");
                Chain::validate_params(&params)?;
                ("ising-ring/heat-bath/v1", "Energy")
            }
            Model::Sse => {
                params.set("topology", "chain");
                params.set("h", 0.0);
                params.set("slices", 64_usize);
                SseTfim::validate_params(&params)?;
                ("tfim-ring/sse/v1", "SseEnergy")
            }
        };
        Ok(Spec {
            stream: Stream {
                task_id: self.task_id,
                chain: 0,
                replica: 0,
                base_seed: self.seed,
            },
            params,
            schema: schema.into(),
            thermalization: self.thermalization,
            target: self.target,
            name: name.into(),
            observable: Observable {
                unit: "J".into(),
                normalization: "total".into(),
            },
        })
    }
}

fn simulate<M: FromParams<Rng = <SseTfim as MonteCarlo>::Rng>>(
    root: &Path,
    spec: &Spec,
    action: Action,
    interval: u64,
    mut pause: bool,
    observe: fn(&M) -> f64,
) -> Fallible<()> {
    let mut job = Session::open(root, spec, action, observe)?;
    while !job.run().is_complete() {
        if job.step()?.is_none() {
            continue;
        }
        let complete = job.run().is_complete();
        if complete || job.run().sweeps_done().is_multiple_of(interval) {
            job.commit()?;
            if pause && !complete {
                let mut line = String::new();
                if io::stdin().read_line(&mut line)? == 0 {
                    return Err("stdin closed while paused after commit".into());
                }
                pause = false;
            }
        }
    }
    Ok(())
}

fn execute(command: &str, input: &Path, root: &Path, pause: bool) -> Fallible<Value> {
    let config: Config = serde_json::from_slice(&fs::read(input)?)?;
    let spec = config.spec()?;
    match command {
        "validate" => return Ok(serde_json::to_value(config)?),
        "run" | "resume" => {
            let action = if command == "run" {
                Action::Retry
            } else {
                Action::Resume
            };
            match config.model {
                Model::Cmc => {
                    simulate::<Chain>(root, &spec, action, config.interval, pause, |mc| {
                        mc.system.energy
                    })?
                }
                Model::Sse => {
                    simulate::<SseTfim>(root, &spec, action, config.interval, pause, |mc| {
                        mc.sampler().energy()
                    })?
                }
            }
        }
        "status" | "results" => {}
        _ => return Err(format!("unknown command {command}").into()),
    }

    // inspect verifies the full chain but permits a different target for extensions.
    let boundary = inspect(root, &spec)?;
    if boundary.target != spec.target {
        return Err("resume target differs from committed target".into());
    }
    let mut state = serde_json::to_value(boundary)?;
    state["model"] = json!(config.model);
    state["complete"] = json!(boundary.measurements == boundary.target);
    if command == "results" {
        let directory = spec.directory(root);
        let mut archives = Vec::new();
        for generation in 1..=boundary.generation {
            let path = directory.join(format!("{generation:020}"));
            // Carlo also supports checkpoints containing only warmup sweeps.
            if path.join("0.manifest.json").try_exists()? {
                archives.push(path);
            }
        }
        state["archives"] = serde_json::to_value(archives)?;
    }
    Ok(state)
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let usage =
        "usage: research <validate|run|status|resume|results> INPUT ROOT [--pause-after-commit]";
    let [command, input, root, flags @ ..] = args.as_slice() else {
        eprintln!("{usage}");
        return ExitCode::from(2);
    };
    let input = Path::new(input);
    let command = command.to_str().unwrap_or_default();
    let pause = match flags {
        [] => false,
        [flag] if flag == "--pause-after-commit" && matches!(command, "run" | "resume") => true,
        _ => {
            eprintln!("{}: {usage}", input.display());
            return ExitCode::from(2);
        }
    };
    match execute(command, input, Path::new(root), pause) {
        Ok(value) => {
            println!("{value}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("{}: {error}", input.display());
            ExitCode::from(2)
        }
    }
}
