//! harness=false. Build this same driver against both revisions with identical
//! toolchain, profile, features and flags. On one idle host with fixed affinity,
//! thread budget and TMPDIR, run H03_BASELINE=/abs/old /abs/new for paired trials.
//! Alternatively run H03_LABEL=old /abs/old and H03_LABEL=new /abs/new separately
//! for exploration. For manual alternation set H03_ROUND=0 (warmup), then 1..5
//! on each binary in turn. Keep stdout, revision IDs and machine/build details.
//! Compare only matching cells across revisions. Recheck and investigate >10%
//! median wall or peak increases, accounting separately for planned changes.
use std::env;
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use scamper::carlo_rs::diagnostics::{chains, series};
use scamper::carlo_rs::RngStreamKey;

#[path = "../tests/research/cost.rs"]
mod cost;
use cost::{Level, Update};

type Fallible<T> = Result<T, Box<dyn std::error::Error>>;
const CHAINS: usize = 8;
const WARM: u64 = 2048;
const N: usize = 16384;
const EXACT: f64 = -2.145374415963298;
const TARGET: f64 = 0.02;

#[derive(Clone, Copy, Debug)]
struct Case {
    update: Update,
    level: Level,
    workers: usize,
}

fn peak_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let field = status.lines().find_map(|l| l.strip_prefix("VmHWM:"))?;
    field.split_whitespace().next()?.parse().ok()
}

fn trial(case: Case) -> Fallible<()> {
    let start = Instant::now();
    let root = cost::Scratch::new()?;
    let mut handles = Vec::new();
    for worker in 0..case.workers {
        handles.push(std::thread::spawn(move || {
            (worker..CHAINS)
                .step_by(case.workers)
                .map(|i| {
                    cost::collect(case.update, i, WARM, N)
                        .map(|trace| (i, trace))
                        .map_err(|e| format!("{case:?} chain={i}: {e}"))
                })
                .collect::<Result<Vec<_>, String>>()
        }));
    }
    let mut rows = Vec::new();
    for handle in handles {
        rows.extend(handle.join().map_err(|_| "worker panic")??);
    }
    rows.sort_by_key(|row| row.0);
    let mut warm = 0.0;
    let mut sample = 0.0;
    let mut measure = 0.0;
    let mut values = Vec::new();
    for (i, t) in rows {
        if i != values.len() {
            return Err("unexpected chain order".into());
        }
        warm += t.warm_s;
        sample += t.sample_s;
        measure += t.measure_s;
        values.push(t.values);
    }
    if values.len() != CHAINS {
        return Err("missing chain".into());
    }
    let acquired = start.elapsed();
    let origins: Vec<_> = (0..CHAINS)
        .map(|i| chains::Origin::Independent {
            target: "Ising4 Energy",
            stream: RngStreamKey::new(cost::BASE).with_chain(i as u64).seed(),
        })
        .collect();
    let mix = chains::diagnose_tagged(&values, &origins)?;
    let mut diagnostics = Vec::new();
    let mut means = Vec::new();
    for xs in &values {
        diagnostics.push(series::diagnose(xs, None)?);
        means.push(xs.iter().sum::<f64>() / N as f64);
    }
    let count = CHAINS as f64;
    let mean = means.iter().sum::<f64>() / count;
    let ss = means.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
    let se = (ss / (count * (count - 1.0))).sqrt();
    let error = (mean - EXACT).abs();
    let ess = diagnostics.iter().map(|d| d.ess).sum::<f64>();
    let met = error <= TARGET
        && se > 0.0
        && se <= TARGET
        && mix.used_per_chain == N
        && mix.bulk_ess >= 400.0
        && mix.split_rhat <= 1.01
        && mix.folded_rhat <= 1.01;
    let analyzed = start.elapsed();
    for (i, xs) in values.into_iter().enumerate() {
        cost::save(
            &root.0,
            case.update,
            case.level,
            i,
            WARM,
            xs,
            &diagnostics[i],
        )?;
    }
    let wall = start.elapsed();
    let seconds = wall.as_secs_f64();
    let peak = peak_kib().map_or_else(|| "NA".into(), |x| x.to_string());
    let hit = if met {
        seconds.to_string()
    } else {
        "unmet".into()
    };
    let mut details = Vec::new();
    for (i, d) in diagnostics.iter().enumerate() {
        details.push(format!("{}:{}:{}:{:?}", means[i], d.g, d.window, d.rule));
    }
    println!(
        "update={:?} retention={:?} workers={} wall_s={seconds} peak_kib={peak} acquire_s={} analysis_s={} write_s={} warm_worker_s={warm} sample_worker_s={sample} measure_worker_s={measure} communication_s=NA draws_s={} ess={ess} ess_s={} mean={mean} abs_error={error} between_se={se} bulk_ess={} split_rhat={} folded_rhat={} target_cost_s={hit} chains={}",
        case.update, case.level, case.workers, acquired.as_secs_f64(),
        (analyzed - acquired).as_secs_f64(), (wall - analyzed).as_secs_f64(),
        (CHAINS * N) as f64 / seconds, ess / seconds, mix.bulk_ess, mix.split_rhat,
        mix.folded_rhat, details.join(",")
    );
    Ok(())
}

fn invoke(binary: &Path, index: usize, case: Case) -> Fallible<String> {
    let output = Command::new(binary)
        .env("H03_CHILD", index.to_string())
        .output()?;
    let line = String::from_utf8(output.stdout)?;
    let prefix = format!(
        "update={:?} retention={:?} workers={} ",
        case.update, case.level, case.workers
    );
    if !output.status.success() || !line.starts_with(&prefix) || line.lines().count() != 1 {
        return Err(format!(
            "{binary:?} {case:?} {} {line} {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }
    Ok(line.trim().to_owned())
}

fn summarize(lines: &[String], key: &str) -> String {
    let mut values = Vec::new();
    for line in lines {
        let Some(x) = line.split_whitespace().find_map(|word| {
            let (name, value) = word.split_once('=')?;
            (name == key).then_some(value)
        }) else {
            return "NA".into();
        };
        let Ok(x) = x.parse::<f64>() else {
            return "NA".into();
        };
        values.push(x);
    }
    values.sort_by(f64::total_cmp);
    format!("{}/{}/{}", values[0], values[2], values[4])
}

fn main() -> Fallible<()> {
    let mut cases = Vec::new();
    for workers in [1, 2, 4] {
        for level in [Level::Summary, Level::Bins, Level::Series] {
            for update in [Update::HeatBath, Update::Metropolis] {
                cases.push(Case {
                    update,
                    level,
                    workers,
                });
            }
        }
    }
    if let Ok(child) = env::var("H03_CHILD") {
        return trial(*cases.get(child.parse::<usize>()?).ok_or("invalid case")?);
    }
    cost::run()?;
    let label = env::var("H03_LABEL").unwrap_or_else(|_| "current".into());
    let mut builds = Vec::new();
    if let Some(path) = env::var_os("H03_BASELINE") {
        builds.push(("baseline", std::path::PathBuf::from(path)));
    }
    builds.push((label.as_str(), env::current_exe()?));
    let rounds = match env::var("H03_ROUND") {
        Ok(s) => {
            let r = s.parse::<usize>()?;
            if r > 5 {
                return Err("H03_ROUND must be 0..5".into());
            }
            r..=r
        }
        Err(_) => 0..=5,
    };
    println!(
        "cost builds={builds:?} os={} arch={} cpus={:?} tmp={:?} mpi={} hdf5={} debug={}",
        env::consts::OS,
        env::consts::ARCH,
        std::thread::available_parallelism(),
        env::temp_dir(),
        cfg!(feature = "mpi"),
        cfg!(feature = "hdf5"),
        cfg!(debug_assertions)
    );
    println!(
        "cost Ising4 periodic J=1 beta=0.5 h=0 cold random_permutation stride=1 Energy_total exact={EXACT} base={} RngStreamKey.with_chain(0..{CHAINS}) warm={WARM} draws_per_chain={N} JSON bin_width={} fixed_end_check=1 abs_error_and_positive_SE_max={TARGET} bulk_min=400 rhat_max=1.01",
        cost::BASE, cost::WIDTH
    );
    println!("cost round0=discarded worker_seconds_overlap acquire=setup+threads+sampling+join communication=shared_memory_unisolated analysis=diagnostics write=pack+append wall=acquire+analysis+write excludes=process_start+report+cleanup peak=process_VmHWM_or_NA retention=disk_only ess=sum_N_over_g chain_fields=mean:g:window_sweeps:rule summary=min/median/max");
    let mut raw = vec![vec![Vec::new(); cases.len()]; builds.len()];
    for round in rounds {
        for (index, &case) in cases.iter().enumerate() {
            for (b, (name, binary)) in builds.iter().enumerate() {
                let line = invoke(binary, index, case)?;
                if round != 0 {
                    println!("cost raw build={name} round={round} {line}");
                    raw[b][index].push(line);
                }
            }
        }
    }
    for ((name, _), data) in builds.iter().zip(raw) {
        for (case, lines) in cases.iter().zip(data) {
            if lines.len() == 5 {
                println!(
                    "cost summary build={name} {case:?} wall_s={} peak_kib={} ess_s={} draws_s={}",
                    summarize(&lines, "wall_s"),
                    summarize(&lines, "peak_kib"),
                    summarize(&lines, "ess_s"),
                    summarize(&lines, "draws_s")
                );
            }
        }
    }
    Ok(())
}
