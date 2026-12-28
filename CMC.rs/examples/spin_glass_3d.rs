//! Periodic 3D Edwards–Anderson model, J = 1. Each D:T pair specifies
//! a disorder seed and an independent thermal seed for the two ladders.
//! Example: spin_glass_3d 3 200 16 50 218:9001 219:9002 220:9003
//! Add --cubic for q⁴, S(0), axial S(k_min), Binder and ξ/L.
//! Undefined ratios or delete-one errors are JSON null.
//! Energy is total. Diagnostics include warmup. Exchange i links beta slots
//! i and i+1, and round trips are indexed by initial walker.
//! Histogram bin m counts sweeps with m matching spins, q = 2m/L³ − 1.

use cmc_rs::lattice::spin_glass::{
    cubic_ratios, disorder_average, EdwardsAnderson, OverlapMoments, RatioEstimate,
    TemperingConfig, ThermalEstimate,
};
use cmc_rs::{build_hypercubic, BondType};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::error::Error;
use std::fs::{create_dir_all, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

const USAGE: &str =
    "spin_glass_3d [--cubic] [--trace DIR] L WARMUP BLOCKS BLOCK_SIZE D:T D:T [D:T ...]";

fn summary(values: &[ThermalEstimate]) -> Result<Value, String> {
    let estimate = disorder_average(values)?;
    Ok(json!({
        "mean": estimate.mean,
        "thermal_stderr": estimate.thermal_stderr,
        "disorder_stderr": estimate.disorder_stderr,
    }))
}

fn ratio(r: RatioEstimate) -> Value {
    json!({"mean": r.mean, "jackknife_stderr": r.jackknife_stderr})
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut cubic = false;
    let mut trace = None;
    let mut positional = Vec::new();
    let mut raw = std::env::args().skip(1);
    while let Some(arg) = raw.next() {
        match arg.as_str() {
            "--cubic" => cubic = true,
            "--trace" if trace.is_none() => {
                trace = Some(PathBuf::from(raw.next().ok_or(USAGE)?));
                cubic = true;
            }
            _ => positional.push(arg),
        }
    }
    let mut args = positional.into_iter();
    let l: usize = args.next().ok_or(USAGE)?.parse()?;
    let warmup: usize = args.next().ok_or(USAGE)?.parse()?;
    let blocks: usize = args.next().ok_or(USAGE)?.parse()?;
    let block_size: usize = args.next().ok_or(USAGE)?.parse()?;
    if !matches!(l, 3..=10) || blocks < 2 || block_size == 0 {
        return Err("need 3 <= L <= 10, BLOCKS >= 2 and BLOCK_SIZE >= 1".into());
    }
    let mut seeds = Vec::new();
    let mut disorder_seeds = HashSet::new();
    let mut thermal_seeds = HashSet::new();
    for pair in args {
        let (d, t) = pair.split_once(':').ok_or(USAGE)?;
        let (d, t) = (d.parse::<u64>()?, t.parse::<u64>()?);
        if !disorder_seeds.insert(d) || !thermal_seeds.insert(t) {
            return Err(
                "disorder seeds and thermal seeds must each be unique across samples".into(),
            );
        }
        seeds.push((d, t));
    }
    if seeds.len() < 2 {
        return Err(USAGE.into());
    }

    let graph = build_hypercubic(
        &[l; 3],
        &[BondType::CubicX, BondType::CubicY, BondType::CubicZ],
        true,
    );
    let resolution = match l {
        3 | 4 => 10,
        5 | 6 => 20,
        7 | 8 => 30,
        _ => 40,
    };
    let betas: Vec<_> = (0..=12 * resolution / 10)
        .map(|i| f64::from(i) / f64::from(resolution))
        .collect();
    let mut energies = vec![Vec::new(); betas.len()];
    let mut overlaps = vec![Vec::new(); betas.len()];
    let mut fourth = vec![Vec::new(); betas.len()];
    let mut sk = vec![Vec::new(); betas.len()];
    let mut pooled = vec![vec![0usize; graph.n_sites + 1]; betas.len()];
    for &(disorder_seed, thermal_seed) in &seeds {
        let sample = EdwardsAnderson::random(graph.clone(), 1.0, disorder_seed)?;
        // The sampler validates the sweep count with checked arithmetic.
        let config = TemperingConfig {
            betas: betas.clone(),
            warmup,
            blocks,
            block_size,
            seed: thermal_seed,
        };
        let (run, extra) = if let Some(dir) = &trace {
            use cmc_rs::lattice::spin_glass::CubicTrace;
            create_dir_all(dir)?;
            let path = dir.join(format!("{disorder_seed}-{thermal_seed}.jsonl"));
            let mut out = BufWriter::new(File::create_new(path)?);
            let header = json!({
                "l": l, "disorder_seed": disorder_seed, "thermal_seed": thermal_seed,
                "betas": betas, "warmup": warmup, "blocks": blocks, "block_size": block_size,
                "production_start": warmup,
            });
            writeln!(out, "{header}")?;
            let (run, extra) = sample.run_cubic_traced(&config, l, |event| {
                match event {
                    CubicTrace::Round(step, positions) => {
                        serde_json::to_writer(&mut out, &("round", step, positions))
                    }
                    CubicTrace::Block(block, slot, values) => {
                        serde_json::to_writer(&mut out, &("block", block, slot, values))
                    }
                }
                .map_err(|e| e.to_string())?;
                writeln!(out).map_err(|e| e.to_string())
            })?;
            out.flush()?;
            (run, Some(extra))
        } else if cubic {
            let (run, extra) = sample.run_cubic(&config, l)?;
            (run, Some(extra))
        } else {
            (sample.run(&config)?, None)
        };
        let positive = sample
            .lattice()
            .edges
            .iter()
            .filter(|e| e.weight > 0.0)
            .count();
        let mut temperatures = Vec::new();
        for (i, result) in run.temperatures.iter().enumerate() {
            energies[i].push(result.energy);
            overlaps[i].push(result.overlap_squared);
            for (total, count) in pooled[i].iter_mut().zip(&result.overlap_histogram) {
                *total = total
                    .checked_add(*count)
                    .ok_or("histogram count overflow")?;
            }
            let mut row = json!({
                "overlap_histogram": result.overlap_histogram,
                "beta": result.beta,
                "energy": {"mean": result.energy.mean, "thermal_stderr": result.energy.stderr},
                "overlap_squared": {"mean": result.overlap_squared.mean, "thermal_stderr": result.overlap_squared.stderr},
            });
            if let Some(extra) = &extra {
                let m = extra[i];
                fourth[i].push(m.q4);
                sk[i].push(m.sk);
                let n = graph.n_sites as f64;
                row["overlap_fourth"] = json!({"mean":m.q4.mean,"thermal_stderr":m.q4.stderr});
                row["s0"] = json!({"mean":n*result.overlap_squared.mean,"thermal_stderr":n*result.overlap_squared.stderr});
                row["sk_min"] = json!({"mean":m.sk.mean,"thermal_stderr":m.sk.stderr});
            }
            temperatures.push(row);
        }
        let ladders = run.ladders.map(|ladder| {
            let exchanges: Vec<_> = ladder
                .exchanges
                .iter()
                .map(|edge| {
                    json!({
                        "attempts": edge.attempts, "accepted": edge.accepted,
                        "acceptance_rate": edge.acceptance_rate(),
                    })
                })
                .collect();
            json!({"exchanges": exchanges, "round_trips": ladder.round_trips})
        });
        println!(
            "{}",
            json!({
                "kind": "sample", "l": l, "sites": graph.n_sites, "j": 1.0,
                "positive_bonds": positive, "negative_bonds": graph.edges.len() - positive,
                "disorder_seed": disorder_seed, "thermal_seed": thermal_seed,
                "warmup": warmup, "blocks": blocks, "block_size": block_size,
                "temperatures": temperatures, "ladders": ladders,
            })
        );
    }
    for (i, beta) in betas.iter().enumerate() {
        let mut row = json!({
            "kind": "disorder_average", "l": l, "samples": seeds.len(), "beta": beta,
            "energy": summary(&energies[i])?,
            "overlap_squared": summary(&overlaps[i])?,
            "overlap_histogram": pooled[i],
        });
        if cubic {
            let moments: Vec<_> = (0..seeds.len())
                .map(|j| OverlapMoments {
                    q2: overlaps[i][j].mean,
                    q4: fourth[i][j].mean,
                    sk: sk[i][j].mean,
                })
                .collect();
            let ratios = cubic_ratios(l, &moments)?;
            let n = graph.n_sites as f64;
            let s0: Vec<_> = overlaps[i]
                .iter()
                .map(|q| ThermalEstimate {
                    mean: n * q.mean,
                    stderr: n * q.stderr,
                })
                .collect();
            row["overlap_fourth"] = summary(&fourth[i])?;
            row["s0"] = summary(&s0)?;
            row["sk_min"] = summary(&sk[i])?;
            row["binder"] = ratio(ratios.binder);
            row["xi_over_l"] = ratio(ratios.xi_over_l);
        }
        println!("{row}");
    }
    Ok(())
}
