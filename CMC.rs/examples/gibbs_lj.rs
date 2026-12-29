use cmc_rs::{
    particle::{
        gibbs::{GibbsEnsemble, GibbsTempering},
        CutoffTreatment, LennardJones, OrthorhombicCell, ParticleConfiguration, ParticleError,
        SimulationCell,
    },
    statistics::checked_statistical_efficiency,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use serde_json::json;
use std::time::Instant;

const TRANSFERS: usize = 16;

fn cubic(n: usize, volume: f64) -> Result<ParticleConfiguration<3>, ParticleError> {
    let length = volume.cbrt();
    let mut positions = Vec::with_capacity(n.pow(3));
    for index in 0..n.pow(3) {
        positions.push(
            [index % n, index / n % n, index / (n * n)]
                .map(|i| (i as f64 + 0.5) * length / n as f64),
        );
    }
    ParticleConfiguration::new(
        positions,
        vec![0; n.pow(3)],
        OrthorhombicCell::new([length; 3])?,
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let first = args.next().ok_or("expected [--temper] SEED WARMUP STEPS")?;
    let temper = first == "--temper";
    let seed: u64 = if temper {
        args.next().ok_or("missing seed")?
    } else {
        first
    }
    .parse()?;
    let warmup: usize = args.next().ok_or("missing warmup")?.parse()?;
    let steps: usize = args.next().ok_or("missing steps")?.parse()?;
    let temperature: f64 = args.next().map(|v| v.parse()).transpose()?.unwrap_or(0.91);
    let particles: usize = args.next().map(|v| v.parse()).transpose()?.unwrap_or(152);
    let trials = args
        .next()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(std::num::NonZeroUsize::MIN);
    let initial_dense: usize = args
        .next()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or((seed % 2) as usize);
    let initial_density: f64 = args.next().map(|v| v.parse()).transpose()?.unwrap_or(0.625);
    let hotter =
        if temper {
            Some(args.next().ok_or(
                "--temper requires SEED WARMUP STEPS T N TRIALS DENSE_BOX DENSITY T2,T3,...",
            )?)
        } else {
            None
        };
    let sweeps = warmup.checked_add(steps).ok_or("sweep count overflow")?;
    if steps < 2
        || !temperature.is_finite()
        || temperature <= 0.0
        || initial_dense > 1
        || !initial_density.is_finite()
        || initial_density <= 0.2
        || args.next().is_some()
    {
        return Err("expected SEED WARMUP STEPS [T [N [TRIALS [DENSE_BOX [DENSITY]]]]], STEPS >= 2, T > 0, DENSE_BOX in {0,1}, DENSITY > 0.2".into());
    }
    let (liquid, gas) = match particles {
        152 => (5, 3),
        189 => (5, 4),
        243 => (6, 3),
        280 => (6, 4),
        407 => (7, 4),
        637 => (8, 5),
        _ => return Err("N must be 152, 189, 243, 280, 407 or 637".into()),
    };
    let total_volume = particles as f64 * 5.0;
    let liquid_volume = (liquid as f64).powi(3) / initial_density;
    let mut initial = [
        cubic(liquid, liquid_volume)?,
        cubic(gas, total_volume - liquid_volume)?,
    ];
    if initial_dense == 1 {
        initial.swap(0, 1);
    }
    let potential = LennardJones::with_treatment(1.0, 1.0, 2.5, CutoffTreatment::ShiftedPotential)?;
    let mut ensemble = GibbsEnsemble::new(initial, potential, 1.0 / temperature, 0.15, 0.08)?;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    if let Some(hotter) = hotter {
        let mut temperatures = vec![temperature];
        for token in hotter.split(',') {
            let t = token.parse::<f64>()?;
            if !(t.is_finite() && t > 0.) {
                return Err("expected positive finite temperatures".into());
            }
            temperatures.push(t);
        }
        let betas: Vec<_> = temperatures.iter().map(|t| 1. / t).collect();
        let mut ladder = GibbsTempering::new(ensemble, &betas)?;
        let mut last = vec![None; betas.len()];
        let mut reversals = vec![0usize; betas.len()];
        let mut cold_last = None;
        let mut cold_reversals = 0usize;
        let mut dense_steps = [0usize; 2];
        let mut low = Vec::with_capacity(steps);
        let mut high = Vec::with_capacity(steps);
        let start = Instant::now();
        for step in 0..sweeps {
            ladder.sweep(TRANSFERS, trials, &mut rng);
            if step < warmup {
                continue;
            }
            for (slot, replica) in ladder.replicas().iter().enumerate() {
                let [a, b] = replica.boxes();
                let va = a.configuration().cell().volume();
                let vb = b.configuration().cell().volume();
                if a.len() + b.len() != particles
                    || (va + vb - total_volume).abs() > 1e-9
                    || a.beta != betas[slot]
                    || b.beta != betas[slot]
                {
                    return Err("replica constraints changed".into());
                }
                let x = a.len() as f64 / va;
                let y = b.len() as f64 / vb;
                let id = ladder.walker_ids()[slot];
                let dense = usize::from(y > x);
                if x != y && last[id].replace(dense).is_some_and(|old| old != dense) {
                    reversals[id] += 1;
                }
                if slot != 0 {
                    continue;
                }
                if x != y {
                    dense_steps[dense] += 1;
                    if cold_last.replace(dense).is_some_and(|old| old != dense) {
                        cold_reversals += 1;
                    }
                }
                low.push(x.min(y));
                high.push(x.max(y));
                println!(
                    "{}",
                    json!({"step":step-warmup,"walker":id,"rho":[x,y],"n":[a.len(),b.len()],"v":[va,vb]})
                );
            }
        }
        for replica in ladder.replicas() {
            for system in replica.boxes() {
                system.validate(replica.potential())?;
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        let means = [&low, &high].map(|v| v.iter().sum::<f64>() / steps as f64);
        let ess = [&low, &high]
            .map(|v| checked_statistical_efficiency(v, elapsed).map(|s| s.effective_samples));
        println!(
            "{}",
            json!({"seed":seed,"warmup":warmup,"steps":steps,"temperatures":temperatures,"particles":particles,"trials":trials.get(),"initial_dense":initial_dense,"initial_density":initial_density,"means":means,"ess":ess,"cold_dense_steps":dense_steps,"cold_label_swaps":cold_reversals,"walker_label_swaps":reversals,"exchanges":ladder.exchanges(),"round_trips":ladder.round_trips(),"total_seconds":elapsed})
        );
        return Ok(());
    }
    let mut phases = [Vec::with_capacity(steps), Vec::with_capacity(steps)];
    let mut accepted = [0usize; 3];
    let mut swaps = 0;
    let mut previous = None;
    let mut dense_steps = [0usize; 2];
    let mut ties = 0;
    let mut longest_residence = 0;
    let mut residence = 0;
    let start = Instant::now();
    let mut measurement = start;
    for index in 0..sweeps {
        if index == warmup {
            measurement = Instant::now();
        }
        let translations = ensemble.translate(&mut rng);
        let transfers = (0..TRANSFERS)
            .filter(|_| ensemble.attempt_biased_transfer(trials, &mut rng))
            .count();
        let volume = ensemble.attempt_volume_exchange(&mut rng);
        if index < warmup {
            continue;
        }
        accepted[0] += translations;
        accepted[1] += transfers;
        accepted[2] += usize::from(volume);
        let systems = ensemble.boxes().each_ref();
        let counts = systems.map(|s| s.len());
        let volumes = systems.map(|s| s.configuration().cell().volume());
        if counts.iter().sum::<usize>() != particles
            || (volumes.iter().sum::<f64>() - total_volume).abs() > 1e-9
        {
            return Err("Gibbs totals changed".into());
        }
        let rho = [counts[0] as f64 / volumes[0], counts[1] as f64 / volumes[1]];
        let dense = usize::from(rho[1] > rho[0]);
        if rho[0] == rho[1] {
            ties += 1;
        } else {
            dense_steps[dense] += 1;
            if previous.replace(dense).is_some_and(|old| old != dense) {
                swaps += 1;
                residence = 0;
            }
            residence += 1;
            longest_residence = longest_residence.max(residence);
        }
        phases[0].push(rho[1 - dense]);
        phases[1].push(rho[dense]);
        println!(
            "{}",
            json!({"step":index-warmup,"n":counts,"v":volumes,"rho":rho})
        );
    }
    let elapsed = measurement.elapsed().as_secs_f64();
    for system in ensemble.boxes() {
        system.validate(ensemble.potential())?;
    }
    let means = phases
        .each_ref()
        .map(|x| x.iter().sum::<f64>() / steps as f64);
    let ess = phases
        .each_ref()
        .map(|x| checked_statistical_efficiency(x, elapsed).map(|s| s.effective_samples));
    let acceptance = [particles, TRANSFERS, 1]
        .into_iter()
        .zip(accepted)
        .map(|(n, a)| a as f64 / steps as f64 / n as f64)
        .collect::<Vec<_>>();
    println!(
        "{}",
        json!({"seed":seed,"steps":steps,"warmup":warmup,"temperature":temperature,"particles":particles,"trials":trials.get(),"volume":total_volume,"means":means,"ess":ess,"label_swaps":swaps,"initial_dense":initial_dense,"initial_density":initial_density,"dense_steps":dense_steps,"tied_steps":ties,"longest_residence":longest_residence,"acceptance":acceptance,"seconds":elapsed,"total_seconds":start.elapsed().as_secs_f64()})
    );
    Ok(())
}
