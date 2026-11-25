//! Short diagnostic at the smallest square in Kong et al. (2025), §4.
//! Run `cargo run --release -p qmc-rs --example phase_h_kong_probe -- fft 1`
//! for four initial sweeps. Optional FFT arguments give equilibration sweeps,
//! measurement blocks, sweeps per block and seed, in that order. The `thermal`
//! mode takes the same arguments and projects each configuration to the fixed
//! particle sector. `thermal-ordered` starts from temporally constant
//! checkerboard fields for an equilibration check. `dqmc` runs the legacy
//! startup diagnostic. Use `20` for strong coupling.

use qmc_rs::fermion::dqmc::DqmcSampler;
use qmc_rs::fermion::dqmc_canonical::canonical_configuration;
use qmc_rs::fermion::fft::{
    CoupledWorldlineSampler, FieldUpdate, FourierKernel, MomentumGrid, C64,
};
use qmc_rs::fermion::hubbard::HubbardModel;
use qmc_rs::fermion::ThermalDqmcSampler;
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::time::Instant;

struct MeasurementPlan {
    equilibration: u32,
    blocks: u32,
    block_size: u32,
}

impl MeasurementPlan {
    fn parse(
        args: &mut impl Iterator<Item = String>,
        rng: &mut Xoshiro256PlusPlus,
    ) -> Result<Option<Self>, Box<dyn std::error::Error>> {
        let Some(equilibration) = args.next() else {
            return Ok(None);
        };
        let blocks = args
            .next()
            .map(|value| value.parse())
            .transpose()?
            .unwrap_or(8);
        let block_size = args
            .next()
            .map(|value| value.parse())
            .transpose()?
            .unwrap_or(8);
        if let Some(seed) = args.next() {
            *rng = Xoshiro256PlusPlus::seed_from_u64(seed.parse()?);
        }
        if blocks < 2 || block_size == 0 || args.next().is_some() {
            return Err("expected at least two nonempty blocks and no extra arguments".into());
        }
        Ok(Some(Self {
            equilibration: equilibration.parse()?,
            blocks,
            block_size,
        }))
    }
}

fn thermal_comparison(
    model: HubbardModel,
    plan: MeasurementPlan,
    ordered_start: bool,
    rng: &mut Xoshiro256PlusPlus,
) -> Result<(), Box<dyn std::error::Error>> {
    let grid = MomentumGrid::square(8, 8)?;
    let staggered = grid.index(&[4, 4]);
    let mut sampler = if ordered_start {
        let fields = (0..model.field_count())
            .map(|index| {
                if (index / 8 + index % 8) % 2 == 0 {
                    1
                } else {
                    -1
                }
            })
            .collect();
        ThermalDqmcSampler::from_fields(model.clone(), fields)?
    } else {
        ThermalDqmcSampler::new(model.clone(), rng)?
    };
    for _ in 0..plan.equilibration {
        sampler.sweep(rng)?;
    }
    println!("# block index canonical_weight signed_step signed_Szz");
    for block in 1..=plan.blocks {
        let mut weight_sum = 0.0;
        let mut momentum_sum = 0.0;
        let mut spin_sum = 0.0;
        for _ in 0..plan.block_size {
            sampler.sweep(rng)?;
            let projection = canonical_configuration(&model, sampler.fields(), [32, 32])?;
            let (sign, log_weight) = projection.sign_and_log_abs_weight();
            let log_ratio = log_weight - sampler.log_abs_weight();
            let weight = log_ratio.exp();
            // Particle-hole symmetry makes the two half-filled spin
            // coefficients have matching signs. Other sectors can be signed.
            if sign != 1.0 || !log_ratio.is_finite() || !weight.is_finite() || weight == 0.0 {
                return Err(format!(
                    "invalid canonical/grand-canonical weight: sign={sign} log ratio={log_ratio}"
                )
                .into());
            }
            let up = projection.up.momentum_occupations(&grid)?;
            let down = projection.down.momentum_occupations(&grid)?;
            let step = up[0].re + down[0].re - up[staggered].re - down[staggered].re;
            let spin = projection.longitudinal_structure_factor(&grid)?[staggered];
            weight_sum += weight;
            momentum_sum += weight * step;
            spin_sum += weight * spin;
        }
        let count = f64::from(plan.block_size);
        println!(
            "block {block} {:.12e} {:.12e} {:.12e}",
            weight_sum / count,
            momentum_sum / count,
            spin_sum / count
        );
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let method = args
        .next()
        .ok_or("expected fft, thermal, thermal-ordered or dqmc")?;
    let interaction: f64 = args.next().ok_or("expected Hubbard U/t")?.parse()?;
    let model = HubbardModel::new(
        CsrGraph::square(8, 8, true)?,
        1.0,
        interaction,
        0.0,
        32.0,
        1024,
    )?;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x2173);
    let started = Instant::now();
    match method.as_str() {
        "fft" => {
            let plan = MeasurementPlan::parse(&mut args, &mut rng)?;
            let grid = MomentumGrid::square(8, 8)?;
            let staggered = grid.index(&[4, 4]);
            let kernel = FourierKernel::from_hubbard(&model, grid)?;
            let mut sampler =
                CoupledWorldlineSampler::new(kernel, 32, FieldUpdate::Gibbs, &mut rng)?;
            println!(
                "U={interaction} init {:.3} s log modulus {}",
                started.elapsed().as_secs_f64(),
                sampler.log_modulus()
            );
            if let Some(MeasurementPlan {
                equilibration,
                blocks,
                block_size,
            }) = plan
            {
                for _ in 0..equilibration {
                    sampler.sweep(&mut rng);
                }
                println!("# block index phase.re phase.im signed_step.re signed_step.im signed_Szz.re signed_Szz.im");
                for block in 1..=blocks {
                    let mut phase_sum = C64::default();
                    let mut momentum_sum = C64::default();
                    let mut spin_sum = C64::default();
                    for _ in 0..block_size {
                        sampler.sweep(&mut rng);
                        let phase = sampler.configuration_weight().signed_phase();
                        let up = sampler.momentum_histogram(0);
                        let down = sampler.momentum_histogram(1);
                        phase_sum += phase;
                        momentum_sum +=
                            phase.scale(up[0] + down[0] - up[staggered] - down[staggered]);
                        spin_sum += phase.scale(sampler.spin_structure_factor_z(staggered)?);
                    }
                    let normalize = 1.0 / f64::from(block_size);
                    let phase = phase_sum.scale(normalize);
                    let momentum = momentum_sum.scale(normalize);
                    let spin = spin_sum.scale(normalize);
                    println!(
                        "block {block} {:.12e} {:.12e} {:.12e} {:.12e} {:.12e} {:.12e}",
                        phase.re, phase.im, momentum.re, momentum.im, spin.re, spin.im
                    );
                }
            } else {
                for number in 1..=4 {
                    let sweep = Instant::now();
                    sampler.sweep(&mut rng);
                    println!(
                        "sweep {number} {:.3} s accumulated phase {:?}",
                        sweep.elapsed().as_secs_f64(),
                        sampler.average_phase()
                    );
                }
            }
        }
        "thermal" | "thermal-ordered" => {
            let plan = MeasurementPlan::parse(&mut args, &mut rng)?
                .ok_or("thermal mode requires the equilibration sweep count")?;
            thermal_comparison(model, plan, method == "thermal-ordered", &mut rng)?;
        }
        "dqmc" => {
            let mut sampler = DqmcSampler::with_stabilization(model, &mut rng, true)?;
            println!(
                "U={interaction} init {:.3} s {:?}",
                started.elapsed().as_secs_f64(),
                sampler.measure()
            );
            let sweep = Instant::now();
            let report = sampler.sweep(&mut rng);
            println!(
                "sweep {:.3} s {report:?} {:?}",
                sweep.elapsed().as_secs_f64(),
                sampler.measure()
            );
        }
        _ => return Err("expected fft, thermal, thermal-ordered or dqmc".into()),
    }
    Ok(())
}
