//! Short diagnostic at the smallest square in Kong et al. (2025), §4.
//! Run `cargo run --release -p qmc-rs --example phase_h_kong_probe -- fft 1`
//! for four initial sweeps. Optional FFT arguments give equilibration sweeps,
//! measurement blocks, sweeps per block and seed, in that order. Use `dqmc`
//! for the determinant comparison and `20` for strong coupling.

use qmc_rs::fermion::dqmc::DqmcSampler;
use qmc_rs::fermion::fft::{
    CoupledWorldlineSampler, FieldUpdate, FourierKernel, MomentumGrid, C64,
};
use qmc_rs::fermion::hubbard::HubbardModel;
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let method = args.next().ok_or("expected fft or dqmc")?;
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
            let equilibration = args.next().map(|value| value.parse::<u32>()).transpose()?;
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
                rng = Xoshiro256PlusPlus::seed_from_u64(seed.parse()?);
            }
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
            if let Some(equilibration) = equilibration {
                if blocks < 2 || block_size == 0 {
                    return Err("expected at least two nonempty measurement blocks".into());
                }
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
        _ => return Err("expected fft or dqmc".into()),
    }
    Ok(())
}
