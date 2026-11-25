//! Short diagnostic at the smallest square in Kong et al. (2025), §4.
//! Run `cargo run --release -p qmc-rs --example phase_h_kong_probe -- fft 1`
//! for four initial sweeps. Use `dqmc` for the determinant comparison and
//! `20` for strong coupling. The DQMC sweep can take several minutes.

use qmc_rs::fermion::dqmc::DqmcSampler;
use qmc_rs::fermion::fft::{CoupledWorldlineSampler, FieldUpdate, FourierKernel, MomentumGrid};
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
            let kernel = FourierKernel::from_hubbard(&model, MomentumGrid::square(8, 8)?)?;
            let mut sampler =
                CoupledWorldlineSampler::new(kernel, 32, FieldUpdate::Gibbs, &mut rng)?;
            println!(
                "U={interaction} init {:.3} s log modulus {}",
                started.elapsed().as_secs_f64(),
                sampler.log_modulus()
            );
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
