//! Short diagnostic at the smallest square in Kong et al. (2025), §4.
//! Run `cargo run --release -p qmc-rs --example phase_h_kong_probe -- fft 1`
//! for four initial sweeps. Optional FFT arguments give equilibration sweeps,
//! measurement blocks, sweeps per block and seed, in that order. The `thermal`
//! mode takes the same arguments and projects each configuration to the fixed
//! particle sector. `thermal-ordered` starts from temporally constant
//! checkerboard fields for an equilibration check. `dqmc` runs the legacy
//! startup diagnostic. `fft-phase-bound U` computes an equilibrium bound for
//! the exact permutation-resolved modulus ensemble without Monte Carlo.
//! Use `20` for strong coupling. `fft-block U LINKS WARM BLOCKS SIZE SEED`
//! starts with random fields and diagonal paths, `fft-block-ordered` with
//! static checkerboard fields and the same initial paths for a given seed.
//! `fft-strict` and `fft-strict-ordered` take the same block arguments and
//! preserve the exact support of binary fields without a link floor.
//! The last two columns in these modes are unsigned diagnostics only.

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

/// Upper bound on the half-filled `ln |Z / Z_modulus|`.
///
/// Uses exact link magnitudes. Flooring zeros for numerical sampling changes
/// the weight of those configurations, so the bound is for Eq. (21)'s target.
fn log_fft_phase_bound(model: &HubbardModel, grid: &MomentumGrid) -> f64 {
    let sites = grid.site_count();
    let particles = sites / 2;
    let mut energies: Vec<_> = (0..sites)
        .map(|k| grid.dispersion(k, model.hopping(), model.chemical_potential()))
        .collect();
    energies.sort_unstable_by(f64::total_cmp);
    let fermion_kinetic_min = 2.0 * energies[..particles].iter().sum::<f64>();
    let all_in_lowest = 2.0 * particles as f64 * energies[0];
    let log_dimension = 2.0
        * (0..particles)
            .map(|j| ((sites - j) as f64 / (j + 1) as f64).ln())
            .sum::<f64>();

    // Restrict the nonnegative denominator to all k at the lowest energy.
    // Every closure contributes on these paths, cancelling the particles!
    // divisor for each spin. For j plus fields and m=(2j-V)/V, the pair
    // of diagonal HS factors is cosh²(λ) * (1 - tanh²(λ) * m²).
    let tanh_squared = -(-model.delta_tau() * model.interaction()).exp_m1();
    let mut binomial_mass = 0.5_f64.powi(sites as i32);
    let mut field_average = 0.0;
    for plus in 0..=sites {
        let imbalance = 2.0 * plus as f64 / sites as f64 - 1.0;
        field_average +=
            binomial_mass * (1.0 - tanh_squared * imbalance * imbalance).powi(particles as i32);
        binomial_mass *= (sites - plus) as f64 / (plus + 1) as f64;
    }
    // The centered Hirsch prefactor exp(-dt * U * V / 4) times
    // cosh^(2*particles)(λ) gives exp(dt * U * V / 4) at half filling.
    // This is also the potential norm in the signed trace upper bound, so
    // the two factors cancel. The residual field average enters per slice.
    log_dimension + model.beta() * (all_in_lowest - fermion_kinetic_min)
        - model.slices() as f64 * field_average.ln()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let method = args
        .next()
        .ok_or("expected fft, fft-phase-bound, thermal, thermal-ordered or dqmc")?;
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
        "fft" | "fft-block" | "fft-block-ordered" | "fft-strict" | "fft-strict-ordered" => {
            let links = if method == "fft" {
                None
            } else {
                Some(args.next().ok_or("expected FFBS link count")?.parse()?)
            };
            let plan = MeasurementPlan::parse(&mut args, &mut rng)?;
            let grid = MomentumGrid::square(8, 8)?;
            let staggered = grid.index(&[4, 4]);
            let kernel = FourierKernel::from_hubbard(&model, grid)?;
            let mut sampler =
                CoupledWorldlineSampler::new(kernel, 32, FieldUpdate::Gibbs, &mut rng)?;
            if links.is_some() {
                sampler.set_block_links(links)?;
                // A checkerboard has sparse Fourier support. Start inside it,
                // including at the endpoints pinned by the first FFBS pass.
                let mut fields = sampler.fields().to_vec();
                if method.ends_with("-ordered") {
                    for (i, field) in fields.iter_mut().enumerate() {
                        *field = if (i / 8 + i % 8) % 2 == 0 { 1 } else { -1 };
                    }
                }
                let paths: Vec<_> = (0..2)
                    .flat_map(|spin| sampler.momenta(spin))
                    .map(|path| vec![path[0]; path.len()])
                    .collect();
                let image: Vec<_> = (0..32).cycle().take(64).collect();
                sampler.set_configuration(&fields, &paths, &image)?;
                if method.starts_with("fft-strict") {
                    sampler.enable_strict_modulus()?;
                }
            }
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
                if links.is_some() {
                    println!("# extra columns: unsigned_step unsigned_Szz");
                }
                for block in 1..=blocks {
                    let mut unsigned_step = 0.0;
                    let mut unsigned_spin = 0.0;
                    let mut phase_sum = C64::default();
                    let mut momentum_sum = C64::default();
                    let mut spin_sum = C64::default();
                    for _ in 0..block_size {
                        sampler.sweep(&mut rng);
                        let phase = sampler.configuration_weight().signed_phase();
                        let up = sampler.momentum_histogram(0);
                        let down = sampler.momentum_histogram(1);
                        phase_sum += phase;
                        let step = up[0] + down[0] - up[staggered] - down[staggered];
                        let factor = sampler.spin_structure_factor_z(staggered)?;
                        unsigned_step += step;
                        unsigned_spin += factor;
                        momentum_sum += phase.scale(step);
                        spin_sum += phase.scale(factor);
                    }
                    let normalize = 1.0 / f64::from(block_size);
                    let phase = phase_sum.scale(normalize);
                    let momentum = momentum_sum.scale(normalize);
                    let spin = spin_sum.scale(normalize);
                    let extra = if links.is_some() {
                        format!(
                            " {:.12e} {:.12e}",
                            unsigned_step * normalize,
                            unsigned_spin * normalize
                        )
                    } else {
                        String::new()
                    };
                    println!(
                        "block {block} {:.12e} {:.12e} {:.12e} {:.12e} {:.12e} {:.12e}{extra}",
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
        "fft-phase-bound" => {
            if args.next().is_some() {
                return Err("fft-phase-bound expects only U/t".into());
            }
            let grid = MomentumGrid::square(8, 8)?;
            let log_bound = log_fft_phase_bound(&model, &grid);
            println!(
                "U/t={interaction} ln |mean phase| <= {log_bound:.9} (log10 <= {:.9})",
                log_bound / std::f64::consts::LN_10
            );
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
        _ => return Err("expected fft, fft-phase-bound, thermal, thermal-ordered or dqmc".into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_bound_contains_the_exact_free_four_site_ratio() {
        let beta = 1.5;
        let model =
            HubbardModel::new(CsrGraph::chain(4, true).unwrap(), 1.0, 0.0, 0.0, beta, 4).unwrap();
        let grid = MomentumGrid::chain(4).unwrap();
        // For either spin the four levels are -2, 0, 0 and 2. Sum the six
        // distinct pairs for the fermionic trace and add the four repeated
        // pairs for the nonnegative permutation sum in the free case.
        let fermion_trace = 2.0 * ((2.0 * beta).exp() + 1.0 + (-2.0 * beta).exp());
        let modulus_trace = fermion_trace + (4.0 * beta).exp() + 2.0 + (-4.0 * beta).exp();
        let exact_log_phase = 2.0 * (fermion_trace / modulus_trace).ln();
        let log_bound = log_fft_phase_bound(&model, &grid);
        assert!((log_bound - (36.0_f64.ln() - 4.0 * beta)).abs() < 1e-12);
        assert!(exact_log_phase <= log_bound && log_bound < 0.0);
    }
}
