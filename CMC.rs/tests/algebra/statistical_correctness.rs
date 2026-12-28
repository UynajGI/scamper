//! Statistical correctness tests for classical Monte Carlo sampling.
//!
//! Verifies that measured observables match exact enumeration for small systems.

use carlo_rs::{Params, RayonBackend, RunConfig, Scheduler};
use cmc_rs::{ClassicalMC, Hamiltonian, IsingModel, MetropolisCore, PottsModel, SWCore, WolffCore};

mod efficiency {
    use cmc_rs::statistics::{checked_statistical_efficiency, statistical_efficiency};
    use rand::{RngExt, SeedableRng};
    use rand_xoshiro::Xoshiro256PlusPlus;

    #[test]
    fn changing_units_preserves_ess() {
        let mut step = [1.0_f64; 64];
        step[..32].fill(-1.0);
        let reference = statistical_efficiency(&step, 1.0).effective_samples;
        assert!(reference < 64.0);
        for factor in [1e-10, f64::from_bits(1), f64::MAX] {
            let scaled = step.map(|x| x * factor);
            let result = statistical_efficiency(&scaled, 1.0);
            assert!((result.effective_samples / reference - 1.0).abs() < 1e-10);
            assert_eq!(checked_statistical_efficiency(&scaled, 1.0), Some(result));
        }
        let adjacent = step.map(|x| if x < 0.0 { 1.0 } else { 1.0 + f64::EPSILON });
        let result = checked_statistical_efficiency(&adjacent, 1.0).unwrap();
        assert!((result.effective_samples / reference - 1.0).abs() < 1e-10);
    }

    #[test]
    fn checked_excludes_unrankable_runs_and_legacy_keeps_fallbacks() {
        for samples in [&[][..], &[1.0], &[3.0; 64]] {
            assert_eq!(checked_statistical_efficiency(samples, 2.0), None);
            let legacy = statistical_efficiency(samples, 2.0);
            assert_eq!(legacy.integrated_autocorrelation_time, 0.5);
            assert_eq!(legacy.effective_samples, samples.len() as f64);
            assert_eq!(
                legacy.effective_samples_per_second,
                samples.len() as f64 / 2.0
            );
        }
        for time in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::from_bits(1)] {
            assert_eq!(checked_statistical_efficiency(&[1.0, 2.0], time), None);
        }
        for value in [f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
            assert_eq!(checked_statistical_efficiency(&[1.0, value], 1.0), None);
        }
        assert_eq!(
            statistical_efficiency(&[1.0, 2.0], 0.0).effective_samples_per_second,
            0.0
        );
    }

    #[test]
    fn geyer_counts_complete_pairs_from_lag_zero() {
        // Raw lag products are 8, 5, 2, -1, -4, -3, -2, -1.
        // Keep (8+5) and (2-1), giving tau = 14/8 - 1/2.
        let step = [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0];
        let result = checked_statistical_efficiency(&step, 2.0).unwrap();
        assert_eq!(result.integrated_autocorrelation_time, 1.25);
        assert_eq!(result.effective_samples, 3.2);
        assert_eq!(result.effective_samples_per_second, 1.6);
        let alternating = checked_statistical_efficiency(&[-1.0, 1.0, -1.0, 1.0], 1.0).unwrap();
        assert_eq!(alternating.effective_samples, 4.0);
    }

    #[test]
    fn stationary_ar1_ess_calibration() {
        const N: usize = 16_384;
        const REPEATS: usize = 32;
        for (case, rho) in [0.0_f64, 0.5, 0.9].into_iter().enumerate() {
            let target = (1.0 - rho) / (1.0 + rho);
            let mut ratios = [0.0; REPEATS];
            for (run, ratio) in ratios.iter_mut().enumerate() {
                let mut rng = Xoshiro256PlusPlus::seed_from_u64((case * REPEATS + run) as u64);
                let mut normal = || {
                    let radius = (-2.0 * (1.0 - rng.random::<f64>()).ln()).sqrt();
                    radius * (std::f64::consts::TAU * rng.random::<f64>()).cos()
                };
                // Draw the initial state from the invariant N(0,1) law.
                let mut x = normal();
                let sigma = (1.0 - rho * rho).sqrt();
                let samples: Vec<_> = (0..N)
                    .map(|_| {
                        x = rho * x + sigma * normal();
                        x
                    })
                    .collect();
                *ratio = checked_statistical_efficiency(&samples, 1.0)
                    .unwrap()
                    .effective_samples
                    / N as f64;
            }
            let mean = ratios.iter().sum::<f64>() / REPEATS as f64;
            let bias = mean - target;
            let variance =
                ratios.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / (REPEATS - 1) as f64;
            let half_width = 2.04 * (variance / REPEATS as f64).sqrt(); // t(31), 95%
            eprintln!(
                "rho={rho} ESS/N mean={mean} target={target} bias={bias} 95% mean CI=[{}, {}]",
                mean - half_width,
                mean + half_width
            );
            assert!(bias.abs() < 0.08 * target, "rho={rho}, bias={bias}");
        }
    }
}

// ---------------------------------------------------------------------------
// Exact enumeration helpers
// ---------------------------------------------------------------------------

/// Boltzmann weight for a configuration: exp(-beta * energy)
fn boltzmann_weight(energy: f64, beta: f64) -> f64 {
    (-beta * energy).exp()
}

/// Enumerate all Ising configurations (2^N states) and compute exact <E>.
fn exact_ising_mean_energy(n: usize, j: f64, beta: f64, pbc: bool) -> f64 {
    let model = IsingModel::new(j);
    let lattice = cmc_rs::build_chain(n, pbc);
    let mut z = 0.0_f64;
    let mut weighted_e = 0.0_f64;
    for mask in 0..(1u32 << n) {
        let spins: Vec<f64> = (0..n)
            .map(|i| if (mask >> i) & 1 == 1 { 1.0 } else { -1.0 })
            .collect();
        let e = model.compute_total_energy(&spins, &lattice, 1.0);
        let w = boltzmann_weight(e, beta);
        z += w;
        weighted_e += e * w;
    }
    weighted_e / z
}

// ---------------------------------------------------------------------------
// A.1: Ising exact enumeration (N=2,3,4)
// ---------------------------------------------------------------------------

#[test]
fn exact_ising_n2_energy() {
    let exact = exact_ising_mean_energy(2, 1.0, 0.5, true);
    let mut params = Params::new();
    params.set("L", 2);
    params.set("J", 1.0);
    params.set("beta", 0.5);
    let config = RunConfig {
        thermalization_sweeps: 5000,
        measurement_sweeps: 10000,
        binsize: 200,
        base_seed: 42,
        ..Default::default()
    };
    let scheduler = Scheduler::new(RayonBackend::new(1), config);
    let results = scheduler.run_one::<ClassicalMC<IsingModel, MetropolisCore>>(&params);
    let e = results.get("Energy").expect("Energy missing");
    assert!(
        (e.mean - exact).abs() < 3.0 * e.stderr.max(1e-4),
        "MC {:.6} ± {:.6}, exact {:.6}",
        e.mean,
        e.stderr,
        exact
    );
}

#[test]
fn exact_ising_n3_energy() {
    let exact = exact_ising_mean_energy(3, 1.0, 0.5, true);
    let mut params = Params::new();
    params.set("L", 3);
    params.set("J", 1.0);
    params.set("beta", 0.5);
    let config = RunConfig {
        thermalization_sweeps: 5000,
        measurement_sweeps: 10000,
        binsize: 200,
        base_seed: 42,
        ..Default::default()
    };
    let scheduler = Scheduler::new(RayonBackend::new(1), config);
    let results = scheduler.run_one::<ClassicalMC<IsingModel, MetropolisCore>>(&params);
    let e = results.get("Energy").expect("Energy missing");
    assert!(
        (e.mean - exact).abs() < 3.0 * e.stderr.max(1e-4),
        "MC {:.6} ± {:.6}, exact {:.6}",
        e.mean,
        e.stderr,
        exact
    );
}

#[test]
fn exact_ising_n4_energy() {
    let exact = exact_ising_mean_energy(4, 1.0, 0.5, true);
    let mut params = Params::new();
    params.set("L", 4);
    params.set("J", 1.0);
    params.set("beta", 0.5);
    let config = RunConfig {
        thermalization_sweeps: 5000,
        measurement_sweeps: 10000,
        binsize: 200,
        base_seed: 42,
        ..Default::default()
    };
    let scheduler = Scheduler::new(RayonBackend::new(1), config);
    let results = scheduler.run_one::<ClassicalMC<IsingModel, MetropolisCore>>(&params);
    let e = results.get("Energy").expect("Energy missing");
    assert!(
        (e.mean - exact).abs() < 3.0 * e.stderr.max(1e-4),
        "MC {:.6} ± {:.6}, exact {:.6}",
        e.mean,
        e.stderr,
        exact
    );
}

// ---------------------------------------------------------------------------
// A.2: Potts q=3 energy distribution on N=4 chain
// ---------------------------------------------------------------------------

#[test]
fn potts_q3_n4_energy_distribution() {
    let n = 4;
    let q = 3;
    let j = 1.0;
    let beta = 0.25;
    let model = PottsModel::new(j, q);
    let lattice = cmc_rs::build_chain(n, true);

    // Enumerate all q^N = 81 states
    let mut z = 0.0_f64;
    let mut weighted_e = 0.0_f64;
    for state in 0..(q as u32).pow(n as u32) {
        let mut s = state;
        let spins: Vec<f64> = (0..n)
            .map(|_| {
                let val = (s % q as u32) as f64;
                s /= q as u32;
                val
            })
            .collect();
        let e = model.compute_total_energy(&spins, &lattice, 1.0);
        let w = boltzmann_weight(e, beta);
        z += w;
        weighted_e += e * w;
    }
    let exact_mean = weighted_e / z;

    let mut params = Params::new();
    params.set("L", n);
    params.set("J", j);
    params.set("q", q);
    params.set("beta", beta);
    let config = RunConfig {
        thermalization_sweeps: 5000,
        measurement_sweeps: 10000,
        binsize: 200,
        base_seed: 42,
        ..Default::default()
    };
    let scheduler = Scheduler::new(RayonBackend::new(1), config);
    let results = scheduler.run_one::<ClassicalMC<PottsModel, MetropolisCore>>(&params);
    let e = results.get("Energy").expect("Energy missing");
    assert!(
        (e.mean - exact_mean).abs() < 3.0 * e.stderr.max(5e-3),
        "MC {:.6} ± {:.6}, exact {:.6}",
        e.mean,
        e.stderr,
        exact_mean
    );
}

// ---------------------------------------------------------------------------
// A.3: Algorithm consistency — Metropolis, Wolff, SW give same means
// ---------------------------------------------------------------------------

fn run_ising_8x8<A>(seed: u64) -> (f64, f64, f64, f64)
where
    A: cmc_rs::Algorithm<IsingModel> + Default,
{
    let mut params = Params::new();
    params.set("Lx", 8);
    params.set("Ly", 8);
    params.set("J", 1.0);
    params.set("beta", 0.44);
    let config = RunConfig {
        thermalization_sweeps: 2000,
        measurement_sweeps: 5000,
        binsize: 200,
        base_seed: seed,
        ..Default::default()
    };
    let scheduler = Scheduler::new(RayonBackend::new(1), config);
    let results = scheduler.run_one::<ClassicalMC<IsingModel, A>>(&params);
    let e = results.get("Energy").expect("Energy missing");
    let m = results.get("Magnetization").expect("Magnetization missing");
    (e.mean, e.stderr, m.mean, m.stderr)
}

#[test]
fn algorithm_consistency_ising_8x8() {
    let seed = 42;
    let (e_met, se_met, m_met, sm_met) = run_ising_8x8::<MetropolisCore>(seed);
    let (e_wolff, se_wolff, m_wolff, sm_wolff) = run_ising_8x8::<WolffCore>(seed);
    let (e_sw, se_sw, m_sw, sm_sw) = run_ising_8x8::<SWCore>(seed);

    // 3-sigma check: all pairs must be within 3 sigma
    for (label_a, ea, sea, ma, sma) in [
        ("met", e_met, se_met, m_met, sm_met),
        ("wolff", e_wolff, se_wolff, m_wolff, sm_wolff),
        ("sw", e_sw, se_sw, m_sw, sm_sw),
    ] {
        for (label_b, eb, seb, mb, smb) in [
            ("met", e_met, se_met, m_met, sm_met),
            ("wolff", e_wolff, se_wolff, m_wolff, sm_wolff),
            ("sw", e_sw, se_sw, m_sw, sm_sw),
        ] {
            if label_a == label_b {
                continue;
            }
            let e_diff = (ea - eb).abs();
            let e_sigma = (sea.powi(2) + seb.powi(2)).sqrt().max(1e-4);
            assert!(
                e_diff < 3.0 * e_sigma,
                "Energy {label_a} vs {label_b}: diff={e_diff:.6}, 3σ={:.6}",
                3.0 * e_sigma
            );
            let m_diff = (ma - mb).abs();
            let m_sigma = (sma.powi(2) + smb.powi(2)).sqrt().max(1e-4);
            assert!(
                m_diff < 3.0 * m_sigma,
                "Mag {label_a} vs {label_b}: diff={m_diff:.6}, 3σ={:.6}",
                3.0 * m_sigma
            );
        }
    }
}

// ---------------------------------------------------------------------------
// A.5: Fixed seed reproducibility
// ---------------------------------------------------------------------------

#[test]
fn fixed_seed_reproducibility() {
    let seed = 12345;
    let run = || {
        let mut params = Params::new();
        params.set("Lx", 4);
        params.set("Ly", 4);
        params.set("J", 1.0);
        params.set("beta", 0.5);
        let config = RunConfig {
            thermalization_sweeps: 100,
            measurement_sweeps: 200,
            binsize: 10,
            base_seed: seed,
            ..Default::default()
        };
        let scheduler = Scheduler::new(RayonBackend::new(1), config);
        let results = scheduler.run_one::<ClassicalMC<IsingModel, MetropolisCore>>(&params);
        let e = results.get("Energy").expect("Energy missing");
        (e.mean, e.stderr)
    };

    let (e1, se1) = run();
    let (e2, se2) = run();
    assert!(
        (e1 - e2).abs() < 1e-14,
        "Reproducibility failed: {e1} vs {e2}"
    );
    assert!(
        (se1 - se2).abs() < 1e-14,
        "Reproducibility failed: {se1} vs {se2}"
    );
}

// ---------------------------------------------------------------------------
// A.4: PT energy consistency under beta changes
// ---------------------------------------------------------------------------

#[test]
fn pt_energy_consistency_under_parameter_change() {
    use carlo_rs::{FromParams, ParallelTemperingCompatible};
    use rand::SeedableRng;

    let mut params = Params::new();
    params.set("L", 4usize);
    params.set("J", 1.0);
    params.set("beta", 1.0);

    let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(12);
    let mc =
        <ClassicalMC<IsingModel, MetropolisCore> as FromParams>::from_params(&params, &mut rng)
            .unwrap();

    // log_weight_ratio for "beta" uses physical energy (not beta*E):
    // log_weight_ratio("beta", new_beta) = (beta_old - beta_new) * energy
    let beta_old = mc.system.beta;
    let beta_new = 2.0;
    let ratio = mc.log_weight_ratio("beta", beta_new);
    assert_eq!(ratio, (beta_old - beta_new) * mc.system.energy);

    // After change_parameter("beta", new_beta), energy must be recomputed
    // (physical energy is beta-independent, but cache is refreshed)
    let mut mc = mc;
    let energy_before = mc.system.energy;
    mc.change_parameter("beta", 2.0);
    assert_eq!(mc.system.beta, 2.0);
    // Physical energy should be unchanged (or recomputed to same value)
    assert!(
        (mc.system.energy - energy_before).abs() < 1e-12,
        "physical energy must be invariant under beta change"
    );
}
