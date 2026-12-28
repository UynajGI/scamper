//! Slow stochastic checks. These are secondary regression tests, not the
//! primary proof of correctness. Every target comes from exact enumeration.

use super::common::exact_ising_moments;
use carlo_rs::{Params, RayonBackend, RunConfig, Scheduler};
use cmc_rs::{build_chain, ClassicalMC, IsingModel, MetropolisCore};

#[test]
fn geyer_stops_at_zero_pairs_across_units_and_offsets() {
    use cmc_rs::statistics::checked_integrated_time;
    for scale in [1.0, 5.0, 2.0_f64.powi(-300), 2.0_f64.powi(300)] {
        for offset in [0.0, 1.0, -5.0] {
            let data = [0., 0., 2., 1., 1., 1., 2., 2., 1., 2.].map(|x| (x + offset) * scale);
            let tau = checked_integrated_time(&data).unwrap();
            assert!((tau - 0.6).abs() < 1e-12, "tau={tau}");
        }
    }
}

#[test]
fn geyer_matches_integer_autocovariance_on_every_short_binary_trace() {
    use cmc_rs::statistics::checked_statistical_efficiency;

    for n in 2..=12 {
        for mask in 0..1usize << n {
            let count = i64::from(mask.count_ones());
            let centered = |i| n as i64 * ((mask >> i) & 1usize) as i64 - count;
            let mut lag = vec![0_i64; n];
            for i in 0..n {
                for j in i..n {
                    lag[j - i] += centered(i) * centered(j);
                }
            }
            let pairs: i64 = lag
                .as_chunks::<2>()
                .0
                .iter()
                .map(|x| x[0] + x[1])
                .take_while(|&x| x > 0)
                .sum();
            for unit in [f64::from_bits(1), 1.0, f64::MAX] {
                let data: Vec<_> = (0..n)
                    .map(|i| if mask & (1 << i) == 0 { 0.0 } else { unit })
                    .collect();
                let result = checked_statistical_efficiency(&data, 2.0);
                if lag[0] == 0 {
                    assert!(result.is_none());
                    continue;
                }
                let expected = (n as i64 * lag[0]) as f64 / (2 * pairs - lag[0]).max(lag[0]) as f64;
                let result = result.unwrap();
                assert!(
                    (result.effective_samples - expected).abs() < 1e-12,
                    "n={n}, mask={mask}, unit={unit:e}"
                );
                assert!((result.effective_samples_per_second - 0.5 * expected).abs() < 1e-12);
            }
        }
    }
}

#[test]
#[ignore = "long statistical regression against exact finite-system moments"]
fn metropolis_energy_matches_exact_four_site_distribution_with_error_budget() {
    let beta = 0.61;
    let lattice = build_chain(4, true);
    let (_, exact_energy, _, _) = exact_ising_moments(&lattice, 1.0, beta);
    let mut params = Params::new();
    params.set("lattice_type", "chain");
    params.set("L", 4usize);
    params.set("pbc", true);
    params.set("beta", beta);
    params.set("J", 1.0);
    let config = RunConfig {
        thermalization_sweeps: 20_000,
        measurement_sweeps: 400_000,
        binsize: 200,
        base_seed: 0x5059_5349_4353,
        ..Default::default()
    };
    let results = Scheduler::new(RayonBackend::new(1), config)
        .run_one::<ClassicalMC<IsingModel, MetropolisCore>>(&params);
    let estimate = results.get("Energy").unwrap();
    let budget = (6.0 * estimate.stderr).max(0.02);
    assert!(
        (estimate.mean - exact_energy).abs() <= budget,
        "measured={} exact={} stderr={} budget={}",
        estimate.mean,
        exact_energy,
        estimate.stderr,
        budget
    );
}
