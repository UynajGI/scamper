#![cfg(not(debug_assertions))]
//! Production-scale anchors for F5-W1: the full-topology DiagMC sampler of the
//! single-site Holstein self-energy.
//!
//! `src/diagrammatic/diagmc.rs` already validates the sampler against the exact
//! enumeration of its own configuration space at small `max_order`. This file
//! is the release-only counterpart and it adds the three things the debug suite
//! cannot afford:
//!
//! 1. the *order distribution* at a coupling where several orders are
//!    populated, from a cold (vacuum, no thermalization) and from an
//!    equilibrated start, with the `zero_returns` classification of the
//!    second-order words printed next to the sampled topology fractions, and
//!    with a 300 000-sweep anchor against `exact_absolute_order_weight` at
//!    `cutoff = 8` so the distribution is checked against the exact
//!    configuration space, not just against itself;
//! 2. `tadpole_dressed_self_energy` against the resummed word space
//!    (`expressible_self_energy`) at three Matsubara frequencies and four
//!    couplings: the difference is finite, equals the irreducible word sum
//!    exactly, and grows monotonically with `g`;
//! 3. the cost curve for `max_order` 2, 4, 6, 8. Fixed-seed runs check the
//!    order histogram and growth in the mean number of sampled vertices.
//!    Timings are always reported. Set `QMC_DIAGMC_STRICT_TIMING=1` to require
//!    non-decreasing minimum wall-clock time per sweep over three repeats.
//!
//! Scope, stated up front because it bounds every number below: the word space
//! samples the whole `2 n`-vertex matching space but *not* the self-energy
//! insertions at the two external points, and it has no hot-start hook --
//! `TopologySampler::run` always starts from the empty configuration, so the
//! "cold" start below is `thermalization = 0` and the "hot" start is the same
//! chain after 20 000 thermalization sweeps, not an independently prepared
//! high-order configuration.

use std::time::Instant;

use qmc_rs::diagrammatic::diagmc::{
    exact_absolute_order_weight, exact_irreducible_split, expressible_self_energy,
    tadpole_dressed_self_energy, zero_returns, Pairing, PhononEnd, SelfEnergyDiagram,
    TopologySampler,
};
use qmc_rs::diagrammatic::HolsteinModel;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

/// `beta = 4`, `Omega = 1`, `epsilon = 0`, and the coupling under test.
fn holstein(coupling: f64) -> HolsteinModel {
    HolsteinModel::new(0.0, 1.0, coupling, 4.0).expect("valid Holstein model")
}

/// The three canonical second-order words of the module documentation:
/// nested `[a [b] a]`, crossed `[a [b a] b]` and sequential `[a] [b]`.
fn second_order_words() -> [(&'static str, Vec<PhononEnd>); 3] {
    let word = |ends: &[(usize, i8)]| -> Vec<PhononEnd> {
        ends.iter()
            .map(|&(line, sign)| PhononEnd { line, sign })
            .collect()
    };
    [
        ("nested", word(&[(0, 1), (1, 1), (1, -1), (0, -1)])),
        ("crossed", word(&[(0, 1), (1, 1), (0, -1), (1, -1)])),
        ("sequential", word(&[(0, 1), (0, -1), (1, 1), (1, -1)])),
    ]
}

// ---------------------------------------------------------------------------
// 1. Order distribution and the zero-return classification
// ---------------------------------------------------------------------------

#[test]
fn order_distribution_from_a_cold_and_an_equilibrated_start() {
    let model = holstein(0.3);
    let max_order = 4;
    let sweeps = 20_000;
    let sampler = TopologySampler::new(&model, 1, 40, max_order).expect("valid sampler");

    let mut cold_rng = Xoshiro256PlusPlus::seed_from_u64(0xD1A6_0001);
    let cold = sampler.run(0, 500, &mut cold_rng);
    let mut hot_rng = Xoshiro256PlusPlus::seed_from_u64(0xD1A6_0002);
    let hot = sampler.run(20_000, sweeps, &mut hot_rng);

    let cold_chain = &cold.chains[0];
    let hot_chain = &hot.chains[0];
    println!("max_order = {max_order}, beta = 4, Omega = 1, g = 0.3, cutoff = 40");
    println!("order  cold fraction  hot fraction");
    for order in 0..=max_order {
        println!(
            "{order:5}  {:13.6}  {:12.6}",
            cold_chain.order_fractions[order], hot_chain.order_fractions[order]
        );
    }
    println!(
        "mean order: cold {:.6} (500 unthermalized sweeps), hot {:.6} ({} measured sweeps)",
        cold_chain.mean_order, hot_chain.mean_order, sweeps
    );
    println!(
        "vacuum fraction: cold {:.6}, hot {:.6}; mean phase hot {:+.4}{:+.4}i",
        cold_chain.vacuum_fraction,
        hot_chain.vacuum_fraction,
        hot_chain.average_sign.re,
        hot_chain.average_sign.im
    );
    println!(
        "topology fractions at second order: nested {:.6}, crossed {:.6}, sequential {:.6}",
        hot_chain.topology_fractions[0],
        hot_chain.topology_fractions[1],
        hot_chain.topology_fractions[2]
    );
    println!(
        "acceptance (insert, delete, reconnect, flip, shift): {:?}",
        hot_chain.acceptance
    );

    // The diagnostics are a partition: the fractions sum to one and the mean
    // order is their first moment. Anything else means the accounting is wrong.
    let sum: f64 = hot_chain.order_fractions.iter().sum();
    assert!(
        (sum - 1.0).abs() < 1e-12,
        "order fractions sum to {sum}, not 1"
    );
    let moment: f64 = hot_chain
        .order_fractions
        .iter()
        .enumerate()
        .map(|(order, fraction)| order as f64 * fraction)
        .sum();
    assert!(
        (moment - hot_chain.mean_order).abs() < 1e-12,
        "mean order {} is not the first moment {moment}",
        hot_chain.mean_order
    );

    // g^2 (order one) and g^4 (order two) are both populated at this coupling,
    // and the second-order sector occupies all three topologies -- which is what
    // makes the zero-return classification below meaningful.
    assert!(
        hot_chain.order_fractions[1] > 0.05,
        "order g^2 is not populated: {}",
        hot_chain.order_fractions[1]
    );
    assert!(
        hot_chain.order_fractions[2] > 0.02,
        "order g^4 is not populated: {}",
        hot_chain.order_fractions[2]
    );
    for (class, &fraction) in hot_chain.topology_fractions.iter().enumerate() {
        assert!(
            fraction > 0.05,
            "topology class {class} is not visited: {fraction:.6}"
        );
    }
    let topology_sum: f64 = hot_chain.topology_fractions.iter().sum();
    assert!(
        (topology_sum - 1.0).abs() < 1e-12,
        "topology fractions sum to {topology_sum}"
    );

    // The measured point is not equilibrated: over 500 unthermalized sweeps the
    // chain *overshoots* the stationary mean order (phonons are inserted faster
    // than the stationary deletion rate removes them) and relaxes back over the
    // 20 000 thermalization sweeps. Both the direction and the size of the bias
    // are asserted, so the thermalization requirement is a measured fact rather
    // than a comment: the order histogram of a cold run is not the equilibrium
    // one.
    let relative_bias = (cold_chain.mean_order - hot_chain.mean_order).abs() / hot_chain.mean_order;
    println!(
        "cold-start mean order {:.6} vs equilibrated {:.6}: relative bias {relative_bias:.4}",
        cold_chain.mean_order, hot_chain.mean_order
    );
    assert!(
        cold_chain.mean_order > hot_chain.mean_order,
        "the unthermalized start does not overshoot: {} vs {}",
        cold_chain.mean_order,
        hot_chain.mean_order
    );
    assert!(
        relative_bias > 0.25,
        "the unthermalized start is within {relative_bias:.4} of the equilibrated mean order,          so 500 sweeps would already be equilibrated"
    );

    // Exact `zero_returns` classification of the second-order words. Nested and
    // crossed return to the vacuum only at the very end of the word, so they are
    // one-particle irreducible; the sequential word returns in its interior.
    println!("second-order word | zero returns | topology");
    for (name, ends) in second_order_words() {
        let returns = zero_returns(&ends);
        let diagram = SelfEnergyDiagram::from_word(&ends, &[1, -1]).expect("consistent word");
        let topology = diagram.second_order_topology().expect("second order");
        println!("{name:<17} | {returns:?} | {topology:?}");
        match topology {
            Pairing::Sequential => assert_eq!(
                returns.len(),
                1,
                "the sequential word must have one interior zero return, got {returns:?}"
            ),
            Pairing::Nested | Pairing::Crossed => assert!(
                returns.is_empty(),
                "the {name} word is irreducible but returns at {returns:?}"
            ),
        }
    }

    // Translate the sampled topology fractions into the zero-return classes the
    // irreducible split uses: nested and crossed are zero-return free, the
    // sequential words carry one interior return. The counts are over the
    // measured second-order configurations.
    let measured = hot_chain.order_fractions[2] * sweeps as f64;
    let irreducible =
        (hot_chain.topology_fractions[0] + hot_chain.topology_fractions[1]) * measured;
    let reducible = hot_chain.topology_fractions[2] * measured;
    println!(
        "second-order configurations: {measured:.1} total = {irreducible:.1} with no zero return \
         + {reducible:.1} with one"
    );
    assert!(
        irreducible > 0.0 && reducible > 0.0,
        "both zero-return classes must be sampled: {irreducible:.1} / {reducible:.1}"
    );
}

#[test]
fn order_population_matches_the_exact_configuration_space() {
    let model = holstein(0.3);
    let cutoff = 8;
    let sweeps = 300_000;
    let sampler = TopologySampler::new(&model, 1, cutoff, 2).expect("valid sampler");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xF00D_1234);
    let run = sampler.run(5_000, sweeps, &mut rng);
    let one = exact_absolute_order_weight(&model, 0, 1, cutoff);
    let two = exact_absolute_order_weight(&model, 0, 2, cutoff);
    // The vacuum carries the exact total weight of the one-phonon sector, so
    // pi(vacuum) = pi(order one) = one / norm.
    let norm = 2.0 * one + two;
    let exact = [one / norm, one / norm, two / norm];
    let measured = &run.chains[0].order_fractions;
    println!("order  exact      measured   deviation");
    for order in 0..=2 {
        println!(
            "{order:5}  {:.6}  {:.6}  {:+.2e}",
            exact[order],
            measured[order],
            measured[order] - exact[order]
        );
        assert!(
            (measured[order] - exact[order]).abs() < 0.01,
            "order {order}: measured {:.6} vs exact {:.6}",
            measured[order],
            exact[order]
        );
    }
}

// ---------------------------------------------------------------------------
// 2. The tadpole-dressed self-energy against the word space
// ---------------------------------------------------------------------------

#[test]
fn tadpole_dressed_self_energy_grows_monotonically_with_coupling() {
    let frequencies = 3;
    let cutoff = 40;
    let max_order = 2;
    let couplings = [0.05_f64, 0.1, 0.2, 0.3];
    println!(
        "freq  g     tadpole_dressed          expressible             |residual|  residual/g^2"
    );
    for frequency in 0..frequencies {
        let mut previous = f64::NEG_INFINITY;
        for &coupling in &couplings {
            let model = holstein(coupling);
            let tadpole = tadpole_dressed_self_energy(&model, frequency);
            let expressible = expressible_self_energy(&model, frequency, max_order, cutoff);
            let split = exact_irreducible_split(&model, frequency, max_order, cutoff);
            // `expressible = tadpole_dressed + irreducible`, so the difference
            // against the non-tadpole result is the irreducible word sum, and
            // `tadpole_dressed + irreducible + reducible` is the full sum.
            let residual = expressible - tadpole;
            let split_sum = split.irreducible + split.reducible;
            let scale = split.total.norm().max(tadpole.norm()).max(1.0);
            assert!(
                (residual - split.irreducible).norm() < 1e-12 * scale,
                "frequency {frequency}, g = {coupling}: residual {:?} is not the irreducible sum {:?}",
                (residual.re, residual.im),
                (split.irreducible.re, split.irreducible.im)
            );
            assert!(
                (split_sum - split.total).norm() < 1e-12 * scale,
                "frequency {frequency}, g = {coupling}: irreducible + reducible != total"
            );
            let magnitude = residual.norm();
            assert!(
                magnitude.is_finite() && magnitude > 0.0,
                "frequency {frequency}, g = {coupling}: residual {magnitude} is not finite and positive"
            );
            assert!(
                magnitude > previous,
                "frequency {frequency}: |residual| not increasing in g: {previous:e} -> {magnitude:e} \
                 at g = {coupling}"
            );
            previous = magnitude;
            println!(
                "{frequency:4}  {coupling:.2}  {:+.6}{:+.6}i  {:+.6}{:+.6}i  {magnitude:.6e}  {:.6e}",
                tadpole.re,
                tadpole.im,
                expressible.re,
                expressible.im,
                magnitude / (coupling * coupling),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 3. The cost curve in the order cutoff
// ---------------------------------------------------------------------------

#[test]
fn per_sweep_cost_is_non_decreasing_in_the_order_cutoff() {
    let coupling = 0.5;
    let cutoff = 20;
    let orders = [2_usize, 4, 6, 8];
    let repeats = 3;
    let sweeps = 10_000;
    let thermalization = 1_000;
    let mut best = Vec::new();
    let mut spread = Vec::new();
    let mut previous_mean_order = 0.0;
    println!("max_order  min ms/sweep  mean ms/sweep  spread  mean order  vacuum");
    for &order in &orders {
        let model = holstein(coupling);
        let sampler = TopologySampler::new(&model, 1, cutoff, order).expect("valid sampler");
        let mut fastest = f64::INFINITY;
        let mut all = Vec::new();
        let mut mean_order = 0.0;
        let mut vacuum = 0.0;
        for repeat in 0..repeats {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(
                0xC0DE_0000 + 0x100 * order as u64 + repeat as u64,
            );
            // `run` includes the thermalization in its wall clock; the cost is
            // reported per attempted sweep of the whole call.
            let started = Instant::now();
            let run = sampler.run(thermalization, sweeps, &mut rng);
            let seconds = started.elapsed().as_secs_f64();
            let per_sweep = 1e3 * seconds / (thermalization + sweeps) as f64;
            fastest = fastest.min(per_sweep);
            all.push(per_sweep);
            let chain = &run.chains[0];
            let fractions = &chain.order_fractions;
            assert_eq!(fractions.len(), order + 1);
            assert!((fractions.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!((fractions[0] - chain.vacuum_fraction).abs() < 1e-12);
            let moment: f64 = fractions
                .iter()
                .enumerate()
                .map(|(n, p)| n as f64 * p)
                .sum();
            assert!(
                (moment - chain.mean_order).abs() < 1e-12,
                "max_order {order}, repeat {repeat}: histogram mean {moment} vs {}",
                chain.mean_order
            );
            mean_order += chain.mean_order / repeats as f64;
            vacuum += chain.vacuum_fraction / repeats as f64;
        }
        let mean = all.iter().sum::<f64>() / repeats as f64;
        let relative_spread = (mean - fastest) / fastest;
        let spread_percent = 100.0 * relative_spread;
        println!(
            "{order:9}  {fastest:12.4}  {mean:13.4}  {spread_percent:6.2}%  {mean_order:10.4}  {vacuum:.4}"
        );
        // Each sampled order n carries 2n vertices. These fixed seeds should
        // exercise larger diagrams as the cutoff opens up more orders.
        assert!(
            mean_order > previous_mean_order,
            "max_order {order}: mean order did not grow ({previous_mean_order} -> {mean_order})"
        );
        previous_mean_order = mean_order;
        best.push(fastest);
        spread.push(relative_spread);
    }
    // Nightly also runs ignored tests, so opt into wall-clock assertions explicitly.
    if std::env::var("QMC_DIAGMC_STRICT_TIMING").as_deref() != Ok("1") {
        return;
    }
    for (index, pair) in best.windows(2).enumerate() {
        assert!(
            pair[1] >= pair[0],
            "max_order {} costs {:.4} ms/sweep, less than max_order {} at {:.4} ms/sweep \
             (repeat spreads {:?})",
            orders[index + 1],
            pair[1],
            orders[index],
            pair[0],
            spread,
        );
    }
}
