//! Q1/Q2 validation: Sweeny exact-FK marginal gates, q = 1 reduction,
//! and Chayes-Machta agreement with Sweeny at integer q.
//!
//! The exact random-cluster measure on a small graph is enumerated in full
//! (`2^E` configurations, own union-find for `k(A)`) and compared with the
//! Markov-chain marginals of `|A|` and `k(A)`. The `q = 1` chain must reduce
//! bitwise to the F2 `BondBernoulli` draw on one all-closed sweep.

use carlo_rs::{Context, MonteCarlo};
use cmc_rs::{
    build_square, BondBernoulli, ChayesMachtaMC, EdgeActivity, EdwardsSokalMC, GraphView,
    ObservablePlan, Probability, StaticConfiguration, SweenyAcceptance, SweenyMC,
    UndirectedGraphView,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn sweep_once(mc: &mut SweenyMC, rng: &mut Xoshiro256PlusPlus) {
    for edge in 0..mc.lattice().edge_count() {
        mc.propose(edge, rng).expect("edge index in range");
    }
}

/// Component count of one bond mask (own union-find).
fn component_count(lattice: &cmc_rs::CsrLattice, mask: usize) -> usize {
    let vertex_count = lattice.vertex_count();
    let mut parent: Vec<usize> = (0..vertex_count).collect();
    fn find(parent: &mut [usize], mut vertex: usize) -> usize {
        while parent[vertex] != vertex {
            parent[vertex] = parent[parent[vertex]];
            vertex = parent[vertex];
        }
        vertex
    }
    let mut components = vertex_count;
    for edge in 0..lattice.edge_count() {
        if (mask >> edge) & 1 == 1 {
            let bond = &lattice.edges[edge];
            let (left, right) = (
                find(&mut parent, bond.source),
                find(&mut parent, bond.target),
            );
            if left != right {
                parent[left] = right;
                components -= 1;
            }
        }
    }
    components
}

#[test]
fn scheduled_bond_sweeps_replay_direct_updates_and_record_current_components() {
    use cmc_rs::StaticObservable;

    let lattice = build_square(3, 3, false);
    let plan = || ObservablePlan::new([StaticObservable::ComponentCount], vec![]);
    let sweeny = || {
        SweenyMC::new(
            lattice.clone(),
            1.5,
            0.47,
            SweenyAcceptance::HeatBath,
            plan(),
        )
        .expect("Sweeny")
    };
    let chayes = || ChayesMachtaMC::new(lattice.clone(), 3, 0.47, plan()).expect("Chayes-Machta");
    let (mut sw, mut sw_direct) = (sweeny(), sweeny());
    let (mut cm, mut cm_direct) = (chayes(), chayes());
    assert_eq!(sw.name(), "Sweeny");
    assert_eq!(cm.name(), "ChayesMachta");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x51EE_A300);
    let mut ctx = Context::new_with_binsize(rng.clone(), 0, 1);
    let check = |ctx: &Context<Xoshiro256PlusPlus>, mask: &[bool], direct: &Xoshiro256PlusPlus| {
        let bits = mask
            .iter()
            .enumerate()
            .fold(0usize, |bits, (i, &open)| bits | ((open as usize) << i));
        let values = ctx.finalize_measurements();
        assert_eq!(values.len(), 1);
        assert_eq!(
            values["ComponentCount"].mean,
            component_count(&lattice, bits) as f64
        );
        assert_eq!(&ctx.rng, direct);
    };
    for _ in 0..24 {
        sweep_once(&mut sw_direct, &mut rng);
        sw.sweep(&mut ctx);
        sw.measure(&mut ctx);
        assert_eq!(sw.mask(), sw_direct.mask());
        check(&ctx, sw.mask(), &rng);
        ctx = Context::new_with_binsize(ctx.rng, 0, 1);

        cm_direct.step(&mut rng);
        cm.sweep(&mut ctx);
        cm.measure(&mut ctx);
        assert_eq!(cm.mask(), cm_direct.mask());
        assert_eq!(cm.colors(), cm_direct.colors());
        assert_eq!(cm.next_active_color(), cm_direct.next_active_color());
        check(&ctx, cm.mask(), &rng);
        ctx = Context::new_with_binsize(ctx.rng, 0, 1);
    }
}

/// Exact unnormalized FK weights and the moments of `|A|` and `k(A)`.
fn exact_moments(lattice: &cmc_rs::CsrLattice, q: f64, p: f64) -> (f64, f64, f64, f64) {
    let edge_count = lattice.edge_count();
    let odds = p / (1.0 - p);
    let mut normalization = 0.0;
    let mut mean_bonds = 0.0;
    let mut mean_square_bonds = 0.0;
    let mut mean_components = 0.0;
    let mut mean_square_components = 0.0;
    for mask in 0_usize..(1_usize << edge_count) {
        let components = component_count(lattice, mask);
        let bonds = mask.count_ones() as f64;
        let weight = odds.powf(bonds) * q.powi(components as i32);
        normalization += weight;
        mean_bonds += weight * bonds;
        mean_square_bonds += weight * bonds * bonds;
        mean_components += weight * components as f64;
        mean_square_components += weight * (components * components) as f64;
    }
    let mean_bonds = mean_bonds / normalization;
    let variance_bonds = mean_square_bonds / normalization - mean_bonds * mean_bonds;
    let mean_components = mean_components / normalization;
    let variance_components =
        mean_square_components / normalization - mean_components * mean_components;
    (
        mean_bonds,
        variance_bonds,
        mean_components,
        variance_components,
    )
}

#[test]
fn sweeny_marginals_match_exact_fk_enumeration() {
    let lattice = build_square(3, 3, false);
    for &(q, p) in &[
        (0.5_f64, 0.4_f64),
        (0.75, 0.4),
        (1.0, 0.4),
        (2.0, 0.4),
        (3.0, 0.55),
    ] {
        let mut chain = SweenyMC::new(
            lattice.clone(),
            q,
            p,
            SweenyAcceptance::HeatBath,
            ObservablePlan::all(vec![]),
        )
        .expect("chain");
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x51EE_0001 + (q * 10.0) as u64);
        for _ in 0..100 {
            sweep_once(&mut chain, &mut rng);
        }
        let samples = 4000;
        let mut bond_sum = 0.0;
        let mut bond_square_sum = 0.0;
        let mut component_sum = 0.0;
        for _ in 0..samples {
            sweep_once(&mut chain, &mut rng);
            let bonds = chain.open_edge_count() as f64;
            bond_sum += bonds;
            bond_square_sum += bonds * bonds;
            component_sum += chain.component_count() as f64;
        }
        let n = samples as f64;
        let empirical_bonds = bond_sum / n;
        let empirical_variance = bond_square_sum / n - empirical_bonds * empirical_bonds;
        let empirical_components = component_sum / n;
        let (exact_bonds, exact_variance, exact_components, exact_component_variance) =
            exact_moments(&lattice, q, p);
        let bond_sem = (exact_variance.max(0.0) / n).sqrt();
        let bond_z = (empirical_bonds - exact_bonds) / bond_sem;
        let component_z = (empirical_components - exact_components)
            / (exact_component_variance.max(0.0) / n).sqrt();
        eprintln!(
            "Q1 exact q={q} p={p}: bonds {empirical_bonds:.4} vs {exact_bonds:.4} (z={bond_z:.2}); \
             components {empirical_components:.4} vs {exact_components:.4} (z={component_z:.2}); \
             empirical var {empirical_variance:.4}"
        );
        assert!(
            bond_z.abs() < 5.0,
            "q={q} p={p}: bond marginal z={bond_z:.2}"
        );
        assert!(
            component_z.abs() < 5.0,
            "q={q} p={p}: component marginal z={component_z:.2}"
        );
    }
}

#[test]
fn q_one_heat_bath_reduces_bitwise_to_bond_bernoulli() {
    let lattice = build_square(4, 4, false);
    let p = 0.37_f64;
    let seed = 0x51EE_1001_u64;
    let mut chain = SweenyMC::new(
        lattice.clone(),
        1.0, // q = 1
        p,
        SweenyAcceptance::HeatBath,
        ObservablePlan::all(vec![]),
    )
    .expect("chain");
    sweep_once(&mut chain, &mut Xoshiro256PlusPlus::seed_from_u64(seed));

    let mut configuration = StaticConfiguration::new(lattice.vertex_count(), lattice.edge_count());
    BondBernoulli::new(Probability::new(p).expect("probability").into())
        .sample(
            &lattice,
            &mut configuration,
            &mut Xoshiro256PlusPlus::seed_from_u64(seed),
        )
        .expect("Bernoulli draw");
    for edge in 0..lattice.edge_count() {
        assert_eq!(
            chain.mask()[edge],
            configuration.edge_active(lattice.edge_id(edge).expect("edge id")),
            "edge {edge}"
        );
    }
    eprintln!("Q1 q=1: one all-closed heat-bath sweep equals BondBernoulli bitwise");
}

/// Exact FK distribution of the open-bond count `|A|` (length `E + 1`).
fn exact_bond_distribution(lattice: &cmc_rs::CsrLattice, q: f64, p: f64) -> Vec<f64> {
    let edge_count = lattice.edge_count();
    let odds = p / (1.0 - p);
    let mut weights = vec![0.0_f64; edge_count + 1];
    let mut normalization = 0.0;
    for mask in 0_usize..(1_usize << edge_count) {
        let bonds = mask.count_ones() as usize;
        let weight = odds.powi(bonds as i32) * q.powi(component_count(lattice, mask) as i32);
        weights[bonds] += weight;
        normalization += weight;
    }
    for weight in &mut weights {
        *weight /= normalization;
    }
    weights
}

#[test]
fn chayes_machta_invariance_at_q2_and_q3() {
    let lattice = build_square(3, 3, true);
    let p = 0.45_f64;
    let samples = 6000_usize;
    for &q in &[2_usize, 3] {
        let mut sweeny = SweenyMC::new(
            lattice.clone(),
            q as f64,
            p,
            SweenyAcceptance::HeatBath,
            ObservablePlan::all(vec![]),
        )
        .expect("Sweeny");
        let mut chayes = ChayesMachtaMC::new(lattice.clone(), q, p, ObservablePlan::all(vec![]))
            .expect("Chayes-Machta");
        let mut sweeny_rng = Xoshiro256PlusPlus::seed_from_u64(0x51EE_3001 + q as u64);
        let mut chayes_rng = Xoshiro256PlusPlus::seed_from_u64(0x51EE_4001 + q as u64);
        for _ in 0..200 {
            sweep_once(&mut sweeny, &mut sweeny_rng);
            chayes.step(&mut chayes_rng);
        }
        let mut sweeny_sum = 0.0;
        let mut sweeny_square = 0.0;
        let mut chayes_sum = 0.0;
        let mut chayes_square = 0.0;
        let mut histogram = vec![0_usize; lattice.edge_count() + 1];
        let mut color_counts = vec![0_usize; q];
        for _ in 0..samples {
            sweep_once(&mut sweeny, &mut sweeny_rng);
            chayes.step(&mut chayes_rng);
            let sweeny_bonds = sweeny.open_edge_count() as f64;
            let chayes_bonds = chayes.open_edge_count() as f64;
            sweeny_sum += sweeny_bonds;
            sweeny_square += sweeny_bonds * sweeny_bonds;
            chayes_sum += chayes_bonds;
            chayes_square += chayes_bonds * chayes_bonds;
            histogram[chayes.open_edge_count()] += 1;
            for &color in chayes.colors() {
                color_counts[color] += 1;
            }
        }
        let n = samples as f64;
        let sweeny_mean = sweeny_sum / n;
        let chayes_mean = chayes_sum / n;
        let sweeny_variance = (sweeny_square / n - sweeny_mean * sweeny_mean).max(0.0);
        let chayes_variance = (chayes_square / n - chayes_mean * chayes_mean).max(0.0);
        let difference = (sweeny_mean - chayes_mean).abs();
        let noise = 4.0 * (sweeny_variance / n + chayes_variance / n).sqrt();
        let exact = exact_bond_distribution(&lattice, q as f64, p);
        let mut max_z = 0.0_f64;
        for bin in 0..exact.len() {
            let expected = samples as f64 * exact[bin];
            if expected >= 10.0 {
                let observed = histogram[bin] as f64;
                let z = (observed - expected) / (expected * (1.0 - exact[bin])).sqrt();
                max_z = max_z.max(z.abs());
            }
        }
        let color_total = (samples * lattice.vertex_count()) as f64;
        let expected_color = color_total / q as f64;
        let color_z = color_counts
            .iter()
            .map(|&count| {
                (count as f64 - expected_color).abs()
                    / (expected_color * (1.0 - 1.0 / q as f64)).sqrt()
            })
            .fold(0.0_f64, f64::max);
        eprintln!(
            "Q2 q={q}: |A| {sweeny_mean:.4} (Q1) vs {chayes_mean:.4} (CM), diff {difference:.4}              noise {noise:.4}; max |A|-histogram |z| {max_z:.2}; colour-marginal smoke stat {color_z:.2} (binomial variance, not cluster-robust)"
        );
        assert!(
            difference <= noise,
            "q={q}: Q1/Q2 bond density differs beyond 4 sigma ({difference:.4} > {noise:.4})"
        );
        assert!(max_z < 5.0, "q={q}: |A| histogram max |z| {max_z:.2}");
        assert!(
            color_z < 4.5,
            "q={q}: colour-marginal smoke stat {color_z:.2} (not a calibrated z)"
        );
    }
}

#[test]
fn chayes_machta_agrees_with_r3_edwards_sokal_at_q_two() {
    // R3's Swendsen-Wang/Edwards-Sokal chain is the q=2 reference. Its bond
    // probability is p = 1 - exp(-2 beta J), so invert that for beta.
    let lattice = build_square(3, 3, true);
    let p = 0.45_f64;
    let beta = -0.5 * (1.0 - p).ln();
    let mut chayes = ChayesMachtaMC::new(lattice.clone(), 2, p, ObservablePlan::all(vec![]))
        .expect("Chayes-Machta");
    let mut edwards =
        EdwardsSokalMC::new(lattice.clone(), beta, ObservablePlan::all(vec![])).expect("R3");
    for &probability in edwards.bond_probabilities() {
        assert!(
            (probability - p).abs() < 1e-12,
            "R3 bond probability mismatch"
        );
    }
    let mut chayes_rng = Xoshiro256PlusPlus::seed_from_u64(0x51EE_5001);
    let mut edwards_ctx = Context::new(Xoshiro256PlusPlus::seed_from_u64(0x51EE_5002), 0);
    for _ in 0..500 {
        chayes.step(&mut chayes_rng);
        edwards.sweep(&mut edwards_ctx);
    }
    let samples = 5000;
    let mut chayes_sum = 0.0;
    let mut chayes_square = 0.0;
    let mut edwards_sum = 0.0;
    let mut edwards_square = 0.0;
    for _ in 0..samples {
        chayes.step(&mut chayes_rng);
        edwards.sweep(&mut edwards_ctx);
        let c = chayes.open_edge_count() as f64;
        let e = edwards.last_bond_sample().open_count() as f64;
        chayes_sum += c;
        chayes_square += c * c;
        edwards_sum += e;
        edwards_square += e * e;
    }
    let n = samples as f64;
    let chayes_mean = chayes_sum / n;
    let edwards_mean = edwards_sum / n;
    let chayes_variance = (chayes_square / n - chayes_mean * chayes_mean).max(0.0);
    let edwards_variance = (edwards_square / n - edwards_mean * edwards_mean).max(0.0);
    let difference = (chayes_mean - edwards_mean).abs();
    let noise = 4.0 * (chayes_variance / n + edwards_variance / n).sqrt();
    eprintln!(
        "Q2 vs R3 q=2: CM |A|={chayes_mean:.4} ES |A|={edwards_mean:.4}          diff={difference:.4} noise={noise:.4}"
    );
    assert!(
        difference <= noise,
        "q=2 CM and R3 ES bond densities differ beyond 4 sigma ({difference:.4} > {noise:.4})"
    );
}

#[test]
fn heat_bath_rate_matches_exact_conditional_on_every_state() {
    // Rate-level detailed balance: for every bond mask A and every edge e,
    // the heat-bath insertion probability must equal the exact FK two-state
    // conditional P(e=1 | rest) = q^{k1} v / (q^{k0} + q^{k1} v).
    let lattice = build_square(3, 3, false);
    let edge_count = lattice.edge_count();
    let p = 0.4_f64;
    let odds = p / (1.0 - p);
    for &q in &[0.5_f64, 1.0, 2.0, 3.0] {
        let rates = cmc_rs::SweenyRates::new(q, p).expect("rates");
        for mask in 0_usize..(1_usize << edge_count) {
            for edge in 0..edge_count {
                let without = mask & !(1_usize << edge);
                let with = mask | (1_usize << edge);
                let delta_n = component_count(&lattice, with) as i32
                    - component_count(&lattice, without) as i32;
                let ratio = q.powi(delta_n) * odds;
                let exact = ratio / (1.0 + ratio);
                let rate = rates.heat_bath(delta_n, 1);
                assert!(
                    (rate - exact).abs() < 1e-12,
                    "q={q} mask={mask:b} edge={edge}: rate {rate} vs exact {exact}"
                );
                let metropolis = rates.metropolis(delta_n, 1);
                assert!((metropolis - ratio.min(1.0)).abs() < 1e-12);
            }
        }
        eprintln!(
            "Q1 detailed-balance rates: q={q} all masks x edges match the exact FK conditional"
        );
    }
}

/// Component-label vector of one bond mask (root vertex per site).
fn component_labels(lattice: &cmc_rs::CsrLattice, mask: usize) -> Vec<usize> {
    let vertex_count = lattice.vertex_count();
    let mut parent: Vec<usize> = (0..vertex_count).collect();
    fn find(parent: &mut [usize], mut vertex: usize) -> usize {
        while parent[vertex] != vertex {
            parent[vertex] = parent[parent[vertex]];
            vertex = parent[vertex];
        }
        vertex
    }
    for edge in 0..lattice.edge_count() {
        if (mask >> edge) & 1 == 1 {
            let bond = &lattice.edges[edge];
            let (left, right) = (
                find(&mut parent, bond.source),
                find(&mut parent, bond.target),
            );
            if left != right {
                parent[left] = right;
            }
        }
    }
    (0..vertex_count)
        .map(|vertex| find(&mut parent, vertex))
        .collect()
}

/// All colorings constant on the components of `labels`.
fn compatible_colorings(labels: &[usize], q: usize) -> Vec<Vec<u8>> {
    let mut roots: Vec<usize> = labels.to_vec();
    roots.sort_unstable();
    roots.dedup();
    let components = roots.len();
    let total = q.pow(components as u32);
    let mut colorings = Vec::with_capacity(total);
    for code in 0..total {
        let mut digits = vec![0_u8; components];
        let mut rest = code;
        for digit in &mut digits {
            *digit = (rest % q) as u8;
            rest /= q;
        }
        let mut colors = vec![0_u8; labels.len()];
        for (vertex, &root) in labels.iter().enumerate() {
            let slot = roots.binary_search(&root).expect("root in sorted list");
            colors[vertex] = digits[slot];
        }
        colorings.push(colors);
    }
    colorings
}

#[test]
fn chayes_machta_single_step_is_exactly_stationary_for_q2_and_q3() {
    use std::collections::HashMap;
    // Exact joint (bond mask, colouring) stationarity of one CM step on a
    // periodic 2x2 square. The CM measure is FK(A) * q^{-k(A)} for each
    // compatible colouring, i.e. mu(A,c) = v^{|A|} / Z_total.
    let lattice = build_square(2, 2, true);
    let edge_count = lattice.edge_count();
    let p = 0.45_f64;
    let v = p / (1.0 - p);
    for &q in &[2_usize, 3] {
        let labels: Vec<Vec<usize>> = (0..(1_usize << edge_count))
            .map(|mask| component_labels(&lattice, mask))
            .collect();
        let mut states: Vec<(usize, Vec<u8>, usize)> = Vec::new();
        let mut index: HashMap<(usize, Vec<u8>), usize> = HashMap::new();
        for (mask, mask_labels) in labels.iter().enumerate() {
            let colorings = compatible_colorings(mask_labels, q);
            let mut roots = mask_labels.clone();
            roots.sort_unstable();
            roots.dedup();
            let components = roots.len();
            for colors in colorings {
                let slot = states.len();
                index.insert((mask, colors.clone()), slot);
                states.push((mask, colors, components));
            }
        }
        let mut normalization = 0.0;
        for (mask, mask_labels) in labels.iter().enumerate() {
            let mut roots = mask_labels.clone();
            roots.sort_unstable();
            roots.dedup();
            normalization += v.powi(mask.count_ones() as i32) * (q.pow(roots.len() as u32) as f64);
        }
        let mu: Vec<f64> = states
            .iter()
            .map(|(mask, _, _)| v.powi(mask.count_ones() as i32) / normalization)
            .collect();
        for active in 0..q {
            let mut next = vec![0.0_f64; states.len()];
            for (slot, (mask, _, components)) in states.iter().enumerate() {
                let base = (q as f64).powi(-(*components as i32));
                for colors in compatible_colorings(&labels[*mask], q) {
                    let awake: Vec<usize> = (0..edge_count)
                        .filter(|&edge| {
                            let bond = &lattice.edges[edge];
                            colors[bond.source] == active as u8
                                && colors[bond.target] == active as u8
                        })
                        .collect();
                    for subset in 0..(1_usize << awake.len()) {
                        let mut target_mask = *mask;
                        let mut probability = base;
                        for (bit, &edge) in awake.iter().enumerate() {
                            if (subset >> bit) & 1 == 1 {
                                target_mask |= 1 << edge;
                                probability *= p;
                            } else {
                                target_mask &= !(1 << edge);
                                probability *= 1.0 - p;
                            }
                        }
                        let target = index[&(target_mask, colors.clone())];
                        next[target] += mu[slot] * probability;
                    }
                }
            }
            let max_deviation = next
                .iter()
                .zip(&mu)
                .map(|(left, right)| (left - right).abs())
                .fold(0.0_f64, f64::max);
            eprintln!(
                "Q2 joint stationarity: q={q} active colour {active}, states={}, \
                 max |muP - mu| = {max_deviation:.2e}",
                states.len()
            );
            assert!(
                max_deviation < 1e-12,
                "q={q} active {active}: max |muP-mu| = {max_deviation:.3e}"
            );
        }
    }
}
