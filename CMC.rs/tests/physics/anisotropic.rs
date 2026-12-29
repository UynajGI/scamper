use super::common::assert_close;
use cmc_rs::lattice::anisotropic::{ClockModel, XxzModel};
use cmc_rs::{
    build_chain, Algorithm, Bond, BondType, CsrLattice, Hamiltonian, HeisenbergModel,
    Initializable, Measurable, MetropolisCore, Proposable, System,
};
use cmc_rs::{
    metropolis_hastings_step, EnergyPatch, MetropolisHastingsAcceptance, ProposalStrategy,
    ProposedMove, SiteSpinMove, Spin, StandardStrategy,
};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use std::f64::consts::TAU;

// Independent Cartesian reference on the explicit cycle 0-1-2-3-0.
// The squared moment includes diagonal and non-nearest-neighbor pairs.
fn ring_reference(labels: [f64; 4], q: usize, j: f64) -> [f64; 3] {
    let v = labels.map(|k| (TAU * k / q as f64).sin_cos());
    let dot = |i: usize, k: usize| v[i].0 * v[k].0 + v[i].1 * v[k].1;
    let e = -j * (dot(0, 1) + dot(1, 2) + dot(2, 3) + dot(3, 0));
    let mut m2 = 0.0;
    for i in 0..4 {
        for k in 0..4 {
            m2 += dot(i, k) / 16.0;
        }
    }
    [e, e * e, m2]
}

// Estimate uncertainty from long blocks of consecutive sweeps.
fn check_equilibrium<M: Initializable + Proposable + Measurable, const N: usize>(
    model: &M,
    mut system: System,
    seed: u64,
    exact: [f64; N],
    random_start: bool,
    observe: impl Fn(&System) -> [f64; N],
) -> [(f64, f64); N] {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    for spin in system.spins.chunks_exact_mut(model.spin_dim()) {
        let initial = if random_start {
            model.random_spin(&mut rng)
        } else {
            model.ordered_spin()
        };
        spin.copy_from_slice(&initial);
    }
    system.validate(model).unwrap();
    system.recompute_energy(model);
    let mut kernel = MetropolisCore::new();
    for _ in 0..512 {
        kernel.sweep(&mut system, model, &mut rng);
    }
    measure(seed, exact, |step| {
        kernel.sweep(&mut system, model, &mut rng);
        if step == 511 {
            system.validate(model).unwrap();
            assert_close(system.energy_error(model), 0.0, 1e-9);
        }
        observe(&system)
    })
}

fn measure<const N: usize>(
    seed: u64,
    exact: [f64; N],
    mut sample: impl FnMut(usize) -> [f64; N],
) -> [(f64, f64); N] {
    let mut blocks = [[0.0; N]; 64];
    for block in &mut blocks {
        for step in 0..512 {
            for (sum, value) in block.iter_mut().zip(sample(step)) {
                *sum += value / 512.0;
            }
        }
    }
    let n = blocks.len() as f64;
    std::array::from_fn(|i| {
        let target = exact[i];
        let mean = blocks.iter().map(|b| b[i]).sum::<f64>() / n;
        let ss = blocks.iter().map(|b| (b[i] - mean).powi(2)).sum::<f64>();
        let stderr = (ss / (n * (n - 1.0))).sqrt();
        eprintln!("spin seed={seed} moment={i} mean={mean} exact={target} stderr={stderr}");
        assert_close(mean, target, 6.0 * stderr + 1e-12);
        (mean, stderr)
    })
}

fn cross_check<M: Initializable + Proposable + Measurable>(
    model: &M,
    system: System,
    seed: u64,
    exact: [f64; 3],
    independent: [(f64, f64); 3],
) {
    let observe = |s: &System| {
        [
            s.energy,
            s.energy.powi(2),
            model.magnetization(&s.spins).powi(2),
        ]
    };
    let random = check_equilibrium(model, system.clone(), seed, exact, true, observe);
    let ordered = check_equilibrium(model, system, seed + 100, exact, false, observe);
    for (a, b) in [
        (random, ordered),
        (random, independent),
        (ordered, independent),
    ] {
        for ((x, sx), (y, sy)) in a.into_iter().zip(b) {
            assert_close(x, y, 6.0 * sx.hypot(sy) + 1e-12);
        }
    }
}

// Systematic Gibbs updates conditional on both neighbors, including the current label.
fn clock_gibbs(q: usize, j: f64, beta: f64, exact: [f64; 3]) -> [(f64, f64); 3] {
    let seed = 800 + q as u64;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut labels = [0., 1., 2., 3.];
    let mut weights = vec![0.; q];
    let mut sweep = || {
        for site in 0..4 {
            for (k, w) in weights.iter_mut().enumerate() {
                let dot = |neighbor: usize| (TAU * (k as f64 - labels[neighbor]) / q as f64).cos();
                *w = (beta * j * (dot((site + 3) % 4) + dot((site + 1) % 4))).exp();
            }
            let mut u = rng.random::<f64>() * weights.iter().sum::<f64>();
            for (k, w) in weights.iter().enumerate() {
                u -= *w;
                if u <= 0.0 || k + 1 == q {
                    labels[site] = k as f64;
                    break;
                }
            }
        }
        labels
    };
    for _ in 0..512 {
        sweep();
    }
    measure(seed, exact, |_| ring_reference(sweep(), q, j))
}

#[test]
fn binary_clock_at_infinite_temperature_visits_all_ring_states() {
    let model = ClockModel::new(1.0, 2);
    let mut system = System::new(build_chain(4, true), 1, 0.0, 0.0);
    system.recompute_energy(&model);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(610);
    let mut kernel = MetropolisCore::new();
    let mut counts = [0usize; 16];
    for _ in 0..16384 {
        kernel.sweep(&mut system, &model, &mut rng);
        let state = system
            .spins
            .iter()
            .fold(0usize, |bits, &k| 2 * bits + k as usize);
        counts[state] += 1;
    }
    // Independent uniform redraws give Binomial(16384, 1/16) per state.
    for count in counts {
        assert_close(count as f64, 1024.0, 6.0 * 960_f64.sqrt());
    }
}

#[test]
fn clock_four_site_enumeration_symmetry_deltas_and_equilibrium() {
    let (j, beta) = (1.25, 0.55);
    for q in [5usize, 6] {
        let model = ClockModel::new(j, q);
        let ring = build_chain(4, true);
        let mut z = 0.0;
        let mut sums = [0.0; 3];
        for mut index in 0..q.pow(4) {
            let labels = std::array::from_fn(|_| {
                let k = index % q;
                index /= q;
                k as f64
            });
            let reference = ring_reference(labels, q, j);
            let weight = (-beta * reference[0]).exp();
            z += weight;
            for (sum, moment) in sums.iter_mut().zip(reference) {
                *sum += weight * moment;
            }
            for state in [labels, labels.map(|k| (k + 1.0) % q as f64)] {
                assert_close(
                    model.compute_total_energy(&state, &ring, beta),
                    reference[0],
                    1e-12,
                );
                assert_close(model.magnetization(&state).powi(2), reference[2], 1e-12);
            }
            for site in 0..4 {
                for k in 0..q {
                    let mut changed = labels;
                    changed[site] = k as f64;
                    assert_close(
                        model.delta_energy(&labels, &ring, site, &[k as f64]),
                        ring_reference(changed, q, j)[0] - reference[0],
                        1e-12,
                    );
                }
            }
        }
        let exact = sums.map(|x| x / z);
        cross_check(
            &model,
            System::new(ring, 1, 0.0, beta),
            600 + q as u64,
            exact,
            clock_gibbs(q, j, beta, exact),
        );
    }
}

// Uniform sphere moments for a dimer. Write X = r1 r2 cos(phi1-phi2),
// Z = z1 z2 and U = z1² + z2². Expand E^n as an exact polynomial in X,Z,U.
fn choose(n: i32, k: i32) -> f64 {
    (1..=k).fold(1., |v, i| v * (n + 1 - i) as f64 / i as f64)
}

fn sphere_moment(a: i32, b: i32, c: i32) -> f64 {
    if a % 2 != 0 || b % 2 != 0 {
        return 0.;
    }
    // Integral of z^p (1-z²)^(a/2) on [0,1] by the beta recurrence.
    let radial = |p: i32| {
        (1..=a / 2).fold(1. / (p + 1) as f64, |v, i| {
            v * (2 * i) as f64 / (p + 1 + 2 * i) as f64
        })
    };
    let angular = choose(a, a / 2) / 2_f64.powi(a);
    angular
        * (0..=c)
            .map(|k| choose(c, k) * radial(b + 2 * k) * radial(b + 2 * (c - k)))
            .sum::<f64>()
}

const XY: f64 = 0.7;
const Z: f64 = -1.1;
const D: f64 = 0.35;
const BETA: f64 = 0.6;

fn dimer_exact(beta: f64) -> [f64; 3] {
    let moment = |n: i32, dot: bool| {
        let mut sum = 0.;
        for a in 0..=n {
            for b in 0..=n - a {
                let c = n - a - b;
                let factor =
                    choose(n, a) * choose(n - a, b) * (-XY).powi(a) * (-Z).powi(b) * D.powi(c);
                let integral = if dot {
                    sphere_moment(a + 1, b, c) + sphere_moment(a, b + 1, c)
                } else {
                    sphere_moment(a, b, c)
                };
                sum += factor * integral;
            }
        }
        sum
    };
    // |E| <= max(|Jxy|,|Jz|)+2D = 1.8. At beta <= 0.6 the degree-20
    // Boltzmann series remainder is <= exp(1.08)*1.08^21/21! < 3e-19.
    let mut partition = 0.;
    let mut sums = [0.; 3];
    let mut coefficient = 1.;
    for n in 0..=20 {
        let m = moment(n, false);
        partition += coefficient * m;
        sums[0] += coefficient * moment(n + 1, false);
        sums[1] += coefficient * moment(n + 2, false);
        sums[2] += coefficient * (m + moment(n, true)) / 2.;
        coefficient *= -beta / (n + 1) as f64;
    }
    sums.map(|x| x / partition)
}

#[test]
fn anisotropic_dimer_series_and_independent_rejection_sampling() {
    let high_t = [
        2. * D / 3.,
        (2. * XY * XY + Z * Z) / 9. + D * D * (2. / 5. + 2. / 9.),
        0.5,
    ];
    for (value, target) in dimer_exact(0.).into_iter().zip(high_t) {
        assert_close(value, target, 1e-13);
    }
    let model = XxzModel::new(XY, Z, D);
    let system = |beta| System::new(build_chain(2, false), 3, 0., beta);
    check_equilibrium(&model, system(0.), 611, high_t, true, |s| {
        [
            s.energy,
            s.energy.powi(2),
            model.magnetization(&s.spins).powi(2),
        ]
    });
    let exact = dimer_exact(BETA);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(812);
    // Draw both spins afresh modulo a common azimuth. D >= 0 gives E >= -|Jz|.
    let independent = measure(812, exact, |_| loop {
        let u = rng.random_range(-1.0_f64..1.0);
        let v = rng.random_range(-1.0_f64..1.0);
        let transverse = ((1. - u * u) * (1. - v * v)).sqrt() * (TAU * rng.random::<f64>()).cos();
        let energy = D * (u * u + v * v) - XY * transverse - Z * u * v;
        if rng.random::<f64>() < (-BETA * (energy + Z.abs())).exp() {
            break [energy, energy * energy, (1. + transverse + u * v) / 2.];
        }
    });
    cross_check(&model, system(BETA), 612, exact, independent);
}

#[test]
fn xxz_isotropic_limit_matches_heisenberg_and_dimer_langevin_function() {
    let j = 1.4;
    let model = XxzModel::new(j, j, 0.0);
    let heisenberg = HeisenbergModel::new(j);
    let ring = build_chain(4, true);
    let spins = [0.6, 0.0, 0.8, 0.0, 0.8, -0.6, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    assert_close(
        model.compute_total_energy(&spins, &ring, 0.1),
        heisenberg.compute_total_energy(&spins, &ring, 1.0),
        1e-12,
    );
    assert_close(
        model.magnetization(&spins),
        heisenberg.magnetization(&spins),
        1e-12,
    );
    let beta = 0.8;
    let x = beta * j;
    let correlation = 1.0 / x.tanh() - 1.0 / x;
    check_equilibrium(
        &model,
        System::new(build_chain(2, false), 3, 0.0, beta),
        607,
        [-j * correlation, (1.0 + correlation) / 2.0],
        true,
        |s| [s.energy, model.magnetization(&s.spins).powi(2)],
    );
}

#[test]
fn xxz_single_ion_and_exchange_limits() {
    let pair = CsrLattice::from_edges(2, vec![Bond::new(0, 1, BondType::Generic, 2.5)]);
    let model = XxzModel::new(2.0, -3.0, 0.75);
    let energy = |spins: &[f64]| model.compute_total_energy(spins, &pair, 7.0);
    assert_close(energy(&[0.0, 1.0, 0.0, 0.0, 1.0, 0.0]), -5.0, 1e-12);
    assert_close(energy(&[0.0, 0.0, 1.0, 0.0, 0.0, -1.0]), -7.5 + 1.5, 1e-12);
    assert_close(energy(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0]), 0.75, 1e-12);
    // At beta D = 1, integrating z^2 exp(-z^2) on [-1,1] gives
    // <z^2> = 1/2 - exp(-1)/(sqrt(pi) erf(1)).
    let ion = XxzModel::new(0.0, 0.0, 1.0);
    check_equilibrium(
        &ion,
        System::new(build_chain(2, false), 3, 0.0, 1.0),
        608,
        [0.2537041018036845],
        true,
        |s| [s.energy / 2.0],
    );
}

#[test]
fn xxz_local_delta_includes_weighted_parallel_bonds_self_loop_and_onsite_term() {
    let graph = CsrLattice::from_edges(
        2,
        vec![
            Bond::new(0, 1, BondType::Generic, 2.0),
            Bond::new(1, 0, BondType::Generic, 0.5),
            Bond::new(0, 0, BondType::Generic, 1.5),
        ],
    );
    let model = XxzModel::new(-0.4, 1.7, -0.8);
    let spins = [0.6, 0.0, 0.8, 0.0, 0.8, -0.6];
    for site in 0..2 {
        let mut changed = spins;
        let proposal = [0.0, 1.0, 0.0];
        changed[3 * site..3 * site + 3].copy_from_slice(&proposal);
        assert_close(
            model.delta_energy(&spins, &graph, site, &proposal),
            model.compute_total_energy(&changed, &graph, 0.0)
                - model.compute_total_energy(&spins, &graph, 1.0),
            1e-12,
        );
    }
}

#[test]
fn initial_states_and_proposals_stay_on_each_manifold() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(609);
    let clock = ClockModel::new(1.0, 5);
    let xxz = XxzModel::new(0.5, 1.0, -0.2);
    let mut label = clock.ordered_spin();
    let mut vector = xxz.ordered_spin();
    let mut transitions = [[0usize; 5]; 5];
    let mut octants = [0usize; 8];
    for _ in 0..32768 {
        clock.validate_spin(&label).unwrap();
        xxz.validate_spin(&vector).unwrap();
        let next = clock.propose_from(&label, &mut rng);
        assert_ne!(next, label);
        transitions[label[0] as usize][next[0] as usize] += 1;
        label = next;
        vector = xxz.propose_from(&vector, &mut rng);
        let octant = vector
            .iter()
            .fold(0usize, |id, &x| 2 * id + usize::from(x > 0.));
        octants[octant] += 1;
    }
    for (from, row) in transitions.into_iter().enumerate() {
        let visits = row.iter().sum::<usize>() as f64;
        assert!(visits > 0.);
        for (to, count) in row.into_iter().enumerate() {
            if from != to {
                assert_close(count as f64, visits / 4., 6. * (visits * 3. / 16.).sqrt());
            }
        }
    }
    for count in octants {
        assert_close(count as f64, 4096., 6. * 3584_f64.sqrt());
    }
}

// Standard proposals have constant density in both directions (counting
// measure for Clock, surface area for XXZ), so it cancels from the flux.
fn check_steps<M: Initializable + Proposable>(model: &M, sites: usize, seed: u64) {
    let dim = model.spin_dim();
    let mut state = System::new(build_chain(sites, sites > 2), dim, 0., BETA);
    for spin in state.spins.chunks_exact_mut(dim) {
        spin.copy_from_slice(&model.ordered_spin());
    }
    state.recompute_energy(model);
    let target = state.canonical_ensemble();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut patch = EnergyPatch::default();
    let mut accepted = 0;
    for step in 0..1024 {
        let site = step % sites;
        let old = state.clone();
        let next = StandardStrategy::new().propose(model, &state, site, &mut rng);
        assert_eq!(next.log_reverse_over_forward, 0.);
        let mut candidate = old.clone();
        candidate.spin_at_mut(site, dim).copy_from_slice(&next.spin);
        let e1 = candidate.recompute_energy(model);
        let e0 = model.compute_total_energy(&old.spins, &old.lattice, BETA);
        let mut attempt = |s: &mut System, spin: Spin| {
            let proposal = ProposedMove::symmetric(SiteSpinMove::new(site, spin));
            metropolis_hastings_step(
                s,
                model,
                &proposal,
                &target,
                &MetropolisHastingsAcceptance,
                &mut patch,
                &mut rng,
            )
        };
        let forward = attempt(&mut state, next.spin);
        let expected = if forward.accepted {
            accepted += 1;
            &candidate
        } else {
            &old
        };
        assert_eq!(state.spins, expected.spins);
        assert_close(state.energy, expected.energy, 5e-13);
        state.validate(model).unwrap();
        let reverse = attempt(&mut candidate, Spin::from_slice(old.spin_at(site, dim)));
        assert_close(forward.log_acceptance, BETA * (e0 - e1), 5e-13);
        assert_close(
            -BETA * e0 + forward.log_acceptance.min(0.),
            -BETA * e1 + reverse.log_acceptance.min(0.),
            5e-13,
        );
    }
    assert!(accepted > 0 && accepted < 1024);
    let mut invalid = state.clone();
    invalid.spins[..dim].fill(0.5);
    assert!(invalid.validate(model).is_err());
    state.spins.pop();
    assert!(state.validate(model).is_err());
}

#[test]
fn local_trials_balance_and_commit_only_on_acceptance() {
    check_steps(&ClockModel::new(1.25, 5), 4, 613);
    check_steps(&XxzModel::new(XY, Z, D), 2, 614);
}

#[test]
fn invalid_parameters_and_spins_are_rejected() {
    #[cfg(target_pointer_width = "64")]
    {
        let limit = 1usize << 53;
        ClockModel::new(1., limit)
            .validate_spin(&[(limit - 1) as f64])
            .unwrap();
        assert!(std::panic::catch_unwind(|| ClockModel::new(1., limit + 1)).is_err());
    }
    for q in [0, 1] {
        assert!(std::panic::catch_unwind(|| ClockModel::new(1.0, q)).is_err());
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(std::panic::catch_unwind(|| ClockModel::new(bad, 5)).is_err());
        for (xy, z, d) in [(bad, 1.0, 0.0), (1.0, bad, 0.0), (1.0, 1.0, bad)] {
            assert!(std::panic::catch_unwind(|| XxzModel::new(xy, z, d)).is_err());
        }
    }
    let clock = ClockModel::new(1.0, 5);
    for spin in [
        &[][..],
        &[-1.0],
        &[5.0],
        &[1.5],
        &[f64::NAN],
        &[f64::INFINITY],
        &[0.0, 1.0],
    ] {
        assert!(clock.validate_spin(spin).is_err());
    }
    let xxz = XxzModel::new(1.0, 1.0, 0.0);
    for spin in [
        &[1.0, 0.0][..],
        &[0.0; 3],
        &[1.0; 3],
        &[0.0, 1.0, f64::NAN],
        &[f64::INFINITY, 0.0, 0.0],
    ] {
        assert!(xxz.validate_spin(spin).is_err());
    }
}
