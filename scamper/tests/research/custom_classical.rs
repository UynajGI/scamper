use scamper::carlo_rs::RngStreamKey;
use scamper::cmc_rs::{
    metropolis_hastings_step, Bond, BondType, CsrLattice, DefaultObservableSet, Hamiltonian,
    MetropolisHastingsAcceptance, Observable, OrthorhombicCell, PairInteraction, PairPotential,
    ParticleConfiguration, ParticleEnergyPatch, ParticleSystem, ParticleTranslation, ProposedMove,
    System,
};

use crate::classical_update::{attempt, Rng};

pub(super) struct Ring;

impl PairInteraction for Ring {
    fn spin_dim(&self) -> usize {
        1
    }

    fn coupling(&self) -> f64 {
        1.0
    }

    fn validate_spin(&self, spin: &[f64]) -> Result<(), String> {
        if spin.len() == 1 && spin[0].abs() == 1.0 {
            Ok(())
        } else {
            Err("expected one Ising spin".into())
        }
    }

    fn bond_energy(&self, left: &[f64], right: &[f64], bond: &Bond) -> f64 {
        -bond.weight * left[0] * right[0]
    }

    fn onsite_energy(&self, site: usize, spin: &[f64]) -> f64 {
        -[0.5, -1.0, 0.25, -0.75][site] * spin[0]
    }
}

fn ring(spins: [f64; 4]) -> System {
    let edges = [1.0, -0.5, 1.5, 0.25]
        .into_iter()
        .enumerate()
        .map(|(i, j)| Bond::new(i, (i + 1) % 4, BondType::ChainX, j))
        .collect();
    let mut state = System::new(CsrLattice::from_edges(4, edges), 1, 1.0, 0.5);
    state.spins.copy_from_slice(&spins);
    state.recompute_energy(&Ring);
    state
}

struct DomainWalls;

impl Observable<Ring> for DomainWalls {
    fn name(&self) -> &str {
        "DomainWalls"
    }

    fn measure(&self, state: &System, _: &Ring) -> f64 {
        state
            .lattice
            .edges
            .iter()
            .filter(|e| state.spins[e.source] != state.spins[e.target])
            .count() as f64
    }
}

struct Repulsion;

impl PairPotential for Repulsion {
    fn cutoff_squared(&self) -> f64 {
        4.0
    }

    fn energy(&self, a: u16, b: u16, r2: f64) -> f64 {
        if r2 < 0.25 {
            f64::INFINITY
        } else {
            (1.0 + f64::from(a) + f64::from(b)) * (4.0 - r2).max(0.0)
        }
    }
}

fn spins(x: usize) -> [f64; 4] {
    std::array::from_fn(|i| if x & (1 << i) == 0 { -1.0 } else { 1.0 })
}

// Independent expansion of the four bonds and four fields.
fn energy(x: usize) -> f64 {
    let [a, b, c, d] = spins(x);
    -a * b + 0.5 * b * c - 1.5 * c * d - 0.25 * d * a - 0.5 * a + b - 0.25 * c + 0.75 * d
}

fn check_kernel(p: &[[f64; 16]; 16]) {
    for (x, row) in p.iter().enumerate() {
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-14);
        let mut seen = [false; 16];
        let mut stack = vec![x];
        seen[x] = true;
        while let Some(i) = stack.pop() {
            for (j, &prob) in p[i].iter().enumerate() {
                if prob > 0.0 && !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }
        for (y, &prob) in row.iter().enumerate() {
            assert_eq!(seen[y], x.count_ones() == y.count_ones());
            let flux = (-0.5 * energy(x)).exp() * prob;
            let reverse = (-0.5 * energy(y)).exp() * p[y][x];
            assert!((flux - reverse).abs() < 1e-13, "{x} -> {y}");
        }
    }
}

pub fn run() -> crate::Fallible<()> {
    let mut rng: Rng = RngStreamKey::new(122903).seeded();
    let mut obs = DefaultObservableSet::<Ring>::empty();
    obs.add(Box::new(DomainWalls));
    let walls = obs.iter().next().expect("registered domain walls");
    assert_eq!(walls.name(), "DomainWalls");
    let mut p = [[0.0; 16]; 16];
    let mut forbidden = 0;
    for (x, row) in p.iter_mut().enumerate() {
        let state = ring(spins(x));
        assert_eq!(state.energy, energy(x));
        let rotated = ((x << 1) & 15) | (x >> 3);
        let expected_walls = (x ^ rotated).count_ones();
        assert_eq!(walls.measure(&state, &Ring), f64::from(expected_walls));
        for i in 0..4 {
            let flip = [-state.spins[i]];
            let de = Ring.delta_energy(&state.spins, &state.lattice, i, &flip);
            assert_eq!(de, energy(x ^ (1 << i)) - energy(x));

            let y = x ^ (1 << i) ^ (1 << ((i + 1) % 4));
            let mut trial = state.clone();
            let out = attempt(&mut trial, i, &mut rng);
            let delta = energy(y) - energy(x);
            assert_eq!(out.delta.thermodynamic.energy, delta);
            let delta_m = 2.0 * (f64::from(y.count_ones()) - f64::from(x.count_ones()));
            assert_eq!(out.delta.magnetization, delta_m);
            if x.count_ones() != y.count_ones() {
                assert_eq!(out.log_acceptance, f64::NEG_INFINITY);
                assert!(!out.accepted);
                forbidden += 1;
            } else {
                assert_eq!(out.log_acceptance, -0.5 * delta);
                assert!(delta > 0.0 || out.accepted);
            }
            let end = if out.accepted { y } else { x };
            assert_eq!(trial.spins, spins(end));
            assert_eq!(trial.energy, energy(end));
            assert_eq!(trial.beta, 0.5);
            trial.validate(&Ring)?;
            let a = out.log_acceptance.min(0.0).exp();
            row[y] += a / 4.0;
            row[x] += (1.0 - a) / 4.0;
        }
    }
    assert_eq!(forbidden, 32);
    check_kernel(&p);
    check_particles(&mut rng)?;
    println!("custom_classical states=16 sectors=5 trials=64 forbidden={forbidden} particles=ok");
    Ok(())
}

fn check_particles(rng: &mut Rng) -> crate::Fallible<()> {
    let cell = OrthorhombicCell::new([8.0, 8.0])?;
    let positions = vec![[0.0, 0.0], [7.0, 0.0]];
    let config = ParticleConfiguration::new(positions.clone(), vec![0, 1], cell)?;
    let mut state = ParticleSystem::new(config, &Repulsion, 0.5)?;
    assert_eq!(state.energy, 6.0);
    let target = state.canonical_ensemble();
    let mut patch = ParticleEnergyPatch::default();
    for (x, delta, accepted) in [(8.0, f64::INFINITY, false), (11.0, -6.0, true)] {
        let proposal = ProposedMove::symmetric(ParticleTranslation::new(1, [x, 0.0]));
        let out = metropolis_hastings_step(
            &mut state,
            &Repulsion,
            &proposal,
            &target,
            &MetropolisHastingsAcceptance,
            &mut patch,
            rng,
        );
        assert_eq!(out.accepted, accepted);
        assert_eq!(out.delta.energy, delta);
        assert_eq!(state.energy, if accepted { 0.0 } else { 6.0 });
        assert_eq!(out.log_acceptance, -0.5 * delta);
        let expected = if accepted { 3.0 } else { positions[1][0] };
        assert_eq!(
            state.configuration().positions(),
            &[[0.0, 0.0], [expected, 0.0]]
        );
        assert_eq!(state.configuration().species(), &[0, 1]);
        state.validate(&Repulsion)?;
    }
    Ok(())
}
