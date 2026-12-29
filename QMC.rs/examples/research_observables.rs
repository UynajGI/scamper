//! cargo run --release -j 2 -p qmc-rs --example research_observables
//! Small external callers. Energies in units of t, hbar = k_B = 1.
//! Sampling tolerances are smoke checks, not uncertainty estimates.
use nalgebra::DMatrix;
use qmc_rs::graph::CsrGraph;
use qmc_rs::variational::kernel::fciqmc::{
    FciqmcKernel, FciqmcOptions, FockHamiltonian, FockState, ShiftControl,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus as Rng;
use std::collections::BTreeMap;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn check(name: &str, value: f64, reference: f64, tolerance: f64) {
    println!("{name} value={value:.9} reference={reference:.9} atol={tolerance}");
    assert!((value - reference).abs() <= tolerance, "{name}");
}

fn charge_response() -> Result<()> {
    use qmc_rs::impurity::{
        fermionic::{KanamoriInteraction, LocalMatrixTrace},
        two_particle::density_response,
    };
    let beta = 1.5;
    let atom = |mu: f64| {
        LocalMatrixTrace::kanamori(
            beta,
            &[-mu, 0.3 - mu],
            KanamoriInteraction::new(2., 1.4, 0.3, 0.3)?,
        )
    };
    let local = atom(0.8)?;
    let number = |mu| -> Result<f64> { Ok(atom(mu)?.atomic_occupations()[..4].iter().sum()) };
    let h = 1e-4;
    let derivative = (number(0.8 + h)? - number(0.8 - h)?) / (2. * h);
    // Diagonalize fixed-charge blocks so every eigenstate has a known number.
    let mut energies = Vec::new();
    let mut n = DMatrix::zeros(16, 16);
    for charge in 0..=4 {
        let states: Vec<_> = (0usize..16).filter(|s| s.count_ones() == charge).collect();
        let block = local
            .hamiltonian()
            .select_rows(&states)
            .select_columns(&states);
        for &energy in block.symmetric_eigen().eigenvalues.iter() {
            let i = energies.len();
            n[(i, i)] = f64::from(charge);
            energies.push(energy);
        }
    }
    let variance = density_response(beta, beta / 2., &energies, &n, &n)?;
    // N commutes with H, so the static susceptibility is beta times the midpoint covariance.
    check(
        "R1a/R2b Kanamori atom beta=1.5 mu=0.8 dN/dmu",
        beta * variance,
        derivative,
        1e-7,
    );
    Ok(())
}

fn transverse_dimer() -> Result<()> {
    use qmc_rs::lattice::{sse_bond_matrix::*, SpinSpace, TermLocation};
    // H = -X_0 X_1 in the Z basis, with Pauli eigenvalues +/-1.
    let mut h = vec![0.; 16];
    for i in 0..4 {
        h[4 * i + (3 - i)] = -1.;
    }
    let model = BondMatrixModel::new(
        "XX",
        "Z",
        CsrGraph::chain(2, false)?,
        SpinSpace::uniform(2, 1)?,
        vec![BondMatrix::new(TermLocation::Edge(0), h, 1.)],
        vec![vec![-1., 1.]; 2],
    )?;
    let mut rng = Rng::seed_from_u64(11);
    let mut s = SseBondMatrixSampler::new(model, 1., SseSettings::new(24), &mut rng)?;
    let mut sum = 0.;
    for i in 0..20500 {
        s.sweep(&mut rng);
        if i >= 500 {
            sum -= s.energy();
        }
    }
    check(
        "R1b open XX beta=1 seed=11 <XX>",
        sum / 20000.,
        1_f64.tanh(),
        0.06,
    );
    Ok(())
}

// One spin-up electron on two sites with opposite gate voltages.
struct Dimer {
    bias: f64,
}
impl FockHamiltonian for Dimer {
    fn contains(&self, s: FockState) -> bool {
        s.down == 0 && matches!(s.up, 1 | 2)
    }
    fn diagonal(&self, s: FockState) -> f64 {
        if s.up == 1 {
            -self.bias
        } else {
            self.bias
        }
    }
    fn off_diagonal(&self, s: FockState, out: &mut Vec<(FockState, f64)>) {
        out.push((FockState { up: s.up ^ 3, ..s }, -1.));
    }
}

fn one_electron() -> Result<()> {
    use qmc_rs::variational::{
        electronic_structure::{Integrals, Propagator},
        kernel::fock_extensions::{dmqmc::DensityMatrix, Sector},
    };
    let bias = 0.6_f64;
    let gap = bias.hypot(1.); // H^2 = gap^2 I
    let left = FockState { up: 1, down: 0 };
    let sector = Sector::new(&Dimer { bias }, vec![left, FockState { up: 2, down: 0 }])?;
    let options = FciqmcOptions {
        time_step: 0.02,
        initial_shift: -1.,
        shift_control: ShiftControl::Fixed,
    };
    let mut fci = FciqmcKernel::new(
        Dimer { bias },
        left,
        options,
        BTreeMap::from([(left, 4000)]),
    )?;
    let mut rng = Rng::seed_from_u64(12);
    for _ in 0..200 {
        fci.step(&mut rng)?;
    }
    let e = fci.projected_energy();
    check(
        "R1c biased dimer seed=12 Eproj",
        e.numerator / e.denominator,
        -gap,
        0.06,
    );

    let mut rng = Rng::seed_from_u64(13);
    let mut dm = DensityMatrix::identity(&sector, 10000, &mut rng)?;
    for _ in 0..100 {
        dm.step(0.005, 0., &mut rng)?;
    }
    let e = dm.energy();
    check(
        "R4b biased dimer beta=0.5 seed=13 Tr(H rho)/Tr(rho)",
        e.numerator / e.denominator,
        -gap * (gap * dm.beta()).tanh(),
        0.05,
    );

    let dump = format!(
        "&FCI NORB=2, NELEC=1, MS2=1 /\n-{bias} 1 1 0 0\n{bias} 2 2 0 0\n-1 1 2 0 0\n0 0 0 0 0"
    );
    let f = Integrals::fcidump(&dump)?;
    let trial = f.reference();
    let dt = 0.2;
    let p = Propagator::new(f, trial.clone(), dt)?;
    let step = p.propagate(&trial, &[])?;
    let z = (gap * dt).tanh();
    check(
        "R3b FCIDUMP left trial dt=0.2 mixed E",
        p.mixed(&step.walker)?.re,
        (-bias - gap * z) / (1. + bias * z / gap),
        1e-12,
    );
    Ok(())
}

fn fermions() -> Result<()> {
    use carlo_rs::{Context, Run, RunConfig, RunId, TaskId};
    use qmc_rs::fermion::{
        afqmc::{AfqmcWindows, Constraint},
        auxiliary::{displaced, Phonons},
        AfqmcSampler, HubbardModel,
    };
    let base = HubbardModel::new(CsrGraph::chain(2, false)?, 1., 0., 0., 1., 4)?;
    let ssh = Phonons::new(base, 1., 1., 0.4, 0.)?;
    let x = [0., 1., 0., 0.5, 0., -0.5, 0., -1.];
    let g = displaced(&ssh, &x, 2)?;
    // All four SSH slices commute. In the bonding channel the first two
    // hoppings integrate to 0.35 and the full path integrates to 1.
    let bonding = g[0][(0, 0)] + g[0][(0, 1)];
    check(
        "R2a SSH beta=1 G+(0.5)",
        bonding,
        0.35_f64.exp() / (1. + 1_f64.exp()),
        1e-12,
    );

    let model = HubbardModel::new(CsrGraph::square(2, 2, false)?, 1., 2., 0.2, 0.1, 4)?;
    let sampler = AfqmcSampler::with_filling(model, 32, Constraint::Phase, 2, 1)?;
    let config = RunConfig {
        thermalization_sweeps: 5,
        measurement_sweeps: 16,
        binsize: 2,
        base_seed: 14,
        ..Default::default()
    };
    let mut run = Run::from_parts(
        Context::new_with_binsize(Rng::seed_from_u64(14), 5, 2),
        AfqmcWindows::replay(sampler, 3)?,
        TaskId(1),
        RunId(1),
        config,
    );
    while !run.is_complete() {
        run.step();
        run.mc().status().unwrap();
    }
    let obs = run.context().finalize_measurements();
    let d = &obs["AfqmcBpDoubleOccupancy"];
    assert_eq!(d.n_bins, 8);
    assert_eq!(obs["AfqmcWindowValid"].mean, 1.);
    let (cos, steps) = run.mc().sampler().phase_totals();
    assert!(steps > 0 && (-1.0..=1.0).contains(&cos));
    // Local moment = density - 2D. At most one pair for (N_up,N_down)=(2,1).
    let moment = 0.75 - 2. * d.mean;
    assert!((0.25..=0.75).contains(&moment));
    println!("R2c open 2x2 U=2 seed=14 BP=3 moment/site={moment} mean_cos={cos} steps={steps}");
    Ok(())
}

fn winding_parity() -> Result<()> {
    use qmc_rs::lattice::pimc::continuum::{Model, Worm};
    let gas = Model {
        particles: 1,
        slices: 8,
        dimensions: 1,
        length: 2.,
        lambda: 1.,
        beta: 1.,
        spring: 0.,
        bias: 1.,
    };
    let mut rng = Rng::seed_from_u64(15);
    let mut worm = Worm::new(gas, &mut rng)?;
    let (mut closed, mut odd) = (0, 0);
    for i in 0..41000 {
        worm.step(&mut rng);
        if i >= 1000 {
            if let Some(w) = worm.path().winding() {
                closed += 1;
                odd += w[0] & 1;
            }
        }
    }
    assert!((1..40000).contains(&closed));
    // Free closed paths have weights exp(-L^2 w^2 / (4 lambda beta)).
    let weight = |w: i32| (-(w * w) as f64).exp();
    let z: f64 = (-8..=8).map(weight).sum();
    let z_odd: f64 = (-7..=7).step_by(2).map(weight).sum();
    check(
        "R3a ring L=2 beta=1 seed=15 P(odd|closed)",
        odd as f64 / closed as f64,
        z_odd / z,
        0.04,
    );
    Ok(())
}

fn spin_order() -> Result<()> {
    use qmc_rs::variational::{kernel::SpinSector, wavefunction::symmetry::DirectSampler};
    let sector = SpinSector::balanced(6)?;
    let walls = |s: &[f64]| {
        (0..s.len())
            .filter(|&i| s[i] != s[(i + 1) % s.len()])
            .count()
    };
    let sampler = DirectSampler::sector(&sector, |s| Ok(0.2 * walls(s) as f64))?;
    // 6, 12 and 2 balanced strings have 2, 4 and 6 walls respectively.
    let ratio = 0.8_f64.exp();
    let p = 2. * ratio * ratio / (6. + 12. * ratio + 2. * ratio * ratio);
    let mut rng = Rng::seed_from_u64(16);
    let ordered = (0..10000)
        .filter(|_| walls(sector.config(sampler.sample(&mut rng)).unwrap().spins()) == 6)
        .count();
    check(
        "R4a balanced ring seed=16 P(Neel)",
        ordered as f64 / 10000.,
        p,
        0.02,
    );
    Ok(())
}

fn crossed_lines() -> Result<()> {
    use qmc_rs::diagrammatic::skeleton::{integrate_box, ChordDiagram};
    let diagrams = ChordDiagram::enumerate(2)?;
    let crossed = diagrams
        .iter()
        .find(|d| d.is_skeleton())
        .ok_or("missing crossing")?;
    // Positive transfers x,y in [0,1]. Three decaying lines give exp(-2x-2y).
    let value = integrate_box(&[(0., 1., 256); 2], |x| {
        crossed.weight(
            |_| 1.0.into(),
            |_, active| (-active.iter().map(|&i| x[i]).sum::<f64>()).exp().into(),
        )
    })?;
    check(
        "R4c crossed order=2 integral",
        value.re,
        ((1. - (-2_f64).exp()) / 2.).powi(2),
        2e-6,
    );
    Ok(())
}

fn main() -> Result<()> {
    charge_response()?;
    transverse_dimer()?;
    one_electron()?;
    fermions()?;
    winding_parity()?;
    spin_order()?;
    crossed_lines()
}
