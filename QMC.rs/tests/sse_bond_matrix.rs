//! External R1b checks. J = k_B = ħ = 1, open boundaries, full thermal trace.
//! Sandvik (2019) Eqs. (18),(19), no Trotter step. Errors are independent-chain SEs.
use carlo_rs::{Context, FromParams, MonteCarlo, Params, Run, RunConfig, RunId, TaskId};
use nalgebra::DMatrix;
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::sse_bond_matrix::*;
use qmc_rs::lattice::{
    LatticeQmcError, PositiveOperatorModel, SpinSpace, SseHeisenbergModel, SseHeisenbergSampler,
    TermLocation,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus as Rng;

const BETA: f64 = 2.;
const M: usize = 24;
const CHAINS: usize = 12;
const WARM: usize = 500;
const SAMPLES: usize = 4000;
type Model = BondMatrixModel<SpinSpace>;

// H = sum S_i.S_{i+1}, after the Marshall rotation on every odd site.
fn chain(n: usize) -> Model {
    let h = vec![
        0.25, 0., 0., 0., 0., -0.25, -0.5, 0., 0., -0.5, -0.25, 0., 0., 0., 0., 0.25,
    ];
    Model::new(
        "AFM",
        "Marshall Sz",
        CsrGraph::chain(n, false).unwrap(),
        SpinSpace::uniform(n, 1).unwrap(),
        (0..n - 1)
            .map(|i| BondMatrix::new(TermLocation::Edge(i), h.clone(), 0.5))
            .collect(),
        vec![vec![-0.5, 0.5]; n],
    )
    .unwrap()
}

fn local(h: Vec<f64>, dim: u16, shift: f64) -> Result<Model, LatticeQmcError> {
    Model::new(
        "local",
        "cluster",
        CsrGraph::chain(1, false).unwrap(),
        SpinSpace::uniform(1, dim - 1).unwrap(),
        vec![BondMatrix::new(TermLocation::Site(0), h, shift)],
        vec![vec![0.; dim as usize]],
    )
}

// A physical dimer grouped as one four-state site. SpinSpace only supplies dimensions.
fn cluster() -> Model {
    let mut h = vec![0.; 16];
    for (i, e) in [-0.75, 0.25, 0.25, 0.25].into_iter().enumerate() {
        h[5 * i] = e;
    }
    Model::new(
        "AFM",
        "s,t-,t0,t+",
        CsrGraph::chain(1, false).unwrap(),
        SpinSpace::uniform(1, 3).unwrap(),
        vec![BondMatrix::new(TermLocation::Site(0), h, 0.5)],
        vec![vec![0., -1., 0., 1.]],
    )
    .unwrap()
}

// Independent unrotated spin-bit ED. The operator in the Lehmann sum is S^z_0.
fn ed(n: usize, beta: f64) -> (f64, f64, f64) {
    let d = 1 << n;
    let mut h = DMatrix::<f64>::zeros(d, d);
    for s in 0..d {
        for i in 0..n - 1 {
            if (s >> i ^ s >> (i + 1)) & 1 == 0 {
                h[(s, s)] += 0.25;
            } else {
                h[(s, s)] -= 0.25;
                h[(s ^ (3 << i), s)] += 0.5;
            }
        }
    }
    let eig = h.symmetric_eigen();
    let half = eig.eigenvalues.map(|e| (-beta * e / 2.).exp());
    let z = half.norm_squared();
    let energy = half.component_mul(&half).dot(&eig.eigenvalues) / z;
    let u = eig.eigenvectors;
    let propagator = &u * DMatrix::from_diagonal(&half) * u.transpose();
    let mut corr = 0.;
    let mut mz2 = 0.;
    for s in 0..d {
        for t in 0..d {
            let w = propagator[(s, t)].powi(2) / z;
            corr += if (s ^ t) & 1 == 0 {
                0.25 * w
            } else {
                -0.25 * w
            };
            mz2 += w * (s.count_ones() as f64 - n as f64 / 2.).powi(2);
        }
    }
    (energy, corr, mz2)
}

fn check(label: &str, values: &[f64], reference: f64, cap: f64) {
    check_with_sigma(label, values, reference, cap, 5.);
}

fn check_with_sigma(label: &str, values: &[f64], reference: f64, cap: f64, sigma: f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let se = (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt();
    eprintln!(
        "{label} {mean:.7} SE {se:.7} ref {reference:.7} z {:.3}",
        (mean - reference) / se
    );
    assert!(
        se > 0. && (mean - reference).abs() <= (sigma * se).min(cap),
        "{label}"
    );
}

fn params() -> Params {
    let mut p = Params::new();
    p.set("L", 2);
    p.set("pbc", false);
    p.set("beta", BETA);
    p.set("cutoff", M);
    p.set("bond_shift", 0.5);
    p.set("J", 1.);
    p
}

#[test]
fn equivalent_bases_and_specialized_sse_match_unrotated_ed() {
    let (energy, corr, mz2) = ed(2, BETA);
    let mut estimates = [[0.; 7]; CHAINS];
    for (seed, row) in estimates.iter_mut().enumerate() {
        for (basis, model) in [chain(2), cluster()].into_iter().enumerate() {
            let mut rng = Rng::seed_from_u64(1000 * (basis + 1) as u64 + seed as u64);
            let mut s =
                SseBondMatrixSampler::new(model, BETA, SseSettings::new(M), &mut rng).unwrap();
            for k in 0..WARM + SAMPLES {
                s.sweep(&mut rng);
                if k < WARM {
                    continue;
                }
                let view = SseMeasureView::new(s.model(), s.configuration()).unwrap();
                row[basis] += s.energy();
                row[2 + basis] += view.diagonal_mean(|states| {
                    states
                        .iter()
                        .enumerate()
                        .map(|(i, &x)| s.model().site_magnetization(i, x))
                        .sum::<f64>()
                        .powi(2)
                });
                if basis == 0 {
                    row[4] += view
                        .diagonal_time_correlation(
                            BETA / 2.,
                            |x| x[0] as f64 - 0.5,
                            |x| x[0] as f64 - 0.5,
                        )
                        .unwrap();
                }
            }
            assert_eq!(s.diagnostics().saturated_sweeps, 0);
            assert_eq!(s.diagnostics().aborted_worms, 0);
        }
        let mut rng = Rng::seed_from_u64(3000 + seed as u64);
        let mut old = SseHeisenbergSampler::new(
            SseHeisenbergModel::new(CsrGraph::chain(2, false).unwrap(), 1., BETA, M).unwrap(),
            &mut rng,
        )
        .unwrap();
        let mut ctx = Context::new(Rng::seed_from_u64(4000 + seed as u64), 0);
        let mut spin = SseBondMatrix::from_params(&params(), &mut ctx.rng).unwrap();
        for k in 0..WARM + SAMPLES {
            old.sweep(&mut rng);
            spin.sweep(&mut ctx);
            if k >= WARM {
                row[5] += old.energy();
                row[6] += spin.sampler().energy();
            }
        }
    }
    for (index, (label, reference)) in [
        ("site E", energy),
        ("cluster E", energy),
        ("site M2", mz2),
        ("cluster M2", mz2),
        ("Czz(beta/2)", corr),
        ("special E", energy),
        ("spin params E", energy),
    ]
    .into_iter()
    .enumerate()
    {
        let values = estimates.map(|row| row[index] / SAMPLES as f64);
        check(label, &values, reference, 0.035);
    }
    let deltas = estimates.map(|row| (row[0] - row[5]) / SAMPLES as f64);
    check("generic - specialized", &deltas, 0., 0.04);
}

// A three-level system with a direct 0 <-> 2 transition and a spectator.
// Its eigenvalues are -g, 0, +g. An adjacent-only update misses the splitting.
#[test]
fn nonadjacent_three_state_transition_matches_partition_function() {
    let g = 0.7_f64;
    let expected = -2. * g * (BETA * g).sinh() / (1. + 2. * (BETA * g).cosh());
    let mut energies = [0.; CHAINS];
    for (seed, mean) in energies.iter_mut().enumerate() {
        let mut rng = Rng::seed_from_u64(6000 + seed as u64);
        let model = local(vec![0., 0., -g, 0., 0., 0., -g, 0., 0.], 3, 0.5).unwrap();
        let mut sampler =
            SseBondMatrixSampler::new(model, BETA, SseSettings::new(M), &mut rng).unwrap();
        for i in 0..WARM + SAMPLES {
            sampler.sweep(&mut rng);
            if i >= WARM {
                *mean += sampler.energy();
            }
        }
        *mean /= SAMPLES as f64;
        assert_eq!(sampler.diagnostics().aborted_worms, 0);
        assert_eq!(sampler.diagnostics().saturated_sweeps, 0);
    }
    check("three-level E", &energies, expected, 0.035);
}

#[test]
#[ignore = "release scale and cutoff comparison"]
fn release_chain_cost_and_cutoff_stability() {
    let mut deltas = [0.; 8];
    for (index, cutoff) in [160, 320].into_iter().enumerate() {
        let start = std::time::Instant::now();
        let mut largest = 0;
        let mut total = 0.;
        for (seed, delta) in deltas.iter_mut().enumerate() {
            let mut rng = Rng::seed_from_u64(7000 + 100 * index as u64 + seed as u64);
            let mut settings = SseSettings::new(cutoff);
            settings.worms_per_sweep = 32;
            let mut sampler =
                SseBondMatrixSampler::new(chain(32), BETA, settings, &mut rng).unwrap();
            let mut energy = 0.;
            for i in 0..WARM + SAMPLES {
                sampler.sweep(&mut rng);
                if i >= WARM {
                    energy += sampler.energy();
                }
            }
            let d = sampler.diagnostics();
            assert_eq!((d.aborted_worms, d.saturated_sweeps), (0, 0));
            largest = largest.max(d.max_order);
            sampler.configuration().validate(sampler.model()).unwrap();
            energy /= 32. * SAMPLES as f64;
            total += energy;
            *delta += if index == 0 { energy } else { -energy };
        }
        eprintln!(
            "L=32 cutoff={cutoff} max_order={largest} E/site={} elapsed={:?}",
            total / 8.,
            start.elapsed()
        );
    }
    check("cutoff E/site difference", &deltas, 0., 0.01);
}

// Sandvik (2010), Computational Studies of Quantum Spin Systems, Table 2,
// first k=0, p=z=+1 singlet. Compare total energies on the periodic ring.
// The quoted number is the ground state. Doubling beta checks residual
// thermal effects separately from finite-chain Monte Carlo uncertainty.
#[test]
#[ignore = "release low-temperature literature comparison"]
fn periodic_ring_approaches_sandvik_table_two() {
    let mut energies = [[0.; 8]; 2];
    for (index, beta) in [24, 48].into_iter().enumerate() {
        let mut p = params();
        p.set("L", 16);
        p.set("pbc", true);
        p.set("beta", beta as f64);
        p.set("cutoff", 24 * beta);
        p.set("worms_per_sweep", 32);
        let mut max_order = 0;
        for (seed, e) in energies[index].iter_mut().enumerate() {
            let mut ctx = Context::new(
                Rng::seed_from_u64(8000 + 100 * index as u64 + seed as u64),
                0,
            );
            let mut mc = SseBondMatrix::from_params(&p, &mut ctx.rng).unwrap();
            for sweep in 0..1000 + SAMPLES {
                mc.sweep(&mut ctx);
                if sweep >= 1000 {
                    *e += mc.sampler().energy();
                }
            }
            *e /= SAMPLES as f64;
            let d = mc.sampler().diagnostics();
            max_order = max_order.max(d.max_order);
            assert_eq!((d.aborted_worms, d.saturated_sweeps), (0, 0));
        }
        eprintln!("periodic beta={beta} max_order={max_order}");
        check(
            "Sandvik Table 2 low-T E",
            &energies[index],
            -7.1422964,
            0.05,
        );
    }
    let difference: Vec<_> = energies[0]
        .iter()
        .zip(energies[1])
        .map(|(a, b)| a - b)
        .collect();
    check("beta doubling E difference", &difference, 0., 0.05);
}

// StochasticSeriesExpansion.jl 3a3bcaed, testjob_magnet_square. Independent
// 256-state ED in .qmc-overnight/upstream.md. The field convention here is -h_z Sz.
#[test]
#[ignore = "release seven-temperature periodic square ED comparison"]
fn periodic_square_matches_upstream_ed() {
    const N: usize = 40_000;
    for (index, (temperature, energy, heat)) in [
        (0.04, -1.066153623267, 1.2e-14),
        (0.70, -0.987987729034, 0.344323499431),
        (1.36, -0.699385140518, 0.413592389716),
        (2.02, -0.486649441936, 0.240951465970),
        (2.68, -0.363592822926, 0.142916181806),
        (3.34, -0.287797584467, 0.091987456010),
        (4.00, -0.237338005897, 0.063456795607),
    ]
    .into_iter()
    .enumerate()
    {
        let start = std::time::Instant::now();
        let mut p = Params::new();
        p.set("topology", "square");
        p.set("Lx", 2);
        p.set("Ly", 4);
        p.set("pbc", true);
        p.set("J", 1.23);
        p.set("h_z", 0.2);
        p.set("bond_shift", 0.75);
        p.set("site_shift", 0.15);
        p.set("beta", 1.0 / temperature);
        p.set("cutoff", if index == 0 { 1024 } else { 96 });
        let mut energies = [0.; 8];
        let mut heats = [0.; 8];
        let mut max_order = 0;
        for seed in 0..8 {
            let mut ctx = Context::new(Rng::seed_from_u64(124535 + (100 * index + seed) as u64), 0);
            let mut mc = SseBondMatrix::from_params(&p, &mut ctx.rng).unwrap();
            let graph = mc.sampler().model().graph();
            assert_eq!(graph.edge_count(), 12);
            assert_eq!(graph.edges().iter().map(|e| e.weight).sum::<f64>(), 16.);
            let (mut sum, mut squares) = (0., 0.);
            for sweep in 0..5000 + N {
                mc.sweep(&mut ctx);
                if sweep >= 5000 {
                    let n = mc.sampler().configuration().order() as f64;
                    sum += n;
                    squares += n * n;
                    energies[seed] += mc.sampler().energy();
                }
            }
            let mean = sum / N as f64;
            energies[seed] /= 8. * N as f64;
            heats[seed] = (squares / N as f64 - mean * mean - mean) / 8.;
            let d = mc.sampler().diagnostics();
            assert_eq!((d.aborted_worms, d.saturated_sweeps), (0, 0));
            max_order = max_order.max(d.max_order);
        }
        eprintln!(
            "square T={temperature} max_order={max_order} elapsed={:?}",
            start.elapsed()
        );
        for (label, values, reference, cap) in [
            ("E/site", energies, energy, 0.015),
            ("Cv/site", heats, heat, if index == 0 { 0.6 } else { 0.06 }),
        ] {
            check_with_sigma(label, &values, reference, cap, 4.);
        }
    }
}

struct Midpoint;
impl SseObservable<Model> for Midpoint {
    fn name(&self) -> &'static str {
        "Midpoint"
    }
    fn measure(&mut self, v: &SseMeasureView<'_, Model>) -> Result<f64, LatticeQmcError> {
        let z = |x: &[u16]| x[0] as f64 - 0.5;
        v.diagonal_time_correlation(v.configuration().beta() / 2., z, z)
    }
}

#[test]
fn external_observable_and_projected_worldlines_in_carlo() {
    let config = RunConfig {
        thermalization_sweeps: 500,
        measurement_sweeps: 8000,
        binsize: 100,
        ..Default::default()
    };
    let mut ctx = Context::new_with_binsize(Rng::seed_from_u64(611), 500, 100);
    let mc = SseBondMatrix::new(chain(4), BETA, SseSettings::new(48), &mut ctx.rng)
        .unwrap()
        .with_observable(Midpoint)
        .unwrap()
        .with_lattice_observables(
            qmc_rs::lattice::LatticeObservablePlan::from_names(&["Energy", "M2Z"]).unwrap(),
        )
        .unwrap();
    let mut run = Run::from_parts(ctx, mc, TaskId::new(0), RunId::new(0), config);
    run.run(8500);
    let results = run.finalize(611);
    let (e, c, _) = ed(4, BETA);
    for (name, expected, cap) in [
        ("SseEnergy", e, 0.08),
        ("Energy", e, 0.08),
        ("SseEnergyPerSite", e / 4., 0.02),
        ("Midpoint", c, 0.012),
    ] {
        let r = results.get(name).unwrap();
        eprintln!("{name} {} ref {expected} bins {}", r.mean, r.n_bins);
        assert!((r.mean - expected).abs() < cap && r.n_bins >= 2);
    }
    assert!(results.get("M2Z").unwrap().mean.is_finite());
}

#[cfg(feature = "hdf5")]
#[test]
fn strict_carlo_resume_reproduces_trajectory_and_rejects_changed_model() {
    type Simulation = Run<SseBondMatrix, Rng>;
    let config = RunConfig {
        thermalization_sweeps: 16,
        measurement_sweeps: 128,
        binsize: 8,
        ..Default::default()
    };
    let mut p = params();
    let mut run = Simulation::new(&p, TaskId::new(0), RunId::new(0), &config, 88).unwrap();
    run.run(63);
    let path = std::env::temp_dir().join(format!(
        "sse-{}-{}.h5",
        std::process::id(),
        rand::random::<u64>()
    ));
    run.write_checkpoint(&path).unwrap();
    let resumed = Simulation::resume(&path, &p, &config, 90);
    p.set("J", 0.75);
    let mismatch = Simulation::resume(&path, &p, &config, 90);
    std::fs::remove_file(path).unwrap();
    assert!(mismatch.is_err());
    let mut resumed = resumed.unwrap().unwrap();
    let state = resumed.mc().checkpoint_bytes().unwrap();
    assert!(resumed
        .mc_mut()
        .restore_checkpoint_bytes(&state[..state.len() / 2])
        .is_err());
    assert_eq!(state, resumed.mc().checkpoint_bytes().unwrap());
    for _ in 0..81 {
        assert_eq!(
            run.mc().sampler().configuration(),
            resumed.mc().sampler().configuration()
        );
        assert_eq!(
            run.mc().sampler().diagnostics(),
            resumed.mc().sampler().diagnostics()
        );
        run.step();
        resumed.step();
    }
    assert_eq!(
        run.mc().checkpoint_bytes().unwrap(),
        resumed.mc().checkpoint_bytes().unwrap()
    );
    let a = run.finalize(88);
    let b = resumed.finalize(88);
    for name in ["SseEnergy", "SseOrder"] {
        assert_eq!(a.get(name).unwrap().mean, b.get(name).unwrap().mean);
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn external_observer_checkpoint_is_strict_and_atomic() {
    struct Running(&'static str, u64);
    impl SseObservable<Model> for Running {
        fn name(&self) -> &'static str {
            self.0
        }
        fn measure(&mut self, view: &SseMeasureView<'_, Model>) -> Result<f64, LatticeQmcError> {
            self.1 += if self.0 == "Count" {
                1
            } else {
                view.configuration().order() as u64
            };
            Ok(self.1 as f64)
        }
        fn checkpoint_schema(&self) -> Option<&'static str> {
            Some("running/v1")
        }
        fn checkpoint_state(&self) -> Result<Vec<u8>, LatticeQmcError> {
            Ok(self.1.to_le_bytes().to_vec())
        }
        fn restored(&self, bytes: &[u8]) -> Result<Box<dyn SseObservable<Model>>, LatticeQmcError> {
            let state = bytes
                .try_into()
                .map_err(|_| LatticeQmcError::InvalidConfiguration("expected u64".into()))?;
            Ok(Box::new(Self(self.0, u64::from_le_bytes(state))))
        }
    }
    struct Undeclared(u64);
    impl SseObservable<Model> for Undeclared {
        fn name(&self) -> &'static str {
            "Count"
        }
        fn measure(&mut self, _: &SseMeasureView<'_, Model>) -> Result<f64, LatticeQmcError> {
            self.0 += 1;
            Ok(self.0 as f64)
        }
    }
    let base = || {
        SseBondMatrix::new(
            chain(2),
            BETA,
            SseSettings::new(M),
            &mut Rng::seed_from_u64(89),
        )
        .unwrap()
    };
    let build = || {
        base()
            .with_observable(Running("Count", 0))
            .unwrap()
            .with_observable(Running("OrderSum", 0))
            .unwrap()
    };
    let config = RunConfig {
        thermalization_sweeps: 16,
        measurement_sweeps: 128,
        binsize: 8,
        ..Default::default()
    };
    let ctx = Context::new_with_binsize(Rng::seed_from_u64(90), 16, 8);
    let mut run = Run::from_parts(ctx, build(), TaskId::new(0), RunId::new(0), config.clone());
    run.run(63); // 47 measurements, including an unfinished bin
    let state = run.mc().checkpoint_bytes().unwrap();
    let mut undeclared = base()
        .with_observable(Undeclared(47))
        .unwrap()
        .with_observable(Running("OrderSum", 0))
        .unwrap();
    assert!(undeclared.checkpoint_bytes().is_err());
    assert!(undeclared.restore_checkpoint_bytes(&state).is_err());
    assert!(base().restore_checkpoint_bytes(&state).is_err());
    let mut target = build();
    let before = target.checkpoint_bytes().unwrap();
    assert!(target
        .restore_checkpoint_bytes(&base().checkpoint_bytes().unwrap())
        .is_err());
    for (i, replacement) in [
        (0, serde_json::json!("Other")),
        (1, serde_json::json!("running/v2")),
        (2, serde_json::json!([])),
    ] {
        let mut broken: serde_json::Value = serde_json::from_slice(&state).unwrap();
        broken[1][1][i] = replacement;
        assert!(target
            .restore_checkpoint_bytes(&serde_json::to_vec(&broken).unwrap())
            .is_err());
        assert_eq!(target.checkpoint_bytes().unwrap(), before);
    }
    let mut broken: serde_json::Value = serde_json::from_slice(&state).unwrap();
    broken[0] = serde_json::json!([]);
    assert!(target
        .restore_checkpoint_bytes(&serde_json::to_vec(&broken).unwrap())
        .is_err());
    assert_eq!(target.checkpoint_bytes().unwrap(), before);
    let path = std::env::temp_dir().join(format!(
        "sse-observer-{}-{}.h5",
        std::process::id(),
        rand::random::<u64>()
    ));
    run.write_checkpoint(&path).unwrap();
    let resumed = Run::resume_from_parts(&path, build(), &config);
    std::fs::remove_file(path).unwrap();
    let mut resumed = resumed.unwrap().unwrap();
    assert_eq!(state, resumed.mc().checkpoint_bytes().unwrap());
    for _ in 0..81 {
        run.step();
        resumed.step();
        assert_eq!(
            run.mc().checkpoint_bytes().unwrap(),
            resumed.mc().checkpoint_bytes().unwrap()
        );
    }
    let (a, b) = (run.finalize(90), resumed.finalize(90));
    assert_eq!(a.get("Count").unwrap().mean, 64.5);
    for name in ["Count", "OrderSum", "SseEnergy", "SseOrder"] {
        let (x, y) = (a.get(name).unwrap(), b.get(name).unwrap());
        eprintln!(
            "resume {name} mean={} stderr={} bins={}",
            x.mean, x.stderr, x.n_bins
        );
        assert_eq!((x.mean, x.stderr, x.n_bins), (y.mean, y.stderr, y.n_bins));
    }
}

#[test]
fn quantum_wang_landau_matches_shifted_dimer_series() {
    let mut settings = SseSettings::new(5);
    settings.worms_per_sweep = 2;
    assert!(wang_landau(chain(2), settings, 1, 1, &mut Rng::seed_from_u64(9)).is_err());
    let mut errors = [[0.; 8]; 6];
    for seed in 0..8 {
        let result = wang_landau(
            chain(2),
            settings,
            100_000,
            12_000,
            &mut Rng::seed_from_u64(5000 + seed),
        )
        .unwrap();
        assert_eq!(result.visits.iter().sum::<u64>(), 60_000);
        assert_eq!(result.diagnostics.aborted_worms, 0);
        let mut factorial = 1.;
        for (n, &log_c) in result.log_coefficients.iter().enumerate() {
            factorial *= n.max(1) as f64;
            let exact = (1.25_f64.powi(n as i32) + 3. * 0.25_f64.powi(n as i32)) / factorial;
            errors[n][seed as usize] = log_c.exp() / exact - 1.;
        }
    }
    assert_eq!(errors[0], [0.; 8]);
    for (n, values) in errors.iter().enumerate().skip(1) {
        check(&format!("c{n} relative error"), values, 0., 0.06);
    }
}

#[test]
fn invalid_inputs_and_nonclosing_strings_are_rejected() {
    for h in [
        vec![0.],
        vec![0., 1., 1., 0.],
        vec![0., -1., 0., 0.],
        vec![f64::NAN; 4],
        vec![1., 0., 0., 0.],
    ] {
        assert!(local(h, 2, 1.).is_err());
    }
    let model = local(vec![0., -1., -1., 0.], 2, 1.).unwrap();
    let flip = |input| {
        Some(SseOperator {
            term: 0,
            kind: model.term(0).kind_for_legs(&[input, 1 - input]).unwrap(),
        })
    };
    assert!(SseConfiguration::from_slots(&model, 2., vec![0], vec![flip(0)]).is_err());
    let c =
        SseConfiguration::from_slots(&model, 2., vec![0], vec![flip(0), None, flip(1)]).unwrap();
    let v = SseMeasureView::new(&model, &c).unwrap();
    let z = |x: &[u16]| 1. - 2. * x[0] as f64;
    for t in [0., 0.5, 1., 2.] {
        assert!((v.diagonal_time_correlation(t, z, z).unwrap() - (1. - t).powi(2)).abs() < 1e-14);
    }
    for t in [-0.1, 2.1, f64::NAN] {
        assert!(v.diagonal_time_correlation(t, z, z).is_err());
    }
    let mut rng = Rng::seed_from_u64(91);
    let mut settings = SseSettings::new(2);
    settings.max_worm_steps = 1;
    let mut s = SseBondMatrixSampler::new(model, 10., settings, &mut rng).unwrap();
    for _ in 0..100 {
        s.sweep(&mut rng);
        s.configuration().validate(s.model()).unwrap();
    }
    assert!(s.diagnostics().aborted_worms > 0 && s.diagnostics().saturated_sweeps > 0);
    let before = s.configuration().clone();
    assert!(s.restore_configuration(c).is_err());
    assert_eq!(s.configuration(), &before);
    for (key, value) in [
        ("cutof", "22"),
        ("worms_per_sweep", "oops"),
        ("max_worm_steps", "0"),
        ("J", "NaN"),
    ] {
        let mut p = params();
        p.set(key, value);
        assert!(SseBondMatrix::validate_params(&p).is_err(), "{key}");
    }
}
