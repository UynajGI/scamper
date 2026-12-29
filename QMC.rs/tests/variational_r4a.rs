//! Independent ED, finite differences and fixtures from r4a_reference.py.
use carlo_rs::{Context, MonteCarlo};
use nalgebra::{DMatrix, DVector};
use qmc_rs::variational::{
    kernel::SpinSector,
    optimizer::matrix_free::{MatrixFreeSr, SrConvention},
    wavefunction::{
        molecular::{MolecularNqs, NeuralOrbital},
        symmetry::{DirectSampler, SpinProjector},
    },
    BlockStats, ContinuumHamiltonian, GradBuffer, HarmonicTrap, Optimizer, ParamGradBuffer,
    Positions, RbmNqs, StochasticReconfiguration, VmcKernel, WaveFunction, WaveFunctionParams,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus as Rng;

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{a} vs {b} (tol {tol})");
}
fn rbm() -> RbmNqs {
    RbmNqs::from_params(4, 1, &[0.2, -0.1, 0.4, 0.05, -0.3, 0.7, -0.2, 0.3, 0.1]).unwrap()
}

#[test]
fn netket_projected_weights_draws_and_sr() {
    let sector = SpinSector::balanced(4).unwrap();
    let g = SpinProjector::ring(4, false).unwrap();
    let state = rbm();
    let sampler =
        DirectSampler::sector(&sector, |s| Ok(g.project(s, |x| state.log_amplitude(x))?.1))
            .unwrap();
    let p = sampler.probabilities();
    close(p.iter().sum(), 1., 1e-14);
    let mut rows = Vec::new();
    for (i, &weight) in p.iter().enumerate() {
        let alternating = i == 1 || i == 4;
        let (sign, log, grad) = g
            .rbm_gradient(&state, sector.config(i).unwrap().spins())
            .unwrap();
        assert_eq!(sign, 1.);
        close(
            log,
            if alternating {
                1.3042104711643014
            } else {
                0.8967995131897462
            },
            1e-14,
        );
        close(
            weight,
            if alternating {
                0.2651906054643759
            } else {
                0.11740469726781207
            },
            1e-14,
        );
        rows.push(([1., -2., 3., 0., 2., -1.][i], grad, weight));
    }
    let step = MatrixFreeSr::new(rows)
        .unwrap()
        .solve(SrConvention::NetKet, 0.1, 0.03, 1e-12, 32)
        .unwrap();
    let expected = [
        0.026941097920504687,
        -0.013725790001565114,
        0.004099856578414837,
        -0.01731516449735481,
        0.02034628703281349,
        0.012316028339779139,
        -0.019464481931510107,
        0.045823826445862914,
        -0.03867537285413164,
    ];
    for (&x, y) in step.delta.iter().zip(expected) {
        close(x, y, 1e-12);
    }
    println!(
        "NetKet δ={:?} residual={:e}",
        step.delta, step.relative_residual
    );
    for seed in [401, 402, 403] {
        let mut rng = Rng::seed_from_u64(seed);
        let mut counts = [0; 6];
        for _ in 0..100_000 {
            counts[sampler.sample(&mut rng)] += 1;
        }
        let mut max_z = 0_f64;
        for (&count, &w) in counts.iter().zip(p) {
            let z = (count as f64 - 100_000. * w).abs() / (100_000. * w * (1. - w)).sqrt();
            max_z = max_z.max(z);
        }
        println!("seed {seed}: {counts:?}, max |z| {max_z}");
        assert!(max_z < 5.);
    }
}

#[test]
fn signed_translation_reflection_nodes_and_invalid_groups() {
    let state = rbm();
    let pi = SpinProjector::ring(4, true).unwrap();
    let reflection =
        SpinProjector::new(vec![(vec![0, 1, 2, 3], 1), (vec![3, 2, 1, 0], -1)]).unwrap();
    let spins = [-1., 1., -1., -1.];
    let mut translated = spins;
    translated.rotate_left(1);
    let mut reflected = spins;
    reflected.reverse();
    for (g, transformed) in [(&pi, translated), (&reflection, reflected)] {
        let (sign, log, grad) = g.rbm_gradient(&state, &spins).unwrap();
        let (s, l, d) = g.rbm_gradient(&state, &transformed).unwrap();
        assert_eq!(s, -sign);
        close(log, l, 1e-13);
        for (x, y) in grad.into_iter().zip(d) {
            close(x, y, 1e-12);
        }
        assert_eq!(
            g.project(&[1.; 4], |x| state.log_amplitude(x)).unwrap(),
            (0., f64::NEG_INFINITY)
        );
        assert!(g.rbm_gradient(&state, &[1.; 4]).is_err());
    }
    assert!(SpinProjector::ring(3, true).is_err());
    assert!(SpinProjector::new(vec![(vec![0, 1], -1)]).is_err());
    assert!(SpinProjector::new(vec![(vec![1, 1], 1)]).is_err());
    assert!(SpinProjector::new(vec![(vec![0, 1, 2], 1), (vec![1, 2, 0], 1)]).is_err());
    for bad in [
        vec![],
        vec![f64::NEG_INFINITY],
        vec![0., f64::NAN],
        vec![f64::INFINITY],
    ] {
        assert!(DirectSampler::from_logs(bad).is_err());
    }
    let sampler =
        DirectSampler::from_logs(vec![f64::NEG_INFINITY, 1000., 999., f64::NEG_INFINITY]).unwrap();
    close(
        sampler.probabilities()[1],
        1. / (1. + (-2_f64).exp()),
        1e-15,
    );
    let mut rng = Rng::seed_from_u64(0);
    for _ in 0..1000 {
        assert!((1..=2).contains(&sampler.sample(&mut rng)));
    }
}

#[test]
fn relative_sr_matches_dense_cholesky_and_detects_failure() {
    let rows: Vec<_> = (0..19)
        .map(|i| {
            let x = i as f64 / 4.;
            (
                x.cos(),
                vec![x, x * x, x.sin(), (3. * x).cos()],
                (i % 5) as f64,
            )
        })
        .collect();
    let mut block = BlockStats::new(4);
    for (e, g, w) in &rows {
        block.push_weighted(*e, g, *w);
    }
    let dense = StochasticReconfiguration::new(0.15, 0.02, 1e-14, 2)
        .unwrap()
        .propose(&block)
        .unwrap();
    let sr = MatrixFreeSr::new(rows).unwrap();
    let step = sr
        .solve(SrConvention::Relative, 0.15, 0.02, 1e-12, 20)
        .unwrap();
    let err = step
        .delta
        .iter()
        .zip(dense)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    println!(
        "relative SR: max abs {err:e}, {} iterations, residual {:e}",
        step.iterations, step.relative_residual
    );
    assert!(err < 1e-11 && step.relative_residual <= 1e-12);
    assert!(sr
        .solve(SrConvention::Relative, 0.15, 0.02, 1e-12, 1)
        .is_err());
    for w in [0., -1., f64::NAN] {
        assert!(MatrixFreeSr::new([(0., vec![1.], w)]).is_err());
    }
    assert!(MatrixFreeSr::new([(0., vec![1.], 1.), (1., vec![1., 2.], 1.)]).is_err());
    let flat = MatrixFreeSr::new([(2., vec![3.], 1.), (2., vec![5.], 2.)]).unwrap();
    assert_eq!(
        flat.solve(SrConvention::Relative, 1., 0.1, 1e-10, 2)
            .unwrap()
            .delta,
        [0.]
    );
}

#[test]
fn wide_sr_matches_rank_one_solution() {
    // O_i = x_i u, E_i = 3 x_i, u_j = ±1, x_i = ±1. A dense metric
    // would need 8 GiB. The uniform-shift solve has a closed form.
    const P: usize = 32768;
    let sign = |i: usize| if i.is_multiple_of(2) { 1. } else { -1. };
    let block = MatrixFreeSr::new((0..32).map(|i| {
        let x = sign(i);
        (3. * x, (0..P).map(|j| x * sign(j)).collect(), 1.)
    }))
    .unwrap();
    let step = block
        .solve(SrConvention::NetKet, 0.25, 0.5, 1e-12, 4)
        .unwrap();
    assert_eq!(step.iterations, 1);
    assert_eq!(step.delta.len(), P);
    for (j, &delta) in step.delta.iter().enumerate() {
        close(delta, -1.5 * sign(j) / (P as f64 + 0.5), 1e-15);
    }
    println!("wide 32 × {P} residual {:e}", step.relative_residual);
}

#[test]
fn projected_training_reaches_four_site_heisenberg_ed() {
    // Marshall rotation on the even sublattice makes each exchange −J/2.
    let basis: Vec<_> = (0_u32..16).filter(|b| b.count_ones() == 2).collect();
    let mut h = DMatrix::<f64>::zeros(6, 6);
    for (i, &b) in basis.iter().enumerate() {
        for k in 0..4 {
            let mask = (1 << k) | (1 << ((k + 1) % 4));
            if (b & mask).count_ones() == 1 {
                let j = basis.iter().position(|&a| a == b ^ mask).unwrap();
                h[(i, j)] -= 0.5;
                h[(i, i)] -= 0.25;
            } else {
                h[(i, i)] += 0.25;
            }
        }
    }
    let exact = h.clone().symmetric_eigen().eigenvalues.min();
    close(exact, -2., 1e-13);
    let group = SpinProjector::ring(4, false).unwrap();
    let mut state = rbm();
    let mut energy = 0.;
    for iteration in 0..=30 {
        let mut psi = DVector::zeros(6);
        let mut rows = Vec::new();
        for (i, b) in basis.iter().enumerate() {
            let s: Vec<_> = (0..4)
                .map(|k| if b & (1 << k) == 0 { -1. } else { 1. })
                .collect();
            let (_, log, g) = group.rbm_gradient(&state, &s).unwrap();
            psi[i] = log.exp();
            rows.push(g);
        }
        psi.normalize_mut();
        let hp = &h * &psi;
        energy = psi.dot(&hp);
        if iteration == 0 {
            println!("ED {exact}, initial {energy}");
            assert!(energy > exact + 0.01);
        }
        if iteration == 30 {
            break;
        }
        let sr = MatrixFreeSr::new(
            rows.into_iter()
                .enumerate()
                .map(|(i, g)| (hp[i] / psi[i], g, psi[i] * psi[i])),
        )
        .unwrap();
        let step = sr
            .solve(SrConvention::NetKet, 0.08, 0.03, 1e-10, 30)
            .unwrap();
        state.update_params(&step.delta).unwrap();
    }
    println!("trained {energy}, error {:e}", energy - exact);
    close(energy, exact, 1e-9);
}

fn molecule() -> (MolecularNqs, Positions) {
    let a = [-0.7, 0., 0.];
    let b = [0.7, 0., 0.];
    let state = MolecularNqs::new(
        vec![
            NeuralOrbital {
                center: a,
                exponent: 0.6,
                weights: [0.8, 0.2, -0.1, 0.4],
            },
            NeuralOrbital {
                center: b,
                exponent: 0.7,
                weights: [-0.3, 0.6, 0.2, -0.1],
            },
        ],
        vec![NeuralOrbital {
            center: a,
            exponent: 0.5,
            weights: [0.7, -0.3, 0.5, 0.1],
        }],
        [0.13, 0.4, -0.2],
    )
    .unwrap();
    (
        state,
        Positions::from_flat(vec![-0.4, 0.2, 0.1, 0.6, -0.3, 0.4, 0.3, 0.5, -0.2]).unwrap(),
    )
}

#[test]
fn molecular_exact_coincidence_is_spin_selective() {
    let (state, mut cfg) = molecule();
    // Seed 17 produced a nonzero LU pivot even with two identical rows.
    let r = [
        0.22706403989156243,
        -0.06261972655311565,
        0.5593768337123617,
    ];
    cfg.as_mut_slice()[..3].copy_from_slice(&r);
    cfg.as_mut_slice()[6..].copy_from_slice(&r);
    assert!(state.log_psi(&cfg).is_finite());
    cfg.as_mut_slice()[3..6].copy_from_slice(&r);
    cfg.as_mut_slice()[3] += 1e-13;
    assert!(state.log_psi(&cfg).is_finite());
    cfg.as_mut_slice()[3] = r[0];
    assert_eq!(state.sign(&cfg), 0.);
    assert_eq!(state.log_psi(&cfg), f64::NEG_INFINITY);
    assert!(state.log_laplacian(&cfg).is_nan());
}

#[test]
fn molecular_node_snapshot_is_rejected_atomically() {
    let (state, _) = molecule();
    let trap = ContinuumHamiltonian::trap_only(HarmonicTrap::new(1., [0.; 3]).unwrap()).unwrap();
    let mut rng = Rng::seed_from_u64(17);
    let mut kernel = VmcKernel::new(state, trap, 2, 3, 1., 0.3, &mut rng).unwrap();
    let before = kernel.save_snapshot();
    kernel.sweep(&mut Context::new_with_binsize(rng, 0, 4));
    let mut damaged = kernel.save_snapshot();
    kernel.load_snapshot(&before).unwrap();
    // Keep the finite cache but place the last walker on the down orbital's tanh node.
    let pos = &mut damaged["walkers"][1]["positions"];
    pos[6] = (-0.7).into();
    pos[7] = (-1.4).into();
    pos[8] = 0.0.into();
    assert!(kernel.load_snapshot(&damaged).is_err());
    assert_eq!(kernel.save_snapshot(), before);
}

#[test]
fn ferminet_deepqmc_heh_and_exchange() {
    use qmc_rs::variational::electronic_structure::{
        Configuration, Expansion, Ion, Molecule, Primitive, Trial,
    };
    let (mut state, cfg) = molecule();
    let mut grad = GradBuffer::new(3);
    state.log_grad(&cfg, &mut grad);
    let log = state.log_psi(&cfg);
    let lap = state.log_laplacian(&cfg);
    let g2 = grad.as_slice().iter().map(|x| x * x).sum::<f64>();
    assert_eq!(state.sign(&cfg), -1.);
    close(log, -3.026159436759651, 1e-13);
    close(lap, -15.480292947487449, 1e-12);
    close(g2, 3.752619790546728, 1e-12);
    // The all-electron Coulomb potential is independent of the R3b trial basis.
    let ions = vec![
        Ion {
            center: [-0.7, 0., 0.],
            charge: 2.,
            ecp: None,
        },
        Ion {
            center: [0.7, 0., 0.],
            charge: 1.,
            ecp: None,
        },
    ];
    let orbitals = ions
        .iter()
        .map(|ion| {
            vec![(
                1.,
                Primitive::Slater1s {
                    center: ion.center,
                    exponent: 1.,
                },
            )]
        })
        .collect();
    let trial = Trial {
        spins: [2, 1],
        orbitals,
        expansion: Expansion::Slater(vec![Configuration {
            coefficient: 1.,
            occupied: [vec![0, 1], vec![0]],
        }]),
    };
    let potential = Molecule::new(trial, ions, None)
        .unwrap()
        .local(&cfg)
        .unwrap()
        .potential;
    let kinetic = -0.5 * (lap + g2);
    let energy = kinetic + potential;
    println!("HeH log {log} lap {lap} g² {g2} T {kinetic} V {potential} E {energy}");
    close(potential, -8.412826527954671, 1e-12);
    close(energy, -2.5489899494843105, 1e-12);
    let mut swapped = cfg.clone();
    swapped.set_particle(0, cfg.particle(1));
    assert_eq!(state.sign(&swapped), 0.);
    assert_eq!(state.log_psi(&swapped), f64::NEG_INFINITY);
    swapped.set_particle(1, cfg.particle(0));
    assert_eq!(state.sign(&swapped), 1.);
    close(state.log_psi(&swapped), log, 1e-13);
    let target = [0.1, -0.2, 0.3];
    let delta = state.delta_log(&cfg, 0, &target);
    let mut moved = cfg.clone();
    state.commit_move(&mut moved, 0, &target);
    close(state.log_psi(&moved) - log, delta.log_ratio, 1e-14);
}

#[test]
fn neural_derivatives_and_checkpoint() {
    let (mut state, cfg) = molecule();
    let mut grad = GradBuffer::new(3);
    grad.as_mut_slice().fill(1.);
    state.log_grad(&cfg, &mut grad);
    let mut lap = 0.;
    let h = 1e-4;
    for (k, &g) in grad.as_slice().iter().enumerate() {
        let sample = |d: f64| {
            let mut x = cfg.clone();
            x.as_mut_slice()[k] += d;
            state.log_psi(&x)
        };
        close((sample(h) - sample(-h)) / (2. * h), g - 1., 1e-7);
        lap += (sample(h) + sample(-h) - 2. * sample(0.)) / (h * h);
    }
    close(lap, state.log_laplacian(&cfg), 2e-6);
    let mut pg = ParamGradBuffer::new(state.n_params());
    pg.as_mut_slice().fill(1.);
    state.log_grad_params(&cfg, &mut pg);
    for (k, &g) in pg.as_slice().iter().enumerate() {
        let sample = |d: f64| {
            let mut w = state.clone();
            let mut delta = vec![0.; w.n_params()];
            delta[k] = d;
            w.update_params(&delta);
            w.log_psi(&cfg)
        };
        close((sample(1e-6) - sample(-1e-6)) / 2e-6, g - 1., 1e-8);
    }
    let old = state.param_values();
    assert!(state
        .try_set_params(&vec![f64::NAN; state.n_params()])
        .is_err());
    assert_eq!(old, state.param_values());
    let trap = ContinuumHamiltonian::trap_only(HarmonicTrap::new(1., [0.; 3]).unwrap()).unwrap();
    let mut rng = Rng::seed_from_u64(45);
    let mut kernel = VmcKernel::new(state, trap, 4, 3, 1., 0.3, &mut rng).unwrap();
    let mut ctx = Context::new_with_binsize(rng, 0, 4);
    for _ in 0..16 {
        kernel.sweep(&mut ctx);
        kernel.measure(&mut ctx);
    }
    let mean = ctx.finalize_measurements()["LocalEnergy"].mean;
    assert!(mean.is_finite());
    let saved = kernel.save_snapshot();
    let mut replay = Context::new_with_binsize(ctx.rng.clone(), 0, 4);
    kernel.sweep(&mut ctx);
    let expected = kernel.save_snapshot();
    kernel.load_snapshot(&saved).unwrap();
    kernel.sweep(&mut replay);
    assert_eq!(expected, kernel.save_snapshot());
    println!("Carlo trap mean {mean}, snapshot replay identical");
}
