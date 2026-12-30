//! Physical reference calculations shared by CPU and one explicitly selected device.
use carlo_rs::compute::{resident::ResidentBackend, ComputeContext, ComputeError};
use cmc_rs::{build_chain, GraphView, UndirectedGraphView};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn close(x: f64, y: f64) {
    assert!((x - y).abs() <= 2e-12 * (1. + y.abs()), "{x} != {y}");
}
fn tiny() -> ComputeContext {
    ComputeContext::cpu(1, 1).unwrap()
}

fn colored(ctx: &ComputeContext, backend: ResidentBackend) {
    use cmc_rs::algorithms::{
        ising_colored_sweep_with_backend as sweep, ising_sublattice_with_backend as sub,
    };
    use cmc_rs::{IsingModel, System};
    assert!(build_chain(5, true).bipartite_sublattices().is_err());
    assert_eq!(
        build_chain(1, false).bipartite_sublattices().unwrap(),
        [vec![0]]
    );
    let mut graph = build_chain(8, true);
    assert_eq!(
        graph.bipartite_sublattices().unwrap(),
        [vec![0, 2, 4, 6], vec![1, 3, 5, 7]]
    );
    let groups = [[4, 0, 6, 2], [7, 1, 5, 3]];
    let model = IsingModel::new(1.);
    for weighted in [false, true] {
        if weighted {
            for (i, e) in graph.edges.iter_mut().enumerate() {
                e.weight = (i as f64 - 3.) / 4.;
            }
        }
        let mut state = System::new(graph.clone(), 1, 1., 0.47);
        state.spins[1] = -1.;
        state.spins[4] = -1.;
        state.recompute_energy(&model);
        let mut control = state.clone();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(271);
        let mut serial = rng.clone();
        let patches = state
            .ising_flip_deltas_with_backend(ctx, backend, &model, &groups[0])
            .unwrap();
        for (patch, i) in patches.iter().zip(groups[0]) {
            let mut trial = control.clone();
            trial.spins[i] *= -1.;
            assert_eq!(
                patch.delta_energy,
                trial.recompute_energy(&model) - control.energy
            );
        }
        for _ in 0..4 {
            let outcomes = sweep(ctx, backend, &mut state, &model, &groups, &mut rng).unwrap();
            assert_eq!(outcomes.len(), 8);
            for (&site, outcome) in groups.iter().flatten().zip(outcomes) {
                let mut trial = control.clone();
                trial.spins[site] *= -1.;
                let de = trial.recompute_energy(&model) - control.energy;
                let log = -control.beta * de;
                let accepted = log >= 0. || serial.random::<f64>().ln() < log;
                assert_eq!(outcome.accepted, accepted);
                assert_eq!(outcome.delta.energy, de);
                if accepted {
                    control = trial;
                }
            }
            assert_eq!(state.spins, control.spins);
            assert_eq!(state.energy, control.energy);
            assert_eq!(rng.clone().random::<u64>(), serial.clone().random::<u64>());
        }
        for invalid in [&[][..], &[1, 1], &[0, 7], &[8]] {
            assert!(sub(ctx, backend, &mut state, &model, invalid, &mut rng).is_err());
        }
        assert!(sweep(ctx, backend, &mut state, &model, &groups[..1], &mut rng).is_err());
        assert!(sweep(&tiny(), backend, &mut state, &model, &groups, &mut rng).is_err());
        assert_eq!(state.spins, control.spins);
        assert_eq!(state.energy, control.energy);
        assert_eq!(rng.random::<u64>(), serial.random::<u64>());
        let got = sub(ctx, backend, &mut state, &model, &groups[0], &mut rng).unwrap();
        assert_eq!(got.len(), 4);
        assert_eq!(state.energy_error(&model), 0.);
    }
    // Non-dyadic weights in degree-four rows must reproduce serial rounding.
    let mut square = cmc_rs::build_square(4, 4, true);
    for (i, edge) in square.edges.iter_mut().enumerate() {
        edge.weight = (i as f64 - 12.) / 7.;
    }
    let sites = square.bipartite_sublattices().unwrap().remove(0);
    let mut state = System::new(square, 1, 1., 0.5);
    state.spins[1] = -1.;
    state.recompute_energy(&model);
    let trials: Vec<_> = sites
        .iter()
        .map(|&site| cmc_rs::SiteSpinMove::new(site, cmc_rs::Spin::from_slice(&[-1.])))
        .collect();
    let mut reference = vec![cmc_rs::EnergyPatch::default(); sites.len()];
    state
        .evaluate_site_moves_parallel(&ComputeContext::serial(), &model, &trials, &mut reference)
        .unwrap();
    let actual = state
        .ising_flip_deltas_with_backend(ctx, backend, &model, &sites)
        .unwrap();
    for (a, b) in actual.iter().zip(reference) {
        assert_eq!(a.delta_energy, b.delta_energy);
    }
    // The first color consumes two draws before the middle site's delta overflows.
    let model = IsingModel::new(f64::MAX * 0.3);
    let mut state = System::new(build_chain(3, false), 1, 1., 1e-315);
    let initial = state.recompute_energy(&model);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(9);
    let mut before = rng.clone();
    assert!(matches!(
        sweep(
            ctx,
            backend,
            &mut state,
            &model,
            &[vec![2, 0], vec![1]],
            &mut rng
        ),
        Err(ComputeError::NonFinite(_))
    ));
    assert_eq!(state.spins, [1.; 3]);
    assert_eq!(state.energy, initial);
    assert_eq!(rng.random::<u64>(), before.random::<u64>());
}

fn pairs(ctx: &ComputeContext, backend: ResidentBackend) {
    use cmc_rs::{
        particle::ParticlePairWorkspace, CutoffTreatment::*, LennardJones, OrthorhombicCell,
        ParticleConfiguration, ParticleSystem,
    };
    let make = |points: &[[f64; 2]], lj: &LennardJones| {
        let cfg = ParticleConfiguration::new(
            points.to_vec(),
            vec![0; points.len()],
            OrthorhombicCell::new([8., 8.]).unwrap(),
        )
        .unwrap();
        ParticleSystem::new(cfg, lj, 1.).unwrap()
    };
    assert!(ParticlePairWorkspace::<2>::new(ctx, backend, 0).is_err());
    let mut w = ParticlePairWorkspace::<2>::new(ctx, backend, 3).unwrap();
    let points = [
        [0.25, 1.],
        [1.4, 1.25],
        [2.6, 2.],
        [3.4, 3.1],
        [7.1, 1.25],
        [6.1, 2.],
    ];
    for treatment in [Truncated, ShiftedPotential, ShiftedForce] {
        let lj = LennardJones::with_treatment(1., 1., 2.5, treatment).unwrap();
        let mut state = make(&points, &lj);
        let expected = state.energy;
        state.energy = 777.;
        let before = state.configuration().clone();
        close(
            state.pair_energy_with_backend(ctx, backend, &lj).unwrap(),
            expected,
        );
        let result = w.pair_energy_and_forces(&state, &lj).unwrap();
        close(result.energy, expected);
        let direct = state
            .pair_energy_and_forces_with_backend(ctx, backend, &lj)
            .unwrap();
        assert_eq!(direct.pair_count, result.pair_count);
        let mut count = 0;
        for (i, p) in points.iter().enumerate() {
            for q in &points[..i] {
                let d = p
                    .iter()
                    .zip(q)
                    .map(|(x, y)| {
                        let d = (x - y).abs();
                        d.min(8. - d).powi(2)
                    })
                    .sum::<f64>();
                count += usize::from(d < 6.25);
            }
            for axis in 0..2 {
                let energy = |dx| {
                    let mut displaced = points;
                    displaced[i][axis] += dx;
                    make(&displaced, &lj).energy
                };
                let force = (energy(-1e-6) - energy(1e-6)) / 2e-6;
                assert!(
                    (result.forces[i][axis] - force).abs() < 2e-8,
                    "{i}/{axis}: {result:?} vs {force}"
                );
                close(result.forces[i][axis], direct.forces[i][axis]);
            }
        }
        assert_eq!(result.pair_count, count);
        for axis in 0..2 {
            close(result.forces.iter().map(|f| f[axis]).sum(), 0.);
        }
        assert!(state
            .pair_energy_with_backend(&tiny(), backend, &lj)
            .is_err());
        assert!(w
            .pair_energy(&state, &LennardJones::new(1., 1., 2.).unwrap())
            .is_err());
        close(w.pair_energy(&state, &lj).unwrap(), expected);
        assert_eq!(state.configuration(), &before);
        assert_eq!(state.energy, 777.);
        for positions in [&[][..], &[[1., 1.]], &[[0., 0.], [1.5, 2.]]] {
            let empty = w
                .pair_energy_and_forces(&make(positions, &lj), &lj)
                .unwrap();
            assert_eq!((empty.pair_count, empty.energy), (0, 0.));
            assert_eq!(empty.forces, vec![[0.; 2]; positions.len()]);
        }
    }
    assert!(w.stats().operations > 3);
}

fn reweight(ctx: &ComputeContext, backend: ResidentBackend) {
    use cmc_rs::generalized::{
        canonical_reweight, canonical_reweight_many_with_backend as many,
        canonical_reweight_observables_with_backend as means,
        histogram_observables_with_backend as hist, DiscreteAxis, Histogram, LogDensityOfStates,
    };
    let axis = DiscreteAxis::new(vec![0., 1., 2.]).unwrap();
    let dos =
        LogDensityOfStates::from_values(vec![1e10, 1e30, 1e10], vec![true, false, true]).unwrap();
    let obs: &[&[f64]] = &[&[2., 50., -1.], &[2.], &[0., f64::NAN, 0.], &[0., 0., 1.]];
    let betas = [0.75, f64::NAN, 0., 500., -1., 0.75];
    let rows = means(ctx, backend, &axis, &dos, &betas, obs).unwrap();
    let estimates = many(ctx, backend, &axis, &dos, &betas).unwrap();
    assert_eq!(rows.len(), betas.len());
    assert_eq!(rows[0], rows[5]);
    for (i, beta) in betas.into_iter().enumerate() {
        if !beta.is_finite() || beta < 0. {
            assert!(rows[i]
                .as_ref()
                .unwrap_err()
                .to_string()
                .contains(&format!("beta[{i}]")));
            assert!(estimates[i].is_err());
            continue;
        }
        let row = rows[i].as_ref().unwrap();
        let reference = canonical_reweight(&axis, &dos, beta).unwrap();
        assert_eq!(reference.probabilities(), row.estimate.probabilities());
        close(
            estimates[i].as_ref().unwrap().mean_energy(),
            reference.mean_energy(),
        );
        let x = (-2. * beta).exp();
        let p = x / (1. + x);
        close(row.estimate.mean_energy(), 2. * p);
        close(
            row.estimate.heat_capacity(),
            4. * beta * beta * p * (1. - p),
        );
        assert!(row.means[1].is_err() && row.means[2].is_err());
        close(*row.means[0].as_ref().unwrap(), 2. - 3. * p);
        close(*row.means[3].as_ref().unwrap(), p);
    }
    assert!(many(ctx, backend, &axis, &dos, &[]).unwrap().is_empty());
    assert!(many(&tiny(), backend, &axis, &dos, &betas).is_err());
    let mut h = Histogram::new(3).unwrap();
    for i in [0, 2, 2, 2] {
        h.record(i);
    }
    let results = hist(
        ctx,
        backend,
        &[
            h.clone(),
            Histogram::new(3).unwrap(),
            Histogram::new(2).unwrap(),
            h,
        ],
        obs,
    )
    .unwrap();
    assert_eq!(results[0], results[3]);
    assert!(results[1].is_err() && results[2].is_err());
    let values = results[0].as_ref().unwrap();
    assert_eq!(values[0], Ok(-0.25));
    assert_eq!(values[3], Ok(0.75));
    assert!(values[1].is_err() && values[2].is_err());
    assert!(hist(ctx, backend, &[], obs).unwrap().is_empty());
}

fn periodic(ctx: &ComputeContext, backend: ResidentBackend) {
    use cmc_rs::observables::{
        spin_correlation_with_backend as corr, spin_structure_factor_with_backend as sf,
        PeriodicSpinPlan,
    };
    for dims in [&[1][..], &[7], &[3, 4], &[2, 3, 5]] {
        let n: usize = dims.iter().product();
        let input: Vec<_> = (0..4 * n)
            .map(|i| ((17 * i + i * i) % 31) as f64 / 8. - 2.)
            .collect();
        let mut plan = PeriodicSpinPlan::new(ctx, backend, 2, 2, dims, 8 << 20).unwrap();
        assert!(plan.spectrum(&[]).is_err());
        assert!(plan.spectrum(&vec![f64::NAN; 4 * n]).is_err());
        let mut spectrum = plan.spectrum(&input).unwrap();
        let power = spectrum.structure_factor_components().unwrap();
        let total = spectrum.structure_factor().unwrap();
        let g = spectrum.correlation().unwrap();
        let stats = plan.stats();
        assert_eq!(
            (stats.operations, stats.upload_bytes, stats.readback_bytes),
            (3, 64 * n as u64, 192 * n as u64)
        );
        let gc = plan
            .spectrum(&input)
            .unwrap()
            .correlation_components()
            .unwrap();
        for (row, spins) in input.chunks_exact(2 * n).enumerate() {
            for k in 0..n {
                let index = row * n + k;
                let mut sum = [0.; 2];
                for c in 0..2 {
                    let mut amplitude = carlo_rs::compute::Complex64::default();
                    let mut product = 0.;
                    for x in 0..n {
                        let (mut stride, mut shifted, mut phase) = (1, 0, 0.);
                        for &len in dims {
                            let a = x / stride % len;
                            let b = k / stride % len;
                            shifted += stride * ((a + b) % len);
                            phase += (a * b) as f64 / len as f64;
                            stride *= len;
                        }
                        product += spins[2 * x + c] * spins[2 * shifted + c];
                        amplitude += carlo_rs::compute::Complex64::from_polar(
                            1.,
                            -std::f64::consts::TAU * phase,
                        ) * spins[2 * x + c];
                    }
                    let s = amplitude.norm_sqr() / n as f64;
                    let r = product / n as f64;
                    close(power[2 * index + c], s);
                    close(gc[2 * index + c], r);
                    sum[0] += s;
                    sum[1] += r;
                }
                close(total[index], sum[0]);
                close(g[index], sum[1]);
            }
        }
    }
    for bad in [&[][..], &[0], &[1, 2, 3, 4]] {
        assert!(corr(ctx, backend, &[1.], 1, bad).is_err());
    }
    assert!(sf(ctx, backend, &[], 1, &[2]).is_err());
    assert!(sf(ctx, backend, &[1.; 3], 2, &[2]).is_err());
    assert!(sf(&tiny(), backend, &[1.], 1, &[1]).is_err());
    assert_eq!(sf(ctx, backend, &[1., -1.], 1, &[2]).unwrap(), [0., 2.]);
    assert_eq!(corr(ctx, backend, &[1., -1.], 1, &[2]).unwrap(), [1., -1.]);
}

fn clusters(ctx: &ComputeContext, backend: ResidentBackend) {
    use cmc_rs::percolation::{
        analyze, analyze_configurations_with_backend as batch, scan_bond, scan_bond_with_backend,
        scan_site, scan_site_with_backend, BoundaryQuery, ComponentWorkspace, NewmanZiffWorkspace,
        StaticConfiguration,
    };
    let g = build_chain(4, false);
    let queries = [
        BoundaryQuery::new(&g, &[0], &[3]).unwrap(),
        BoundaryQuery::new(&g, &[2], &[1, 2]).unwrap(),
    ];
    let mut configs = Vec::new();
    for mask in 0..128 {
        let mut conf = StaticConfiguration::new(4, 3);
        for i in 0..4 {
            conf.set_vertex_active(g.vertex_id(i).unwrap(), mask & (1 << i) != 0);
        }
        for i in 0..3 {
            conf.set_edge_active(g.edge_id(i).unwrap(), mask & (16 << i) != 0);
        }
        configs.push(conf);
    }
    configs.insert(7, StaticConfiguration::new(3, 3));
    let rows = batch(ctx, backend, &g, &configs, &queries).unwrap();
    let mut workspace = ComponentWorkspace::new();
    assert_eq!(rows.len(), 129);
    for (conf, row) in configs.iter().zip(rows) {
        let expected = analyze(&g, conf, conf, &queries, &mut workspace)
            .map(|r| (r.summary(), r.query_outcomes().to_vec()));
        assert_eq!(
            row.map_err(|e| e.to_string()),
            expected.map_err(|e| e.to_string())
        );
    }
    assert!(batch(&tiny(), backend, &g, &configs, &queries).is_err());
    assert!(batch(ctx, backend, &g, &[], &queries).unwrap().is_empty());
    let mut a = NewmanZiffWorkspace::new();
    let mut b = NewmanZiffWorkspace::new();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(713);
    let mut control = rng.clone();
    for graph in [build_chain(1, false), build_chain(17, true)] {
        for site in [true, false] {
            let expected = if site {
                scan_site(&graph, &mut a, &mut control)
            } else {
                scan_bond(&graph, &mut a, &mut control)
            }
            .unwrap();
            let got = if site {
                scan_site_with_backend(ctx, backend, &graph, &mut b, &mut rng)
            } else {
                scan_bond_with_backend(ctx, backend, &graph, &mut b, &mut rng)
            }
            .unwrap();
            assert_eq!(got.activation_order(), expected.activation_order());
            assert_eq!(got.points(), expected.points());
            assert_eq!(rng.random::<u64>(), control.random::<u64>());
        }
    }
}

#[test]
fn color_order_rng_and_cache() {
    colored(
        &ComputeContext::cpu(3, 16 << 20).unwrap(),
        ResidentBackend::Cpu,
    );
}
#[test]
fn minimum_image_forces_and_cutoff() {
    pairs(&ComputeContext::serial(), ResidentBackend::Cpu);
}
#[test]
fn stable_observables_with_local_errors() {
    reweight(
        &ComputeContext::cpu(3, 16 << 20).unwrap(),
        ResidentBackend::Cpu,
    );
}
#[test]
fn periodic_grid_matches_direct_sums() {
    periodic(
        &ComputeContext::cpu(3, 16 << 20).unwrap(),
        ResidentBackend::Cpu,
    );
}
#[test]
fn exhaustive_masks_and_scan_replay() {
    clusters(
        &ComputeContext::cpu(3, 16 << 20).unwrap(),
        ResidentBackend::Cpu,
    );
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CR01 worker and one idle CUDA card"]
fn classical_single_device() {
    let ctx = ComputeContext::cpu(2, 64 << 20).unwrap();
    for (name, check) in ["colored", "pairs", "reweight", "periodic", "clusters"]
        .into_iter()
        .zip([colored, pairs, reweight, periodic, clusters])
    {
        eprintln!("starting {name}");
        check(&ctx, ResidentBackend::CudaNative);
        assert_eq!(ctx.reserved_bytes(), 0);
    }
}
