use std::time::Instant;

use qmc_rs::capabilities::determinant::DenseMatrix;
use qmc_rs::fermion::dqmc::stabilized_configuration;
use qmc_rs::fermion::{HubbardModel, ThermalDqmcError, ThermalDqmcSampler};
use qmc_rs::graph::CsrGraph;
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn max_difference(left: &DenseMatrix, right: &DenseMatrix) -> f64 {
    left.data()
        .iter()
        .zip(right.data())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

#[test]
fn full_product_rejects_unrepresentable_weight_without_resampling() {
    use qmc_rs::capabilities::determinant::DeterminantPath;
    use qmc_rs::fermion::dqmc::DqmcSampler;

    let model =
        HubbardModel::new(CsrGraph::chain(2, false).unwrap(), 0., 0., 200., 1., 32).unwrap();
    let fields = vec![1; model.field_count()];
    let stable = stabilized_configuration(&model, &fields).unwrap();
    assert!((stable.sign_and_log_abs_weight().1 - 800.).abs() < 1e-10);
    for path in [DeterminantPath::Cached, DeterminantPath::Recompute] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
        let mut expected = rng.clone();
        for _ in &fields {
            expected.random::<bool>();
        }
        let result = DqmcSampler::with_update_path(model.clone(), &mut rng, path, 8, true);
        assert!(matches!(result,
            Err(qmc_rs::capabilities::determinant::MatrixError::WeightOutOfRange { log_abs_weight })
                if (log_abs_weight - 800.).abs() < 1e-10
        ));
        assert_eq!(rng.random::<u64>(), expected.random::<u64>());
    }
}

#[test]
fn degenerate_complete_graph_preserves_uniform_orbital() {
    use qmc_rs::capabilities::FreeFermionBasis;
    use qmc_rs::graph::EdgeSpec;

    for n in [3, 6] {
        let edges = (0..n).flat_map(|i| (0..i).map(move |j| EdgeSpec::new(i, j)));
        let graph = CsrGraph::from_edges(n, edges).unwrap();
        let model = HubbardModel::new(graph, 1., 0., 0.3, 1., 4).unwrap();
        let h = nalgebra::DMatrix::from_fn(n, n, |i, j| if i == j { -0.3 } else { -1. });
        let basis = FreeFermionBasis::from_one_body(&h).unwrap();
        let uniform = 0.7 - n as f64;
        let kernel =
            |i, j, f: fn(f64) -> f64| (f(uniform) - f(0.7)) / n as f64 + f64::from(i == j) * f(0.7);
        for j in 0..n {
            for (i, x) in model.half_hop_column(j).into_iter().enumerate() {
                let half = kernel(i, j, |e| (-e / 8.).exp());
                let green = kernel(i, j, |e| 1. / (1. + e.exp()));
                assert!((x - half).abs() < 1e-12, "n={n} ({i},{j}) {x} vs {half}");
                assert!((model.lattice_green_function(i, j, 0.) - green).abs() < 1e-12);
                let projector = basis.amplitude(0, i) * basis.amplitude(0, j);
                assert!((projector - 1. / n as f64).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn moving_origin_sweeps_match_dense_symmetric_proposals() {
    // Three checkpoint blocks, including a one-slice final block. The HS
    // matrices do not commute, so a reversed suffix or wrong cyclic cut fails.
    let model =
        HubbardModel::new(CsrGraph::chain(4, true).unwrap(), 1.0, 3.0, 0.0, 2.0, 9).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x318);
    let mut sampler = ThermalDqmcSampler::new(model.clone(), &mut rng).unwrap();
    let mut dense_rng = rng.clone();
    let mut fields = sampler.fields().to_vec();
    let (mut weight, sign) = model.weight_and_sign(&fields).unwrap();
    assert_eq!(sign, 1.0);
    assert!((sampler.log_abs_weight() - weight.ln()).abs() < 1e-10);

    for _ in 0..5 {
        let mut accepted = 0;
        for index in 0..fields.len() {
            fields[index] = -fields[index];
            let (proposed, sign) = model.weight_and_sign(&fields).unwrap();
            assert_eq!(sign, 1.0);
            if dense_rng.random::<f64>() < (proposed / weight).min(1.0) {
                accepted += 1;
                weight = proposed;
            } else {
                fields[index] = -fields[index];
            }
        }

        let report = sampler.sweep(&mut rng).unwrap();
        assert_eq!(report.proposed, 36);
        assert_eq!(report.rebuilds, 3);
        assert_eq!(report.accepted, accepted);
        assert_eq!(sampler.fields(), fields);
        assert!(report.max_green_drift < 1e-10, "{report:?}");
        assert!(report.max_log_weight_drift < 1e-10, "{report:?}");
        assert!((report.log_abs_weight - weight.ln()).abs() < 1e-10);
        let (up, down) = sampler.equal_time_greens();
        assert!(max_difference(&up, model.green_function(1.0, &fields).unwrap().inverse()) < 1e-10);
        assert!(
            max_difference(
                &down,
                model.green_function(-1.0, &fields).unwrap().inverse()
            ) < 1e-10
        );
        let measured = sampler.measure();
        let expected = model.observables(&fields).unwrap();
        assert_eq!(measured.sign, expected.sign);
        assert!((measured.density - expected.density).abs() < 1e-10);
        assert!((measured.double_occupancy - expected.double_occupancy).abs() < 1e-10);
        assert!((measured.energy - expected.energy).abs() < 1e-10);
    }
}

#[test]
fn particle_hole_sampler_validates_its_sector_and_initial_fields() {
    let triangle =
        HubbardModel::new(CsrGraph::chain(3, true).unwrap(), 1.0, 3.0, 0.0, 1.0, 3).unwrap();
    assert!(matches!(
        ThermalDqmcSampler::from_fields(triangle, vec![1; 9]),
        Err(ThermalDqmcError::NonbipartiteGraph)
    ));
    let chain = CsrGraph::chain(3, false).unwrap();
    let doped = HubbardModel::new(chain.clone(), 1.0, 3.0, 0.1, 1.0, 3).unwrap();
    assert!(matches!(
        ThermalDqmcSampler::from_fields(doped, vec![1; 9]),
        Err(ThermalDqmcError::NonzeroChemicalPotential)
    ));
    let half_filled = HubbardModel::new(chain, 1.0, 3.0, 0.0, 1.0, 3).unwrap();
    assert!(matches!(
        ThermalDqmcSampler::from_fields(half_filled.clone(), vec![1; 8]),
        Err(ThermalDqmcError::Matrix(_))
    ));
    assert!(matches!(
        ThermalDqmcSampler::from_fields(half_filled, vec![0; 9]),
        Err(ThermalDqmcError::InvalidField { index: 0, value: 0 })
    ));
}

#[test]
#[ignore = "8x8 paper-point control; run in release mode with --ignored --nocapture"]
fn thermal_sweeps_at_kong_parameters() {
    const SWEEPS: usize = 5;
    const SEED: u64 = 0x2173;
    for interaction in [1.0, 20.0] {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(SEED);
        let model = HubbardModel::new(
            CsrGraph::square(8, 8, true).unwrap(),
            1.0,
            interaction,
            0.0,
            32.0,
            1024,
        )
        .unwrap();
        let init = Instant::now();
        let mut sampler = ThermalDqmcSampler::new(model.clone(), &mut rng).unwrap();
        let mut sweep_time = std::time::Duration::ZERO;
        eprintln!(
            "U={interaction} seed={SEED:#x} initialization={:?}",
            init.elapsed()
        );
        for sweep in 1..=SWEEPS {
            let start = Instant::now();
            let report = sampler.sweep(&mut rng).unwrap();
            sweep_time += start.elapsed();
            let measured = sampler.measure();
            // Independent factorization in the symmetric basis, with both
            // spins evaluated directly rather than reconstructed by symmetry.
            let expected = stabilized_configuration(&model, sampler.fields()).unwrap();
            let (sign, log_abs_weight) = expected.sign_and_log_abs_weight();
            let (density, double) = expected.density_and_double_occupancy();
            let (up, down) = sampler.equal_time_greens();
            let green_error = max_difference(&up, &expected.up.green)
                .max(max_difference(&down, &expected.down.green));
            let log_weight_error = (report.log_abs_weight - log_abs_weight).abs();
            eprintln!(
                "U={interaction} sweep={sweep} accepted={}/{} rebuilds={} sign={sign} density={density:.10} D={:.10} E={:.10} ln_w={:.10} drift={:.3e} log_weight_drift={:.3e} green_error={green_error:.3e} log_weight_error={log_weight_error:.3e}",
                report.accepted, report.proposed, report.rebuilds, measured.double_occupancy,
                measured.energy, report.log_abs_weight, report.max_green_drift, report.max_log_weight_drift,
            );
            assert_eq!(report.proposed, 65_536);
            assert_eq!(report.rebuilds, 256);
            assert!(report.accepted > 0);
            assert_eq!(sign, 1.0);
            assert!(measured.energy.is_finite());
            assert!(report.log_abs_weight.is_finite());
            assert!(report.max_green_drift < 1e-4, "{report:?}");
            assert!(report.max_log_weight_drift < 1e-6, "{report:?}");
            assert!((density - 1.0).abs() < 1e-8);
            assert!((measured.double_occupancy - double).abs() < 1e-7);
            assert!(green_error < 1e-6, "Green error {green_error}");
            assert!(
                log_weight_error < 1e-6,
                "log-weight error {log_weight_error}"
            );
        }
        eprintln!(
            "U={interaction} sweeps={SWEEPS} total={sweep_time:?} mean={:?}",
            sweep_time / SWEEPS as u32
        );
    }
}
