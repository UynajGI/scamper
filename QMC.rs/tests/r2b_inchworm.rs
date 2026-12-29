use nalgebra::DMatrix;
use qmc_rs::impurity::{
    fermionic::{KanamoriInteraction, LocalMatrixTrace},
    inchworm::{DiagonalImpurity, MatrixImpurity},
    BathLevel,
};

#[test]
fn extrapolate_two_degenerate_bath_levels() {
    // Only the linear combination parallel to V couples. The spectator
    // cancels against one free bath factor, leaving energies ±s.
    let baths = [vec![
        BathLevel::new(0.1, 0.06).unwrap(),
        BathLevel::new(0.1, -0.08).unwrap(),
    ]];
    let model = DiagonalImpurity {
        energies: &[0., -0.1],
        baths: &baths,
        beta: 1.,
    };
    let s = 0.1 * 2f64.sqrt();
    let log_z = 2. * (2. * (s / 2.).cosh()).ln() - (1. + (-0.1_f64).exp()).ln();
    let n = 0.5 + 0.05 / s * (s / 2.).tanh();
    let scan = model.extrapolate(6, 3).unwrap();
    assert_eq!(scan.steps, [6, 12, 24]);
    assert_eq!(scan.order, 3);
    for (steps, point) in scan.steps.into_iter().zip(&scan.raw) {
        let direct = model.propagate(steps, 3).unwrap();
        assert_eq!(point.log_partition, direct.log_partition);
        assert_eq!(point.density[(1, 1)], direct.probabilities[1]);
        assert_eq!(point.density[(0, 1)], 0.);
    }
    let estimate = &scan.extrapolated;
    assert!((estimate.log_partition - log_z).abs() < 1e-7);
    assert!((estimate.density[(1, 1)] - n).abs() < 1e-7);
    assert!((estimate.density.trace() - 1.).abs() < 1e-13);
    for (steps, order) in [(0, 1), (1025, 3), (usize::MAX, 1), (4, 4)] {
        assert!(model.extrapolate(steps, order).is_err());
    }
    assert!(DiagonalImpurity { beta: 0., ..model }
        .extrapolate(4, 1)
        .is_err());
}

#[test]
fn matrix_grid_retains_sixteen_step_cancellation() {
    let atom = LocalMatrixTrace::kanamori(
        1.6,
        &[-0.7; 2],
        KanamoriInteraction::new(1.2, 0.7, 0.25, 0.25).unwrap(),
    )
    .unwrap();
    let baths = [
        vec![BathLevel::new(-0.15, 0.48).unwrap()],
        vec![BathLevel::new(-0.15, 0.48).unwrap()],
        vec![],
        vec![],
    ];
    let model = MatrixImpurity {
        atom: &atom,
        baths: &baths,
    };
    // Independent 64-state reference for A in r2b-grid/evidence.md.
    let reference = 3.8126993460473115;
    let second = model.extrapolate(4, 2).unwrap();
    let third = model.extrapolate(4, 3).unwrap();
    let e2 = second.raw[2].log_partition - reference;
    let e3 = third.raw[2].log_partition - reference;
    assert!(e2 < 0. && e3 > 2. * e2.abs());
    assert!(second.grid_bias.log_partition > 0.);
    assert!(second.extrapolated.log_partition < reference);
    assert!((third.extrapolated.log_partition - reference + 5.12117e-6).abs() < 1e-10);
    let [a, b, c] = &third.raw;
    let ratio = (a.log_partition - b.log_partition) / (b.log_partition - c.log_partition);
    assert!((third.log_partition_order.unwrap() - ratio.abs().log2()).abs() < 1e-12);
    let prior = (4. * b.log_partition - a.log_partition) / 3.;
    let current = (4. * c.log_partition - b.log_partition) / 3.;
    assert!((third.drift.log_partition - (current - prior)).abs() < 1e-13);
    assert!((third.grid_bias.log_partition - (c.log_partition - current)).abs() < 1e-13);
    let rho = &third.extrapolated.density;
    assert!((rho[(6, 9)] - 0.03277259011286576).abs() < 2e-6);
    assert!((rho[(3, 12)] + 0.0151972723558401).abs() < 2e-6);
    for i in 0..rho.len() {
        let prior = (4. * b.density[i] - a.density[i]) / 3.;
        let current = (4. * c.density[i] - b.density[i]) / 3.;
        assert!((rho[i] - current).abs() < 1e-13);
        assert!((third.drift.density[i] - (current - prior)).abs() < 1e-13);
        assert!((third.grid_bias.density[i] - (c.density[i] - current)).abs() < 1e-13);
    }
    assert!(model.extrapolate(4, 4).is_err());
    assert!(model.extrapolate(usize::MAX, 2).is_err());
}

#[test]
fn atomic_and_limits() {
    let energies: Vec<_> = (0u32..16)
        .map(|i| (i.count_ones() as f64 - 2.).powi(2) - 3.)
        .collect();
    let baths = vec![vec![]; 4];
    let model = DiagonalImpurity {
        energies: &energies,
        baths: &baths,
        beta: 2.,
    };
    let result = model.propagate(8, 3).unwrap();
    let z: f64 = energies.iter().map(|e| (-2. * e).exp()).sum();
    assert!((result.log_partition - z.ln()).abs() < 1e-12);
    assert!((result.probabilities[3] - 6f64.exp() / z).abs() < 1e-12);
    let flat = DiagonalImpurity {
        energies: &[0.; 16],
        ..model
    }
    .extrapolate(2, 0)
    .unwrap();
    assert_eq!(flat.log_partition_order, None);
    assert_eq!(flat.drift.density.amax(), 0.);
    assert!(model.propagate(8, 4).is_err());
    assert!(model.propagate(0, 1).is_err());
    assert!(DiagonalImpurity {
        energies: &energies[..8],
        ..model
    }
    .propagate(8, 1)
    .is_err());
}

#[test]
fn two_spinful_orbitals_with_four_active_baths() {
    // Independent resonant levels factorize into bonding/antibonding pairs.
    let couplings = [0.12_f64, 0.12, 0.18, 0.18];
    let baths = couplings.map(|v| vec![BathLevel::new(0., v).unwrap()]);
    let model = DiagonalImpurity {
        energies: &[0.; 16],
        baths: &baths,
        beta: 1.,
    };
    let exact: f64 = couplings.iter().map(|v| (1. + v.cosh()).ln()).sum();
    let result = model.propagate(8, 3).unwrap();
    eprintln!(
        "four active channels log Z error={}",
        result.log_partition - exact
    );
    assert!((result.log_partition - exact).abs() < 1e-5);
    for p in result.probabilities {
        assert!((p - 1. / 16.).abs() < 1e-12);
    }
}

#[test]
fn qinchworm_endpoint_and_grid_scan() {
    let baths = [vec![BathLevel::new(0.1, -0.1).unwrap()]];
    let model = DiagonalImpurity {
        energies: &[0., -0.1],
        baths: &baths,
        beta: 10.,
    };
    let exact = 0.5 + 0.5 / 2f64.sqrt() * (1. / 2f64.sqrt()).tanh();
    let n = |steps, order| model.propagate(steps, order).unwrap().probabilities[1];
    let coarse = n(19, 3);
    let fine = n(38, 3);
    let nca = n(38, 1);
    eprintln!(
        "QInchworm n=0.7150418994164083 ED={exact} order3[19,38]={coarse},{fine} NCA[38]={nca}"
    );
    assert!((coarse - 0.7150418994164083).abs() < 1.5e-4);
    assert!((fine - exact).abs() < 0.3 * (coarse - exact).abs());
    assert!((fine - exact).abs() < (nca - exact).abs());
}

// Independent ED in interleaved (d0,b0,d1,b1) order. Adjacent orbitals
// have positive hopping matrix element and no intervening parity string.
#[test]
fn interacting_two_orbital_order_scan() {
    let beta = 2.;
    let energies = [0., -0.4, -0.2, 0.3];
    let baths = [
        vec![BathLevel::new(-0.25, 0.35).unwrap()],
        vec![BathLevel::new(0.15, 0.3).unwrap()],
    ];
    let mut h = DMatrix::zeros(16, 16);
    let mut bath_log_z = 0.;
    for (f, b) in baths.iter().enumerate() {
        bath_log_z += (1. + (-beta * b[0].energy).exp()).ln();
        for i in 0..16 {
            let pair = (i >> (2 * f)) & 3;
            if pair >= 2 {
                h[(i, i)] += b[0].energy;
            }
            if pair == 1 || pair == 2 {
                h[(i, i ^ (3 << (2 * f)))] = b[0].coupling;
            }
        }
    }
    for i in 0..16 {
        h[(i, i)] += energies[(i & 1) + ((i >> 1) & 2)];
    }
    let exact = h
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .map(|e| (-beta * e).exp())
        .sum::<f64>()
        .ln()
        - bath_log_z;
    let model = DiagonalImpurity {
        energies: &energies,
        baths: &baths,
        beta,
    };
    let errors = [0, 1, 2, 3].map(|order| {
        let log_z = model.propagate(20, order).unwrap().log_partition;
        eprintln!(
            "order {order} log Z={log_z} ED={exact} error={}",
            log_z - exact
        );
        (log_z - exact).abs()
    });
    assert!(errors.windows(2).all(|pair| pair[1] < pair[0]));
    assert!(errors[3] < 2e-5);
    // With h halved, cancel the leading O(h^2) trapezoid bias at fixed order.
    let extrapolated = [1, 2, 3].map(|order| {
        let coarse = model.propagate(10, order).unwrap().log_partition;
        let fine = model.propagate(20, order).unwrap().log_partition;
        let estimate = (4. * fine - coarse) / 3.;
        eprintln!(
            "order {order} extrapolated log Z error={}",
            estimate - exact
        );
        (estimate - exact).abs()
    });
    assert!(extrapolated.windows(2).all(|pair| pair[1] < pair[0]));
}
