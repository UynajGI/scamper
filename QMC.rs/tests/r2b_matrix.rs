use nalgebra::DMatrix;
use qmc_rs::impurity::{
    fermionic::{KanamoriInteraction, LocalMatrixTrace},
    inchworm::MatrixImpurity,
    BathLevel,
};

const BETA: f64 = 1.6;
const U: f64 = 1.2;
const J: f64 = 0.25;
const EPS: f64 = -0.7;
fn atom() -> LocalMatrixTrace {
    LocalMatrixTrace::kanamori(
        BETA,
        &[EPS; 2],
        KanamoriInteraction::new(U, U - 2. * J, J, J).unwrap(),
    )
    .unwrap()
}

#[test]
fn signed_multiplets_and_symmetry_boundary() {
    let atom = atom();
    let baths = vec![vec![]; 4];
    let model = MatrixImpurity {
        atom: &atom,
        baths: &baths,
    };
    let r = model.propagate(5, 3).unwrap();
    assert!((atom.log_partition() - r.log_partition).abs() < 1e-13);
    let p = r.density * r.log_partition.exp();
    let weight = |e: f64| (-BETA * (2. * EPS + e)).exp();
    for (value, e) in [
        (p[(5, 5)], U - 3. * J),
        (p[(10, 10)], U - 3. * J),
        (p[(6, 6)] + p[(6, 9)], U - 3. * J),
        (p[(6, 6)] - p[(6, 9)], U - J),
        (p[(3, 3)] - p[(3, 12)], U - J),
        (p[(3, 3)] + p[(3, 12)], U + J),
    ] {
        assert!(
            (value - weight(e)).abs() < 1e-12,
            "{value} vs {}",
            weight(e)
        );
    }
    assert!(model.propagate(4, 4).is_err());
    let mut h = atom.hamiltonian().clone();
    h[(1, 4)] = 0.1;
    h[(4, 1)] = 0.1;
    let hopping = LocalMatrixTrace::new(BETA, 4, h).unwrap();
    assert!(MatrixImpurity {
        atom: &hopping,
        baths: &baths
    }
    .propagate(4, 1)
    .is_err());
}

// Independent ED. The bath bits follow the four local bits.
// Build the Kanamori entries explicitly and trace over identical bath masks.
fn exact(v: f64, e: f64) -> (f64, DMatrix<f64>) {
    exact_baths(&[v, v], e, 0.)
}
fn exact_baths(couplings: &[f64], e: f64, split: f64) -> (f64, DMatrix<f64>) {
    let bath_dim = 1usize << couplings.len();
    let dim = bath_dim * 16;
    let mut h = DMatrix::zeros(dim, dim);
    for s in 0..dim {
        let m = s % 16;
        let n = m.count_ones() as f64;
        let interaction = match m {
            3 | 12 => U,
            5 | 10 => U - 3. * J,
            6 | 9 => U - 2. * J,
            7 | 11 | 13 | 14 => 3. * U - 5. * J,
            15 => 6. * U - 10. * J,
            _ => 0.,
        };
        h[(s, s)] = n * EPS
            + (m >> 2).count_ones() as f64 * split
            + interaction
            + (s >> 4).count_ones() as f64 * e;
        match m {
            3 | 12 => h[(s, s ^ 15)] = J,
            6 | 9 => h[(s, s ^ 15)] = -J,
            _ => {}
        }
        for (i, &v) in couplings.iter().enumerate() {
            if (s >> i) & 1 != (s >> (i + 4)) & 1 {
                let odd = ((s >> (i + 1)) & 7).count_ones() % 2 == 1;
                h[(s, s ^ (17 << i))] = if odd { -v } else { v };
            }
        }
    }
    let eig = h.symmetric_eigen();
    let thermal = &eig.eigenvectors
        * DMatrix::from_diagonal(&eig.eigenvalues.map(|x| (-BETA * x).exp()))
        * eig.eigenvectors.transpose();
    let z = thermal.trace();
    let rho = DMatrix::from_fn(16, 16, |i, j| {
        (0..bath_dim)
            .map(|b| thermal[(16 * b + i, 16 * b + j)])
            .sum::<f64>()
            / z
    });
    (
        z.ln() - couplings.len() as f64 * (-BETA * e).exp().ln_1p(),
        rho,
    )
}

#[test]
fn measured_density_vs_same_ed() {
    use carlo_rs::{Params, Results, Run, RunConfig, RunId, TaskId};
    use qmc_rs::impurity::{fermionic::MatrixCthyb, two_particle::carlo::connected_density};
    type Chain = Run<MatrixCthyb, rand_xoshiro::Xoshiro256PlusPlus>;
    let mut params = Params::new();
    params.set("beta", BETA);
    params.set("u", U);
    params.set("j", J);
    params.set("epsilon", "[-0.7,-0.7]");
    params.set("bath", "[[[-0.15,0.48]],[]]");
    params.set("bins", 4);
    let cfg = RunConfig {
        thermalization_sweeps: 64,
        measurement_sweeps: 1024,
        binsize: 32,
        ..Default::default()
    };
    let mut mixed = Chain::new(&params, TaskId(0), RunId(0), &cfg, 7300).unwrap();
    mixed
        .context_mut()
        .register_observable("MatrixDenominator", 33);
    mixed.run(1088);
    let mixed = mixed.try_finalize(7300).unwrap();
    assert_eq!(mixed.get("MatrixDenominator").unwrap().n_bins, 32);
    assert!(mixed.attribute("binsize").is_none());
    let mut results = Vec::new();
    for seed in 7301..7309 {
        let mut chain = Chain::new(&params, TaskId(0), RunId(0), &cfg, seed).unwrap();
        chain.run(197);
        #[cfg(feature = "hdf5")]
        let restored = if seed == 7301 {
            let path = std::env::temp_dir().join(format!("r2b-{}-{seed}.h5", std::process::id()));
            chain.write_checkpoint(&path).unwrap();
            eprintln!(
                "checkpoint bytes={}",
                std::fs::metadata(&path).unwrap().len()
            );
            let mut other = Chain::resume(&path, &params, &cfg, 999).unwrap().unwrap();
            std::fs::remove_file(path).unwrap();
            other.run(891);
            Some(other.finalize(seed))
        } else {
            None
        };
        chain.run(891);
        assert!(chain.is_complete());
        let result = chain.finalize(seed);
        #[cfg(feature = "hdf5")]
        let result = if let Some(other) = restored {
            for run in [&result, &other] {
                assert_eq!(run.get("MatrixDenominator").unwrap().n_bins, 32);
            }
            let means = |r: &Results| {
                r.get_array("MatrixOccupations")
                    .unwrap()
                    .elements
                    .iter()
                    .map(|v| (v.mean, v.stderr))
                    .collect::<Vec<_>>()
            };
            assert_eq!(means(&result), means(&other));
            assert_eq!(
                result.get("MatrixDenominator").unwrap().mean,
                other.get("MatrixDenominator").unwrap().mean
            );
            other
        } else {
            result
        };
        assert_eq!(
            result.attribute("binsize").and_then(|v| v.as_u64()),
            Some(32)
        );
        results.push(Results::from_json(&result.to_json().unwrap()).unwrap());
    }
    let estimate = connected_density(&results, 0).unwrap();
    let (_, rho) = exact(0.48, -0.15);
    let occupation = |mask: usize| {
        (0..16)
            .filter(|i| i & mask == mask)
            .map(|i| rho[(i, i)])
            .sum::<f64>()
    };
    let expected = occupation(3) - occupation(1) * occupation(2);
    eprintln!(
        "connected density {} +/- {}, ED={expected}",
        estimate.mean, estimate.stderr
    );
    assert!(estimate.stderr > 0. && estimate.stderr < 0.01);
    assert!((estimate.mean - expected).abs() < 5. * estimate.stderr);
    assert!(connected_density(&results, 2).is_err());
    assert!(connected_density(&results[..1], 0).is_err());
    results.push(mixed);
    assert!(connected_density(&results, 0).is_err());
    let mut output = Results::new();
    output.add("ConnectedDensity0", estimate);
    assert_eq!(
        Results::from_json(&output.to_json().unwrap())
            .unwrap()
            .get("ConnectedDensity0")
            .unwrap()
            .n_bins,
        8
    );
}

#[test]
fn exchange_with_active_spin_pair_vs_ed() {
    let atom = atom();
    let (v, e) = (0.48, -0.15);
    let bath = vec![BathLevel::new(e, v).unwrap()];
    let baths = [bath.clone(), bath, vec![], vec![]];
    let model = MatrixImpurity {
        atom: &atom,
        baths: &baths,
    };
    let (z, rho) = exact(v, e);
    eprintln!(
        "ED logZ={z}, exchange={}, pair={}",
        rho[(6, 9)],
        rho[(3, 12)]
    );
    let mut previous = f64::INFINITY;
    for order in 0..=3 {
        let coarse = model.propagate(8, order).unwrap();
        let fine = model.propagate(16, order).unwrap();
        let err = (4. * fine.log_partition - coarse.log_partition) / 3. - z;
        let density = (fine.density * 4. - coarse.density) / 3.;
        let deviation = (&density - &rho).amax();
        eprintln!(
            "order={order} logZ errors {},{}, extrapolated={err}, max rho error={deviation}",
            coarse.log_partition - z,
            fine.log_partition - z
        );
        assert!(err.abs() < previous);
        previous = err.abs();
        if order == 3 {
            assert!(err.abs() < 1e-5 && deviation < 1e-5);
            assert!(density[(6, 9)] > 0. && density[(3, 12)] < 0.);
            assert!((density[(5, 5)] - density[(6, 6)] - density[(6, 9)]).abs() < 1e-12);
        }
    }
}

#[test]
fn split_orbitals_four_active_channels() {
    let split = 0.3;
    let atom = LocalMatrixTrace::kanamori(
        BETA,
        &[EPS, EPS + split],
        KanamoriInteraction::new(U, U - 2. * J, J, J).unwrap(),
    )
    .unwrap();
    let v = [0.28, 0.28, -0.21, -0.21];
    let e = 0.12;
    let baths = v.map(|x| vec![BathLevel::new(e, x).unwrap()]);
    let model = MatrixImpurity {
        atom: &atom,
        baths: &baths,
    };
    let (z, rho) = exact_baths(&v, e, split);
    let mut last = f64::INFINITY;
    for order in 1..=3 {
        let start = std::time::Instant::now();
        let a = model.propagate(6, order).unwrap();
        let b = model.propagate(12, order).unwrap();
        let err = (4. * b.log_partition - a.log_partition) / 3. - z;
        let diff = ((b.density * 4. - a.density) / 3. - &rho).amax();
        eprintln!("four baths ED={z}, order={order}, extrapolated error={err}, max density error={diff}, time={:?}",start.elapsed());
        assert!(err.abs() < last);
        last = err.abs();
        if order == 3 {
            assert!(err.abs() < 1e-5 && diff < 1e-5);
        }
    }
}
