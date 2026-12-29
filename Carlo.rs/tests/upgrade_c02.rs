use carlo_rs::diagnostics::chains::{
    diagnose, diagnose_tagged, diagnose_vector, ChainError, Origin, TailError,
};
use carlo_rs::{RngPhase, RngStreamKey};
use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;

fn normals(chain: u64) -> Vec<f64> {
    let mut rng: Xoshiro256PlusPlus = RngStreamKey::new(122922)
        .with_chain(chain)
        .with_phase(RngPhase::Measurement)
        .seeded();
    (0..4096)
        .map(|_| {
            let radius = (-2.0 * (1.0 - rng.random::<f64>()).ln()).sqrt();
            radius * (std::f64::consts::TAU * rng.random::<f64>()).cos()
        })
        .collect()
}

#[test]
fn calibration() {
    let base: Vec<_> = (0..4).map(normals).collect();
    let mut shifted = base.clone();
    let mut scaled = base.clone();
    shifted[0].iter_mut().for_each(|x| *x += 2.0);
    scaled[0].iter_mut().for_each(|x| *x *= 3.0);
    let stable = diagnose(&base).unwrap();
    let location = diagnose(&shifted).unwrap();
    let scale = diagnose(&scaled).unwrap();
    let constant = diagnose(&vec![vec![1.0; 4096]; 4]);
    println!("C02 Xoshiro256PlusPlus Box-Muller seed=122922 Measurement chains=0..4 draws=4096 warmup=0 threshold=1.01 no retries");
    for (case, d) in [
        ("iid", &stable),
        ("chain0+2", &location),
        ("chain0*3", &scale),
    ] {
        println!(
            "{case} worst_rhat={} {d:?}",
            d.split_rhat.max(d.folded_rhat)
        );
    }
    println!("constant={constant:?}");
    assert!(stable.split_rhat.max(stable.folded_rhat) <= 1.01);
    assert!(stable.bulk_ess > 12000.0 && stable.tail_ess.unwrap() > 12000.0);
    assert!(location.split_rhat > 1.01 && location.bulk_ess < 400.0);
    assert!(scale.folded_rhat > 1.01 && scale.tail_ess.unwrap() < 400.0);
    assert!(matches!(constant, Err(ChainError::Degenerate)));
}

#[test]
fn tied_binary_draws_have_a_hand_computable_ess() {
    // Each half has four zeros and two ones. Average ranks 8.5 and 20.5
    // give an affine transform. W=4/15, V+=2/9, gamma(1)=5/54,
    // rho(1)=13/60, rho(2)+rho(3)<0. Folding at zero changes nothing.
    let a = [0., 0., 0., 0., 1., 1.].repeat(2);
    let b = [1., 1., 0., 0., 0., 0.].repeat(2);
    let d = diagnose(&[a, b]).unwrap();
    assert!((d.split_rhat.powi(2) - 5.0 / 6.0).abs() < 1e-12);
    assert_eq!(d.split_rhat, d.folded_rhat);
    assert!((d.bulk_ess - 24.0 * 30.0 / 43.0).abs() < 1e-10);
    assert_eq!(d.tail_ess, None);
    assert_eq!(d.tail_error, Some(TailError::ConstantIndicator));
}

#[test]
fn both_tail_indicators_isolate_one_endpoint_per_split() {
    // Type-7 cutoffs 0.95 and 18.05. Each indicator (or its complement)
    // has W=1/20, V+=19/400, gamma(1)=-1/8000 and rho(1)=-21/380.
    let a = (0..20).map(f64::from).collect::<Vec<_>>().repeat(2);
    let b = a.iter().rev().copied().collect();
    let d = diagnose(&[a, b]).unwrap();
    assert!((d.tail_ess.unwrap() - 80.0 * 190.0 / 169.0).abs() < 1e-10);
}

#[test]
fn coincident_quantiles_and_alignment() {
    let mut a = vec![0.; 101];
    a[1] = -4.;
    a[73] = 4.;
    let mut b = a.clone();
    b.rotate_left(1);
    b.extend([7., 9.]);
    let d = diagnose(&[a, b]).unwrap();
    assert_eq!(d.used_per_chain, 100);
    assert_eq!(d.trends[0].discarded, 1);
    assert_eq!(d.trends[1].discarded, 3);
    assert_eq!(d.trends[1].first, -4.);
    assert_eq!(d.trends[0].first_half_mean, -4. / 50.);
    assert_eq!(d.trends[0].second_half_mean, 4. / 50.);
    assert_eq!(d.tail_error, Some(TailError::CoincidentQuantiles));
    assert!(d.tail_ess.is_none() && d.bulk_ess > 0.);
}

#[test]
fn rejects_bad_samples_and_origins() {
    let mut x = vec![normals(0), normals(1)];
    assert!(diagnose(&[]).is_err());
    assert!(diagnose(&x[..1]).is_err());
    assert!(diagnose(&[vec![0.; 3], vec![1.; 3]]).is_err());
    let origin = |target, stream| Origin::Independent { target, stream };
    let first = origin("beta=.5", 0);
    for other in [first, origin("beta=.6", 1), Origin::ReplicaExchange] {
        assert!(diagnose_tagged(&x, &[first, other]).is_err());
    }
    assert!(diagnose_tagged(&x, &[first, origin("beta=.5", 1)]).is_ok());
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        x[0].push(bad);
        assert!(matches!(diagnose(&x), Err(ChainError::NonFinite { .. })));
        x[0].pop();
    }
}

#[test]
fn vector_preserves_component_order_and_worst_indices() {
    let mut data: Vec<Vec<Vec<f64>>> = (0..4)
        .map(|i| {
            normals(i)
                .into_iter()
                .map(|x| vec![x, if i == 0 { x + 2. } else { x }])
                .collect()
        })
        .collect();
    let d = diagnose_vector(&data).unwrap();
    assert_eq!(d.components.len(), 2);
    assert_eq!(d.worst_rhat, 1);
    assert_eq!(d.worst_bulk_ess, 1);
    assert_eq!(d.worst_tail_ess, Some(1));
    data[1][7].pop();
    assert!(diagnose_vector(&data).is_err());
}
