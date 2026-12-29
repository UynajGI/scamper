//! Check Kong et al. (21)-(22) error propagation, without claiming convergence.
use super::*;
use carlo_rs::{evaluable::paired_ratio, Measurements};
use nalgebra::Complex;
use qmc_rs::{
    fermion::{
        fft::{CoupledWorldlineSampler, FieldUpdate, FourierKernel, MomentumGrid},
        HubbardModel,
    },
    graph::CsrGraph,
};

#[test]
fn merged_fft_bins_match_explicit_deletions() {
    let model = HubbardModel::new(CsrGraph::chain(4, true).unwrap(), 1., 2., 0., 1., 4).unwrap();
    let mut rows = Vec::new();
    for seed in [SEED, SEED + 1] {
        let kernel = FourierKernel::from_hubbard(&model, MomentumGrid::chain(4).unwrap()).unwrap();
        let mut rng = Rng::seed_from_u64(seed);
        let mut sampler =
            CoupledWorldlineSampler::new(kernel, 1, FieldUpdate::Metropolis, &mut rng).unwrap();
        let mut measurements = Measurements::new(8);
        for step in 0..288 {
            sampler.sweep(&mut rng);
            if step >= 32 {
                let s = sampler.configuration_weight().signed_phase();
                let n = sampler.momentum_histogram(0)[0];
                measurements
                    .try_add_sample_array(
                        "signed_occupation_phase",
                        &[n * s.re, n * s.im, s.re, s.im],
                    )
                    .unwrap();
            }
        }
        for bin in measurements.observables()["signed_occupation_phase"].bins() {
            rows.push([bin[0], bin[1], bin[2], bin[3]]);
        }
    }
    assert_eq!(rows.len(), 64);
    assert!(rows.iter().any(|r| r[3].abs() > 1e-8));
    let result = paired_ratio(&rows, 1e-12).unwrap();
    let direct = |skip: usize| {
        let mut num = Complex::new(0., 0.);
        let mut den = Complex::new(0., 0.);
        for (k, &[a, b, c, d]) in rows.iter().enumerate() {
            if k != skip {
                num += Complex::new(a, b);
                den += Complex::new(c, d);
            }
        }
        let ratio = num / den;
        [ratio.re, ratio.im]
    };
    let deleted: Vec<_> = (0..64).map(direct).collect();
    let center = |i: usize| deleted.iter().map(|x| x[i]).sum::<f64>() / 64.;
    for i in 0..2 {
        assert!((direct(64)[i] - result.mean[i]).abs() < 1e-12);
        for j in 0..2 {
            let cov = deleted
                .iter()
                .map(|x| (x[i] - center(i)) * (x[j] - center(j)))
                .sum::<f64>()
                * 63.
                / 64.;
            assert!((cov - result.covariance[i][j]).abs() < 1e-12);
        }
    }
    println!("{result:?}");
}
