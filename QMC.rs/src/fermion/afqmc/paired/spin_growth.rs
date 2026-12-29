use super::{AfqmcSampler, HubbardModel};
use crate::graph::CsrGraph;
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus as Stream;

#[test]
fn paired_growth_uses_pre_resampling_mean_norm() {
    let model =
        HubbardModel::new(CsrGraph::square(2, 2, false).unwrap(), 1., 2., 0., 0.1, 4).unwrap();
    let mut rng = Stream::seed_from_u64(731004);
    let mut fields_rng = rng.clone();
    let trial = AfqmcSampler::with_paired_staggered_trial(model.clone(), 32, 0.5).unwrap();
    let mut total = 0.;
    for _ in 0..32 {
        let fields: [i8; 4] =
            std::array::from_fn(|_| if fields_rng.random::<bool>() { 1 } else { -1 });
        let mut weight = 1.;
        for (spin, q) in [(1., &trial.trial_up), (-1., &trial.trial_down)] {
            let orbitals = super::slice_matrix(&trial.model, spin, &fields) * q;
            weight *= (orbitals.transpose() * orbitals).determinant().sqrt();
        }
        total += weight;
    }
    let rows =
        AfqmcSampler::paired_projection_with_growth(model, 32, 0.5, 0, &[1], &mut rng).unwrap();
    let [ket, bra] = rows[0].1;
    assert_eq!(bra, 0.);
    assert!((ket - (total / 32_f64).ln()).abs() < 1e-12);
}
