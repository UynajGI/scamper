//! Compare chain-local streams, operator strings and equal-time measurements.
use carlo_rs::{ComputeContext, FromParams, Params};
use qmc_rs::graph::CsrGraph;
use qmc_rs::lattice::{
    SseHeisenberg, SseHeisenbergModel, SseHeisenbergSampler, SseTfimModel, SseTfimSampler,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

#[test]
fn tfim_replays_serial_draws_and_slice_sums_with_odd_site_count() {
    let model = SseTfimModel::new(CsrGraph::chain(7, false).unwrap(), 1., 1.2, 2., 97).unwrap();
    let mut rngs = [1, 7, 18, 29, 39].map(Xoshiro256PlusPlus::seed_from_u64);
    let mut chains = rngs
        .each_mut()
        .map(|rng| SseTfimSampler::new(model.clone(), rng).unwrap());
    let mut serial = chains.clone();
    let mut draws = rngs.clone();
    assert!(SseTfimSampler::sweep_independent(
        &ComputeContext::serial(),
        &mut chains,
        &mut rngs[..4]
    )
    .is_err());
    assert_eq!(draws, rngs);
    for n in [4, 1, 3] {
        let ctx = ComputeContext::cpu(n, 1 << 20).unwrap();
        for _ in 0..8 {
            SseTfimSampler::sweep_independent(&ctx, &mut chains, &mut rngs).unwrap();
            for ((a, b), rng) in chains.iter().zip(&mut serial).zip(&mut draws) {
                b.sweep(rng);
                assert_eq!(a.operator_kinds(), b.operator_kinds());
                assert_eq!(a.energy(), b.energy());
                assert_eq!(
                    a.spin_observables_with_context(&ctx),
                    (b.nearest_neighbor_z(), b.abs_magnetization_z())
                );
            }
            assert_eq!(draws, rngs);
        }
    }
}

#[test]
fn heisenberg_compact_loops_match_serial_and_pair_sum_fourier_reference() {
    let model = SseHeisenbergModel::new(CsrGraph::chain(6, true).unwrap(), 1., 2., 80).unwrap();
    let mut rngs = [2, 13, 19].map(Xoshiro256PlusPlus::seed_from_u64);
    let mut serial = rngs
        .each_mut()
        .map(|rng| SseHeisenbergSampler::new(model.clone(), rng).unwrap());
    let mut draws = rngs.clone();
    let mut chains = serial
        .clone()
        .map(|s| s.with_compact_storage().with_parallel_loops(true));
    let pairs = [(2, 3), (0, 0), (4, 1), (2, 3)];
    let q = 0.73;
    assert!(SseHeisenbergSampler::sweep_independent(
        &ComputeContext::serial(),
        &mut chains[..2],
        &mut rngs
    )
    .is_err());
    assert_eq!(draws, rngs);
    for n in [3, 1, 4] {
        let ctx = ComputeContext::cpu(n, 1 << 20).unwrap();
        assert!(chains[0]
            .z_correlations_with_context(&ctx, &[(0, 1), (6, 1)])
            .is_err());
        assert!(chains[0]
            .z_correlations_with_context(&ctx, &[])
            .unwrap()
            .is_empty());
        for _ in 0..5 {
            SseHeisenbergSampler::sweep_independent(&ctx, &mut chains, &mut rngs).unwrap();
            for ((a, b), rng) in chains.iter().zip(&mut serial).zip(&mut draws) {
                b.sweep(rng);
                assert_eq!(a.operator_kinds(), b.operator_kinds());
                let z = a.z_correlations_with_context(&ctx, &pairs).unwrap();
                assert_eq!(z, pairs.map(|(i, j)| b.z_correlation(i, j)));
                assert_eq!(z[1], 0.25);
                let actual = a.static_structure_factor_z_with_context(&ctx, q);
                assert_eq!(actual, b.static_structure_factor_z(q));
                let mut expected = 0.;
                for i in 0..6 {
                    for j in 0..6 {
                        expected += b.z_correlation(i, j) * (q * (i as f64 - j as f64)).cos() / 6.;
                    }
                }
                assert!((expected - actual).abs() < 1e-13);
            }
            assert_eq!(draws, rngs);
        }
    }
}

#[test]
fn heisenberg_preflight_rejects_invalid_structure_factor_before_any_draw() {
    let mut params = Params::new();
    params.set("topology", "chain");
    params.set("L", 4);
    params.set("beta", 1.);
    params.set("J", 1.);
    params.set("pbc", false);
    SseHeisenberg::validate_params(&params).unwrap();
    params.set("structure_factor_q", "invalid");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let original = rng.clone();
    assert!(SseHeisenberg::validate_params(&params).is_err());
    assert!(SseHeisenberg::from_params(&params, &mut rng).is_err());
    assert_eq!(rng, original);
}
