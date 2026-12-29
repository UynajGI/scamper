use carlo_rs::{Context, MonteCarlo};
use cmc_rs::{
    build_chain, percolation::CheckpointGrid, AchlioptasGrid, AchlioptasProcessMC, AchlioptasRule,
    AttackGrid, AttackPolicy, CandidateSampling, DegreeAttackMC, EdgeUniverse, TiePolicy,
};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn context() -> Context<Xoshiro256PlusPlus> {
    Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(123), 0, 1)
}

fn process(grid: impl CheckpointGrid) -> AchlioptasProcessMC {
    AchlioptasProcessMC::new(
        build_chain(9, false),
        AchlioptasRule::Product,
        CandidateSampling::WithoutReplacement,
        2,
        TiePolicy::LowestEdgeIndex,
        EdgeUniverse::AllEdges,
        grid,
    )
    .unwrap()
}

#[test]
fn every_and_custom_grids_preserve_coordinates_orders_and_streams() {
    let policy = AttackPolicy::DegreeDescendingSeededShuffle;
    let custom = |limit| vec![limit, 6, 0, 3, 3];
    let mut a =
        DegreeAttackMC::new(build_chain(8, false), policy, AttackGrid::Every { step: 3 }).unwrap();
    let mut b = DegreeAttackMC::new(build_chain(8, false), policy, custom).unwrap();
    let mut c = process(AchlioptasGrid::Every { step: 3 });
    let mut d = process(custom);
    for checkpoints in [
        a.checkpoints(),
        b.checkpoints(),
        c.checkpoints(),
        d.checkpoints(),
    ] {
        assert_eq!(checkpoints, [0, 3, 6, 8]);
    }
    let (mut x, mut y) = (context(), context());
    for _ in 0..8 {
        a.sweep(&mut x);
        b.sweep(&mut y);
        a.measure(&mut x);
        b.measure(&mut y);
        assert_eq!(a.removal_order(), b.removal_order());
        assert_eq!(a.curve_values(), b.curve_values());
        c.sweep(&mut x);
        d.sweep(&mut y);
        c.measure(&mut x);
        d.measure(&mut y);
        assert_eq!(c.accepted_edges(), d.accepted_edges());
        assert_eq!(c.largest_curve(), d.largest_curve());
        assert_eq!(x.rng.random::<u64>(), y.rng.random::<u64>());
    }
}

#[test]
fn custom_points_obey_the_same_domain_as_explicit_points() {
    let attack = |points: Vec<usize>| {
        DegreeAttackMC::new(
            build_chain(8, false),
            AttackPolicy::DegreeDescendingStableId,
            move |_| points,
        )
    };
    assert!(attack(vec![]).is_err());
    assert!(attack(vec![9, 1]).is_err());
    let interior = |n| vec![n - 1, 1, 1];
    assert_eq!(process(interior).checkpoints(), [1, 7]);
    assert_eq!(attack(interior(8)).unwrap().checkpoints(), [1, 7]);
}
