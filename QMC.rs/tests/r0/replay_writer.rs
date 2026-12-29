//! Standalone driver for pre-direct-v2 rlibs. See .qmc-overnight/replay.md.
use carlo_rs::{FromParams, Params, Run, RunConfig, RunId, TaskId};
use qmc_rs::{
    fermion::DqmcHubbard, impurity::CtiSiam, lattice::WormHeisenberg, steady::SteadyTwoLevel,
};
use rand_xoshiro::Xoshiro256PlusPlus as Rng;
use std::path::Path;

fn write<M: FromParams<Rng = Rng>>(dir: &Path, params: &Params, name: &str) {
    let schema = format!("qmc/{name}/replay-v1");
    assert_eq!(M::checkpoint_schema(), Some(schema.as_str()));
    let cfg = RunConfig {
        base_seed: 20261226,
        thermalization_sweeps: 3,
        measurement_sweeps: 18,
        binsize: 3,
        ..Default::default()
    };
    let mut run = Run::<M, Rng>::new(params, TaskId(3), RunId(7), &cfg, cfg.base_seed).unwrap();
    run.run(7);
    assert_eq!(run.sweep_count(), 7);
    assert_eq!(run.mc().name(), name);
    let file = dir.join(format!("old-{name}.h5"));
    run.write_checkpoint(&file).unwrap();
    let saved = Run::<M, Rng>::resume(&file, params, &cfg, cfg.base_seed + 1)
        .unwrap()
        .unwrap();
    assert_eq!(saved.sweep_count(), 7);
    assert_eq!(saved.context().rng, run.context().rng);
    assert_eq!(
        saved.mc().checkpoint_bytes().unwrap(),
        run.mc().checkpoint_bytes().unwrap()
    );
    println!("{schema} old reader OK");
}

fn main() {
    let output = std::env::args_os().nth(1).expect("new output directory");
    let dir = Path::new(&output);
    std::fs::create_dir(dir).unwrap();
    let mut chain = Params::new();
    chain.set("topology", "chain");
    chain.set("L", 4);
    chain.set("pbc", false);
    chain.set("beta", 2.);
    chain.set("J", 1.);
    write::<WormHeisenberg>(dir, &chain, "WormHeisenberg");
    let mut siam = Params::new();
    siam.set("beta", 2.);
    siam.set("U", 1.);
    siam.set("bath_energies", "-1,1");
    siam.set("bath_couplings", "0.5,0.5");
    write::<CtiSiam>(dir, &siam, "CtiSiam");
    let mut hub = Params::new();
    hub.set("topology", "chain");
    hub.set("L", 2);
    hub.set("pbc", false);
    hub.set("U", 1.);
    hub.set("t", 1.);
    hub.set("beta", 2.);
    hub.set("mu", 0.);
    hub.set("slices", 8);
    hub.set("update_path", "cached");
    write::<DqmcHubbard>(dir, &hub, "DqmcHubbard");
    write::<SteadyTwoLevel>(dir, &Params::new(), "SteadyTwoLevel");
}
