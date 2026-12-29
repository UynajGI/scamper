//! R0 characterization through the public Carlo lifecycle.
use carlo_rs::{Context, FromParams, MonteCarlo, Params, Results, Run, RunConfig, RunId, TaskId};
use qmc_rs::variational::{ContinuumHamiltonian, GaussianTrap, HarmonicTrap, VmcKernel};
use qmc_rs::{
    diagrammatic::CdetPolaron, fermion::DqmcHubbard, impurity::CtiSiam, lattice::WormHeisenberg,
    steady::SteadyTwoLevel,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus as Rng;

#[cfg(feature = "hdf5")]
#[path = "r0/external_chains.rs"]
mod external_chains;
#[cfg(feature = "hdf5")]
#[path = "r0/fields.rs"]
mod fields;
#[path = "r0/phase.rs"]
mod phase;
#[cfg(feature = "hdf5")]
#[path = "r0/vmc.rs"]
mod saved_vmc;

#[cfg(feature = "hdf5")]
#[test]
fn failed_matrix_writes_preserve_last_checkpoint() {
    use qmc_rs::impurity::fermionic::MatrixCthyb;
    use std::fs;
    type Chain = Run<MatrixCthyb, Rng>;
    let mut p = Params::new();
    p.set("beta", 2.);
    p.set("u", 3.);
    p.set("j", 0.92);
    p.set("epsilon", "[-0.65,-0.65]");
    let levels = "[[0,1e154],[0,1e154],[0,1e154],[0,1e154]]";
    p.set("bath", format!("[{levels},{levels}]"));
    p.set("bins", 4);
    let cfg = RunConfig {
        measurement_sweeps: 320,
        thermalization_sweeps: 7,
        binsize: 16,
        ..config()
    };
    let mut a = Chain::new(&p, TaskId(0), RunId(0), &cfg, 8).unwrap();
    let dir = std::env::temp_dir().join(format!("r0-matrix-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let saved = dir.join("saved.h5");
    let fresh = dir.join("fresh.h5");
    a.write_checkpoint(&saved).unwrap();
    let bytes = fs::read(&saved).unwrap();
    let state = a.mc().checkpoint_bytes().unwrap();
    a.run(100);
    assert!(a.mc().runtime_error().unwrap().contains("bath kernel"));
    for _ in 0..2 {
        assert!(a.write_checkpoint(&fresh).is_err());
        assert!(a.write_checkpoint(&saved).is_err());
    }
    let unchanged = fs::read(&saved).unwrap() == bytes;
    let restored = Chain::resume(&saved, &p, &cfg, 8);
    let entries = fs::read_dir(&dir).unwrap().count();
    let residual = fresh.exists();
    fs::remove_dir_all(&dir).unwrap();
    assert!(
        unchanged && !residual && entries == 1,
        "unchanged={unchanged} residual={residual} entries={entries} resume_ok={}",
        restored.is_ok()
    );
    let restored = restored.unwrap().unwrap();
    assert_eq!(restored.sweep_count(), 0);
    assert_eq!(restored.mc().checkpoint_bytes().unwrap(), state);
}

const SEED: u64 = 20261226;
fn config() -> RunConfig {
    RunConfig {
        base_seed: SEED,
        thermalization_sweeps: 0,
        measurement_sweeps: 12,
        binsize: 3,
        ..Default::default()
    }
}
fn assert_stream<M: MonteCarlo<Rng = Rng>>(run: &Run<M, Rng>) {
    let expected = match run.mc().name() {
        "WormHeisenberg" => 10288783477886828220,
        "CtiSiam" => 14567434055699601887,
        "DqmcHubbard" => 5464488111726532529,
        "VariationalMetropolis" => 12009189748186355618,
        "CdetPolaron" => 7463541092106160126,
        "SteadyTwoLevel" => 9393618289256349741,
        name => panic!("unexpected solver {name}"),
    };
    let mut stream = run.context().rng.clone();
    assert_eq!(
        rand::Rng::next_u64(&mut stream),
        expected,
        "{}",
        run.mc().name()
    );
}
fn drive<M: FromParams<Rng = Rng>>(p: &Params) -> Results {
    let mut run = Run::<M, Rng>::new(p, TaskId(3), RunId(7), &config(), SEED).unwrap();
    run.run(12);
    assert_stream(&run);
    assert!(run.is_complete());
    run.finalize(SEED)
}
fn trap(seed: u64) -> VmcKernel<GaussianTrap> {
    VmcKernel::new(
        GaussianTrap::new(0.5, [0.; 3]).unwrap(),
        ContinuumHamiltonian::trap_only(HarmonicTrap::new(1., [0.; 3]).unwrap()).unwrap(),
        4,
        2,
        1.5,
        0.5,
        &mut Rng::seed_from_u64(seed),
    )
    .unwrap()
}
fn vmc() -> Results {
    let mut run = Run::from_parts(
        Context::new_with_binsize(Rng::seed_from_u64(SEED), 0, 3),
        trap(42),
        TaskId(3),
        RunId(7),
        config(),
    );
    run.run(12);
    assert_stream(&run);
    let results = run.finalize(SEED);
    assert!((results.get("LocalEnergy").unwrap().mean - 3.).abs() < 1e-12);
    results
}
fn columns(r: Results) -> Vec<(String, u64, u64, usize)> {
    let mut data: Vec<_> = r
        .estimates()
        .iter()
        .filter(|(k, _)| !k.starts_with("_ll_"))
        .map(|(k, v)| (k.clone(), v.mean.to_bits(), v.stderr.to_bits(), v.n_bins))
        .collect();
    for (key, arr) in r.array_estimates() {
        for (i, v) in arr.elements.iter().enumerate() {
            data.push((
                format!("{key}[{i}]"),
                v.mean.to_bits(),
                v.stderr.to_bits(),
                v.n_bins,
            ));
        }
    }
    data
}
fn inputs() -> [Params; 4] {
    let mut chain = Params::new();
    chain.set("topology", "chain");
    chain.set("L", 4);
    chain.set("pbc", false);
    chain.set("beta", 2.);
    chain.set("J", 1.);
    let mut siam = Params::new();
    siam.set("beta", 2.);
    siam.set("U", 1.);
    siam.set("bath_energies", "-1,1");
    siam.set("bath_couplings", "0.5,0.5");
    let mut hub = Params::new();
    hub.set("topology", "chain");
    hub.set("L", 2);
    hub.set("pbc", false);
    hub.set("U", 1.);
    hub.set("t", 1.);
    hub.set("beta", 2.);
    hub.set("mu", 0.);
    hub.set("slices", 8);
    let mut ring = Params::new();
    ring.set("sites", 4);
    ring.set("t_c", 0.5);
    ring.set("t_d", 0.3);
    ring.set("eps_d", 0.2);
    ring.set("mu", 0.);
    ring.set("U", 0.4);
    ring.set("beta", 2.);
    [chain, siam, hub, ring]
}

#[cfg(feature = "hdf5")]
#[path = "r0/default_resume.rs"]
mod default_resume;

#[test]
fn default_columns_and_streams() {
    let [chain, siam, hub, ring] = inputs();
    let cases: [&dyn Fn() -> Results; 6] = [
        &|| drive::<WormHeisenberg>(&chain),
        &|| drive::<CtiSiam>(&siam),
        &|| drive::<DqmcHubbard>(&hub),
        &vmc,
        &|| drive::<CdetPolaron>(&ring),
        &|| drive::<SteadyTwoLevel>(&Params::new()),
    ];
    let expected=[
        "HeisenbergWormCorrelation HeisenbergWormEnergy HeisenbergWormInsertionAcceptance HeisenbergWormMeanOrder",
        "CtiAcceptance CtiAverageSign CtiDoubleOccupancySigned CtiExpansionOrder CtiSignedExpansionOrder",
        "DqmcAcceptance DqmcAverageSign DqmcDensitySigned DqmcDoubleOccupancySigned DqmcEnergySigned",
        "EnergyPerParticle LocalEnergy LocalEnergySquared LogGradSquared",
        "CdetAverageSign CdetBathNumber CdetGreenAtTau CdetPartitionRatio",
        "SteadyJumpRate SteadyNorm SteadySigmaX SteadySigmaZ",
    ];
    for (case, names) in cases.into_iter().zip(expected) {
        let result = case();
        assert!(result.complex_estimates().is_empty());
        assert_eq!(result.metadata().base_seed, SEED);
        assert_eq!(result.metadata().measurement_sweeps, 12);
        assert_eq!(result.metadata().thermalization_sweeps, 0);
        let arrays: Vec<_> = result
            .array_estimates()
            .iter()
            .map(|(k, v)| (k.as_str(), v.shape.clone()))
            .collect();
        if names.starts_with("CtiAcceptance") {
            assert_eq!(arrays, [("CtiGreen", vec![8])]);
        } else {
            assert!(arrays.is_empty());
        }
        assert_eq!(
            result
                .estimates()
                .keys()
                .filter(|k| !k.starts_with("_ll_"))
                .cloned()
                .collect::<Vec<_>>()
                .join(" "),
            names
        );
        let actual = columns(result);
        assert!(actual
            .iter()
            .all(|(_, mean, err, n)| f64::from_bits(*mean).is_finite()
                && f64::from_bits(*err).is_finite()
                && *n > 0));
        assert_eq!(actual, columns(case()));
    }
}
