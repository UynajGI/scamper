//! Second real payload. The field solver rebuilds its determinants from saved fields.
use super::*;

use qmc_rs::{
    fermion::{
        auxiliary::{FieldSampler, Phonons},
        HubbardModel,
    },
    graph::CsrGraph,
};

fn build(coupling: f64) -> FieldSampler<Phonons> {
    let dimer = HubbardModel::new(CsrGraph::chain(2, false).unwrap(), 1., 0., 0., 1., 4).unwrap();
    let model = Phonons::new(dimer, 1., 1., coupling, 0.1).unwrap();
    FieldSampler::new(model, vec![0.; 8], 2).unwrap()
}
#[test]
fn auxiliary_fields_resume_and_reject_changed_coupling() {
    let path = std::env::temp_dir().join(format!("qmc-r0-fields-{}.h5", std::process::id()));
    let mut a = Run::from_parts(
        Context::new_with_binsize(Rng::seed_from_u64(SEED), 0, 3),
        build(0.25),
        TaskId(1),
        RunId(2),
        config(),
    );
    a.run(5);
    assert_ne!(a.mc().fields(), &[0.; 8]);
    a.write_checkpoint(&path).unwrap();
    assert!(Run::resume_from_parts(&path, build(0.5), &config()).is_err());
    let mut b = Run::resume_from_parts(&path, build(0.25), &config())
        .unwrap()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    while !a.is_complete() {
        assert_eq!(a.mc().fields(), b.mc().fields());
        a.step();
        b.step();
        a.mc().status().unwrap();
        b.mc().status().unwrap();
    }
    assert_eq!(a.mc().fields(), b.mc().fields());
    assert_eq!(columns(a.finalize(SEED)), columns(b.finalize(SEED)));
}
