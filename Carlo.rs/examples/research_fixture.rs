//! Generate the on-disk inputs for the independent Python reader tests.
use std::error::Error;
use std::path::PathBuf;

use carlo_rs::output::archive::{
    append, Covariance, Format, Observable, Retention, Segment, Stream,
};
use carlo_rs::output::reanalyze::{analyze, Config, Method, Tail};
use carlo_rs::{output, ArrayEstimate, ComplexEstimate, Estimate, Results};
use serde_json::json;

fn series() -> Segment {
    let x = Estimate::from_bins(&[1., 3.]);
    let y = Estimate::from_bins(&[2., 6.]);
    let mut results = Results::new();
    let mut metadata = results.metadata().clone();
    metadata.base_seed = u64::MAX;
    results.set_metadata(metadata);
    results.set_attribute("rng", "SplitMix64");
    results.add("X", x.clone());
    results.add("Y", y.clone());
    results.add_array(
        "pair",
        ArrayEstimate::new(vec![1, 2], vec![x.clone(), y.clone()]).unwrap(),
    );
    results.add_complex("z", ComplexEstimate::new(x, y));
    let mut s = Segment::new(
        Stream {
            task_id: 17,
            chain: 3,
            replica: 2,
            base_seed: u64::MAX,
        },
        10..12,
        results,
    );
    s.parameters.insert("temperature".into(), json!(0.125));
    s.parameters.insert("lattice".into(), json!([2, 3]));
    s.parameters.insert("periodic".into(), json!(true));
    s.thermalization_end = Some(10);
    for name in ["X", "Y", "pair", "z"] {
        s.observables.insert(
            name.into(),
            Observable {
                unit: "J".into(),
                normalization: "per site".into(),
            },
        );
    }
    s.covariance = Some(Covariance {
        axes: vec!["X".into(), "Y".into()],
        values: vec![1., 2., 2., 4.],
    });
    s.retention = Retention::Series;
    s.samples.insert("X".into(), vec![1., 3.]);
    s.samples.insert("Y".into(), vec![2., 6.]);
    for name in ["pair", "z"] {
        s.samples.insert(name.into(), vec![1., 2., 3., 6.]);
    }
    s
}

fn main() -> Result<(), Box<dyn Error>> {
    let root = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("expected output directory")?,
    );
    std::fs::create_dir_all(&root)?;
    let archive = root.join("json");
    let mut s = series();
    let mut segments = vec![s.clone()];
    s.range = 12..14;
    segments.push(s);
    for segment in &segments {
        append(&archive, Format::Json, segment)?;
    }
    let mut cfg = Config {
        x: "X".into(),
        y: "Y".into(),
        width: 1,
        tail: Tail::Reject,
        method: Method::Jackknife,
        factor: 2.,
        min_signal: 0.,
    };
    analyze(&archive, &cfg)?.save(&root.join("analysis.json"))?;
    cfg.min_signal = 10.;
    cfg.method = Method::Bootstrap { draws: 32, seed: 9 };
    analyze(&archive, &cfg)?.save(&root.join("weak.json"))?;

    let mut bins = segments[0].clone();
    bins.range = 16..21;
    bins.retention = Retention::Bins {
        width: 4,
        counts: vec![4, 1],
    };
    let mut summary = segments[0].clone();
    summary.stream.chain += 1;
    summary.retention = Retention::Summary;
    summary.samples.clear();
    for segment in [&bins, &summary] {
        append(&root.join("retained"), Format::Json, segment)?;
    }
    output::save_json(&segments[0].results, &root.join("legacy.json"))?;
    #[cfg(feature = "hdf5")]
    {
        for segment in &segments {
            append(&root.join("hdf5"), Format::Hdf5, segment)?;
        }
        output::save_hdf5(&segments[0].results, &root.join("legacy.h5"))?;
    }
    Ok(())
}
