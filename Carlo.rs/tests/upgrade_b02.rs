use std::fs;

use carlo_rs::output::archive::{
    append, read, read_legacy, Covariance, Format, Observable, Retention, Segment, Stream,
};
use carlo_rs::{output, ArrayEstimate, ComplexEstimate, Estimate, Results};
use serde_json::json;

fn directory() -> tempfile::TempDir {
    tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap()
}

fn segment() -> Segment {
    let mut results = Results::new();
    let x = Estimate::from_bins(&[1., 3.]);
    let y = Estimate::from_bins(&[2., 6.]);
    results.add("X", x.clone());
    results.add("Y", y.clone());
    results.add_array(
        "pair",
        ArrayEstimate::new(vec![1, 2], vec![x.clone(), y.clone()]).unwrap(),
    );
    results.add_complex("z", ComplexEstimate::new(x, y));
    results.set_attribute("rng", "SplitMix64");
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
    s.parameters.insert("solver".into(), "CMC".into());
    s.parameters.insert("temperature".into(), 0.125.into());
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
    s.samples.insert("pair".into(), vec![1., 2., 3., 6.]);
    s.samples.insert("z".into(), vec![1., 2., 3., 6.]);
    s
}

fn round_trip(format: Format) {
    let dir = directory();
    let root = dir.path();
    let mut s = segment();
    let first = append(root, format, &s).unwrap();
    let original = fs::read(&first).unwrap();
    #[cfg(feature = "hdf5")]
    if format == Format::Hdf5 {
        let file = hdf5::File::open(&first).unwrap();
        assert_eq!(file.dataset("covariance").unwrap().shape(), [2, 2]);
    }
    let loaded = read(root).unwrap().remove(0);
    assert_eq!(json!(loaded), json!(s));
    assert_eq!(loaded.results.get("Y").unwrap().mean, 4.);
    assert_eq!(loaded.results.get_complex("z").unwrap().im.mean, 4.);
    assert_eq!(loaded.results.get_array("pair").unwrap().shape, [1, 2]);
    assert_eq!(loaded.covariance.unwrap().values, [1., 2., 2., 4.]);
    assert!(append(root, format, &s).is_err());
    s.range = 11..13;
    assert!(append(root, format, &s).is_err());
    s.range = 12..17;
    s.retention = Retention::Bins {
        width: 4,
        counts: vec![4, 1],
    };
    append(root, format, &s).unwrap();
    let bins = read(root).unwrap().remove(1);
    assert_eq!(json!(bins), json!(s));
    s.stream.chain += 1;
    s.range = 10..12;
    s.retention = Retention::Summary;
    s.samples.clear();
    append(root, format, &s).unwrap();
    let all = read(root).unwrap();
    assert_eq!(all.len(), 3);
    assert_eq!(all[1].range, 12..17);
    assert_eq!(all[2].stream.chain, 4);
    assert_eq!(fs::read(&first).unwrap(), original);
    fs::write(&first, &original[..original.len() / 2]).unwrap();
    let error = read(root).unwrap_err().to_string();
    assert!(
        error.contains("17") && error.contains("checksum"),
        "{error}"
    );
    s.stream.chain += 1;
    assert!(append(root, format, &s).is_err());
    fs::remove_file(first).unwrap();
    assert!(read(root).unwrap_err().to_string().contains("17"));
}

#[test]
fn json_segments() {
    round_trip(Format::Json);
}

#[cfg(feature = "hdf5")]
#[test]
fn hdf5_segments() {
    round_trip(Format::Hdf5);
    let dir = directory();
    let path = dir.path().join("old.h5");
    output::save_hdf5(&segment().results, &path).unwrap();
    let old = read_legacy(&path, Format::Hdf5).unwrap();
    assert_eq!(old["observables"]["X"]["mean"], 2.);
    assert_eq!(old["array_observables"]["pair"]["shape"], json!([1, 2]));
    assert_eq!(old["complex_observables"]["z"]["im"]["mean"], 4.);
    assert!(old["metadata"].get("n_tasks").is_none());
}

#[test]
fn invalid_segments_never_publish() {
    let dir = directory();
    let reject = |s: &Segment, field: &str| {
        let error = append(dir.path(), Format::Json, s).unwrap_err().to_string();
        assert!(error.contains("17") && error.contains(field), "{error}");
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    };
    let mut s = segment();
    s.results.add_array(
        "pair",
        ArrayEstimate {
            shape: vec![usize::MAX, 2],
            elements: vec![],
        },
    );
    reject(&s, "pair");
    let mut s = segment();
    s.samples.get_mut("z").unwrap().pop();
    reject(&s, "z");
    let mut s = segment();
    s.samples.get_mut("X").unwrap()[0] = f64::NAN;
    reject(&s, "X");
    let mut s = segment();
    s.covariance.as_mut().unwrap().values.pop();
    reject(&s, "covariance");
    let mut s = segment();
    s.retention = Retention::Bins {
        width: 2,
        counts: vec![1, 1],
    };
    reject(&s, "counts");
}

#[test]
fn incompatible_manifest_and_legacy_json() {
    let dir = directory();
    let root = dir.path();
    let path = root.join("old.results.json");
    let s = segment();
    output::save_json(&s.results, &path).unwrap();
    let mut old = read_legacy(&path, Format::Json).unwrap();
    assert_eq!(old["metadata"]["attributes"]["rng"], "SplitMix64");
    old.as_object_mut().unwrap().remove("metadata");
    fs::write(&path, old.to_string()).unwrap();
    assert_eq!(read_legacy(&path, Format::Json).unwrap(), old);
    old["array_observables"]["pair"]["shape"] = json!([3, 1]);
    fs::write(&path, old.to_string()).unwrap();
    let error = read_legacy(&path, Format::Json).unwrap_err().to_string();
    assert!(error.contains("pair.shape"), "{error}");
    let archive = root.join("archive");
    append(&archive, Format::Json, &s).unwrap();
    let path = archive.join("0.manifest.json");
    let mut entry: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    entry["major"] = json!(99);
    fs::write(&path, entry.to_string()).unwrap();
    let error = read(&archive).unwrap_err().to_string();
    assert!(error.contains("17") && error.contains("major"), "{error}");
}
