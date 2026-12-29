#![cfg(feature = "hdf5")]
use carlo_rs::merge::{merge_task_results, MergeOptions};
use ndarray::array;

fn fixture() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let file = hdf5::File::create(dir.path().join("run.meas.h5")).unwrap();
    let root = file.create_group("observables").unwrap();
    for (name, shape, data) in [
        ("v", vec![2, 2], vec![1., 2., 10., 20.]),
        ("x", vec![2], vec![1., 2.]),
    ] {
        let g = root.create_group(name).unwrap();
        g.new_dataset_builder()
            .with_data(&[4u64])
            .create("bin_length")
            .unwrap();
        g.new_dataset::<f64>()
            .shape(shape)
            .create("samples")
            .unwrap()
            .write_raw(&data)
            .unwrap();
    }
    dir
}

#[test]
fn merge_native_arrays_with_an_explicit_bin_axis() {
    let dir = tempfile::tempdir().unwrap();
    let mut measurements = carlo_rs::Measurements::new(2);
    for x in [0., 2., 1., 3., 2., 4.] {
        measurements
            .try_add_sample_array("v", &[x, 10. * x])
            .unwrap();
    }
    let file = hdf5::File::create(dir.path().join("native.meas.h5")).unwrap();
    measurements
        .write_hdf5(&mut file.group("/").unwrap())
        .unwrap();
    drop(file);
    let result =
        merge_task_results(&dir.path().to_owned(), &MergeOptions::default(), |_| {}).unwrap();
    assert_eq!(
        result["v"].rebin_means,
        array![[1., 2., 3.], [10., 20., 30.]].into_dyn()
    );
    assert_eq!(result["v"].mean, array![2., 20.].into_dyn());
}

#[test]
fn vector_bins() {
    let dir = fixture();
    let opts = MergeOptions {
        estimate_covariance: true,
        ..Default::default()
    };
    let result = merge_task_results(&dir.path().to_owned(), &opts, |_| {}).unwrap();
    let v = &result["v"];
    assert_eq!(
        v.covariance.as_ref().unwrap(),
        &array![[0.25, 2.5], [2.5, 25.]].into_dyn()
    );
    assert_eq!(v.rebin_means, array![[1., 2.], [10., 20.]].into_dyn());
}

#[test]
fn reject_zero_width_and_incompatible_native_arrays() {
    let dir = fixture();
    let zero = MergeOptions {
        rebin_length: Some(0),
        ..Default::default()
    };
    assert!(merge_task_results(&dir.path().to_owned(), &zero, |_| {}).is_err());
    let mut other = carlo_rs::Measurements::new(4);
    for _ in 0..8 {
        other.try_add_sample_array("v", &[1., 2., 3.]).unwrap();
        other.add_sample("x", 1.);
    }
    let file = hdf5::File::create(dir.path().join("other.meas.h5")).unwrap();
    other.write_hdf5(&mut file.group("/").unwrap()).unwrap();
    drop(file);
    assert!(merge_task_results(&dir.path().to_owned(), &MergeOptions::default(), |_| {}).is_err());
}

#[test]
fn derived_json() {
    let dir = fixture();
    let opts = MergeOptions {
        estimate_covariance: true,
        ..Default::default()
    };
    let result = merge_task_results(&dir.path().to_owned(), &opts, |e| {
        e.evaluate("twice", &["x"], |a| &a[0] * 2.).unwrap();
    })
    .unwrap();
    let json = serde_json::to_value(&result["twice"]).unwrap();
    assert_eq!(json["error"]["data"][0], 1.0);
    assert_eq!(json["rebin_count"], 2);
    assert_eq!(json["internal_bin_len"], 4);
    assert_eq!(json["rebin_len"], 1);
}

#[test]
fn default_merge_keeps_synchronized_bins() {
    let dir = fixture();
    let result = merge_task_results(&dir.path().to_owned(), &MergeOptions::default(), |e| {
        e.evaluate("square", &["x"], |a| &a[0] * &a[0]).unwrap();
        e.evaluate("residual", &["v", "x"], |a| &a[0] - &a[1])
            .unwrap();
    })
    .unwrap();
    let square = &result["square"];
    assert_eq!(square.mean[0], 2.0);
    assert_eq!(square.error[0], 1.5);
    assert_eq!(square.rebin_means, array![[0.5, 3.5]].into_dyn());
    let residual = &result["residual"];
    assert_eq!(residual.mean, array![0., 13.5].into_dyn());
    assert_eq!(residual.error, array![0., 4.5].into_dyn());
    assert!(residual.covariance.is_none());
}

#[test]
fn joint_vector_errors_match_covariance() {
    let dir = fixture();
    let opts = MergeOptions {
        estimate_covariance: true,
        ..Default::default()
    };
    let result = merge_task_results(&dir.path().to_owned(), &opts, |e| {
        e.evaluate("twice", &["v"], |a| &a[0] * 2.).unwrap();
    })
    .unwrap();
    let twice = &result["twice"];
    assert_eq!(twice.mean, array![3., 30.].into_dyn());
    assert_eq!(twice.error, array![1., 10.].into_dyn());
    assert_eq!(
        twice.covariance.as_ref().unwrap(),
        &array![[1., 10.], [10., 100.]].into_dyn()
    );
}
