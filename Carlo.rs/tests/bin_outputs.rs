use carlo_rs::Accumulator;

#[test]
fn two_complete_bins_determine_sample_covariance() {
    let mut acc = Accumulator::with_shape(2, &[2]);
    for x in [0., 2., 2.] {
        acc.try_add_array(&[x, -3. * x]).unwrap();
    }
    assert!(acc.covariance().is_none());
    acc.try_add_array(&[4., -12.]).unwrap();
    // Bin means [1, -3] and [3, -9], with one degree of freedom.
    let expected = ndarray::array![[2., -6.], [-6., 18.]].into_dyn();
    assert_eq!(acc.covariance().unwrap(), expected);
    acc.try_add_array(&[100., 500.]).unwrap();
    assert_eq!(acc.covariance().unwrap(), expected);
    assert_eq!(acc.finalize_array().unwrap().element(0).unwrap().n_bins, 3);
}

#[cfg(feature = "hdf5")]
mod files {
    use carlo_rs::{save_hdf5, save_json, Measurements, Results};
    use hdf5::File;

    fn samples(count: usize) -> Measurements {
        let mut m = Measurements::new(5);
        for i in 0..count {
            let x = if count < 5 || i >= 10 { 1. } else { 0. };
            m.add_sample("x", x);
            m.try_add_sample_array("pair", &[x, -3. * x]).unwrap();
            m.add_sample_complex("z", x, -3. * x);
        }
        m
    }

    #[test]
    fn measurement_roundtrip_keeps_tail_separate_from_completed_bins() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("run.meas.h5");
        for (count, mean) in [(12, 2. / 12.), (2, 1.), (10, 0.)] {
            let m = samples(count);
            m.write_hdf5(&mut File::create(&path).unwrap().group("/").unwrap())
                .unwrap();
            let restored = Measurements::read_hdf5(&File::open(&path).unwrap()).unwrap();
            let a = &restored.observables()["pair"];
            assert_eq!(a.num_bins(), count / 5);
            assert_eq!(a.total_samples(), count);
            let (s, arrays) = restored.finalize_split();
            let z = restored.finalize_complex();
            for (e, factor) in [
                (&s["x"], 1.),
                (arrays["pair"].element(1).unwrap(), -3.),
                (&z["z"].re, 1.),
                (&z["z"].im, -3.),
            ] {
                assert_eq!(e.n_bins, count.div_ceil(5));
                assert_eq!(e.mean, factor * mean);
                let error = if count == 12 {
                    (5.0_f64 / 72.).sqrt()
                } else {
                    0.
                };
                assert!((e.stderr - factor.abs() * error).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn estimates_reach_json_and_hdf5() {
        let m = samples(12);
        let (s, a) = m.finalize_split();
        let mut results = Results::from_measurements_with_arrays(&s, &a);
        results.add_complex("z", m.finalize_complex().remove("z").unwrap());
        let dir = tempfile::tempdir().unwrap();
        let json = dir.path().join("results.json");
        save_json(&results, &json).unwrap();
        let parsed = Results::from_json(&std::fs::read_to_string(json).unwrap()).unwrap();
        assert_eq!(
            parsed.array_estimates()["pair"].element(1).unwrap().mean,
            -0.5
        );
        assert_eq!(parsed.complex_estimates()["z"].im.n_bins, 3);
        let path = dir.path().join("results.h5");
        save_hdf5(&results, &path).unwrap();
        let file = File::open(path).unwrap();
        for (name, expected) in [
            ("observables/x", vec![1. / 6.]),
            ("array_observables/pair", vec![1. / 6., -0.5]),
            ("complex_observables/z/im", vec![-0.5]),
        ] {
            assert!(file.link_exists(name), "missing {name}");
            let group = file.group(name).unwrap();
            let errors = group.dataset("stderr").unwrap().read_raw::<f64>().unwrap();
            assert_eq!(errors.len(), expected.len());
            for (error, mean) in errors.iter().zip(&expected) {
                assert!((error - f64::abs(*mean) * 6. * (5.0_f64 / 72.).sqrt()).abs() < 1e-12);
            }
            assert_eq!(
                group.dataset("mean").unwrap().read_raw::<f64>().unwrap(),
                expected
            );
            assert_eq!(
                group.dataset("n_bins").unwrap().read_raw::<i64>().unwrap(),
                vec![3; expected.len()]
            );
        }
    }
}
