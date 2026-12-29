use std::fs;
use std::path::{Path, PathBuf};

use carlo_rs::output::archive::{self, Format, Observable, Retention, Segment, Stream};
use carlo_rs::output::reanalyze::{analyze, Analysis, Config, Error, Method, RatioIssue, Tail};
use carlo_rs::{Estimate, Results};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

fn config(width: u64) -> Config {
    Config {
        x: "X".into(),
        y: "Y".into(),
        width,
        tail: Tail::Drop,
        method: Method::Jackknife,
        factor: 2.0,
        min_signal: 1.0,
    }
}

fn segment(chain: u64, start: u64, x: &[f64], y: &[f64]) -> Segment {
    let stream = Stream {
        task_id: 3,
        chain,
        replica: 0,
        base_seed: 122923,
    };
    let mut s = Segment::new(stream, start..start + x.len() as u64, Results::new());
    s.retention = Retention::Series;
    for (name, data) in [("X", x), ("Y", y)] {
        s.results.add(name, Estimate::from_bins(data));
        s.samples.insert(name.into(), data.to_vec());
        s.observables.insert(
            name.into(),
            Observable {
                unit: "1".into(),
                normalization: "total".into(),
            },
        );
    }
    s
}

fn snapshot(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut files = vec![];
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files.extend(snapshot(&path));
        } else {
            files.push((path.clone(), fs::read(path).unwrap()));
        }
    }
    files.sort();
    files
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-12, "{a} vs {b}");
}

// Materialize every replicate independently, including both paired columns.
fn direct(rows: &[[f64; 2]]) -> [f64; 5] {
    let n = rows.len() as f64;
    let x = rows.iter().map(|r| r[0]).sum::<f64>() / n;
    let y = rows.iter().map(|r| r[1]).sum::<f64>() / n;
    let v = rows.iter().map(|r| (r[0] - x).powi(2)).sum::<f64>() / (n - 1.0);
    [x, y, v, y - 2.0 * x, y / x]
}

fn compare(a: &Analysis, blocks: &[[f64; 2]]) {
    let n = blocks.len();
    let (draws, scale) = match a.config.method {
        Method::Jackknife => (n, (n - 1) as f64 / n as f64),
        Method::Bootstrap { draws, .. } => (draws, 1.0 / (draws - 1) as f64),
    };
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(122923);
    let mut replicates = vec![];
    for omitted in 0..draws {
        let mut rows = blocks.to_vec();
        match a.config.method {
            Method::Jackknife => {
                rows.remove(omitted);
            }
            Method::Bootstrap { .. } => {
                for row in &mut rows {
                    *row = blocks[rng.random_range(0..n)];
                }
            }
        }
        replicates.push(direct(&rows));
    }
    assert_eq!(
        a.covariance.axes,
        ["mean_x", "mean_y", "variance_x", "difference", "ratio"]
    );
    let center = |i: usize| replicates.iter().map(|r| r[i]).sum::<f64>() / draws as f64;
    for (i, value) in direct(blocks).into_iter().enumerate() {
        close(a.values[i], value);
        for j in 0..5 {
            let (u, v) = (center(i), center(j));
            let cov = replicates
                .iter()
                .map(|r| (r[i] - u) * (r[j] - v))
                .sum::<f64>()
                * scale;
            close(a.covariance.values[i * 5 + j], cov);
            if i == j {
                close(a.stderr[i], cov.sqrt());
            }
        }
    }
}

#[test]
fn paired_reanalysis_round_trips_without_changing_the_archive() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("raw");
    let x: Vec<_> = (0..67).map(|i| 10.0 + (i % 7) as f64).collect();
    for nonlinear in [false, true] {
        let source = root.join(nonlinear.to_string());
        let y: Vec<_> = x
            .iter()
            .map(|v| if nonlinear { v + 3.0 } else { 2.0 * v })
            .collect();
        archive::append(&source, Format::Json, &segment(0, 0, &x, &y)).unwrap();
        let before = snapshot(&source);
        for width in [1, 4, 16] {
            let blocks: Vec<_> = x
                .chunks_exact(width)
                .zip(y.chunks_exact(width))
                .map(|(u, v)| {
                    [
                        u.iter().sum::<f64>() / width as f64,
                        v.iter().sum::<f64>() / width as f64,
                    ]
                })
                .collect();
            for method in [
                Method::Jackknife,
                Method::Bootstrap {
                    draws: 128,
                    seed: 122923,
                },
            ] {
                let mut cfg = config(width as u64);
                cfg.method = method;
                let a = analyze(&source, &cfg).unwrap();
                assert_eq!(a.used, (67 / width * width) as u64);
                assert_eq!(a.dropped, (67 % width) as u64);
                assert_eq!(a.blocks, blocks.len());
                assert_eq!(a.runs[0].dropped, a.dropped);
                compare(&a, &blocks);
                if !nonlinear {
                    close(a.values[3], 0.0);
                    close(a.stderr[3], 0.0);
                }
                assert!(a.save(&source.join("analysis.json")).is_err());
                let bootstrap = matches!(method, Method::Bootstrap { .. });
                let path = dir
                    .path()
                    .join(format!("{nonlinear}-{width}-{bootstrap}.json"));
                a.save(&path).unwrap();
                assert!(a.save(&path).is_err());
                let loaded = Analysis::read(&path).unwrap();
                assert_eq!(loaded.config, cfg);
                assert_eq!(loaded.source, source.canonicalize().unwrap());
                compare(&loaded, &blocks);
            }
        }
        assert_eq!(snapshot(&source), before);
    }
}

#[test]
fn contiguous_only_even_when_manifests_are_interleaved() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    for (chain, start, n, value) in [(0, 3, 3, 2.), (1, 0, 6, 4.), (0, 0, 3, 2.), (0, 8, 6, 6.)] {
        let s = segment(chain, start, &vec![value; n], &vec![2. * value; n]);
        archive::append(root, Format::Json, &s).unwrap();
    }
    let mut cfg = config(4);
    let a = analyze(root, &cfg).unwrap();
    assert_eq!((a.blocks, a.used, a.dropped), (3, 12, 6));
    assert_eq!(a.runs.len(), 3);
    assert_eq!(a.runs[0].range, 0..6);
    assert_eq!(a.runs[1].range, 8..14);
    assert_eq!(a.runs[2].stream.chain, 1);
    compare(&a, &[[2., 4.], [6., 12.], [4., 8.]]);
    cfg.tail = Tail::Reject;
    assert!(matches!(analyze(root, &cfg), Err(Error::Incomplete { .. })));
}

#[test]
fn retention_and_precision_limits_are_explicit() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut s = segment(
        0,
        0,
        &[1., 2., 3., 4., 5., 6., 7.],
        &[2., 4., 6., 8., 10., 12., 14.],
    );
    s.range = 0..13;
    s.retention = Retention::Bins {
        width: 2,
        counts: vec![2, 2, 2, 2, 2, 2, 1],
    };
    archive::append(root, Format::Json, &s).unwrap();
    let a = analyze(root, &config(4)).unwrap();
    assert_eq!((a.used, a.dropped), (12, 1));
    compare(&a, &[[1.5, 3.], [3.5, 7.], [5.5, 11.]]);
    for w in [1, 3] {
        assert!(matches!(
            analyze(root, &config(w)),
            Err(Error::Resolution { .. })
        ));
    }
    assert!(matches!(
        analyze(root, &config(6)),
        Err(Error::Insufficient { .. })
    ));
    s.range = 13..26;
    s.retention = Retention::Summary;
    s.samples.clear();
    archive::append(root, Format::Json, &s).unwrap();
    assert!(matches!(analyze(root, &config(4)), Err(Error::Summary)));
}

#[test]
fn short_bin_is_weighted_and_a_straddling_bin_cannot_be_split() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut s = segment(0, 0, &[1., 3.], &[2., 6.]);
    s.range = 0..3;
    s.retention = Retention::Bins {
        width: 2,
        counts: vec![2, 1],
    };
    archive::append(root, Format::Json, &s).unwrap();
    let series = segment(0, 3, &[7.; 10], &[14.; 10]);
    archive::append(root, Format::Json, &series).unwrap();
    let a = analyze(root, &config(4)).unwrap();
    compare(&a, &[[3., 6.], [7., 14.], [7., 14.]]);
    assert_eq!(a.dropped, 1);
    s.range = 13..16;
    archive::append(root, Format::Json, &s).unwrap();
    s.range = 16..19;
    archive::append(root, Format::Json, &s).unwrap();
    s.range = 19..22;
    archive::append(root, Format::Json, &s).unwrap();
    assert!(matches!(
        analyze(root, &config(4)),
        Err(Error::Resolution { .. })
    ));
}

#[test]
fn invalid_inputs_are_not_combined() {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut s = segment(0, 0, &[2.; 4], &[4.; 4]);
    archive::append(root, Format::Json, &s).unwrap();
    assert!(matches!(analyze(root, &config(0)), Err(Error::Invalid(_))));
    assert!(matches!(
        analyze(root, &config(u64::MAX)),
        Err(Error::Numeric)
    ));
    let mut cfg = config(1);
    cfg.method = Method::Bootstrap {
        draws: 1,
        seed: 122923,
    };
    assert!(matches!(analyze(root, &cfg), Err(Error::Invalid(_))));
    cfg = config(1);
    cfg.factor = f64::MAX;
    assert!(matches!(analyze(root, &cfg), Err(Error::Numeric)));
    s.stream.replica = 1;
    archive::append(root, Format::Json, &s).unwrap();
    assert!(matches!(analyze(root, &config(1)), Err(Error::Invalid(_))));
}

#[test]
fn unavailable_ratio_preserves_other_statistics() {
    for (x, issue) in [
        ([0., 0., 0.], RatioIssue::Zero),
        ([-2., 1., 2.], RatioIssue::Weak),
        ([0., 0., 3.], RatioIssue::ReplicateZero),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let s = segment(0, 0, &x, &[1., 2., 3.]);
        archive::append(dir.path(), Format::Json, &s).unwrap();
        let mut cfg = config(1);
        if issue == RatioIssue::ReplicateZero {
            cfg.min_signal = 0.0;
        }
        let a = analyze(dir.path(), &cfg).unwrap();
        assert_eq!(a.ratio_issue, Some(issue));
        assert_eq!(a.values.len(), 4);
        assert_eq!(a.covariance.values.len(), 16);
        close(a.values[1], 2.0);
    }
}
