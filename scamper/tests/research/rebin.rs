use scamper::carlo_rs::output::archive::{append, Format, Observable, Retention, Segment, Stream};
use scamper::carlo_rs::output::reanalyze::{analyze, Analysis, Config, Method, Tail};
use scamper::carlo_rs::{Estimate, Results};

pub fn run(root: &std::path::Path) -> crate::Fallible<()> {
    let source = root.join("rebin-raw");
    let stream = Stream {
        task_id: 3,
        chain: 0,
        replica: 0,
        base_seed: 122923,
    };
    let mut s = Segment::new(stream, 0..67, Results::new());
    s.retention = Retention::Series;
    for (name, factor) in [("X", 1.0), ("Y", 2.0)] {
        let data: Vec<_> = (1..=67).map(|i| factor * f64::from(i)).collect();
        s.results.add(name, Estimate::from_bins(&data));
        s.observables.insert(
            name.into(),
            Observable {
                unit: "1".into(),
                normalization: "total".into(),
            },
        );
        s.samples.insert(name.into(), data);
    }
    append(&source, Format::Json, &s)?;
    for width in [1, 4, 16] {
        let config = Config {
            x: "X".into(),
            y: "Y".into(),
            width,
            tail: Tail::Drop,
            method: Method::Jackknife,
            factor: 2.0,
            min_signal: 1.0,
        };
        let path = root.join(format!("rebin-{width}.json"));
        analyze(&source, &config)?.save(&path)?;
        let a = Analysis::read(&path)?;
        if a.config != config
            || a.used != 67 / width * width
            || a.dropped != 67 % width
            || a.values[3].abs() > 1e-12
            || a.stderr[3].abs() > 1e-12
            || a.values.get(4) != Some(&2.0)
        {
            return Err(format!("invalid paired analysis at width {width}").into());
        }
        println!(
            "rebin width={width} blocks={} used={} dropped={} diff={} stderr={}",
            a.blocks, a.used, a.dropped, a.values[3], a.stderr[3]
        );
    }
    Ok(())
}
