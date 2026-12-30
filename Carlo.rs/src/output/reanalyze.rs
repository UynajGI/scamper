//! Offline analysis of paired scalar observations. Only complete, equal-size
//! blocks enter the pooled estimator. Check chain compatibility before pooling.

use std::fs::{self, File};
use std::io::Write;
use std::ops::Range;
use std::path::{Path, PathBuf};

use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};

use super::archive::{self, Covariance, Retention, Segment, Stream};
use crate::CarloError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tail {
    Drop,
    Reject,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Method {
    Jackknife,
    /// Draw as many paired blocks as the original sample, with replacement,
    /// using rand_xoshiro 0.8 Xoshiro256PlusPlus and rand 0.10 random_range.
    Bootstrap {
        draws: usize,
        seed: u64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Config {
    pub x: String,
    pub y: String,
    /// Number of original observations, independent of archive retention.
    pub width: u64,
    pub tail: Tail,
    pub method: Method,
    /// Difference is mean(Y) - factor * mean(X), ratio is mean(Y) / mean(X).
    pub factor: f64,
    /// Require |mean(X)| above this multiple of its block standard error.
    pub min_signal: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RatioIssue {
    Zero,
    Weak,
    ReplicateZero,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Run {
    pub stream: Stream,
    pub range: Range<u64>,
    /// Original manifest indices in sample order.
    pub segments: Vec<usize>,
    pub dropped: u64,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Analysis {
    pub version: u32,
    pub source: PathBuf,
    pub config: Config,
    pub runs: Vec<Run>,
    pub used: u64,
    pub dropped: u64,
    pub blocks: usize,
    /// Full-sample estimates in covariance axis order. variance_x is the
    /// sample variance of block means (divisor blocks - 1), at the chosen width.
    pub values: Vec<f64>,
    pub stderr: Vec<f64>,
    pub covariance: Covariance,
    /// When present the ratio axis alone is omitted from all three arrays.
    pub ratio_issue: Option<RatioIssue>,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Archive(#[from] CarloError),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Invalid(&'static str),
    #[error("summary lacks paired observations")]
    Summary,
    #[error("cannot split retained width {base} for requested width {width}")]
    Resolution { base: u64, width: u64 },
    #[error("incomplete block in {stream:?}: {count} observations")]
    Incomplete { stream: Stream, count: u64 },
    #[error("need {required} complete blocks, found {blocks}")]
    Insufficient { required: usize, blocks: usize },
    #[error("count overflow, loss of integer precision or non-finite statistic")]
    Numeric,
}

impl Analysis {
    /// Create a separate JSON record without replacing an earlier analysis.
    pub fn save(&self, path: &Path) -> Result<(), Error> {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        if parent
            .canonicalize()?
            .starts_with(self.source.canonicalize()?)
        {
            return Err(Error::Invalid("write analysis outside the source archive"));
        }
        let bytes = serde_json::to_vec_pretty(self)?;
        let mut file = File::create_new(path)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        Ok(())
    }

    pub fn read(path: &Path) -> Result<Self, Error> {
        let a: Self = serde_json::from_slice(&fs::read(path)?)?;
        let n = if a.ratio_issue.is_some() { 4 } else { 5 };
        if a.version != 1
            || a.values.len() != n
            || a.stderr.len() != n
            || a.covariance.axes.len() != n
            || a.covariance.values.len() != n * n
        {
            return Err(Error::Invalid("unsupported analysis version or shape"));
        }
        Ok(a)
    }
}

/// Read a verified archive for one task and replica. Adjacent segments of a
/// stream share their pending block. Each gap or stream ends a separate run.
pub fn analyze(root: &Path, cfg: &Config) -> Result<Analysis, Error> {
    validate_config(cfg)?;
    let mut blocks = Vec::new();
    let runs = collect_runs(root, cfg, &mut blocks)?;
    let dropped = count_dropped(&runs, cfg.tail)?;
    let required = if cfg.method == Method::Jackknife {
        3
    } else {
        2
    };
    if blocks.len() < required {
        return Err(Error::Insufficient {
            required,
            blocks: blocks.len(),
        });
    }
    let used = cfg
        .width
        .checked_mul(blocks.len() as u64)
        .ok_or(Error::Numeric)?;
    let full = Moments::from_rows(blocks.iter().copied());
    let mut issue = if full.x == 0.0 {
        Some(RatioIssue::Zero)
    } else if full.x.abs() <= cfg.min_signal * (full.variance() / full.n).sqrt() {
        Some(RatioIssue::Weak)
    } else {
        None
    };
    let point = full.statistics(cfg.factor, &mut issue);
    let mut samples = Vec::new();
    let scale = match cfg.method {
        Method::Jackknife => {
            for &block in &blocks {
                samples.push(full.without(block).statistics(cfg.factor, &mut issue));
            }
            (full.n - 1.0) / full.n
        }
        Method::Bootstrap { draws, seed } => {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            for _ in 0..draws {
                let rows = (0..blocks.len()).map(|_| blocks[rng.random_range(0..blocks.len())]);
                samples.push(Moments::from_rows(rows).statistics(cfg.factor, &mut issue));
            }
            1.0 / (draws - 1) as f64
        }
    };
    let n = if issue.is_some() { 4 } else { 5 };
    let covariance = covariance(&samples, scale, n);
    let values = point[..n].to_vec();
    if values
        .iter()
        .chain(&covariance.values)
        .any(|v| !v.is_finite())
    {
        return Err(Error::Numeric);
    }
    let stderr = (0..n)
        .map(|i| covariance.values[i * n + i].sqrt())
        .collect();
    Ok(Analysis {
        version: 1,
        source: root.canonicalize()?,
        config: cfg.clone(),
        runs,
        used,
        dropped,
        blocks: blocks.len(),
        values,
        stderr,
        covariance,
        ratio_issue: issue,
    })
}

fn validate_config(cfg: &Config) -> Result<(), Error> {
    if cfg.width == 0
        || !cfg.factor.is_finite()
        || !cfg.min_signal.is_finite()
        || cfg.min_signal < 0.0
    {
        return Err(Error::Invalid("invalid width, factor or minimum signal"));
    }
    if cfg.width > 1 << 53 {
        return Err(Error::Numeric);
    }
    if matches!(cfg.method, Method::Bootstrap { draws: 0..=1, .. }) {
        return Err(Error::Invalid("bootstrap needs at least two draws"));
    }
    Ok(())
}

fn collect_runs(root: &Path, cfg: &Config, blocks: &mut Vec<[f64; 2]>) -> Result<Vec<Run>, Error> {
    let mut segments: Vec<_> = archive::read(root)?.into_iter().enumerate().collect();
    segments.sort_by_key(|(_, s)| (s.stream.chain, s.range.start));
    let mut runs: Vec<Run> = Vec::new();
    let mut sums = [0.0; 2];
    for (index, s) in segments {
        if let Some(first) = runs.first() {
            if first.stream.task_id != s.stream.task_id || first.stream.replica != s.stream.replica
            {
                return Err(Error::Invalid("mixed tasks or replicas"));
            }
        }
        if !runs
            .last()
            .is_some_and(|r| r.stream == s.stream && r.range.end == s.range.start)
        {
            sums = [0.0; 2];
            runs.push(Run {
                stream: s.stream,
                range: s.range.clone(),
                segments: Vec::new(),
                dropped: 0,
            });
        }
        let run = runs.last_mut().expect("current run exists");
        run.range.end = s.range.end;
        run.segments.push(index);
        extend(&s, cfg, &mut run.dropped, &mut sums, blocks)?;
    }
    Ok(runs)
}

fn count_dropped(runs: &[Run], tail: Tail) -> Result<u64, Error> {
    let mut dropped = 0_u64;
    for run in runs {
        if tail == Tail::Reject && run.dropped > 0 {
            return Err(Error::Incomplete {
                stream: run.stream,
                count: run.dropped,
            });
        }
        dropped = dropped.checked_add(run.dropped).ok_or(Error::Numeric)?;
    }
    Ok(dropped)
}

fn extend(
    s: &Segment,
    cfg: &Config,
    count: &mut u64,
    sums: &mut [f64; 2],
    blocks: &mut Vec<[f64; 2]>,
) -> Result<(), Error> {
    let (base, counts) = match &s.retention {
        Retention::Summary => return Err(Error::Summary),
        Retention::Series => (1, None),
        Retention::Bins { width, counts } => (*width, Some(counts)),
    };
    let width = cfg.width;
    if !width.is_multiple_of(base) {
        return Err(Error::Resolution { base, width });
    }
    if s.results.get(&cfg.x).is_none() || s.results.get(&cfg.y).is_none() {
        return Err(Error::Invalid("both axes must name stored scalar results"));
    }
    if s.observables[&cfg.x] != s.observables[&cfg.y] {
        return Err(Error::Invalid(
            "difference requires matching units and normalization",
        ));
    }
    for (i, (&x, &y)) in s.samples[&cfg.x].iter().zip(&s.samples[&cfg.y]).enumerate() {
        let weight = counts.map_or(1, |c| c[i]);
        if weight > width - *count {
            return Err(Error::Resolution { base, width });
        }
        *count += weight;
        sums[0] += x * weight as f64;
        sums[1] += y * weight as f64;
        if *count == width {
            blocks.push([sums[0] / width as f64, sums[1] / width as f64]);
            *count = 0;
            *sums = [0.0; 2];
        }
    }
    Ok(())
}

// Centered sums allow a linear-time delete-one pass without subtracting raw squares.
struct Moments {
    n: f64,
    x: f64,
    y: f64,
    m2: f64,
}

impl Moments {
    fn from_rows(rows: impl Iterator<Item = [f64; 2]>) -> Self {
        let mut m = Self {
            n: 0.0,
            x: 0.0,
            y: 0.0,
            m2: 0.0,
        };
        for [x, y] in rows {
            m.n += 1.0;
            let delta = x - m.x;
            m.x += delta / m.n;
            m.y += (y - m.y) / m.n;
            m.m2 += delta * (x - m.x);
        }
        m
    }

    fn without(&self, [x, y]: [f64; 2]) -> Self {
        let n = self.n - 1.0;
        let mean = self.x - (x - self.x) / n;
        Self {
            n,
            x: mean,
            y: self.y - (y - self.y) / n,
            m2: self.m2 - (x - self.x) * (x - mean),
        }
    }

    fn variance(&self) -> f64 {
        self.m2 / (self.n - 1.0)
    }

    fn statistics(&self, factor: f64, issue: &mut Option<RatioIssue>) -> [f64; 5] {
        if self.x == 0.0 {
            issue.get_or_insert(RatioIssue::ReplicateZero);
        }
        let ratio = if issue.is_none() {
            self.y / self.x
        } else {
            0.0
        };
        [
            self.x,
            self.y,
            self.variance(),
            self.y - factor * self.x,
            ratio,
        ]
    }
}

fn covariance(rows: &[[f64; 5]], scale: f64, n: usize) -> Covariance {
    let mut center = [0.0; 5];
    let mut values = vec![0.0; n * n];
    for i in 0..n {
        center[i] = rows.iter().map(|r| r[i]).sum::<f64>() / rows.len() as f64;
        for j in 0..=i {
            let sum = rows
                .iter()
                .map(|r| (r[i] - center[i]) * (r[j] - center[j]))
                .sum::<f64>();
            values[i * n + j] = scale * sum;
            values[j * n + i] = scale * sum;
        }
    }
    let names = ["mean_x", "mean_y", "variance_x", "difference", "ratio"];
    Covariance {
        axes: names[..n].iter().map(|s| s.to_string()).collect(),
        values,
    }
}
