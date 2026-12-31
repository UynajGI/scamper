use super::super::Implementation;
use super::{end, seed, validate_schedule, Fields, Outcome, Plan, Point};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::Path;

const FILE: &str = "extension-v1.json";

#[derive(Default, Serialize, Deserialize)]
pub(super) struct Archive {
    generation: u64,
    pub points: BTreeMap<u64, Record>,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Record {
    pub id: u64,
    pub plan: Plan,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request: Option<Point>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub declaration: Option<Value>,
    pub chains: Vec<Chain>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Chain {
    pub chain: usize,
    pub seed: u64,
    pub sweep: u64,
    pub samples: Vec<Sample>,
    pub intervals: Vec<Interval>,
    pub checkpoint: Vec<u8>,
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Sample {
    pub sweep: u64,
    pub values: Fields,
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Participation {
    pub group: usize,
    pub ranks_per_chain: usize,
    pub update_ranks: Vec<usize>,
    pub measurement_rank: usize,
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Interval {
    pub first: u64,
    pub last: u64,
    pub first_measurement: u64,
    pub request: Point,
    pub effective: Point,
    pub metadata: Value,
    pub actual: BTreeMap<String, Implementation>,
    pub reasons: BTreeMap<String, String>,
    pub versions: BTreeMap<String, String>,
    pub observables: BTreeMap<String, Value>,
    pub mode: String,
    pub rank: usize,
    pub world_size: usize,
    // Omit on reserialization to preserve checksums of pre-group archives.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub participation: Option<Participation>,
    pub pid: u32,
    pub thread: String,
    pub local_peak: usize,
}

impl Chain {
    pub fn new(chain: usize, seed: u64) -> Self {
        Self {
            chain,
            seed,
            sweep: 0,
            samples: Vec::new(),
            intervals: Vec::new(),
            checkpoint: Vec::new(),
        }
    }

    fn validate(&self, p: &Point, index: usize) -> Outcome<()> {
        if self.chain != index || self.seed != seed(p, index) {
            return Err("logical chain or RNG stream conflict".into());
        }
        if self.sweep != end(p)? || self.samples.len() as u64 != p.target {
            return Err("incomplete measurement coverage".into());
        }
        let mut through = 0;
        let mut samples = self.samples.iter();
        for span in &self.intervals {
            validate_interval(span, p, through, self.sweep)?;
            validate_participation(span)?;
            through = validate_samples(span, p, through, &mut samples)?;
        }
        if through != self.sweep || samples.next().is_some() {
            return Err("missing execution history".into());
        }
        Ok(())
    }
}

fn validate_interval(span: &Interval, p: &Point, through: u64, sweep: u64) -> Outcome<()> {
    if through >= sweep
        || span.first != through + 1
        || span.last <= through
        || span.last > sweep
        || span.last != end(&span.effective)?
        || span.effective.id != p.id
        || span.effective.interval != p.interval
        || span.effective.thermalization != p.thermalization
        || span.effective.seed != p.seed
        || span.local_peak == 0
        || span.rank >= span.world_size
    {
        return Err("inconsistent execution interval".into());
    }
    Ok(())
}

fn validate_participation(span: &Interval) -> Outcome<()> {
    if let Some(team) = &span.participation {
        let width = team.ranks_per_chain;
        if span.mode != "mpi"
            || width == 0
            || !span.world_size.is_multiple_of(width)
            || !span.rank.is_multiple_of(width)
            || team.group != span.rank / width
            || team.measurement_rank != span.rank
            || !team
                .update_ranks
                .iter()
                .copied()
                .eq(span.rank..span.rank + width)
        {
            return Err("inconsistent MPI participation".into());
        }
    }
    Ok(())
}

fn validate_samples(
    span: &Interval,
    p: &Point,
    through: u64,
    samples: &mut std::slice::Iter<'_, Sample>,
) -> Outcome<u64> {
    let mut through = through.max(p.thermalization);
    if through.checked_add(p.interval) != Some(span.first_measurement) {
        return Err("inconsistent first measurement".into());
    }
    while through < span.last {
        let sample = samples.next().ok_or("missing sample")?;
        if through.checked_add(p.interval) != Some(sample.sweep)
            || sample.values.len() != span.effective.observables.len()
            || !span
                .effective
                .observables
                .iter()
                .all(|name| sample.values.contains_key(name))
        {
            return Err("inconsistent sample coordinates or observables".into());
        }
        through = sample.sweep;
    }
    if through != span.last {
        return Err("misaligned interval".into());
    }
    Ok(through)
}

#[derive(Serialize, Deserialize)]
struct Snapshot<T> {
    sha256: String,
    archive: T,
}

fn error(e: impl std::fmt::Display) -> String {
    format!("{FILE}: {e}")
}

impl Archive {
    fn digest(&self) -> Outcome<String> {
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(self).map_err(error)?)
        ))
    }

    pub fn load(root: &Path) -> Outcome<Self> {
        let bytes = match fs::read(root.join(FILE)) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(error(e)),
        };
        let snapshot: Snapshot<Archive> = serde_json::from_slice(&bytes).map_err(error)?;
        if snapshot.sha256 != snapshot.archive.digest()? {
            return Err(error("checksum mismatch"));
        }
        snapshot.archive.validate()?;
        Ok(snapshot.archive)
    }

    pub fn validate(&self) -> Outcome<()> {
        let mut seeds = BTreeSet::new();
        for (&id, record) in &self.points {
            let p = &record.plan.point;
            validate_schedule(p).map_err(|e| format!("point {id}: {e}"))?;
            if record.id != id || p.id != id || record.chains.len() != p.chains {
                return Err(format!(
                    "point {id}: archive identity or chain count conflict"
                ));
            }
            for (i, chain) in record.chains.iter().enumerate() {
                chain
                    .validate(p, i)
                    .map_err(|e| format!("point {id} chain {i}: {e}"))?;
                if !seeds.insert(chain.seed) {
                    return Err(format!("point {id} chain {i}: duplicate RNG stream"));
                }
            }
        }
        Ok(())
    }

    // Serialize publishers only. Sampling runs against an immutable generation.
    // Keep the lock file in place so competing handles always lock the same inode.
    pub fn commit(&mut self, root: &Path) -> Outcome<()> {
        fs::create_dir_all(root).map_err(error)?;
        let lock = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(root.join("extension-v1.lock"))
            .map_err(error)?;
        lock.try_lock().map_err(error)?;
        if Self::load(root)?.generation != self.generation {
            return Err(error("concurrent commit; reload before continuing"));
        }
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or("generation overflow")?;
        let tmp = root.join(format!("extension-v1.{}.pending", std::process::id()));
        let sha256 = self.digest()?;
        let mut file = std::io::BufWriter::new(File::create_new(&tmp).map_err(error)?);
        let result = (|| {
            serde_json::to_writer(
                &mut file,
                &Snapshot {
                    sha256,
                    archive: &*self,
                },
            )
            .map_err(error)?;
            file.flush().map_err(error)?;
            file.get_ref().sync_all().map_err(error)
        })();
        drop(file);
        let result = result.and_then(|_| fs::rename(&tmp, root.join(FILE)).map_err(error));
        if result.is_err() {
            let _ = fs::remove_file(tmp);
        }
        result
    }

    pub fn report(&self, ids: Vec<u64>) -> Outcome<Value> {
        let mut points = Vec::new();
        let mut seen = BTreeSet::new();
        for id in ids {
            if !seen.insert(id) {
                return Err(format!("duplicate point {id}"));
            }
            let record = self
                .points
                .get(&id)
                .ok_or_else(|| format!("point {id}: no archive"))?;
            let chains: Vec<_> = record
                .chains
                .iter()
                .map(|c| {
                    json!({
                        "chain":c.chain,"seed":c.seed,"rng":"RngStreamKey/v1", "sweep":c.sweep,
                        "samples":c.samples,"intervals":c.intervals,
                    })
                })
                .collect();
            points.push(json!({"id":id,"plan":record.plan,"chains":chains,
                "request":record.request, "declaration":record.declaration}));
        }
        Ok(json!({"points":points}))
    }
}
