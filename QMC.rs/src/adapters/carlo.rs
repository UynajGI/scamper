//! Parameter parsing shared by the Carlo adapters.

use std::str::FromStr;

use carlo_rs::{CarloError, Params};
#[cfg(feature = "hdf5")]
use rand_xoshiro::Xoshiro256PlusPlus as Stream;

#[cfg(feature = "hdf5")]
pub(crate) fn corrupt(error: impl std::fmt::Display) -> CarloError {
    CarloError::CheckpointCorrupted {
        detail: error.to_string(),
    }
}

// Validate the outer schema and inner version together. Only the JSON
// migration path may run without the model/context integrity tag.
#[cfg(feature = "hdf5")]
macro_rules! direct_checkpoint {
    ($model:literal) => {
        fn checkpoint_schema() -> Option<&'static str> {
            Some(concat!("qmc/", $model, "/direct-v2"))
        }
        fn accepts_checkpoint(schema: &[u8], payload: &[u8]) -> bool {
            (schema == concat!("qmc/", $model, "/replay-v1").as_bytes()
                && payload.starts_with(b"["))
                || (schema == concat!("qmc/", $model, "/direct-v2").as_bytes()
                    && payload.starts_with($crate::adapters::carlo::DIRECT))
        }
        fn checkpoint_context_tag(
            &self,
            ctx: &Context<Self::Rng>,
        ) -> Result<Option<u64>, CarloError> {
            let mut bytes = self.checkpoint_bytes()?;
            if self.steps != ctx.sweep_count() {
                return Err($crate::adapters::carlo::corrupt(
                    "model and context sweep counts differ",
                ));
            }
            let clocks = (ctx.checkpoint_state(), &ctx.rng);
            serde_json::to_writer(&mut bytes, &clocks).map_err($crate::adapters::carlo::corrupt)?;
            Ok(Some($crate::adapters::carlo::checksum(&bytes)))
        }
    };
}
#[cfg(feature = "hdf5")]
pub(crate) use direct_checkpoint;
#[cfg(feature = "hdf5")]
pub(crate) const DIRECT: &[u8] = b"QMC\x02";

#[cfg(feature = "hdf5")]
pub(crate) fn checksum(bytes: &[u8]) -> u64 {
    // FNV-1a detects accidental corruption, not deliberate modification.
    bytes.iter().fold(0xcbf29ce484222325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    })
}

#[cfg(feature = "hdf5")]
#[derive(Default)]
pub(crate) struct Clock {
    pub(crate) steps: u64,
    pub(crate) reset: Option<u64>,
    pub(crate) reported: Option<u64>,
}

#[cfg(feature = "hdf5")]
impl Clock {
    pub(crate) fn encode(
        &self,
        identity: &impl AsRef<[u8]>,
        sampler: &impl crate::capabilities::snapshot::State,
    ) -> Result<Vec<u8>, CarloError> {
        use crate::capabilities::snapshot::State;
        let mut out = DIRECT.to_vec();
        let mut header = identity.as_ref().to_vec();
        serde_json::to_writer(&mut header, &(self.steps, self.reset, self.reported))
            .map_err(corrupt)?;
        header.len().put(&mut out);
        out.extend(header);
        sampler.put(&mut out);
        checksum(&out).put(&mut out);
        Ok(out)
    }
    pub(crate) fn decode(
        bytes: &[u8],
        identity: &impl AsRef<[u8]>,
        sampler: &mut impl crate::capabilities::snapshot::State,
    ) -> Result<Self, CarloError> {
        use crate::capabilities::snapshot::State;
        let bad = || corrupt("invalid direct snapshot");
        let (payload, sum) = bytes
            .split_at_checked(bytes.len().checked_sub(8).ok_or_else(bad)?)
            .ok_or_else(bad)?;
        if checksum(payload).to_le_bytes() != sum {
            return Err(corrupt("snapshot checksum mismatch"));
        }
        let mut input = payload.strip_prefix(DIRECT).ok_or_else(bad)?;
        let mut len = 0usize;
        len.read_state(&mut input).ok_or_else(bad)?;
        let (header, mut body) = input.split_at_checked(len).ok_or_else(bad)?;
        let clocks = header
            .strip_prefix(identity.as_ref())
            .ok_or_else(|| corrupt("snapshot model mismatch"))?;
        let (steps, reset, reported): (u64, Option<u64>, Option<u64>) =
            serde_json::from_slice(clocks).map_err(corrupt)?;
        if steps == u64::MAX || reset.is_some_and(|r| r > steps || reported.is_none()) {
            return Err(corrupt("snapshot identity or phase mismatch"));
        }
        sampler.read_state(&mut body).ok_or_else(bad)?;
        if !body.is_empty() {
            return Err(bad());
        }
        Ok(Self {
            steps,
            reset,
            reported,
        })
    }
}

// Legacy JSON only. Never advance the restored Context during migration.
#[cfg(feature = "hdf5")]
#[derive(Debug, Clone, Default)]
pub(crate) struct Replay {
    segments: Vec<(Stream, u64)>,
    end: Option<Stream>,
    pub(crate) steps: u64,
}

#[cfg(feature = "hdf5")]
impl Replay {
    pub(crate) fn save(&self, state: String) -> Result<Vec<u8>, CarloError> {
        serde_json::to_vec(&(&self.segments, &self.end, self.steps, state)).map_err(corrupt)
    }

    pub(crate) fn load(
        bytes: &[u8],
        mut update: impl FnMut(u64, &mut Stream),
    ) -> Result<Self, CarloError> {
        let (segments, end, steps, _): (Vec<(Stream, u64)>, Option<Stream>, u64, String) =
            serde_json::from_slice(bytes).map_err(corrupt)?;
        // Validate the entire stream before executing even the first segment.
        let total = segments.iter().try_fold(0u64, |n, (_, count)| {
            if *count == 0 {
                None
            } else {
                n.checked_add(*count)
            }
        });
        if total != Some(steps) || end.is_some() != (steps > 0) {
            return Err(corrupt("invalid sampler history length"));
        }
        // An explicit budget lets batch jobs reject costly legacy histories
        // without changing the on-disk schema or truncating a valid chain.
        if let Some(raw) = std::env::var_os("QMC_MAX_REPLAY_SWEEPS") {
            let limit = raw
                .to_str()
                .and_then(|s| s.parse::<u64>().ok())
                .ok_or_else(|| {
                    invalid("QMC_MAX_REPLAY_SWEEPS", "expected a nonnegative integer")
                })?;
            if steps > limit {
                return Err(invalid(
                    "QMC_MAX_REPLAY_SWEEPS",
                    format!("checkpoint needs {steps} sweeps, budget is {limit}"),
                ));
            }
        }
        let mut next = 0;
        let mut last = None;
        for (start, count) in &segments {
            let mut rng = start.clone();
            for _ in 0..*count {
                update(next, &mut rng);
                next += 1;
            }
            last = Some(rng);
        }
        if next != steps || last != end {
            return Err(corrupt("sampler history diverged"));
        }
        Ok(Self {
            segments,
            end,
            steps,
        })
    }
}

// Compare the entire reconstructed physical state before replacing the live model.
#[cfg(feature = "hdf5")]
pub(crate) fn verify_state(actual: Vec<u8>, saved: &[u8]) -> Result<(), CarloError> {
    if actual != saved {
        return Err(corrupt("checkpoint model or sampler state mismatch"));
    }
    Ok(())
}

pub(crate) fn invalid(field: &str, reason: impl Into<String>) -> CarloError {
    CarloError::InvalidConfig {
        field: field.into(),
        reason: reason.into(),
    }
}

pub(crate) fn required<T: FromStr>(params: &Params, field: &str) -> Result<T, CarloError> {
    params
        .get(field)
        .ok_or_else(|| invalid(field, "missing or unparsable"))
}

pub(crate) fn required_named<T: FromStr>(params: &Params, field: &str) -> Result<T, CarloError> {
    params
        .get(field)
        .ok_or_else(|| invalid(field, format!("parameter `{field}` is required")))
}

/// Reject parameter keys the caller does not understand.
///
/// [`Params::get`] returns `None` for an unknown key and every adapter falls
/// back to a default, so `betta=2.0` used to run a perfectly valid simulation
/// with the default coupling. Each adapter knows its own key set; calling this
/// first turns a typo into an `InvalidConfig` naming the key.
pub(crate) fn reject_unknown_keys(params: &Params, known: &[&str]) -> Result<(), CarloError> {
    reject_unknown_keys_matching(params, known, |_| false)
}

/// [`reject_unknown_keys`] for adapters that also accept indexed families.
///
/// `OccupationWorldlineQmc` reads `omega_<i>` / `g_<i>` / `cutoff_<i>` for
/// `i = 0, 1, 2, ...`, so its key set is not a fixed list. `is_family_key`
/// recognises those; everything else still has to be declared.
pub(crate) fn reject_unknown_keys_matching(
    params: &Params,
    known: &[&str],
    is_family_key: impl Fn(&str) -> bool,
) -> Result<(), CarloError> {
    match params
        .keys()
        .find(|key| !known.contains(key) && !is_family_key(key))
    {
        None => Ok(()),
        Some(unknown) => Err(invalid(
            unknown,
            format!(
                "unknown parameter; accepted keys are: {} \
                 (plus indexed `omega_<i>`/`g_<i>`/`cutoff_<i>` where documented)",
                known.join(", ")
            ),
        )),
    }
}

pub(crate) fn csv_f64(raw: &str) -> Result<Vec<f64>, String> {
    raw.split(',')
        .map(str::trim)
        .map(|token| {
            token
                .parse::<f64>()
                .map_err(|_| format!("cannot parse `{token}` as f64"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "hdf5")]
    #[test]
    fn malformed_history_is_rejected_before_the_first_transition() {
        use rand::SeedableRng;
        let rng = Stream::seed_from_u64(9);
        for (counts, steps) in [([1, 0], 1), ([1, 1], 3), ([u64::MAX, 1], u64::MAX)] {
            let segments = counts.map(|n| (rng.clone(), n));
            let bytes = serde_json::to_vec(&(segments, Some(&rng), steps, "state")).unwrap();
            assert!(Replay::load(&bytes, |_, _| panic!("replayed malformed stream")).is_err());
        }
    }

    #[test]
    fn required_parameters_keep_the_adapter_error_messages() {
        let mut params = Params::new();
        params.set("beta", "bad");
        for field in ["beta", "missing"] {
            let Err(CarloError::InvalidConfig { field: key, reason }) =
                required::<f64>(&params, field)
            else {
                panic!("expected configuration error for {field}");
            };
            assert_eq!(key, field);
            assert_eq!(reason, "missing or unparsable");
            let Err(CarloError::InvalidConfig { field: key, reason }) =
                required_named::<f64>(&params, field)
            else {
                panic!("expected named configuration error for {field}");
            };
            assert_eq!(key, field);
            assert_eq!(reason, format!("parameter `{field}` is required"));
        }
        params.set("beta", 2.5);
        assert_eq!(required::<f64>(&params, "beta").expect("valid beta"), 2.5);
    }

    #[test]
    fn csv_reports_the_first_invalid_trimmed_token() {
        assert_eq!(csv_f64(" 1.0, 2.5 "), Ok(vec![1.0, 2.5]));
        assert_eq!(
            csv_f64("1,  bad ,3"),
            Err("cannot parse `bad` as f64".into())
        );
        assert_eq!(csv_f64("1, ,3"), Err("cannot parse `` as f64".into()));
    }
}
