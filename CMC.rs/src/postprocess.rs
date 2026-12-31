//! Derived observables from accumulated measurement data.
//!
//! These functions compute quantities like susceptibility and specific heat
//! from the primary observables (E, E², M, M², M⁴) stored in [`carlo_rs::Results`].

use crate::{
    Algorithm, ClassicalMC, DefaultObservableSet, FromHamiltonianParams, Hamiltonian,
    Initializable, Measurable, ObservableSet, System,
};
use carlo_rs::{CarloError, Context, FromParams, Params, Results};
use rand::{Rng, SeedableRng};
use std::cell::Cell;

/// Population moments of total energy, mergeable across measurement batches.
/// Counts are exact u64s, but weights above 2^53 observations lose integer
/// resolution. Supply disjoint measurements in common energy units. Updates
/// return `None` without mutation on count overflow, nonfinite moments or
/// underflow of a nonzero spread. Subnormal centered sums require an exact
/// integer check in units of 2^-1074. Unverifiable updates return `None`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EnergyMoments {
    count: u64,
    origin: f64,
    offset: f64,
    m2: f64,
}

impl EnergyMoments {
    pub fn count(&self) -> u64 {
        self.count
    }

    pub fn mean(&self) -> Option<f64> {
        (self.count > 0).then_some(self.origin + self.offset)
    }

    pub fn push(&mut self, energy: f64) -> Option<()> {
        if !energy.is_finite() {
            return None;
        }
        self.merge(&Self {
            count: 1,
            origin: energy,
            offset: 0.,
            m2: 0.,
        })
    }

    // Squaring one unit gives the least positive f64. For subnormal M2,
    // each sample is within 2^26 units of the mean. Leave room for sums
    // of deviations while keeping squared shifts times u64 counts in i128.
    fn spread_units(value: f64) -> Option<i128> {
        let units = value * 2_f64.powi(537);
        (units.abs() <= (1 << 28) as f64 && units.fract() == 0.).then_some(units as i128)
    }

    fn check_subnormal_merge(&self, other: &Self, offset: f64, m2: f64) -> Option<()> {
        let gap = other.origin - self.origin;
        // FastTwoSum residual check with the larger magnitude first.
        let exact_gap = if other.origin.abs() >= self.origin.abs() {
            gap - other.origin == -self.origin
        } else {
            gap + self.origin == other.origin
        };
        if !exact_gap {
            return None;
        }
        let mean = Self::spread_units(offset)?;
        let left = Self::spread_units(self.offset)? - mean;
        let right = Self::spread_units(gap)? + Self::spread_units(other.offset)? - mean;
        let a = i128::from(self.count);
        let b = i128::from(other.count);
        // Check both the weighted mean and the parallel-axis identity without
        // rounding a fractional correction into an existing nonzero sum.
        let correction = a * left * left + b * right * right;
        let prior = i128::from(self.m2.abs().to_bits()) + i128::from(other.m2.abs().to_bits());
        (a * left + b * right == 0 && prior + correction == i128::from(m2.to_bits())).then_some(())
    }

    /// Chan's update with means relative to each batch's first sample.
    pub fn merge(&mut self, other: &Self) -> Option<()> {
        if other.count == 0 {
            return Some(());
        }
        if self.count == 0 {
            *self = *other;
            return Some(());
        }
        let count = self.count.checked_add(other.count)?;
        let delta = (other.origin - self.origin) + (other.offset - self.offset);
        let weight = other.count as f64 / count as f64;
        let offset = delta.mul_add(weight, self.offset);
        let m2 = (delta * weight).mul_add(delta * self.count as f64, self.m2 + other.m2);
        // A nonzero separation cannot produce a constant batch. Fail before
        // mutating it if the centered sum itself is below the f64 range.
        if !m2.is_finite() || !(self.origin + offset).is_finite() || (delta != 0. && m2 == 0.) {
            return None;
        }
        if m2.is_subnormal() {
            self.check_subnormal_merge(other, offset, m2)?;
        }
        *self = Self {
            count,
            origin: self.origin,
            offset,
            m2,
        };
        Some(())
    }

    pub fn specific_heat(&self, beta: f64, n_sites: usize) -> Option<f64> {
        if self.count == 0 || !beta.is_finite() || beta < 0. || n_sites == 0 {
            return None;
        }
        if self.m2 == 0. || beta == 0. {
            return Some(0.);
        }
        let variance = self.m2 / self.count as f64 / n_sites as f64;
        // Scale first when normalization alone would lose significant bits.
        let result = if variance.is_normal() {
            variance * beta * beta
        } else {
            self.m2 * beta / self.count as f64 / n_sites as f64 * beta
        };
        (result.is_finite() && result > 0.).then_some(result)
    }
}

// Deserialize directly so duplicate keys (including escaped aliases) cannot
// disappear in a Value. Derived structs normally accept positional arrays too.
fn object_only<'de, D, T>(decoder: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de>,
{
    struct Object<T>(std::marker::PhantomData<T>);
    impl<'de, T: serde::Deserialize<'de>> serde::de::Visitor<'de> for Object<T> {
        type Value = T;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a JSON object")
        }
        fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
            T::deserialize(serde::de::value::MapAccessDeserializer::new(map))
        }
    }
    decoder.deserialize_map(Object(std::marker::PhantomData))
}

fn parse_object<T: serde::de::DeserializeOwned>(json: &str) -> Option<T> {
    let mut decoder = serde_json::Deserializer::from_str(json);
    let value = object_only(&mut decoder).ok()?;
    decoder.end().ok()?;
    Some(value)
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RecordV1 {
    version: u64,
    chain_id: u64,
    beta: u64,
    n_sites: usize,
    count: u64,
    origin: u64,
    offset: u64,
    m2: u64,
}

/// A nonempty fixed-temperature production sample from one independent chain.
/// Use the same ID for all snapshots of a chain. Merge disjoint batches of that
/// chain with [`EnergyMoments::merge`] before constructing its single record.
/// A subnormal centered sum requires an exactly reproducible two-sample
/// record. Longer batches with such sums are supported only in memory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyChainRecord {
    chain_id: u64,
    beta: f64,
    n_sites: usize,
    moments: EnergyMoments,
}

impl EnergyChainRecord {
    pub fn new(chain_id: u64, beta: f64, n_sites: usize, moments: EnergyMoments) -> Option<Self> {
        let EnergyMoments {
            count,
            origin,
            offset,
            m2,
        } = moments;
        if !beta.is_finite()
            || beta < 0.
            || n_sites == 0
            || count == 0
            || !origin.is_finite()
            || !offset.is_finite()
            || !(origin + offset).is_finite()
            || !m2.is_finite()
            || m2 < 0.
            || (count == 1 && (offset != 0. || m2 != 0.))
        {
            return None;
        }
        Self::validate_spread(moments)?;
        Some(Self {
            chain_id,
            beta,
            n_sites,
            moments,
        })
    }

    fn validate_spread(moments: EnergyMoments) -> Option<()> {
        let EnergyMoments {
            count,
            origin,
            offset,
            m2,
        } = moments;
        // Only a pair can be reconstructed from the first sample and mean.
        // V1 cannot distinguish rounded subnormal sums for longer histories.
        if m2.is_subnormal() {
            if count != 2 {
                return None;
            }
            let mut replay = EnergyMoments::default();
            replay.push(origin)?;
            replay.push(origin + 2. * offset)?;
            if replay != moments {
                return None;
            }
        }
        // The first deviation is -offset. The remaining deviations sum to
        // offset, so Cauchy gives M2 >= offset² n/(n-1), tight for n = 2.
        if count > 1 {
            let minimum = offset * offset * (count as f64 / (count - 1) as f64);
            let tolerance = 64. * f64::EPSILON * minimum.max(m2) + f64::from_bits(2);
            if !minimum.is_finite()
                || (m2 == 0. && offset != 0.)
                || minimum - m2 > tolerance
                || (count == 2 && (m2 - minimum > tolerance || (offset == 0. && m2 != 0.)))
            {
                return None;
            }
        }
        Some(())
    }

    pub fn chain_id(&self) -> u64 {
        self.chain_id
    }
    pub fn beta(&self) -> f64 {
        self.beta
    }
    pub fn n_sites(&self) -> usize {
        self.n_sites
    }
    pub fn moments(&self) -> EnergyMoments {
        self.moments
    }

    /// Version 1 stores beta, origin, mean offset and sum of squared deviations
    /// as IEEE-754 bits in unsigned JSON integers. Readers must preserve u64s.
    pub fn to_json(&self) -> serde_json::Result<String> {
        serde_json::to_string(&self.json_value())
    }

    fn json_value(&self) -> serde_json::Value {
        serde_json::json!({
            "version": 1,
            "chain_id": self.chain_id,
            "beta": self.beta.to_bits(),
            "n_sites": self.n_sites,
            "count": self.moments.count,
            "origin": self.moments.origin.to_bits(),
            "offset": self.moments.offset.to_bits(),
            "m2": self.moments.m2.to_bits(),
        })
    }

    /// Reject malformed, unsupported or inconsistent records before merging.
    /// Version 1 has no checksum or provenance. A plausible replacement value,
    /// a relabeled chain or a changed Hamiltonian can pass these checks.
    pub fn from_json(json: &str) -> Option<Self> {
        Self::from_wire(parse_object(json)?)
    }

    fn from_wire(data: RecordV1) -> Option<Self> {
        if data.version != 1 {
            return None;
        }
        Self::new(
            data.chain_id,
            f64::from_bits(data.beta),
            data.n_sites,
            EnergyMoments {
                count: data.count,
                origin: f64::from_bits(data.origin),
                offset: f64::from_bits(data.offset),
                m2: f64::from_bits(data.m2),
            },
        )
    }
}

/// Statistics of a nonempty batch at zero-based production positions `[start, end)`.
/// A task identifies the producer. The global chain ID must stay fixed across
/// task boundaries, including retries. Neither ID establishes independence.
/// This stores no spins, RNG state or other simulation state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyChainSegment {
    task_id: u64,
    start: u64,
    end: u64,
    record: EnergyChainRecord,
}

impl EnergyChainSegment {
    /// Supply only fresh observations, e.g. from [`WithEnergyMoments::take_batch`].
    pub fn new(task_id: u64, start: u64, record: EnergyChainRecord) -> Option<Self> {
        let end = start.checked_add(record.moments.count)?;
        Some(Self {
            task_id,
            start,
            end,
            record,
        })
    }

    pub fn task_id(&self) -> u64 {
        self.task_id
    }
    pub fn chain_id(&self) -> u64 {
        self.record.chain_id
    }
    pub fn start(&self) -> u64 {
        self.start
    }
    pub fn end(&self) -> u64 {
        self.end
    }
    pub fn moments(&self) -> EnergyMoments {
        self.record.moments
    }
    pub fn beta(&self) -> f64 {
        self.record.beta
    }
    pub fn n_sites(&self) -> usize {
        self.record.n_sites
    }

    /// The nested record preserves floating-point bits. Preserve all JSON u64s.
    pub fn to_json(&self) -> serde_json::Result<String> {
        serde_json::to_string(&serde_json::json!({
            "version": 1,
            "task_id": self.task_id,
            "start": self.start,
            "end": self.end,
            "record": self.record.json_value(),
        }))
    }

    pub fn from_json(json: &str) -> Option<Self> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct SegmentV1 {
            version: u64,
            task_id: u64,
            start: u64,
            end: u64,
            #[serde(deserialize_with = "object_only")]
            record: RecordV1,
        }
        let data: SegmentV1 = parse_object(json)?;
        if data.version != 1 {
            return None;
        }
        let segment = Self::new(
            data.task_id,
            data.start,
            EnergyChainRecord::from_wire(data.record)?,
        )?;
        (segment.end == data.end).then_some(segment)
    }

    /// Replay a nonempty log in observation order for each chain, allowing
    /// interleaved tasks. Return one record per chain in first-seen order.
    /// Each chain must cover a contiguous prefix from zero at common beta and
    /// site count. Its restored count is the next start. A missing final tail
    /// cannot be detected without an external expected length.
    pub fn restore(segments: &[Self]) -> Option<Vec<EnergyChainRecord>> {
        let first = segments.first()?;
        let mut indices = std::collections::HashMap::new();
        let mut records = Vec::new();
        for segment in segments {
            if segment.beta() != first.beta() || segment.n_sites() != first.n_sites() {
                return None;
            }
            let index = *indices.entry(segment.chain_id()).or_insert_with(|| {
                records.push(EnergyChainRecord {
                    moments: EnergyMoments::default(),
                    ..segment.record
                });
                records.len() - 1
            });
            let moments = &mut records[index].moments;
            if moments.count != segment.start {
                return None;
            }
            moments.merge(&segment.record.moments)?;
        }
        Some(records)
    }
}

/// Specific heat of the equally weighted mixture of empirical chain distributions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EqualChainHeat {
    pub specific_heat_per_site: f64,
    pub jackknife_se: f64,
}

/// Pooled population estimate and its independent-chain jackknife uncertainty.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyChainSummary {
    pub moments: EnergyMoments,
    pub specific_heat_per_site: f64,
    /// Standard error of `specific_heat_per_site`.
    pub jackknife_se: f64,
}

impl EnergyChainSummary {
    /// Give each of K independent production chains mass 1/K, each observation
    /// in chain i mass 1/(K n_i). The variance includes between-chain variation.
    /// Use the same estimator after deleting each whole chain, with SE² equal
    /// to (K-1)/K times the sum of squared deviations of those estimates.
    ///
    /// Requires K >= 2, a common equilibrium distribution, Hamiltonian, energy
    /// zero and non-informative run lengths. Lengths and autocorrelation may
    /// differ. The SE is asymptotic in the number of independent chains with
    /// finite fourth moments and no dominant chain. Few chains, poor mixing or
    /// biased stopping can make it unreliable. Restore segments before use.
    /// The coverage test targets 64 independent eight-site Ising rings at
    /// beta = 0.4 with heat-bath and lazy Wolff updates. It does not establish
    /// nominal coverage near criticality or with correlated random streams.
    /// Each within-chain variance must be representable before beta scaling.
    pub fn equal_chain_weight(records: &[EnergyChainRecord]) -> Option<EqualChainHeat> {
        Self::validate_group(records)?;
        let first = records.first()?;
        let heat = |m: EnergyMoments| m.specific_heat(first.beta, first.n_sites);
        // In this private accumulator count measures chain mass. Retain the
        // split mean so a large energy origin never enters the variance.
        let unit = |record: &EnergyChainRecord| {
            let m2 = record.moments.specific_heat(1., 1)?;
            Some(EnergyMoments {
                count: 1,
                m2,
                ..record.moments
            })
        };
        let mut prefixes = Vec::with_capacity(records.len());
        let mut full = EnergyMoments::default();
        for record in records {
            prefixes.push(full);
            full.merge(&unit(record)?)?;
        }
        let mut suffix = EnergyMoments::default();
        // Accumulate the norm directly. Squaring a finite heat difference can
        // underflow or overflow even when the standard error is representable.
        let mut origin = None;
        let mut center = 0.;
        let mut norm = 0_f64;
        for (i, (record, mut remaining)) in records.iter().zip(prefixes).rev().enumerate() {
            remaining.merge(&suffix)?;
            let leaf = heat(remaining)?;
            let delta = (leaf - *origin.get_or_insert(leaf)) - center;
            let n = (i + 1) as f64;
            center += delta / n;
            norm = norm.hypot(delta * (i as f64 / n).sqrt());
            suffix.merge(&unit(record)?)?;
        }
        let k = records.len() as f64;
        let jackknife_se = norm * ((k - 1.) / k).sqrt();
        if !jackknife_se.is_finite() {
            return None;
        }
        Some(EqualChainHeat {
            specific_heat_per_site: heat(full)?,
            jackknife_se,
        })
    }

    fn validate_group(records: &[EnergyChainRecord]) -> Option<()> {
        let first = records.first()?;
        let mut ids = std::collections::HashSet::new();
        (records.len() >= 2
            && records.iter().all(|r| {
                r.beta == first.beta && r.n_sites == first.n_sites && ids.insert(r.chain_id)
            }))
        .then_some(())
    }

    /// Requires at least two distinct IDs and identical beta and site count.
    /// The caller ensures independence, common Hamiltonian and energy zero.
    /// Returns `None` on incompatible input, count overflow or nonfinite results.
    ///
    /// For K chains with weights w_i = n_i/N, let C and C_i denote the pooled
    /// heat and the estimate omitting chain i. Use delete-group pseudovalues
    /// P_i = C + (N-n_i)/n_i * (C-C_i). With Pbar = sum(w_i P_i), estimate
    /// SE² = sum(w_i (P_i-Pbar)²)/(K-1). This assumes comparable information
    /// per sweep across chains. Equal lengths recover the usual (K-1)/K
    /// multiplier on the sum of squared deviations of the C_i.
    pub fn from_records(records: &[EnergyChainRecord]) -> Option<Self> {
        Self::validate_group(records)?;
        let first = records.first()?;
        let heat = |m: EnergyMoments| m.specific_heat(first.beta, first.n_sites);
        let mut prefixes = Vec::with_capacity(records.len());
        let mut moments = EnergyMoments::default();
        for r in records {
            prefixes.push(moments);
            moments.merge(&r.moments)?;
        }
        let full = heat(moments)?;
        // Recombine prefixes and suffixes in linear time without subtracting M2.
        // The common additive C cancels when centering the pseudovalues.
        let mut suffix = EnergyMoments::default();
        let mut deviations = Vec::with_capacity(records.len());
        let mut center = 0.;
        for (r, mut remaining) in records.iter().zip(prefixes).rev() {
            remaining.merge(&suffix)?;
            let n = r.moments.count as f64;
            let weight = n / moments.count as f64;
            let d = (full - heat(remaining)?) * (remaining.count as f64 / n);
            center += weight * d;
            deviations.push((weight, d));
            suffix.merge(&r.moments)?;
        }
        let df = (records.len() - 1) as f64;
        let jackknife_se = deviations.into_iter().fold(0_f64, |norm, (w, d)| {
            norm.hypot((w / df).sqrt() * (d - center))
        });
        jackknife_se.is_finite().then_some(Self {
            moments,
            specific_heat_per_site: full,
            jackknife_se,
        })
    }
}

/// Attach to a chain with `ClassicalMC::with_observables`. Retrieve the
/// batch before dropping the chain. Invalid samples invalidate the batch.
pub struct WithEnergyMoments<O> {
    pub inner: O,
    batch: Cell<Option<EnergyMoments>>,
}

impl<O> WithEnergyMoments<O> {
    pub fn new(inner: O) -> Self {
        Self {
            inner,
            batch: Cell::new(Some(EnergyMoments::default())),
        }
    }

    pub fn moments(&self) -> Option<EnergyMoments> {
        self.batch.get()
    }

    pub fn take_batch(&mut self) -> Option<EnergyMoments> {
        self.batch.replace(Some(EnergyMoments::default()))
    }
}

impl<H: Hamiltonian, O: ObservableSet<H>> ObservableSet<H> for WithEnergyMoments<O> {
    fn measure_all<R: Rng + SeedableRng>(
        &self,
        system: &System,
        model: &H,
        context: &mut Context<R>,
    ) {
        self.inner.measure_all(system, model, context);
        self.batch.set(self.batch.get().and_then(|mut batch| {
            batch.push(system.energy)?;
            Some(batch)
        }));
    }
}

/// Opt in to centered total-energy statistics alongside the default Carlo observables.
/// Use `scheduler.run_controlled_with_state::<EnergyMomentsMC<H, A>, _>(params, control)`
/// to retain the chain and the usual [`Results`]. The controller sets the run length.
/// Each measurement contributes once, including samples in an incomplete final bin.
/// `run_one` and `run_parallel` discard the chain and thus its moments.
pub type EnergyMomentsMC<H, A> = ClassicalMC<H, A, WithEnergyMoments<DefaultObservableSet<H>>>;

impl<H, A> FromParams for EnergyMomentsMC<H, A>
where
    H: Hamiltonian + Initializable + Measurable + FromHamiltonianParams,
    A: Algorithm<H> + Default,
{
    fn validate_params(params: &Params) -> Result<(), CarloError> {
        ClassicalMC::<H, A>::validate_params(params)
    }

    fn from_params(params: &Params, rng: &mut Self::Rng) -> Result<Self, CarloError> {
        let chain = ClassicalMC::<H, A>::from_params(params, rng)?;
        Ok(Self::with_observables(
            chain.system,
            chain.model,
            chain.algorithm,
            WithEnergyMoments::new(chain.observables),
        ))
    }
}

impl<H, A, O> ClassicalMC<H, A, WithEnergyMoments<O>>
where
    H: Hamiltonian,
    A: Algorithm<H>,
    O: ObservableSet<H>,
{
    /// Snapshot the current batch without draining it. Call before changing beta.
    pub fn energy_chain_record(&self, chain_id: u64) -> Option<EnergyChainRecord> {
        EnergyChainRecord::new(
            chain_id,
            self.system.beta,
            self.system.n_sites(),
            self.observables.moments()?,
        )
    }

    /// Population specific heat per site for the current batch at fixed beta.
    /// Read before changing beta or draining the batch. Empty or invalid batches return `None`.
    pub fn specific_heat_per_site(&self) -> Option<f64> {
        self.observables
            .moments()?
            .specific_heat(self.system.beta, self.system.n_sites())
    }
}

/// Connected fluctuation of the recorded scalar order parameter:
/// `β N (⟨M²⟩ - ⟨M⟩²)`.
///
/// The built-in Ising, Potts and O(N) `Magnetization` observables are
/// non-negative magnitudes/order parameters. Consequently this quantity is
/// generally **not** the signed linear-response susceptibility.
/// Requires `"Magnetization"` and `"M2"`.
pub fn connected_order_parameter_fluctuation(
    results: &Results,
    beta: f64,
    n_sites: usize,
) -> Option<f64> {
    if !beta.is_finite() || beta < 0.0 || n_sites == 0 {
        return None;
    }
    let m = results.get("Magnetization")?;
    let m2 = results.get("M2")?;
    Some(beta * n_sites as f64 * (m2.mean - m.mean * m.mean))
}

/// Compatibility alias for [`connected_order_parameter_fluctuation`].
///
/// This name is retained for source compatibility. With the default built-in
/// magnitude observables it must not be interpreted as a signed
/// linear-response susceptibility.
pub fn susceptibility(results: &Results, beta: f64, n_sites: usize) -> Option<f64> {
    connected_order_parameter_fluctuation(results, beta, n_sites)
}

/// Zero-field Ising susceptibility per site for a finite spin-flip symmetric
/// system: `χ = β N ⟨m²⟩`.
///
/// The default Ising observable stores `|m|`, but `|m|² = m²`, so `"M2"` is
/// sufficient. This formula assumes exactly zero magnetic field and global
/// spin-flip symmetry.
pub fn zero_field_ising_susceptibility(
    results: &Results,
    beta: f64,
    n_sites: usize,
) -> Option<f64> {
    if !beta.is_finite() || beta < 0.0 || n_sites == 0 {
        return None;
    }
    let m2 = results.get("M2")?;
    Some(beta * n_sites as f64 * m2.mean)
}

/// Specific heat per site: C_v = β²/N · (⟨E²⟩ − ⟨E⟩²)
///
/// Requires "Energy", "E2" in results.
pub fn specific_heat(results: &Results, beta: f64, n_sites: usize) -> Option<f64> {
    if !beta.is_finite() || beta < 0.0 || n_sites == 0 {
        return None;
    }
    let e = results.get("Energy")?;
    let e2 = results.get("E2")?;
    Some(beta * beta / n_sites as f64 * (e2.mean - e.mean * e.mean))
}

/// Binder cumulant: U₄ = 1 − ⟨M⁴⟩ / (3·⟨M²⟩²)
///
/// Requires "M2", "M4" in results.
pub fn binder_cumulant(results: &Results) -> Option<f64> {
    let m2 = results.get("M2")?;
    let m4 = results.get("M4")?;
    if m2.mean * m2.mean < 1e-15 {
        return None;
    }
    Some(1.0 - m4.mean / (3.0 * m2.mean * m2.mean))
}

/// Compute 1D equal-time correlation function G(r) = ⟨s_i · s_{i+r}⟩.
///
/// `spins` is a flat slice with `spin_dim` components per site.
/// For a chain of `n_sites` with PBC, returns G(r) for r = 0..=n_sites/2.
pub fn compute_correlation_1d(spins: &[f64], spin_dim: usize, n_sites: usize) -> Vec<f64> {
    if spin_dim == 0 || n_sites == 0 {
        return Vec::new();
    }
    assert_eq!(
        spins.len(),
        spin_dim * n_sites,
        "spin buffer length does not match spin_dim * n_sites"
    );
    let max_r = n_sites / 2;
    let mut g = vec![0.0; max_r + 1];
    let mut counts = vec![0usize; max_r + 1];

    for i in 0..n_sites {
        for j in 0..n_sites {
            let dist = i.abs_diff(j);
            let r = dist.min(n_sites - dist);
            if r > max_r {
                continue;
            }

            let dot: f64 = (0..spin_dim)
                .map(|k| spins[i * spin_dim + k] * spins[j * spin_dim + k])
                .sum();
            g[r] += dot;
            counts[r] += 1;
        }
    }

    for r in 0..=max_r {
        g[r] /= counts[r] as f64;
    }
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithms::MetropolisCore;
    use crate::classical_mc::ClassicalMC;
    use crate::lattice::models::IsingModel;
    use carlo_rs::{Params, RayonBackend, RunConfig, Scheduler};

    #[test]
    fn test_compute_correlation_1d_ordered() {
        let spins = vec![1.0; 16];
        let g = compute_correlation_1d(&spins, 1, 16);
        for (r, &val) in g.iter().enumerate() {
            assert!((val - 1.0).abs() < 1e-10, "G({r}) = {val}");
        }
    }

    #[test]
    fn test_compute_correlation_1d_alternating() {
        // Alternating +1, -1, +1, -1, ...
        let spins: Vec<f64> = (0..8)
            .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
            .collect();
        let g = compute_correlation_1d(&spins, 1, 8);
        assert!((g[0] - 1.0).abs() < 1e-10, "G(0) should be 1");
        assert!((g[1] + 1.0).abs() < 1e-10, "G(1) should be -1");
        assert!((g[2] - 1.0).abs() < 1e-10, "G(2) should be 1");
    }

    #[test]
    fn test_susceptibility_positive() {
        let mut params = Params::new();
        params.set("L", 8usize);
        params.set("beta", 1.0);
        params.set("J", 1.0);

        let config = RunConfig {
            thermalization_sweeps: 200,
            measurement_sweeps: 500,
            binsize: 50,
            base_seed: 42,
            ..Default::default()
        };

        let backend = RayonBackend::new(1);
        let scheduler = Scheduler::new(backend, config);
        let results = scheduler.run_one::<ClassicalMC<IsingModel, MetropolisCore>>(&params);

        let chi = susceptibility(&results, 1.0, 64).expect("susceptibility failed");
        assert!(chi > 0.0, "Susceptibility should be positive, got {chi}");
    }

    #[test]
    fn test_specific_heat_positive() {
        let mut params = Params::new();
        params.set("L", 8usize);
        params.set("beta", 1.0);
        params.set("J", 1.0);

        let config = RunConfig {
            thermalization_sweeps: 200,
            measurement_sweeps: 500,
            binsize: 50,
            base_seed: 42,
            ..Default::default()
        };

        let backend = RayonBackend::new(1);
        let scheduler = Scheduler::new(backend, config);
        let results = scheduler.run_one::<ClassicalMC<IsingModel, MetropolisCore>>(&params);

        let cv = specific_heat(&results, 1.0, 64).expect("specific_heat failed");
        assert!(cv > 0.0, "Specific heat should be positive, got {cv}");
    }

    #[test]
    fn test_correlation_1d_ising_decay() {
        let mut params = Params::new();
        params.set("L", 16usize);
        params.set("beta", 0.5);
        params.set("J", 1.0);

        let config = RunConfig {
            thermalization_sweeps: 300,
            measurement_sweeps: 1000,
            binsize: 100,
            base_seed: 42,
            ..Default::default()
        };

        let backend = RayonBackend::new(1);
        let scheduler = Scheduler::new(backend, config);
        let results = scheduler.run_one::<ClassicalMC<IsingModel, MetropolisCore>>(&params);

        // Reconstruct a representative spin config from the final state
        // is not directly available. Instead, verify correlation properties
        // from known moments:
        // G(0) = ⟨σ_i²⟩ = 1 exactly for Ising
        // G(1) = ⟨E⟩/(N_bonds * J) for nearest-neighbor
        let e = results.get("Energy").expect("Energy missing");
        let n_sites = 16usize;
        // For 1D chain with PBC, E = -J * N * G(1), so G(1) = -E / (J * N)
        let g1_est = -e.mean / (1.0 * n_sites as f64);
        // At beta=0.5, exact G(1) = tanh(1*0.5) = tanh(0.5) ≈ 0.462
        let g1_exact = (0.5f64).tanh();
        assert!(
            (g1_est - g1_exact).abs() < 0.1,
            "G(1) estimate {g1_est:.4} should be near exact {g1_exact:.4}"
        );
    }

    #[test]
    fn test_binder_cumulant_ordered_phase() {
        let mut params = Params::new();
        params.set("L", 8usize);
        params.set("beta", 5.0); // cold → ordered
        params.set("J", 1.0);

        let config = RunConfig {
            thermalization_sweeps: 300,
            measurement_sweeps: 500,
            binsize: 50,
            base_seed: 42,
            ..Default::default()
        };

        let backend = RayonBackend::new(1);
        let scheduler = Scheduler::new(backend, config);
        let results = scheduler.run_one::<ClassicalMC<IsingModel, MetropolisCore>>(&params);

        let u4 = binder_cumulant(&results).expect("binder_cumulant failed");
        // In ordered phase, M ≈ const, so ⟨M⁴⟩ ≈ ⟨M²⟩², U₄ ≈ 1 - 1/3 = 2/3
        assert!(
            (0.5..=1.0).contains(&u4),
            "Binder cumulant in ordered phase should be ~0.67, got {u4}"
        );
    }
}
