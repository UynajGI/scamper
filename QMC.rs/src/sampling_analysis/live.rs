use crate::fermion::{CtintLatticeSampler, HubbardModel, ThermalDqmcError, ThermalDqmcSampler};
use crate::graph::CsrGraph;
use carlo_rs::diagnostics::analysis::Chain;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(tag = "name", rename_all = "snake_case", deny_unknown_fields)]
pub enum Algorithm {
    ThermalDqmc {
        slices: usize,
        /// Re-solve the same fields before replacing every nth production draw.
        recompute_every: Option<usize>,
        /// Absolute entrywise Green drift allowed before invalidating a chain.
        max_green_drift: Option<f64>,
    },
    CtInt {
        chemical_potential: f64,
        proposals_per_sweep: usize,
    },
}

impl Algorithm {
    pub(super) fn components(self) -> Vec<String> {
        match self {
            Self::ThermalDqmc { .. } => [
                "density_per_site",
                "double_occupancy_per_site",
                "shifted_energy_per_site",
            ],
            Self::CtInt { .. } => [
                "particle_number",
                "kinetic_energy",
                "unshifted_grand_energy",
            ],
        }
        .map(String::from)
        .to_vec()
    }

    pub(super) fn scope(self) -> &'static str {
        match self {
            Self::ThermalDqmc { .. } => "Half-filled shifted Hubbard, bipartite, mu=0. Checks each wrap, flip ratio, accepted Green update and log weight, prefix/suffix blocks, stabilized resets and measured scalars. Stabilizations count completed sweep resets. Internal factorization singularities may be opaque. Recomputations count measurement retries only.",
            Self::CtInt { .. } => "Spin-balanced lattice CT-INT, unshifted Hubbard. Checks returned current/candidate determinants, proposal ratios and measured totals. Candidate zero includes singular determinant fallback. No slice propagation or stabilized resets. Internal LU arithmetic not collected.",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Simulation {
    pub algorithm: Algorithm,
    pub sites: usize,
    pub periodic: bool,
    pub hopping: f64,
    pub interaction: f64,
    pub beta: f64,
    /// One independent random start per unique seed. Chain id is its decimal seed.
    pub seeds: Vec<u64>,
    pub warmup: usize,
    pub draws: usize,
}

/// Sweep coordinates include warmup. Initialization occupies [0,0).
/// Measurement ids count post-warmup draws within a chain from zero.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Record {
    pub chain: String,
    pub start: usize,
    pub end: usize,
    pub phase: String,
    pub measurement_id: Option<usize>,
    pub proposed: Option<u64>,
    pub accepted: Option<u64>,
    pub initialization_nonfinite: Option<usize>,
    pub update_nonfinite: Option<usize>,
    pub propagation_nonfinite: Option<usize>,
    pub stabilization_nonfinite: Option<usize>,
    pub measurement_nonfinite: Option<usize>,
    pub stabilizations: Option<usize>,
    pub reset_slices: Option<Vec<usize>>,
    pub recomputations: Option<usize>,
    pub original_measurement_id: Option<usize>,
    pub replaced: Option<bool>,
    pub max_green_drift: Option<f64>,
    pub max_log_weight_drift: Option<f64>,
    pub log_abs_weight: Option<f64>,
    pub order: Option<usize>,
    pub sign: Option<f64>,
    /// Original observable vector, with nonfinite entries encoded as strings.
    pub original: Option<Vec<serde_json::Value>>,
    pub replacement: Option<Vec<serde_json::Value>>,
    /// Final unsigned observables. Exactly one row is used per measurement id.
    pub values: Option<Vec<f64>>,
    pub anomalies: Vec<String>,
    pub failed_operation: Option<String>,
    pub slice: Option<usize>,
    pub site: Option<usize>,
    pub proposal: Option<usize>,
    pub failure: Option<String>,
}

fn raw(values: &[f64]) -> Vec<serde_json::Value> {
    values
        .iter()
        .map(|&v| {
            if v.is_finite() {
                v.into()
            } else {
                v.to_string().into()
            }
        })
        .collect()
}

impl Record {
    fn fail(&mut self, operation: &str, reason: impl ToString) {
        self.failed_operation = Some(operation.into());
        self.failure = Some(reason.to_string());
    }

    fn measure(&mut self, values: Vec<f64>, retry: bool) {
        let bad = values.iter().filter(|v| !v.is_finite()).count();
        *self.measurement_nonfinite.get_or_insert(0) += bad;
        if retry {
            self.replacement = Some(raw(&values));
        } else {
            self.original = Some(raw(&values));
        }
        if bad > 0 {
            self.anomalies.push(format!(
                "{} nonfinite measurement components, retry={retry}",
                bad
            ));
            self.values = None;
        } else {
            self.values = Some(values);
        }
    }

    fn thermal_step(&mut self, sampler: &mut ThermalDqmcSampler, rng: &mut Xoshiro256PlusPlus) {
        let mut at = ("start", 0, None);
        self.stabilizations = Some(0);
        self.reset_slices = Some(Vec::new());
        let result = sampler.sweep_observed::<true>(rng, |op, slice, site| {
            at = (op, slice, site);
            match op {
                "wrap" => self.propagation_nonfinite = Some(0),
                "ratio" => self.update_nonfinite = Some(0),
                "rebuilt" => {
                    *self.stabilizations.get_or_insert(0) += 1;
                    self.reset_slices.get_or_insert_default().push(slice);
                }
                _ => self.stabilization_nonfinite = Some(0),
            }
        });
        match result {
            Ok(sweep) => {
                self.accepted = Some(sweep.accepted);
                self.proposed = Some(sweep.proposed);
                self.max_green_drift = Some(sweep.max_green_drift);
                self.max_log_weight_drift = Some(sweep.max_log_weight_drift);
                self.log_abs_weight = Some(sweep.log_abs_weight);
            }
            Err(error) => {
                let (op, slice, site) = at;
                self.slice = Some(slice);
                self.site = site;
                if matches!(error, ThermalDqmcError::NonFinite { .. }) {
                    match op {
                        "wrap" => self.propagation_nonfinite = Some(1),
                        "flip" | "ratio" => self.update_nonfinite = Some(1),
                        _ => self.stabilization_nonfinite = Some(1),
                    }
                } else {
                    // The factorization maps both singular and nonfinite solves to Singular.
                    self.stabilization_nonfinite = None;
                }
                self.fail(op, error);
            }
        }
    }

    fn thermal_measure(
        &mut self,
        sampler: &mut ThermalDqmcSampler,
        model: &HubbardModel,
        scheduled: bool,
    ) {
        let read = |s: &ThermalDqmcSampler| {
            let m = s.measure();
            vec![m.density, m.double_occupancy, m.energy]
        };
        self.sign = Some(1.0);
        self.recomputations = Some(0);
        self.replaced = Some(false);
        self.measure(read(sampler), false);
        if scheduled || self.values.is_none() {
            self.original_measurement_id = self.measurement_id;
            self.recomputations = Some(1);
            match ThermalDqmcSampler::from_fields(model.clone(), sampler.fields().to_vec()) {
                Ok(fresh) => {
                    self.measure(read(&fresh), true);
                    if self.values.is_some() {
                        self.replaced = Some(true);
                        *sampler = fresh;
                    } else {
                        self.fail("remeasure", "nonfinite result after field rebuild");
                    }
                }
                Err(error) => {
                    if let ThermalDqmcError::NonFinite { slice } = &error {
                        self.slice = Some(*slice);
                        *self.stabilization_nonfinite.get_or_insert(0) += 1;
                    } else {
                        self.stabilization_nonfinite = None;
                    }
                    self.fail("recompute", error);
                }
            }
        }
    }

    fn ct_step(&mut self, sampler: &mut CtintLatticeSampler, rng: &mut Xoshiro256PlusPlus) {
        self.update_nonfinite = Some(0);
        let sweep = sampler.sweep_observed(rng, |proposal, op, value| {
            if !value.is_finite()
                || (op == "current_determinant" && value.abs() < f64::MIN_POSITIVE)
            {
                if !value.is_finite() {
                    *self.update_nonfinite.get_or_insert(0) += 1;
                }
                let detail = format!("proposal {proposal} {op}={value}");
                if self.failure.is_none() {
                    self.proposal = Some(proposal);
                    self.fail(op, &detail);
                }
                self.anomalies.push(detail);
            }
        });
        self.accepted = Some(sweep.accepted);
        self.proposed = Some(sweep.proposed);
        self.order = Some(sweep.order);
        self.sign = Some(sweep.sign);
        if self.failure.is_none() && self.measurement_id.is_some() {
            if let Some(m) = sampler.observables() {
                self.measure(vec![m.particle_number, m.kinetic_energy, m.energy], false);
                if self.values.is_none() {
                    self.fail("measure", "nonfinite CT-INT observable");
                }
            } else {
                self.fail("measure", "CT-INT vertex matrix inversion failed");
            }
        }
    }
}

enum Sampler {
    Thermal(Box<ThermalDqmcSampler>),
    Interaction(Box<CtintLatticeSampler>),
}

impl Simulation {
    fn model(&self) -> Result<HubbardModel, String> {
        let mut seen = HashSet::new();
        if self.seeds.is_empty() || !self.seeds.iter().all(|s| seen.insert(s)) || self.draws == 0 {
            return Err("require distinct chain seeds and positive draws".into());
        }
        let (mu, slices) = match self.algorithm {
            Algorithm::ThermalDqmc {
                slices,
                recompute_every,
                max_green_drift,
            } => {
                if recompute_every == Some(0)
                    || max_green_drift.is_some_and(|x| !x.is_finite() || x < 0.0)
                {
                    return Err(
                        "require positive recomputation period and finite nonnegative drift limit"
                            .into(),
                    );
                }
                (0.0, slices)
            }
            // CT-INT only uses the one-body eigensystem, never the Trotter cache.
            Algorithm::CtInt {
                chemical_potential, ..
            } => (chemical_potential, 2),
        };
        self.sites
            .checked_mul(slices)
            .and_then(|_| self.sites.checked_mul(self.sites))
            .ok_or("model dimensions overflow")?;
        let graph = CsrGraph::chain(self.sites, self.periodic).map_err(|e| e.to_string())?;
        HubbardModel::new(graph, self.hopping, self.interaction, mu, self.beta, slices)
    }

    pub(super) fn collect(&self) -> Result<(Vec<Chain>, Vec<Record>), String> {
        let total = self
            .warmup
            .checked_add(self.draws)
            .ok_or("sweep count overflow")?;
        let model = self.model()?;
        let mut records = Vec::new();
        let mut chains = Vec::new();
        for &seed in &self.seeds {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
            let id = seed.to_string();
            let mut init = Record {
                chain: id.clone(),
                phase: "initialize".into(),
                initialization_nonfinite: Some(0),
                ..Record::default()
            };
            let mut sampler = match self.algorithm {
                Algorithm::ThermalDqmc { .. } => {
                    match ThermalDqmcSampler::new(model.clone(), &mut rng) {
                        Ok(s) => Sampler::Thermal(Box::new(s)),
                        Err(e) => {
                            if let ThermalDqmcError::NonFinite { slice } = &e {
                                init.slice = Some(*slice);
                                init.initialization_nonfinite = Some(1);
                            } else {
                                init.initialization_nonfinite = None;
                            }
                            init.fail("initialize", e);
                            records.push(init);
                            continue;
                        }
                    }
                }
                Algorithm::CtInt {
                    proposals_per_sweep,
                    ..
                } => Sampler::Interaction(Box::new(CtintLatticeSampler::new(
                    model.clone(),
                    proposals_per_sweep,
                )?)),
            };
            records.push(init);
            let mut values = Vec::new();
            for start in 0..total {
                let measurement_id = start.checked_sub(self.warmup);
                let mut row = Record {
                    chain: id.clone(),
                    start,
                    end: start + 1,
                    measurement_id,
                    phase: if measurement_id.is_some() {
                        "production"
                    } else {
                        "warmup"
                    }
                    .into(),
                    ..Record::default()
                };
                match &mut sampler {
                    Sampler::Thermal(s) => {
                        row.thermal_step(s, &mut rng);
                        if let Algorithm::ThermalDqmc {
                            max_green_drift,
                            recompute_every,
                            ..
                        } = self.algorithm
                        {
                            if let (Some(d), Some(limit)) = (row.max_green_drift, max_green_drift) {
                                if d > limit {
                                    row.fail(
                                        "green_drift",
                                        format!("observed {d} exceeds {limit}"),
                                    );
                                }
                            }
                            if let Some(index) = measurement_id.filter(|_| row.failure.is_none()) {
                                let scheduled = recompute_every
                                    .is_some_and(|period| (index + 1).is_multiple_of(period));
                                row.thermal_measure(s, &model, scheduled);
                            }
                        }
                    }
                    Sampler::Interaction(s) => row.ct_step(s, &mut rng),
                }
                let failed = row.failure.is_some();
                if !failed {
                    if let (Some(observables), Some(sign)) = (&row.values, row.sign) {
                        let mut pair: Vec<_> = observables.iter().map(|o| o * sign).collect();
                        pair.push(sign);
                        values.push(pair);
                    }
                }
                records.push(row);
                if failed {
                    break;
                }
            }
            chains.push(Chain {
                id,
                start: 0,
                stride: 1,
                values,
                weights: None,
            });
        }
        Ok((chains, records))
    }
}
