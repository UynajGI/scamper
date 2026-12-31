//! Canonical reweighting on a common discrete total-energy grid (k_B = 1).
//! All sampled ensembles must have the same Hamiltonian and differ only in beta.
//! Empty levels stay empty. An ESS screen cannot detect unseen phases.

use crate::generalized::{canonical_reweight, DiscreteAxis, LogDensityOfStates};
use carlo_rs::diagnostics::analysis::{self, Chain, Input, Method, Remainder, Sampling};
use carlo_rs::evaluable::multistate::{mbar, Sample};
use carlo_rs::CarloError;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// Strictly increasing, in the same order as every input row.
    pub energies: Vec<f64>,
    pub target_betas: Vec<f64>,
    pub source: Source,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Source {
    /// Natural log degeneracies up to a common offset. Null marks absent levels.
    LogDensity { values: Vec<Option<f64>> },
    Sampled {
        betas: Vec<f64>,
        /// `[synchronized block][source beta][energy]`. Within each source,
        /// blocks must have equal exposure and exceed the correlation scale.
        /// Supply one block for aggregate counts without error estimates.
        blocks: Vec<Vec<Vec<u64>>>,
        /// Minimum sum of pointwise minima of two normalized histograms.
        /// Even at zero, links require a shared occupied energy.
        min_overlap: f64,
        /// Minimum full-data Kish effective sample count at each target.
        min_ess: f64,
    },
}

impl Request {
    /// Order of one input block, with energy varying fastest.
    pub fn components(&self) -> Vec<String> {
        match &self.source {
            Source::LogDensity { .. } => (0..self.energies.len())
                .map(|e| format!("log_density[{e}]"))
                .collect(),
            Source::Sampled { betas, .. } => (0..betas.len())
                .flat_map(|s| (0..self.energies.len()).map(move |e| format!("count[{s}][{e}]")))
                .collect(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    /// Full-data estimates in target order.
    pub targets: Vec<Target>,
    /// Absent for supplied densities.
    pub sampling: Option<Diagnostics>,
    /// Joint delete-one-block uncertainty. Absent for a single block or a supplied density.
    pub jackknife: Option<Uncertainty>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Target {
    pub beta: f64,
    pub probabilities: Vec<f64>,
    pub mean_energy: f64,
    /// Total beta^2 Var(E).
    pub heat_capacity: f64,
    /// Treats counts as repetitions, without autocorrelation correction.
    pub ess: Option<f64>,
    pub outside_sampled_beta_range: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Diagnostics {
    pub beta_range: [f64; 2],
    /// Inclusive first and last occupied energy per source. Holes are possible.
    pub energy_ranges: Vec<[f64; 2]>,
    /// Empirical overlap coefficients in source order.
    pub overlap: Vec<Vec<f64>>,
    /// Reduced free energies relative to source zero, using E - energies[0].
    pub relative_free_energies: Vec<f64>,
    pub max_log_residual: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Uncertainty {
    pub blocks: usize,
    pub labels: Vec<String>,
    pub stderr: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
}

fn check_betas(betas: &[f64], field: &str) -> Result<(), String> {
    if betas.is_empty() || betas.iter().any(|&b| !b.is_finite() || b < 0.) {
        return Err(format!(
            "{field} requires finite nonnegative inverse temperatures"
        ));
    }
    Ok(())
}

/// Invalid support, failed normalization or a failed deletion invalidates the fit.
pub fn run(request: &Request) -> Result<Report, String> {
    let energies = &request.energies;
    if energies.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err("energies must be strictly increasing".into());
    }
    let axis = DiscreteAxis::with_tolerance(energies.clone(), 0., 0.).map_err(|e| e.to_string())?;
    check_betas(&request.target_betas, "target_betas")?;
    match &request.source {
        Source::LogDensity { values } => {
            let density = LogDensityOfStates::from_values(
                values.iter().map(|x| x.unwrap_or_default()).collect(),
                values.iter().map(Option::is_some).collect(),
            )
            .map_err(|e| e.to_string())?;
            let mut targets = Vec::new();
            for &beta in &request.target_betas {
                let result =
                    canonical_reweight(&axis, &density, beta).map_err(|e| e.to_string())?;
                targets.push(Target {
                    beta,
                    probabilities: result.probabilities().to_vec(),
                    mean_energy: result.mean_energy(),
                    heat_capacity: result.heat_capacity(),
                    ess: None,
                    outside_sampled_beta_range: None,
                });
            }
            Ok(Report {
                targets,
                sampling: None,
                jackknife: None,
            })
        }
        Source::Sampled {
            betas,
            blocks,
            min_overlap,
            min_ess,
        } => {
            check_betas(betas, "betas")?;
            if !(0.0..=1.0).contains(min_overlap) || !min_ess.is_finite() || *min_ess < 0. {
                return Err("require min_overlap in [0,1] and finite min_ess >= 0".into());
            }
            let rows = block_rows(blocks, betas.len(), energies.len())?;
            let totals = block_totals(&rows);
            let fit = Fit {
                axis: &axis,
                betas,
                targets: &request.target_betas,
                min_overlap: *min_overlap,
            };
            let (targets, diagnostics) = fit.solve(&totals)?;
            for target in &targets {
                if let Some(ess) = target.ess {
                    if ess < *min_ess {
                        return Err(format!(
                            "beta {}: ESS {ess} below min_ess {min_ess}",
                            target.beta
                        ));
                    }
                }
            }
            let jackknife = if rows.len() > 1 {
                Some(fit.jackknife(rows, request.components())?)
            } else {
                None
            };
            Ok(Report {
                targets,
                sampling: Some(diagnostics),
                jackknife,
            })
        }
    }
}

fn block_totals(rows: &[Vec<f64>]) -> Vec<f64> {
    let mut totals = vec![0.; rows[0].len()];
    for row in rows {
        for (total, count) in totals.iter_mut().zip(row) {
            *total += count;
        }
    }
    totals
}

fn block_rows(
    blocks: &[Vec<Vec<u64>>],
    states: usize,
    bins: usize,
) -> Result<Vec<Vec<f64>>, String> {
    if blocks.is_empty() {
        return Err("missing histogram blocks".into());
    }
    let mut exposure = vec![0_u64; states];
    let mut rows = Vec::new();
    for (k, block) in blocks.iter().enumerate() {
        if block.len() != states {
            return Err(format!("block {k}: expected one histogram per source beta"));
        }
        for (s, counts) in block.iter().enumerate() {
            if counts.len() != bins {
                return Err(format!(
                    "block {k}, source {s}: expected {bins} energy counts"
                ));
            }
            let n = counts
                .iter()
                .copied()
                .try_fold(0_u64, u64::checked_add)
                .ok_or("count overflow")?;
            if n == 0 || n > (1_u64 << 53) / blocks.len() as u64 || (k > 0 && n != exposure[s]) {
                return Err(format!("block {k}, source {s}: need equal positive block sizes and source count <= 2^53"));
            }
            exposure[s] = n;
        }
        rows.push(block.iter().flatten().map(|&x| x as f64).collect());
    }
    Ok(rows)
}

struct Fit<'a> {
    axis: &'a DiscreteAxis,
    betas: &'a [f64],
    targets: &'a [f64],
    min_overlap: f64,
}

impl Fit<'_> {
    fn solve(&self, counts: &[f64]) -> Result<(Vec<Target>, Diagnostics), String> {
        let energies = self.axis.values();
        let rows: Vec<_> = counts.chunks_exact(energies.len()).collect();
        let sizes: Vec<f64> = rows.iter().map(|r| r.iter().sum()).collect();
        let overlap = connected_overlap(&rows, &sizes, self.min_overlap)?;
        let mut energy_ranges = Vec::new();
        let mut pooled = vec![0.; energies.len()];
        let mut samples = Vec::new();
        for (origin, row) in rows.iter().enumerate() {
            let first = row.iter().position(|&n| n > 0.).ok_or("empty histogram")?;
            let last = row.iter().rposition(|&n| n > 0.).ok_or("empty histogram")?;
            energy_ranges.push([energies[first], energies[last]]);
            for (e, &weight) in row.iter().enumerate().filter(|(_, n)| **n > 0.) {
                pooled[e] += weight;
                // Subtract a common potential from every ensemble at this level.
                let reduced: Vec<_> = self
                    .betas
                    .iter()
                    .map(|b| (b - self.betas[0]) * (energies[e] - energies[0]))
                    .collect();
                if reduced.iter().any(|u| !u.is_finite()) {
                    return Err("nonfinite reduced potential".into());
                }
                samples.push(Sample {
                    origin,
                    weight,
                    reduced,
                });
            }
        }
        let fit = mbar(&samples).map_err(|e| format!("histogram normalization: {e}"))?;
        let free = (0..rows.len())
            .map(|i| {
                fit.difference(0, i)
                    .filter(|f| f.is_finite())
                    .ok_or_else(|| format!("lost numerical overlap with source {i}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let beta_range = [
            self.betas.iter().copied().fold(f64::INFINITY, f64::min),
            self.betas.iter().copied().fold(0., f64::max),
        ];
        // log g(E) - beta_0 * dE in the common MBAR gauge. For one source
        // this is exactly log H(E) - log N, independent of beta_0.
        let mut base = vec![0.; energies.len()];
        for (e, &n) in pooled.iter().enumerate().filter(|(_, n)| **n > 0.) {
            let de = energies[e] - energies[0];
            let terms = self
                .betas
                .iter()
                .zip(&free)
                .zip(&sizes)
                .map(|((&b, &f), &size)| size.ln() + (f - (b - self.betas[0]) * de));
            let peak = terms.clone().fold(f64::NEG_INFINITY, f64::max);
            base[e] = n.ln() - peak - terms.map(|x| (x - peak).exp()).sum::<f64>().ln();
        }
        let mut targets = Vec::new();
        for &beta in self.targets {
            // Fold the signed beta difference into log mass before calling
            // canonical_reweight, which only accepts nonnegative beta.
            let delta = beta - self.betas[0];
            let logs = base
                .iter()
                .enumerate()
                .map(|(e, &x)| {
                    if pooled[e] > 0. {
                        (-delta).mul_add(energies[e] - energies[0], x)
                    } else {
                        0.
                    }
                })
                .collect();
            let mass =
                LogDensityOfStates::from_values(logs, pooled.iter().map(|&n| n > 0.).collect())
                    .map_err(|e| e.to_string())?;
            let result = canonical_reweight(self.axis, &mass, 0.).map_err(|e| e.to_string())?;
            let probabilities = result.probabilities().to_vec();
            let occupied = probabilities.iter().enumerate().filter(|(_, p)| **p > 0.);
            let reference = energies[occupied.clone().next().ok_or("empty target")?.0];
            let mean = occupied
                .clone()
                .map(|(e, p)| p * (energies[e] - reference))
                .sum::<f64>();
            let mut heat_capacity = 0.;
            let mut inverse_ess = 0.0_f64;
            for (e, &p) in occupied {
                heat_capacity += (beta * (p.sqrt() * ((energies[e] - reference) - mean))).powi(2);
                inverse_ess += p * p / pooled[e];
            }
            let ess = inverse_ess.recip();
            if !heat_capacity.is_finite() || !ess.is_finite() {
                return Err(format!("beta {beta}: nonfinite heat capacity or ESS"));
            }
            targets.push(Target {
                beta,
                probabilities,
                mean_energy: result.mean_energy(),
                heat_capacity,
                ess: Some(ess),
                outside_sampled_beta_range: Some(beta < beta_range[0] || beta > beta_range[1]),
            });
        }
        Ok((
            targets,
            Diagnostics {
                beta_range,
                energy_ranges,
                overlap,
                relative_free_energies: free,
                max_log_residual: fit.residual,
            },
        ))
    }

    fn jackknife(&self, values: Vec<Vec<f64>>, labels: Vec<String>) -> Result<Uncertainty, String> {
        let input = Input {
            sampling: Sampling::Correlated,
            chains: vec![Chain {
                id: "paired_histograms".into(),
                start: 0,
                stride: 1,
                values,
                weights: None,
            }],
            labels,
            block_size: 1,
            method: Method::Jackknife,
            replicates: 0,
            seed: 0,
            remainder: Remainder::Reject,
            derived: Vec::new(),
            fit: None,
        };
        let mut outputs = Vec::new();
        for i in 0..self.targets.len() {
            outputs.extend((0..self.axis.values().len()).map(|e| format!("probability[{i}][{e}]")));
            outputs.push(format!("mean_energy[{i}]"));
            outputs.push(format!("heat_capacity[{i}]"));
        }
        // Carlo supplies mean counts per retained block. A common factor
        // cancels in MBAR and target probabilities. ESS uses full counts above.
        let report =
            analysis::estimate_with(&input, outputs, "canonical histogram MBAR v1", |row| {
                let (targets, _) = self
                    .solve(row)
                    .map_err(|reason| CarloError::InvalidConfig {
                        field: "histogram".into(),
                        reason,
                    })?;
                let mut output = Vec::new();
                for target in targets {
                    output.extend(target.probabilities);
                    output.extend([target.mean_energy, target.heat_capacity]);
                }
                Ok(output)
            })
            .map_err(|e| e.to_string())?;
        Ok(Uncertainty {
            blocks: report.blocks,
            labels: report.labels,
            stderr: report.stderr,
            covariance: report.covariance,
        })
    }
}

fn connected_overlap(
    rows: &[&[f64]],
    sizes: &[f64],
    minimum: f64,
) -> Result<Vec<Vec<f64>>, String> {
    let mut overlap = vec![vec![1.; rows.len()]; rows.len()];
    for (i, a) in rows.iter().enumerate() {
        for (j, b) in rows[..i].iter().enumerate() {
            // Use the direct sum in the small-overlap tail. Subtracting
            // total variation from one can erase a weak but genuine link.
            let mut shared = 0.0_f64;
            let mut identical = true;
            for (&x, &y) in a.iter().zip(*b) {
                let (p, q) = (x / sizes[i], y / sizes[j]);
                shared += p.min(q);
                identical &= p == q;
            }
            let shared = if identical { 1. } else { shared.min(1.) };
            overlap[i][j] = shared;
            overlap[j][i] = shared;
        }
    }
    let mut seen = vec![false; rows.len()];
    seen[0] = true;
    let mut stack = vec![0];
    while let Some(i) = stack.pop() {
        for (j, &link) in overlap[i].iter().enumerate() {
            if !seen[j] && link > 0. && link >= minimum {
                seen[j] = true;
                stack.push(j);
            }
        }
    }
    if let Some(i) = seen.iter().position(|ok| !ok) {
        return Err(format!("insufficient histogram overlap: source {i} disconnected from source 0 at min_overlap {minimum}"));
    }
    Ok(overlap)
}
