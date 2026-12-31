use super::*;
use crate::fermion::dqmc::stabilized_configuration;
use crate::fermion::{DqmcSampler, HubbardModel};
use crate::graph::{CsrGraph, EdgeSpec};

pub(super) fn compile(
    topology: &Topology,
    t: f64,
    u: f64,
    mu: f64,
    beta: f64,
    slices: usize,
) -> Outcome<HubbardModel> {
    let n = topology.sites.len();
    let mut pairs = BTreeMap::new();
    for (index, e) in topology.edges.iter().enumerate() {
        if e.directed || e.from == e.to {
            return Err(format!(
                "lattice edge {index} ({}): dqmc requires undirected non-loop hopping",
                e.kind
            ));
        }
        *pairs
            .entry((e.from.min(e.to), e.from.max(e.to)))
            .or_insert(0usize) += 1;
    }
    // HubbardModel assigns, rather than accumulates, a uniform hopping to each
    // CSR pair. Fold a uniform multiplicity (e.g. the two-cell ring) into t.
    let multiplicity = pairs.values().next().copied().unwrap_or(1);
    if let Some((pair, _)) = pairs.iter().find(|(_, m)| **m != multiplicity) {
        return Err(format!(
            "dqmc cannot represent nonuniform bond multiplicity at {pair:?}"
        ));
    }
    n.checked_mul(slices)
        .and_then(|x| x.checked_mul(n))
        .and_then(|x| x.checked_mul(8))
        .filter(|x| *x <= isize::MAX as usize)
        .ok_or("dqmc matrix storage overflow")?;
    let graph = CsrGraph::from_edges(n, pairs.into_keys().map(|(i, j)| EdgeSpec::new(i, j)))
        .map_err(text)?;
    let model = HubbardModel::new(graph, t * multiplicity as f64, u, mu, beta, slices)?;
    if !model.lambda().is_finite() || model.delta_tau() <= 0.0 || !model.lambda().exp().is_finite()
    {
        return Err("nonrepresentable dqmc slice, adjust beta, interaction or slices".into());
    }
    Ok(model)
}

fn pair(c: &Correlation) -> Outcome<(f64, bool)> {
    match (c.operators[0].as_str(), c.operators[1].as_str()) {
        ("c_up", "cdag_up") => Ok((1.0, false)),
        ("cdag_up", "c_up") => Ok((1.0, true)),
        ("c_down", "cdag_down") => Ok((-1.0, false)),
        ("cdag_down", "c_down") => Ok((-1.0, true)),
        other => Err(format!(
            "expected a same-spin c and cdag pair, got {other:?}"
        )),
    }
}

fn slice(model: &HubbardModel, t: f64) -> Outcome<usize> {
    let x = t / model.delta_tau();
    let k = x.round() as usize;
    if !x.is_finite()
        || k >= model.slices()
        || (k == 0 && t != 0.0)
        || (x - x.round()).abs() > (32.0 * f64::EPSILON * x).min(0.25)
    {
        return Err(format!(
            "time {t} is off the dqmc grid dt={}",
            model.delta_tau()
        ));
    }
    Ok(k)
}

pub(super) fn grid(model: &HubbardModel, c: &Correlation) -> Outcome<Vec<[usize; 2]>> {
    pair(c)?;
    c.times
        .iter()
        .map(|&[t, u]| Ok([slice(model, t)?, slice(model, u)?]))
        .collect()
}

// <T A_i(t) B_j(u)>, without the optional conventional overall Green minus.
// A creation operator on the left uses the complementary interval around the
// thermal trace. At coincident times keep the explicit CAR contact term.
fn correlation(model: &HubbardModel, fields: &[i8], c: &Correlation, sign: f64) -> Outcome<Value> {
    let (spin, creation) = pair(c)?;
    let n = model.site_count();
    let mut result = Vec::with_capacity(c.times.len());
    let [i, j] = c.sites;
    for [a, b] in grid(model, c)? {
        // Propagate from creation (column) to annihilation (row). Only
        // swapping the written factors for time ordering contributes a minus.
        let parity = if a < b { -1.0 } else { 1.0 };
        let (start, end, row, col) = if creation { (a, b, j, i) } else { (b, a, i, j) };
        let mut rotated = fields.to_vec();
        rotated.rotate_left(start * n);
        let config = stabilized_configuration(model, &rotated).map_err(text)?;
        if config.sign_and_log_abs_weight().0 != sign {
            return Err(format!(
                "dqmc determinant sign changed at time origin {start}"
            ));
        }
        let mut green = if spin > 0.0 {
            config.up.green
        } else {
            config.down.green
        };
        let steps = if end >= start {
            end - start
        } else {
            model.slices() - (start - end)
        };
        for k in 0..steps {
            green = model
                .slice_matrix(spin, k, &rotated)
                .multiply(&green)
                .map_err(text)?;
        }
        let mut value = green[(row, col)];
        if creation && a == b {
            value = if i == j { 1.0 - value } else { -value };
        }
        result.push(sign * parity * value / c.divisor(n));
    }
    Ok(json!(result))
}

/// Evaluate one slice-major +/-1 Hubbard field without running a chain.
/// Returns conditional (unsigned) estimators and the determinant sign separately.
pub fn fixed_configuration(model: &HubbardModel, fields: &[i8]) -> Outcome<Value> {
    if fields.len() != model.field_count() || fields.iter().any(|&s| s != 1 && s != -1) {
        return Err("expected one +/-1 auxiliary field per slice and site".into());
    }
    let config = stabilized_configuration(model, fields).map_err(text)?;
    let (sign, log_weight) = config.sign_and_log_abs_weight();
    let (density, double) = config.density_and_double_occupancy();
    if ![sign, log_weight, density, double]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err("nonfinite fixed configuration".into());
    }
    Ok(
        json!({"mode":"fixed_configuration","samples":0,"sign":sign,"log_abs_weight":log_weight,"density":density,"double_occupancy":double,"normalization":"per_site","signed_numerator":false}),
    )
}

pub(super) struct Chain {
    sampler: DqmcSampler,
    initial: u64,
    seeds: Vec<u64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Replay {
    initial: u64,
    seeds: Vec<u64>,
    fields: Vec<i8>,
}

impl Chain {
    pub(super) fn open(model: HubbardModel, step: &Step<'_>, data: Option<Value>) -> Outcome<Self> {
        let saved = data
            .map(serde_json::from_value::<Replay>)
            .transpose()
            .map_err(text)?;
        let initial = step.seed;
        if saved
            .as_ref()
            .is_some_and(|r| r.initial != initial || r.seeds.len() as u64 != step.sweep)
        {
            return Err("dqmc checkpoint chain seed or sweep mismatch".into());
        }
        let sampler =
            DqmcSampler::with_stabilization(model, &mut Rng::seed_from_u64(initial), true)
                .map_err(text)?;
        let mut chain = Self {
            sampler,
            initial,
            seeds: Vec::new(),
        };
        // Reconstruct cached inverses and the adaptive rebuild clock exactly,
        // including rejected proposals. Replay never emits a Carlo measurement.
        if let Some(replay) = saved {
            for s in replay.seeds {
                chain.update(s)?;
            }
            if chain.sampler.fields() != replay.fields.as_slice() {
                return Err("dqmc checkpoint replay diverged".into());
            }
        }
        Ok(chain)
    }

    pub(super) fn update(&mut self, seed: u64) -> Outcome<()> {
        self.sampler.sweep(&mut Rng::seed_from_u64(seed));
        self.sampler.try_measure().map_err(text)?;
        self.seeds.push(seed);
        Ok(())
    }

    pub(super) fn snapshot(&self) -> Value {
        json!({"initial":self.initial,"seeds":self.seeds,"fields":self.sampler.fields()})
    }

    pub(super) fn measure(&self, name: &str, c: Option<&Correlation>) -> Outcome<Value> {
        let obs = self.sampler.try_measure().map_err(text)?;
        let sign = obs.sign;
        match name {
            "sign" => Ok(json!(sign)),
            "energy" => Ok(json!(sign * obs.energy)),
            "density" => Ok(json!(sign * obs.density)),
            "double_occupancy" => Ok(json!(sign * obs.double_occupancy)),
            _ => correlation(
                self.sampler.model(),
                self.sampler.fields(),
                c.ok_or("missing dqmc correlation")?,
                sign,
            ),
        }
    }
}
