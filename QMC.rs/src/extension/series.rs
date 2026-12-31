use super::*;
use crate::graph::{CsrGraph, EdgeSpec};
use crate::lattice::sse_bond_matrix::{
    BondMatrix, BondMatrixModel, SseBondMatrixSampler, SseConfiguration, SseOperator, SseSettings,
};
use crate::lattice::{PositiveOperatorModel, SpinSpace, TermLocation};
use nalgebra::{Complex, DMatrix};

type Number = Complex<f64>;
type Matrix = DMatrix<Number>;
type Model = BondMatrixModel<SpinSpace>;

#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum Entry {
    Real(f64),
    Complex([f64; 2]),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Term {
    coefficient: Scalar,
    // With no bond kind, apply the product once at every site.
    bond: Option<String>,
    factors: Vec<(usize, String)>,
}

pub(super) struct Catalog {
    model: Model,
    operators: BTreeMap<String, Matrix>,
    beta: f64,
    cutoff: usize,
    sampling_operators: BTreeSet<String>,
    basis: Vec<String>,
}

pub(super) fn compile(
    topology: &Topology,
    basis: Vec<String>,
    entries: BTreeMap<String, Vec<Entry>>,
    terms: Vec<Term>,
    params: &mut Parameters<'_>,
    beta: f64,
    cutoff: usize,
) -> Outcome<Catalog> {
    if terms.is_empty() {
        return Err("hamiltonian.terms must not be empty".into());
    }
    if cutoff > isize::MAX as usize / std::mem::size_of::<Option<SseOperator>>() {
        return Err("parameters.cutoff exceeds addressable operator storage".into());
    }
    let sampling_operators = terms
        .iter()
        .flat_map(|term| term.factors.iter().map(|(_, name)| name.clone()))
        .collect();
    let operators = compile_operators(&basis, entries)?;
    let d = basis.len();
    let blocks = accumulate_terms(topology, terms, params, &operators, d)?;
    let model = build_model(topology.sites.len(), &basis, blocks)?;
    Ok(Catalog {
        model,
        operators,
        beta,
        cutoff,
        sampling_operators,
        basis,
    })
}

fn compile_operators(
    basis: &[String],
    entries: BTreeMap<String, Vec<Entry>>,
) -> Outcome<BTreeMap<String, Matrix>> {
    let d = basis.len();
    if !(2..=65536).contains(&d)
        || basis.iter().any(|v| v.trim().is_empty())
        || basis.iter().collect::<BTreeSet<_>>().len() != d
    {
        return Err("hamiltonian.basis needs distinct nonempty local labels".into());
    }
    let mut operators = BTreeMap::new();
    for (name, values) in entries {
        if name.trim().is_empty() || d.checked_mul(d) != Some(values.len()) {
            return Err(format!(
                "operators.{name}: expected {d} by {d} row-major entries"
            ));
        }
        let values: Vec<_> = values
            .into_iter()
            .map(|v| match v {
                Entry::Real(x) => Number::new(x, 0.0),
                Entry::Complex([x, y]) => Number::new(x, y),
            })
            .collect();
        operators.insert(name, Matrix::from_row_slice(d, d, &values));
    }
    Ok(operators)
}

type Blocks = BTreeMap<(usize, usize), (Matrix, BTreeSet<usize>)>;

fn accumulate_terms(
    topology: &Topology,
    terms: Vec<Term>,
    params: &mut Parameters<'_>,
    operators: &BTreeMap<String, Matrix>,
    d: usize,
) -> Outcome<Blocks> {
    let n = topology.sites.len();
    // CSR sorts undirected endpoints. Canonicalize after mapping factor indices,
    // and sum every occurrence, including repeated templates and windings.
    let mut blocks = Blocks::new();
    for (index, term) in terms.into_iter().enumerate() {
        let path = format!("hamiltonian.terms[{index}]");
        if term.factors.is_empty() {
            return Err(format!("{path}: missing factors"));
        }
        let coefficient = params
            .resolve(&term.coefficient)
            .map_err(|e| format!("{path}: {e}"))?;
        let targets: Vec<_> = match &term.bond {
            None => (0..n).map(|i| [i, i]).collect(),
            Some(kind) => topology
                .edges
                .iter()
                .filter(|e| &e.kind == kind)
                .map(|e| [e.from, e.to])
                .collect(),
        };
        if targets.is_empty() {
            return Err(format!("{path}: no expanded bonds for {:?}", term.bond));
        }
        for sites in targets {
            let (pair, mut product) = term_product(&term, sites, operators, d, &path)?;
            product *= Number::new(coefficient, 0.0);
            let (matrix, sources) = blocks.entry(pair).or_insert_with(|| {
                (
                    Matrix::zeros(product.nrows(), product.ncols()),
                    BTreeSet::new(),
                )
            });
            *matrix += product;
            sources.insert(index);
        }
    }
    Ok(blocks)
}

fn term_product(
    term: &Term,
    sites: [usize; 2],
    operators: &BTreeMap<String, Matrix>,
    d: usize,
    path: &str,
) -> Outcome<((usize, usize), Matrix)> {
    let i = sites[0].min(sites[1]);
    let j = sites[0].max(sites[1]);
    let mut a = Matrix::identity(d, d);
    let mut b = Matrix::identity(d, d);
    for (endpoint, name) in &term.factors {
        if *endpoint > usize::from(term.bond.is_some()) {
            return Err(format!("{path}: invalid endpoint {endpoint}"));
        }
        let op = operators
            .get(name)
            .ok_or_else(|| format!("{path}: unknown operator {name}"))?;
        if sites[*endpoint] == i {
            a = &a * op;
        } else {
            b = &b * op;
        }
    }
    let product = if i == j { a } else { a.kronecker(&b) };
    Ok(((i, j), product))
}

fn build_model(n: usize, basis: &[String], blocks: Blocks) -> Outcome<Model> {
    let d = basis.len();
    let graph = CsrGraph::from_edges(
        n,
        blocks
            .keys()
            .filter_map(|&(i, j)| (i != j).then_some(EdgeSpec::new(i, j))),
    )
    .map_err(text)?;
    let mut edge = 0;
    let mut matrices = Vec::new();
    for ((i, j), (matrix, sources)) in blocks {
        let location = if i == j {
            TermLocation::Site(i)
        } else {
            edge += 1;
            TermLocation::Edge(edge - 1)
        };
        let mut shift = f64::NEG_INFINITY;
        let mut real = Vec::with_capacity(matrix.len());
        for (k, v) in matrix.iter().enumerate() {
            let (row, col) = (k % matrix.nrows(), k / matrix.nrows());
            if v.im != 0.0
                || !v.re.is_finite()
                || *v != matrix[(col, row)]
                || (row != col && v.re > 0.0)
            {
                return Err(format!("hamiltonian.terms {sources:?} at sites ({i},{j}) [{row},{col}]={v}: SSE requires real symmetric H with nonpositive off-diagonals"));
            }
            if row == col {
                shift = shift.max(v.re);
            }
            // Symmetry makes the column-major and row-major buffers identical.
            real.push(v.re);
        }
        matrices.push(BondMatrix::new(location, real, shift + 1.0));
    }
    let space = SpinSpace::uniform(n, (d - 1) as u16).map_err(text)?;
    let magnetization: Vec<_> = (0..d).map(|q| q as f64 - (d - 1) as f64 / 2.0).collect();
    Model::new(
        "quantum",
        json!(basis).to_string(),
        graph,
        space,
        matrices,
        vec![magnetization; n],
    )
    .map_err(text)
}

impl Catalog {
    pub(super) fn take_measurement_operators(
        &self,
        operators: &mut Value,
    ) -> serde_json::Map<String, Value> {
        let Some(map) = operators.as_object_mut() else {
            return serde_json::Map::new();
        };
        self.operators
            .keys()
            .filter(|name| !self.sampling_operators.contains(*name))
            .filter_map(|name| map.remove(name).map(|value| (name.clone(), value)))
            .collect()
    }

    pub(super) fn metadata(&self) -> Value {
        json!({
            "basis": self.basis, "matrix": "row-major [out,in]", "statistics": "spin",
            "phase": "real positive weights after summation", "time_boundary": "periodic trace",
            "cutoff": self.cutoff, "shift": self.model.constant_shift(), "blocks": self.model.term_count(),
            "correlation": "binomial average over nonidentity vertices; equal times preserve factor order"
        })
    }

    pub(super) fn validate(&self, c: &Correlation) -> Outcome<()> {
        let [left, right] = &c.operators;
        let a = self
            .operators
            .get(left)
            .ok_or_else(|| format!("unknown operator {left}"))?;
        let b = self
            .operators
            .get(right)
            .ok_or_else(|| format!("unknown operator {right}"))?;
        let diagonal = |m: &Matrix| {
            m.iter().enumerate().all(|(k, v)| {
                v.im == 0.0 && v.re.is_finite() && (k % m.nrows() == k / m.nrows() || v.re == 0.0)
            })
        };
        if c.sites[0] == c.sites[1] && c.times.iter().all(|[t, u]| t == u) {
            if diagonal(&(a * b)) {
                return Ok(());
            }
        } else if diagonal(a) && diagonal(b) {
            return Ok(());
        }
        Err(format!("SSE requires real diagonal insertions or a real diagonal equal-site equal-time product {left} {right}"))
    }

    pub(super) fn open(self, seed: u64, data: Option<Value>) -> Outcome<Chain> {
        let mut sampler = SseBondMatrixSampler::new(
            self.model,
            self.beta,
            SseSettings::new(self.cutoff),
            &mut Rng::seed_from_u64(seed),
        )
        .map_err(text)?;
        if let Some(data) = data {
            let (states, slots): (Vec<u16>, Vec<Option<[usize; 2]>>) =
                serde_json::from_value(data).map_err(text)?;
            let slots = slots
                .into_iter()
                .map(|s| s.map(|[term, kind]| SseOperator { term, kind }))
                .collect();
            let config = SseConfiguration::from_slots(sampler.model(), self.beta, states, slots)
                .map_err(text)?;
            sampler.restore_configuration(config).map_err(text)?;
        }
        Ok(Chain {
            sampler,
            operators: self.operators,
        })
    }
}

pub(super) struct Chain {
    sampler: SseBondMatrixSampler<Model>,
    operators: BTreeMap<String, Matrix>,
}

impl Chain {
    pub(super) fn update(&mut self, seed: u64) {
        self.sampler.sweep(&mut Rng::seed_from_u64(seed));
    }

    pub(super) fn snapshot(&self) -> Value {
        let cfg = self.sampler.configuration();
        json!([
            cfg.initial_states(),
            cfg.slots()
                .iter()
                .map(|s| s.map(|op| [op.term, op.kind]))
                .collect::<Vec<_>>()
        ])
    }

    pub(super) fn measure(&self, name: &str, c: Option<&Correlation>) -> Outcome<Value> {
        let cfg = self.sampler.configuration();
        let n = cfg.initial_states().len();
        match name {
            "energy" => return Ok(json!(self.sampler.energy() / n as f64)),
            "order" => return Ok(json!(cfg.order())),
            _ => {}
        }
        let c = c.ok_or("missing SSE correlation")?;
        let [i, j] = c.sites;
        let a = &self.operators[&c.operators[0]];
        let b = &self.operators[&c.operators[1]];
        let q = usize::from(cfg.initial_states()[i]);
        let r = usize::from(cfg.initial_states()[j]);
        // Use the same ordered complex product checked by validate. Never
        // project the two factors separately for coincident insertions.
        let contact = (i == j && c.times.iter().any(|[t, u]| t == u)).then(|| (a * b)[(q, q)].re);
        let mut result = Vec::with_capacity(c.times.len());
        // Translate the earlier insertion to the trace origin. Conditional on
        // order k, the number before the later insertion is Bin(k, |dt|/beta).
        for &[t, u] in &c.times {
            let value = if t == u {
                contact.unwrap_or_else(|| a[(q, q)].re * b[(r, r)].re)
            } else {
                let (site, late, early, mut state) = if t > u {
                    (i, a, b[(r, r)].re, q)
                } else {
                    (j, b, a[(q, q)].re, r)
                };
                let mut values = vec![late[(state, state)].re];
                for op in cfg.slots().iter().flatten() {
                    let term = self.sampler.model().term(op.term);
                    if let Some(k) = term.sites().iter().position(|&s| s == site) {
                        state = usize::from(term.kind(op.kind).legs()[2 * k + 1]);
                    }
                    values.push(late[(state, state)].re);
                }
                early * binomial_mean(&values, (t - u).abs() / cfg.beta())
            };
            result.push(value / c.divisor(n));
        }
        Ok(json!(result))
    }
}

// Start at the mode so large expansion orders never require factorials.
fn binomial_mean(values: &[f64], p: f64) -> f64 {
    let n = values.len() - 1;
    if p == 0.0 {
        return values[0];
    }
    if p >= 1.0 {
        return values[n];
    }
    let mode = (((n + 1) as f64 * p) as usize).min(n);
    let (mut sum, mut norm, mut weight) = (values[mode], 1.0, 1.0);
    for k in (1..=mode).rev() {
        weight *= k as f64 * (1.0 - p) / ((n - k + 1) as f64 * p);
        sum += weight * values[k - 1];
        norm += weight;
    }
    weight = 1.0;
    for k in mode..n {
        weight *= (n - k) as f64 * p / ((k + 1) as f64 * (1.0 - p));
        sum += weight * values[k + 1];
        norm += weight;
    }
    sum / norm
}
