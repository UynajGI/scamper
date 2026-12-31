use super::{Fields, Outcome};
use crate::lattice::graph::{Bond, BondType, CsrLattice};
use carlo_rs::topology::{Lattice, Topology};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Coefficient {
    Constant(f64),
    Parameter(String),
}

/// Table entries are energies before multiplication by `coefficient`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Term {
    Exchange {
        kind: String,
        coefficient: Coefficient,
    },
    Pair {
        kind: String,
        coefficient: Coefficient,
        table: Vec<Vec<f64>>,
    },
    Field {
        coefficient: Coefficient,
        #[serde(default)]
        sites: Vec<usize>,
    },
    Local {
        coefficient: Coefficient,
        table: Vec<f64>,
        #[serde(default)]
        sites: Vec<usize>,
    },
}

fn ising() -> Vec<f64> {
    vec![-1.0, 1.0]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Definition {
    pub lattice: Lattice,
    #[serde(default = "ising")]
    pub spins: Vec<f64>,
    pub terms: Vec<Term>,
}

struct Factor {
    coefficient: f64,
    table: Vec<f64>,
}

/// Configurations store zero-based indices into `spins()`. CSR edge IDs
/// index the original expanded edges, including their direction and winding.
pub struct Hamiltonian {
    topology: Topology,
    graph: CsrLattice,
    spins: Vec<f64>,
    factors: Vec<Factor>,
    bonds: Vec<Vec<usize>>,
    local: Vec<Vec<usize>>,
    pub(super) parameters: BTreeSet<String>,
}

impl Hamiltonian {
    /// Resolve exactly the named coefficients used by the definition.
    pub fn new(def: &Definition, parameters: &Fields) -> Outcome<Self> {
        let h = Self::compile(def, parameters)?;
        if let Some(key) = parameters.keys().find(|k| !h.parameters.contains(*k)) {
            return Err(format!("parameters.{key}: unused coefficient"));
        }
        Ok(h)
    }

    fn compile_lattice(def: &Definition) -> Outcome<(Topology, CsrLattice)> {
        let q = def.spins.len();
        if q < 2
            || def
                .spins
                .iter()
                .enumerate()
                .any(|(i, s)| !s.is_finite() || def.spins[..i].contains(s))
        {
            return Err("definition.spins: need at least two distinct finite values".into());
        }
        let topology = def
            .lattice
            .expand()
            .map_err(|e| format!("definition.lattice: {e}"))?;
        let n = topology.sites.len();
        if n == 0 {
            return Err("definition.lattice: no sites".into());
        }
        let edges = topology
            .edges
            .iter()
            .map(|e| Bond::new(e.from, e.to, BondType::Generic, 1.0))
            .collect();
        let graph = CsrLattice::try_from_edges(n, edges)?;
        Ok((topology, graph))
    }

    fn pair_table(
        def: &Definition,
        kind: &str,
        table: &[Vec<f64>],
        path: &str,
    ) -> Outcome<Vec<f64>> {
        let q = def.spins.len();
        if table.len() != q || table.iter().any(|r| r.len() != q) {
            return Err(format!("{path}.table: expected {q} by {q}"));
        }
        if def
            .lattice
            .bonds
            .iter()
            .any(|b| b.kind == kind && !b.directed)
            && (0..q).any(|i| (0..i).any(|j| table[i][j] != table[j][i]))
        {
            return Err(format!("{path}.table: undirected bonds require symmetry"));
        }
        Ok(table.iter().flatten().copied().collect())
    }

    fn index_local_term(
        local: &mut [Vec<usize>],
        sites: &[usize],
        index: usize,
        path: &str,
    ) -> Outcome<()> {
        if sites.is_empty() {
            for list in local {
                list.push(index);
            }
        } else {
            for &site in sites {
                if site >= local.len() || local[site].last() == Some(&index) {
                    return Err(format!("{path}.sites: repeated or invalid site {site}"));
                }
                local[site].push(index);
            }
        }
        Ok(())
    }

    fn compile_factor(
        coefficient: &Coefficient,
        table: Vec<f64>,
        parameters: &Fields,
        used: &mut BTreeSet<String>,
        path: &str,
    ) -> Outcome<Factor> {
        let coefficient = match coefficient {
            Coefficient::Constant(x) => *x,
            Coefficient::Parameter(key) => {
                if key.trim().is_empty() || key == "beta" || key == "passes" {
                    return Err(format!("{path}.coefficient: reserved or empty name {key}"));
                }
                used.insert(key.clone());
                parameters
                    .get(key)
                    .and_then(|x| x.as_f64())
                    .ok_or_else(|| format!("parameters.{key}: expected number for {path}"))?
            }
        };
        if table.iter().any(|x| !(x * coefficient).is_finite()) {
            return Err(format!("{path}: non-finite energy"));
        }
        Ok(Factor { coefficient, table })
    }

    pub(super) fn compile(def: &Definition, parameters: &Fields) -> Outcome<Self> {
        let (topology, graph) = Self::compile_lattice(def)?;
        let q = def.spins.len();
        let n = topology.sites.len();
        let mut kinds = BTreeMap::<&str, Vec<usize>>::new();
        let mut local = vec![Vec::new(); n];
        let mut used = BTreeSet::new();
        let mut factors = Vec::new();
        for (index, term) in def.terms.iter().enumerate() {
            let path = format!("definition.terms[{index}]");
            let (coefficient, table) = match term {
                Term::Exchange { kind, coefficient }
                | Term::Pair {
                    kind, coefficient, ..
                } => {
                    if !def.lattice.bonds.iter().any(|b| b.kind == *kind) {
                        return Err(format!("{path}.kind: unknown bond {kind}"));
                    }
                    kinds.entry(kind).or_default().push(index);
                    let table = if let Term::Pair { table, .. } = term {
                        Self::pair_table(def, kind, table, &path)?
                    } else {
                        def.spins
                            .iter()
                            .flat_map(|a| def.spins.iter().map(move |b| -a * b))
                            .collect()
                    };
                    (coefficient, table)
                }
                Term::Field { coefficient, sites }
                | Term::Local {
                    coefficient, sites, ..
                } => {
                    Self::index_local_term(&mut local, sites, index, &path)?;
                    let table = if let Term::Local { table, .. } = term {
                        if table.len() != q {
                            return Err(format!("{path}.table: expected {q} entries"));
                        }
                        table.clone()
                    } else {
                        def.spins.iter().map(|s| -s).collect()
                    };
                    (coefficient, table)
                }
            };
            factors.push(Self::compile_factor(
                coefficient,
                table,
                parameters,
                &mut used,
                &path,
            )?);
        }
        for bond in &def.lattice.bonds {
            if !kinds.contains_key(bond.kind.as_str()) {
                return Err(format!(
                    "definition.terms: missing interaction for {}",
                    bond.kind
                ));
            }
        }
        let bonds = topology
            .edges
            .iter()
            .map(|e| kinds[e.kind.as_str()].clone())
            .collect();
        Ok(Self {
            topology,
            graph,
            spins: def.spins.clone(),
            factors,
            bonds,
            local,
            parameters: used,
        })
    }

    pub fn topology(&self) -> &Topology {
        &self.topology
    }
    pub fn spins(&self) -> &[f64] {
        &self.spins
    }
    pub fn validate(&self, state: &[usize]) -> Outcome<()> {
        if state.len() != self.graph.n_sites || state.iter().any(|&x| x >= self.spins.len()) {
            return Err("invalid configuration length or spin index".into());
        }
        Ok(())
    }

    // Same factor order for the CPU sum and both operands of the GPU dot product.
    fn entries<'a>(&'a self, state: &'a [usize]) -> impl Iterator<Item = (f64, f64)> + 'a {
        let pair = self
            .topology
            .edges
            .iter()
            .zip(&self.bonds)
            .flat_map(move |(e, terms)| {
                let i = state[e.from] * self.spins.len() + state[e.to];
                self.entries_at(terms, i)
            });
        pair.chain(
            self.local
                .iter()
                .zip(state)
                .flat_map(move |(terms, &s)| self.entries_at(terms, s)),
        )
    }

    fn entries_at<'a>(
        &'a self,
        terms: &'a [usize],
        i: usize,
    ) -> impl Iterator<Item = (f64, f64)> + 'a {
        terms
            .iter()
            .map(move |&t| (self.factors[t].coefficient, self.factors[t].table[i]))
    }

    pub(super) fn weights(&self) -> Vec<f64> {
        self.bonds
            .iter()
            .chain(&self.local)
            .flatten()
            .map(|&t| self.factors[t].coefficient)
            .collect()
    }
    pub(super) fn features(&self, state: &[usize]) -> Vec<f64> {
        self.entries(state).map(|(_, value)| value).collect()
    }
    pub fn total_energy(&self, state: &[usize]) -> Outcome<f64> {
        self.validate(state)?;
        finite(self.entries(state).map(|(a, b)| a * b).sum())
    }
    pub fn delta_energy(&self, state: &[usize], site: usize, proposed: usize) -> Outcome<f64> {
        self.validate(state)?;
        if site >= state.len() || proposed >= self.spins.len() {
            return Err("invalid proposal".into());
        }
        self.delta(state, site, proposed)
    }
    pub(super) fn delta(&self, state: &[usize], site: usize, proposed: usize) -> Outcome<f64> {
        Self::sum_changes(self.changes(state, site, proposed).map(|change| change()))
    }

    // Keep the local subtotal first, then one subtotal per physical edge in CSR order.
    // Lazy evaluation lets MPI ranks skip arithmetic for slots owned by their peers.
    pub(super) fn changes<'a>(
        &'a self,
        state: &'a [usize],
        site: usize,
        proposed: usize,
    ) -> impl Iterator<Item = impl FnOnce() -> f64 + 'a> + 'a {
        let after = move |i: usize| if i == site { proposed } else { state[i] };
        let q = self.spins.len();
        let ids = self.graph.edge_ids(site);
        let local = std::iter::once((&self.local[site], state[site], proposed));
        let edges = ids.iter().enumerate().filter_map(move |(i, &id)| {
            // Only self-loops have two consecutive incidences with the same ID.
            if i > 0 && ids[i - 1] == id {
                return None;
            }
            let e = &self.topology.edges[id];
            Some((
                &self.bonds[id],
                state[e.from] * q + state[e.to],
                after(e.from) * q + after(e.to),
            ))
        });
        local.chain(edges).map(move |(terms, old, new)| {
            move || {
                terms
                    .iter()
                    .map(|&t| {
                        let f = &self.factors[t];
                        f.coefficient * f.table[new] - f.coefficient * f.table[old]
                    })
                    .sum()
            }
        })
    }

    pub(super) fn sum_changes(changes: impl Iterator<Item = f64>) -> Outcome<f64> {
        finite(changes.reduce(|a, b| a + b).unwrap_or(0.0))
    }
}

pub(super) fn finite(x: f64) -> Outcome<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err("non-finite classical result".into())
    }
}
