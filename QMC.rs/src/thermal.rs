use crate::graph::{CsrGraph, EdgeSpec};
use crate::impurity::fermionic::local_matrix_trace::{LocalOperator, LocalOperatorKind};
use crate::impurity::fermionic::{BathLevel, SiamModel};
use crate::lattice::local_space::{LocalHilbertSpace, ParticleStatistics};
use carlo_rs::topology::Topology;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

mod adapters {
    pub(super) mod carlo;
}
mod chain;
mod sampling;
pub use sampling::{Archive, Comparison, Estimate, Provenance, Record, Sampling};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub solver: Solver,
    pub compatibility: Result<Plan, String>,
}

type Outcome<T> = Result<T, String>;
fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Hamiltonian {
    Hubbard {
        sites: usize,
        bonds: Vec<[usize; 2]>,
        hopping: f64,
        interaction: f64,
        mu: f64,
        beta: f64,
    },
    Siam {
        impurity_energy: f64,
        interaction: f64,
        beta: f64,
        bath: Vec<[f64; 2]>,
    },
}

pub trait Model {
    fn hamiltonian(&self) -> Outcome<Hamiltonian>;
}

impl Model for Hamiltonian {
    fn hamiltonian(&self) -> Outcome<Hamiltonian> {
        Ok(self.clone())
    }
}

impl Model for crate::fermion::HubbardModel {
    fn hamiltonian(&self) -> Outcome<Hamiltonian> {
        std::ops::Deref::deref(self).hamiltonian()
    }
}

impl Model for crate::fermion::hubbard::HubbardKernel {
    fn hamiltonian(&self) -> Outcome<Hamiltonian> {
        // The legacy hopping matrix assigns one amplitude per pair regardless of CSR weight.
        let mut bonds: Vec<_> = self
            .graph()
            .edges()
            .iter()
            .map(|e| [e.source, e.target])
            .collect();
        bonds.sort_unstable();
        if bonds.windows(2).any(|b| b[0] == b[1]) {
            return Err("ambiguous parallel edges in existing Hubbard kernel".into());
        }
        Ok(Hamiltonian::Hubbard {
            sites: self.site_count(),
            bonds,
            hopping: self.hopping(),
            interaction: self.interaction(),
            mu: self.chemical_potential(),
            beta: self.beta(),
        })
    }
}

impl Model for SiamModel {
    fn hamiltonian(&self) -> Outcome<Hamiltonian> {
        Ok(Hamiltonian::Siam {
            impurity_energy: self.impurity_energy(),
            interaction: self.interaction(),
            beta: self.beta(),
            bath: self.bath().iter().map(|x| [x.energy, x.coupling]).collect(),
        })
    }
}

impl LocalHilbertSpace for Hamiltonian {
    fn site_count(&self) -> usize {
        match self {
            Self::Hubbard { sites, .. } => *sites,
            Self::Siam { bath, .. } => 1 + bath.len(),
        }
    }
    fn statistics(&self) -> ParticleStatistics {
        ParticleStatistics::Fermion
    }
    fn dimension(&self, _: usize) -> usize {
        4
    }
}

impl Hamiltonian {
    pub fn hubbard(
        graph: &CsrGraph,
        hopping: f64,
        interaction: f64,
        mu: f64,
        beta: f64,
    ) -> Outcome<Self> {
        let mut bonds = Vec::with_capacity(graph.edges().len());
        for edge in graph.edges() {
            let pair = [edge.source, edge.target];
            if edge.weight == 2.0 {
                bonds.push(pair);
            } else if edge.weight != 1.0 {
                return Err(format!(
                    "unsupported Hubbard bond weight {} at {pair:?}",
                    edge.weight
                ));
            }
            bonds.push(pair);
        }
        Ok(Self::Hubbard {
            sites: graph.site_count(),
            bonds,
            hopping,
            interaction,
            mu,
            beta,
        })
    }

    pub fn from_topology(
        topology: &Topology,
        hopping: f64,
        interaction: f64,
        mu: f64,
        beta: f64,
    ) -> Outcome<Self> {
        if let Some(e) = topology.edges.iter().find(|e| e.directed || e.from == e.to) {
            return Err(format!(
                "Hubbard hopping requires undirected non-loop edges: {}",
                e.kind
            ));
        }
        Ok(Self::Hubbard {
            sites: topology.sites.len(),
            bonds: topology.edges.iter().map(|e| [e.from, e.to]).collect(),
            hopping,
            interaction,
            mu,
            beta,
        })
    }

    pub fn beta(&self) -> f64 {
        match self {
            Self::Hubbard { beta, .. } | Self::Siam { beta, .. } => *beta,
        }
    }
    pub fn interaction(&self) -> f64 {
        match self {
            Self::Hubbard { interaction, .. } | Self::Siam { interaction, .. } => *interaction,
        }
    }

    pub(crate) fn graph(&self) -> Outcome<(CsrGraph, f64)> {
        let Self::Hubbard {
            sites,
            bonds,
            hopping,
            ..
        } = self
        else {
            return Err("SIAM has no lattice hopping graph".into());
        };
        // The one-body matrix assigns each pair once, so repeated periodic bonds scale t.
        let mut pairs = BTreeMap::new();
        for &[i, j] in bonds {
            *pairs.entry((i.min(j), i.max(j))).or_insert(0usize) += 1;
        }
        let multiplicity = pairs.values().next().copied().unwrap_or(1);
        if let Some((pair, _)) = pairs.iter().find(|(_, m)| **m != multiplicity) {
            return Err(format!("nonuniform bond multiplicity at {pair:?}"));
        }
        let graph =
            CsrGraph::from_edges(*sites, pairs.into_keys().map(|(i, j)| EdgeSpec::new(i, j)))
                .map_err(text)?;
        Ok((graph, *hopping * multiplicity as f64))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Solver {
    Dqmc { slices: usize },
    CtInt { proposals: usize },
    CtAux { k: f64, proposals: usize },
    CtHyb { proposals: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Update {
    AuxiliaryField,
    InteractionVertex,
    AuxiliaryVertex,
    Segment,
}

impl Solver {
    pub fn update(self) -> Update {
        match self {
            Self::Dqmc { .. } => Update::AuxiliaryField,
            Self::CtInt { .. } => Update::InteractionVertex,
            Self::CtAux { .. } => Update::AuxiliaryVertex,
            Self::CtHyb { .. } => Update::Segment,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Grid {
    Points(Vec<f64>),
    BinEdges(Vec<f64>),
}

impl Grid {
    pub fn len(&self) -> usize {
        match self {
            Self::Points(t) => t.len(),
            Self::BinEdges(t) => t.len().saturating_sub(1),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn validate(&self, beta: f64, solver: Solver) -> Outcome<()> {
        let times = match self {
            Self::Points(t) => {
                if matches!(solver, Solver::CtHyb { .. }) {
                    return Err("CT-HYB requires bin boundaries for the connected estimator, not point coordinates".into());
                }
                if t.iter().any(|&x| x <= 0.0 || x >= beta) {
                    return Err("Green points must be strictly inside (0,beta)".into());
                }
                t
            }
            Self::BinEdges(t) => t,
        };
        if self.is_empty()
            || times.iter().any(|&x| !x.is_finite() || x < 0.0 || x > beta)
            || times.windows(2).any(|x| x[0] >= x[1])
        {
            return Err("expected strictly increasing finite coordinates in [0,beta] and at least one point or bin".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Parameters {
    pub solver: Solver,
    pub update: Update,
    pub effective_hopping: Option<f64>,
    pub effective_mu: Option<f64>,
    pub effective_impurity_energy: Option<f64>,
    pub delta_tau: Option<f64>,
    pub energy_shift_per_site: Option<f64>,
    pub convention: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sample {
    pub sign: f64,
    pub density: f64,
    pub double_occupancy: f64,
    pub energy_per_site: Option<f64>,
    pub green: Vec<f64>,
    pub measurement_times: Vec<f64>,
    pub raw_density: f64,
    pub raw_energy: Option<f64>,
    pub raw_double: f64,
    pub order: Option<usize>,
}

pub trait Observable {
    fn name(&self) -> &str;
    fn definition(&self) -> &str;
    fn check(
        &self,
        model: &Hamiltonian,
        parameters: &Parameters,
        grid: Option<&Grid>,
    ) -> Outcome<()>;
    fn measure(&self, sample: &Sample) -> Outcome<f64>;
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Origin {
    Sampled(String),
    Symmetry(String),
    Derived(String),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    pub error_sources: Vec<String>,
    pub representation: String,
    pub model: String,
    pub physical: Hamiltonian,
    pub parameters: Parameters,
    pub grid: Option<Grid>,
    pub observables: BTreeMap<String, Origin>,
}

pub struct Study {
    model: String,
    physical: Hamiltonian,
    grid: Option<Grid>,
    custom: Vec<Box<dyn Observable>>,
}

impl Study {
    pub fn new(name: impl Into<String>, model: &impl Model) -> Outcome<Self> {
        let model_name = name.into();
        if model_name.trim().is_empty() {
            return Err("model name cannot be empty".into());
        }
        Ok(Self {
            model: model_name,
            physical: model.hamiltonian()?,
            grid: None,
            custom: Vec::new(),
        })
    }
    pub fn green(mut self, grid: Grid) -> Self {
        self.grid = Some(grid);
        self
    }
    pub fn observe(mut self, observable: impl Observable + 'static) -> Self {
        self.custom.push(Box::new(observable));
        self
    }
    pub fn candidates(
        &self,
        solvers: impl IntoIterator<Item = Solver>,
        backend: &str,
    ) -> Vec<Candidate> {
        solvers
            .into_iter()
            .map(|solver| Candidate {
                solver,
                compatibility: self.plan_on(solver, solver.update(), backend),
            })
            .collect()
    }

    pub fn compatibility(&self, solver: Solver, update: Update) -> Outcome<Plan> {
        self.plan_on(solver, update, "cpu")
    }

    pub fn plan_on(&self, solver: Solver, update: Update, backend: &str) -> Outcome<Plan> {
        if backend != "cpu" {
            return Err(format!("{solver:?} thermal update and measurement support cpu/f64 only, requested {backend}"));
        }
        if update != solver.update() {
            return Err(format!(
                "{solver:?} requires {:?}, got {update:?}",
                solver.update()
            ));
        }
        let physical = &self.physical;
        let beta = physical.beta();
        let u = physical.interaction();
        let n = physical.site_count();
        Self::validate_interaction(solver, beta, u, n)?;
        if let Solver::CtAux { k, .. } = solver {
            let volume = if matches!(physical, Hamiltonian::Siam { .. }) {
                1
            } else {
                n
            };
            Self::validate_aux_coupling(k, u, beta, volume)?;
        }
        let mut params = Parameters {
            solver,
            update,
            effective_hopping: None,
            effective_mu: None,
            effective_impurity_energy: None,
            delta_tau: None,
            energy_shift_per_site: None,
            convention: String::new(),
        };
        let mut observables = BTreeMap::new();
        let mut density =
            Origin::Sampled("sum over spins of the equal-time occupation per site".into());
        let mut double = Origin::Sampled("on-site double occupation per site".into());
        Self::configure_sweeps(&mut params, beta, u, n)?;
        match physical {
            Hamiltonian::Hubbard { mu, .. } => {
                self.configure_hubbard(*mu, u, &mut params, &mut observables, &mut density)?;
            }
            Hamiltonian::Siam {
                impurity_energy,
                bath,
                ..
            } => {
                self.configure_siam(
                    *impurity_energy,
                    bath,
                    &mut params,
                    &mut observables,
                    &mut double,
                )?;
            }
        }
        if matches!(solver, Solver::CtInt { .. }) {
            double = Origin::Derived(
                "-order/(beta U N_interacting), sign applied once in paired ratio".into(),
            )
        }
        observables.insert("density".into(), density);
        observables.insert("double_occupancy".into(), double);
        self.register_custom(&params, &mut observables)?;
        Ok(self.assemble_plan(params, observables))
    }

    fn validate_interaction(solver: Solver, beta: f64, u: f64, n: usize) -> Outcome<()> {
        if !beta.is_finite() || beta <= 0.0 || !u.is_finite() || u < 0.0 || n == 0 {
            return Err("require finite beta > 0, U >= 0 and nonempty system".into());
        }
        if matches!(solver, Solver::CtAux { .. } | Solver::CtInt { .. }) && u == 0.0 {
            return Err("CT-INT and CT-AUX require U > 0".into());
        }
        Ok(())
    }

    fn validate_aux_coupling(k: f64, u: f64, beta: f64, volume: usize) -> Outcome<()> {
        let gamma = (1.0 + 0.5 * u * beta * volume as f64 / k).acosh();
        if !k.is_finite() || k <= 0.0 || !gamma.exp().is_finite() || gamma == 0.0 {
            return Err(
                "CT-AUX requires positive finite K and representable nonzero coupling".into(),
            );
        }
        Ok(())
    }

    fn configure_sweeps(params: &mut Parameters, beta: f64, u: f64, n: usize) -> Outcome<()> {
        let scale = match params.solver {
            Solver::Dqmc { slices } => {
                let dt = beta / slices as f64;
                if slices < 2 || dt <= 0.0 || !(0.5 * dt * u).exp().acosh().exp().is_finite() {
                    return Err("DQMC requires at least two representable Trotter slices".into());
                }
                params.delta_tau = Some(dt);
                slices
            }
            Solver::CtAux { proposals, .. }
            | Solver::CtHyb { proposals }
            | Solver::CtInt { proposals } => {
                if proposals == 0 {
                    return Err("proposals per sweep must be positive".into());
                }
                1
            }
        };
        n.checked_mul(n)
            .and_then(|v| v.checked_mul(scale))
            .and_then(|v| v.checked_mul(8))
            .filter(|&v| v <= isize::MAX as usize)
            .ok_or("matrix storage overflow")?;
        Ok(())
    }

    fn configure_hubbard(
        &self,
        mu: f64,
        u: f64,
        params: &mut Parameters,
        observables: &mut BTreeMap<String, Origin>,
        density: &mut Origin,
    ) -> Outcome<()> {
        let solver = params.solver;
        if matches!(solver, Solver::CtHyb { .. }) {
            return Err("segment CT-HYB requires a SIAM bath".into());
        }
        if self.grid.is_some() {
            return Err("impurity Green measurement requires SIAM".into());
        }
        let (graph, t) = self.physical.graph()?;
        let unshifted = matches!(solver, Solver::CtInt { .. });
        let effective_mu = if unshifted { mu + u / 2.0 } else { mu };
        if !effective_mu.is_finite() || !t.is_finite() {
            return Err("nonfinite effective hopping or chemical potential".into());
        }
        params.effective_hopping = Some(t);
        params.effective_mu = Some(effective_mu);
        params.energy_shift_per_site = Some(if unshifted { u / 4.0 } else { 0.0 });
        params.convention = if unshifted {
            "U n_up n_down, mu'=mu+U/2, E=K_raw/N+U/4"
        } else {
            "U(n_up-1/2)(n_down-1/2), E=K_raw/N including -mu n"
        }
        .into();
        if matches!(solver, Solver::Dqmc { .. }) && mu == 0.0 && bipartite(&graph) {
            *density = Origin::Symmetry("mu=0, bipartite spin-balanced hopping: n=1".into());
        }
        observables.insert(
            "energy_per_site".into(),
            Origin::Derived(params.convention.clone()),
        );
        Ok(())
    }

    fn configure_siam(
        &self,
        impurity_energy: f64,
        bath: &[[f64; 2]],
        params: &mut Parameters,
        observables: &mut BTreeMap<String, Origin>,
        double: &mut Origin,
    ) -> Outcome<()> {
        let solver = params.solver;
        let beta = self.physical.beta();
        let u = self.physical.interaction();
        if matches!(solver, Solver::Dqmc { .. }) {
            return Err("lattice DQMC cannot represent the impurity bath".into());
        }
        if !bath.iter().flatten().all(|v| v.is_finite()) || !bath.iter().any(|x| x[1] != 0.0) {
            return Err("SIAM requires a finite bath with nonzero hybridization".into());
        }
        SiamModel::validate_parameters(impurity_energy, u, beta).map_err(text)?;
        let aux = matches!(solver, Solver::CtAux { .. });
        let energy = if aux {
            impurity_energy + u / 2.0
        } else {
            impurity_energy
        };
        if !energy.is_finite() {
            return Err("nonfinite impurity energy".into());
        }
        params.effective_impurity_energy = Some(energy);
        params.convention = if aux {
            "bath and impurity levels relative to mu, epsilon'=epsilon+U/2 internally, G=-G_paper"
        } else {
            "bath and impurity levels relative to mu, unshifted U, no lattice energy"
        }
        .into();
        if aux {
            *double = Origin::Derived("(K-order)/(beta U) + n/2".into());
        }
        if let Some(grid) = &self.grid {
            grid.validate(beta, solver)?;
            for i in 0..grid.len() {
                observables.insert(
                    format!("green[{i}]"),
                    Origin::Sampled(
                        "-<T d_up(tau) d_up^dag(0)>, per spin, grid as specified".into(),
                    ),
                );
            }
        }
        Ok(())
    }

    fn register_custom(
        &self,
        params: &Parameters,
        observables: &mut BTreeMap<String, Origin>,
    ) -> Outcome<()> {
        for obs in &self.custom {
            if obs.name().trim().is_empty()
                || obs.definition().trim().is_empty()
                || obs.name().starts_with("green[")
                || matches!(
                    obs.name(),
                    "energy_per_site" | "order" | "sign" | "acceptance"
                )
                || observables.contains_key(obs.name())
            {
                return Err(format!(
                    "empty or duplicate observable definition: {}",
                    obs.name()
                ));
            }
            obs.check(&self.physical, params, self.grid.as_ref())
                .map_err(|e| format!("{}: {e}", obs.name()))?;
            observables.insert(obs.name().into(), Origin::Derived(obs.definition().into()));
        }
        Ok(())
    }

    fn assemble_plan(&self, params: Parameters, observables: BTreeMap<String, Origin>) -> Plan {
        let mut error_sources = vec!["finite correlated samples, paired-bin jackknife".into()];
        if params.delta_tau.is_some() {
            error_sources
                .push("finite Trotter step, systematic error not included in sampling error".into())
        }
        if matches!(self.grid, Some(Grid::BinEdges(_))) {
            error_sources.push("uniform random quadrature in each interval".into())
        }
        Plan {
            error_sources,
            representation: "fermion Fock basis |0>, |up>, |down>, |up down>, grand canonical"
                .into(),
            model: self.model.clone(),
            physical: self.physical.clone(),
            parameters: params,
            grid: self.grid.clone(),
            observables,
        }
    }
}

impl Plan {
    pub fn green_operators(&self, tau: f64) -> Outcome<[LocalOperator; 2]> {
        if self.grid.is_none() || !tau.is_finite() || tau <= 0.0 || tau >= self.physical.beta() {
            return Err("expected interior impurity Green time".into());
        }
        Ok([
            LocalOperator {
                tau,
                flavour: 0,
                kind: LocalOperatorKind::Annihilate,
            },
            LocalOperator {
                tau: 0.0,
                flavour: 0,
                kind: LocalOperatorKind::Create,
            },
        ])
    }
}

fn bipartite(graph: &CsrGraph) -> bool {
    let mut colors = vec![0i8; graph.site_count()];
    for root in 0..colors.len() {
        if colors[root] != 0 {
            continue;
        }
        colors[root] = 1;
        let mut stack = vec![root];
        while let Some(i) = stack.pop() {
            for edge in graph.neighbors(i) {
                let j = edge.site;
                if colors[j] == colors[i] {
                    return false;
                }
                if colors[j] == 0 {
                    colors[j] = -colors[i];
                    stack.push(j)
                }
            }
        }
    }
    true
}
