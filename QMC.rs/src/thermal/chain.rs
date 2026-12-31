use super::*;
use crate::fermion::hubbard::HubbardKernel;
use crate::fermion::{CtintLatticeSampler, DqmcSampler, HubbardModel, LatticeAuxSampler};
use crate::impurity::fermionic::{CauxSampler, CthybSampler, CtiSampler};
use rand::distr::{Distribution, Open01};
use rand_xoshiro::Xoshiro256PlusPlus as Rng;

pub(super) enum Chain {
    Dqmc(Box<DqmcSampler>),
    Int(CtintLatticeSampler<Box<HubbardKernel>>),
    Aux(LatticeAuxSampler<Box<HubbardKernel>>),
    ImpurityInt(Box<CtiSampler>),
    ImpurityAux(Box<CauxSampler>),
    Hyb(Box<CthybSampler>),
}

impl Chain {
    pub(super) fn new(plan: &Plan, rng: &mut Rng) -> Outcome<Self> {
        let p = &plan.parameters;
        let beta = plan.physical.beta();
        let u = plan.physical.interaction();
        match &plan.physical {
            Hamiltonian::Hubbard { .. } => {
                let (graph, t) = plan.physical.graph()?;
                let mu = p.effective_mu.ok_or("missing lattice chemical potential")?;
                if let Solver::Dqmc { slices } = p.solver {
                    let model = HubbardModel::new(graph, t, u, mu, beta, slices)?;
                    let sampler =
                        DqmcSampler::with_stabilization(model, rng, true).map_err(text)?;
                    return Ok(Self::Dqmc(Box::new(sampler)));
                }
                let kernel = Box::new(HubbardKernel::new(graph, t, u, mu, beta)?);
                match p.solver {
                    Solver::CtInt { proposals } => {
                        Ok(Self::Int(CtintLatticeSampler::new(kernel, proposals)?))
                    }
                    Solver::CtAux { k, proposals } => {
                        Ok(Self::Aux(LatticeAuxSampler::new(kernel, k, proposals)?))
                    }
                    _ => Err("unsupported continuous lattice solver".into()),
                }
            }
            Hamiltonian::Siam {
                impurity_energy,
                bath,
                ..
            } => {
                let levels = bath
                    .iter()
                    .map(|&[energy, coupling]| BathLevel::new(energy, coupling))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(text)?;
                let model = SiamModel::new(*impurity_energy, u, beta, levels).map_err(text)?;
                Self::impurity(model, p)
            }
        }
    }

    fn impurity(model: SiamModel, p: &Parameters) -> Outcome<Self> {
        match p.solver {
            Solver::CtInt { proposals } => Ok(Self::ImpurityInt(Box::new(
                CtiSampler::new(model, proposals).map_err(text)?,
            ))),
            Solver::CtAux { k, proposals } => {
                let aux = CauxSampler::new(&model, k, proposals).map_err(text)?;
                if Some(aux.model().impurity_energy()) != p.effective_impurity_energy {
                    return Err("CT-AUX impurity shift mismatch".into());
                }
                Ok(Self::ImpurityAux(Box::new(aux)))
            }
            Solver::CtHyb { proposals } => Ok(Self::Hyb(Box::new(
                CthybSampler::new(model, proposals).map_err(text)?,
            ))),
            _ => Err("unsupported impurity solver".into()),
        }
    }

    pub(super) fn sweep(&mut self, rng: &mut Rng) -> (u64, u64) {
        macro_rules! update {
            ($s:expr) => {{
                let report = $s.sweep(rng);
                (report.accepted, report.proposed)
            }};
        }
        match self {
            Self::Dqmc(s) => update!(s),
            Self::Int(s) => update!(s),
            Self::Aux(s) => update!(s),
            Self::ImpurityInt(s) => update!(s),
            Self::ImpurityAux(s) => update!(s),
            Self::Hyb(s) => update!(s),
        }
    }

    fn measurement_times(grid: Option<&Grid>, rng: &mut Rng) -> Outcome<Vec<f64>> {
        Ok(match grid {
            None => Vec::new(),
            Some(Grid::Points(points)) => points.clone(),
            Some(Grid::BinEdges(edges)) => edges
                .windows(2)
                .map(|ab| {
                    let u: f64 = Open01.sample(rng);
                    let t = ab[0] + (ab[1] - ab[0]) * u;
                    if t <= ab[0] || t >= ab[1] {
                        return Err("Green interval cannot resolve an interior sample");
                    }
                    Ok(t)
                })
                .collect::<Result<Vec<_>, _>>()?,
        })
    }

    pub(super) fn measure(&self, plan: &Plan, rng: &mut Rng) -> Outcome<Sample> {
        let n = plan.physical.site_count() as f64;
        let times = Self::measurement_times(plan.grid.as_ref(), rng)?;
        let mut sample = self.measure_at(plan, n, times)?;
        if matches!(plan.observables.get("density"), Some(Origin::Symmetry(_))) {
            sample.density = 1.0;
        }
        if sample.sign.abs() != 1.0
            || !sample.raw_density.is_finite()
            || !sample.raw_double.is_finite()
            || sample.raw_energy.is_some_and(|v| !v.is_finite())
        {
            return Err("singular or nonfinite measurement".into());
        }
        Ok(sample)
    }

    fn hyb_green(s: &CthybSampler, grid: Option<&Grid>, times: &[f64]) -> Outcome<Vec<f64>> {
        match grid {
            Some(Grid::BinEdges(edges)) => s.green_bin_averages(edges, times).map_err(text),
            None => Ok(Vec::new()),
            Some(Grid::Points(_)) => Err("CT-HYB needs bin edges".into()),
        }
    }

    fn measure_at(&self, plan: &Plan, n: f64, times: Vec<f64>) -> Outcome<Sample> {
        Ok(match self {
            Self::Dqmc(s) => {
                let x = s.try_measure().map_err(text)?;
                Sample {
                    sign: x.sign,
                    density: x.density,
                    raw_density: x.density,
                    double_occupancy: x.double_occupancy,
                    raw_double: x.double_occupancy,
                    energy_per_site: Some(x.energy),
                    raw_energy: Some(x.energy * n),
                    order: None,
                    green: Vec::new(),
                    measurement_times: times,
                }
            }
            Self::Int(s) => {
                let x = s
                    .observables()
                    .ok_or("CT-INT singular lattice vertex matrix")?;
                let raw = s.double_occupancy();
                Sample {
                    sign: s.sign(),
                    density: x.particle_number / n,
                    raw_density: x.particle_number / n,
                    double_occupancy: -raw,
                    raw_double: raw,
                    energy_per_site: Some(x.energy / n + plan.physical.interaction() / 4.0),
                    raw_energy: Some(x.energy),
                    order: Some(s.order()),
                    green: Vec::new(),
                    measurement_times: times,
                }
            }
            Self::Aux(s) => {
                let x = s.observables().map_err(text)?;
                Sample {
                    sign: s.sign(),
                    density: x.density,
                    raw_density: x.density,
                    double_occupancy: x.double_occupancy,
                    raw_double: x.double_occupancy,
                    energy_per_site: Some(x.total_energy),
                    raw_energy: Some(x.total_energy * n),
                    order: Some(s.order()),
                    green: Vec::new(),
                    measurement_times: times,
                }
            }
            Self::ImpurityInt(s) => {
                let density = 2.0 * s.green_function_grid(&[0.0]).map_err(text)?[0];
                let raw = s.double_occupancy();
                Sample {
                    sign: s.sign(),
                    density,
                    raw_density: density,
                    double_occupancy: -raw,
                    raw_double: raw,
                    energy_per_site: None,
                    raw_energy: None,
                    order: Some(s.order()),
                    green: s.green_function_grid(&times).map_err(text)?,
                    measurement_times: times,
                }
            }
            Self::ImpurityAux(s) => {
                let density = s.density().map_err(text)?;
                let raw = s.interaction_energy();
                let green = s
                    .green_function_grid(&times)
                    .map_err(text)?
                    .into_iter()
                    .map(|g| -g)
                    .collect();
                Sample {
                    sign: s.sign(),
                    density,
                    raw_density: density,
                    double_occupancy: raw / plan.physical.interaction() + density / 2.0,
                    raw_double: raw,
                    energy_per_site: None,
                    raw_energy: None,
                    order: Some(s.order()),
                    green,
                    measurement_times: times,
                }
            }
            Self::Hyb(s) => {
                let green = Self::hyb_green(s, plan.grid.as_ref(), &times)?;
                Sample {
                    sign: s.sign(),
                    density: s.density(0) + s.density(1),
                    raw_density: s.density(0) + s.density(1),
                    double_occupancy: s.double_occupancy(),
                    raw_double: s.double_occupancy(),
                    energy_per_site: None,
                    raw_energy: None,
                    order: Some(s.order()),
                    green,
                    measurement_times: times,
                }
            }
        })
    }
}
