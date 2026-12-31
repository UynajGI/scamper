use qmc_rs::graph::CsrGraph;
use qmc_rs::thermal::{
    Archive, Grid, Hamiltonian, Model, Observable, Parameters, Sample, Sampling, Solver, Study,
};
use std::path::PathBuf;

struct HubbardRing {
    sites: usize,
    hopping: f64,
    interaction: f64,
    beta: f64,
}

impl Model for HubbardRing {
    fn hamiltonian(&self) -> Result<Hamiltonian, String> {
        let graph = CsrGraph::chain(self.sites, true).map_err(|e| e.to_string())?;
        Hamiltonian::hubbard(&graph, self.hopping, self.interaction, 0.0, self.beta)
    }
}

struct LocalMoment;

impl Observable for LocalMoment {
    fn name(&self) -> &str {
        "local_moment"
    }
    fn definition(&self) -> &str {
        "<(n_up - n_down)^2> = n - 2D per site"
    }
    fn check(&self, model: &Hamiltonian, _: &Parameters, _: Option<&Grid>) -> Result<(), String> {
        if !matches!(model, Hamiltonian::Hubbard { .. }) {
            return Err("requires lattice occupations".into());
        }
        Ok(())
    }
    fn measure(&self, s: &Sample) -> Result<f64, String> {
        Ok(s.density - 2.0 * s.double_occupancy)
    }
}

fn main() -> Result<(), String> {
    let output = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("provide a new output directory")?,
    );
    let model = HubbardRing {
        sites: 4,
        hopping: 1.0,
        interaction: 1.0,
        beta: 1.0,
    };
    let study = Study::new("half-filled ring", &model)?.observe(LocalMoment);
    let solvers = [
        Solver::Dqmc { slices: 16 },
        Solver::CtAux {
            k: 1.0,
            proposals: 8,
        },
    ];
    for candidate in study.candidates(solvers, "cpu") {
        println!("{:?}", candidate.compatibility?);
    }
    std::fs::create_dir(&output).map_err(|e| e.to_string())?;
    let points = solvers.into_iter().zip([17, 23]).map(|(solver, seed)| {
        (
            &study,
            solver,
            Sampling {
                seed,
                warmup: 128,
                bins: 32,
                bin_size: 64,
            },
        )
    });
    let archives = Study::scan(points)?;
    let paths = [output.join("dqmc.json"), output.join("ctaux.json")];
    for (archive, path) in archives.iter().zip(&paths) {
        archive.save(path)?;
    }
    let dqmc = Archive::load(&paths[0])?;
    let ctaux = Archive::load(&paths[1])?;
    for name in ["local_moment", "double_occupancy", "energy_per_site"] {
        let comparison = dqmc.compare(&ctaux, name)?;
        println!(
            "{name}: DQMC - CT-AUX = {} +/- {} (sampling), dt = {:?}",
            comparison.difference, comparison.independent_error, comparison.delta_tau
        );
    }
    Ok(())
}
