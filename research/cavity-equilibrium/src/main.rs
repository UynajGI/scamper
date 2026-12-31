use qmc_rs::quantum::{
    scan_to, Axis, Boundary, Estimate, Identity, JointPotential, Observable, PimcConfig, ScanPoint,
    System,
};
use std::path::Path;

#[derive(Clone, Copy)]
struct Molecule {
    stiffness: f64,
    quartic: f64,
    curvature: f64,
    omega: f64,
    coupling: f64,
}

impl JointPotential for Molecule {
    fn value(&self, x: &[f64]) -> f64 {
        let (r, q) = (x[0], x[1]);
        let dipole = r + self.curvature * r * r;
        let molecular = 0.5 * self.stiffness * r * r + self.quartic * r.powi(4);
        molecular + 0.5 * (self.omega * q - self.coupling * dipole).powi(2)
    }

    fn identity(&self) -> Identity {
        let mut id = Identity::new("quartic molecule and mass-normalized mode", "1");
        id.parameters = [
            ("stiffness".into(), self.stiffness),
            ("quartic".into(), self.quartic),
            ("dipole_curvature".into(), self.curvature),
            ("omega".into(), self.omega),
            ("lambda".into(), self.coupling),
        ]
        .into();
        id
    }
}

struct Coordinate(usize);

impl Observable for Coordinate {
    fn value(&self, x: &[f64]) -> f64 {
        x[self.0]
    }
    fn identity(&self) -> Identity {
        Identity::new(format!("coordinate-{}", self.0), "1")
    }
}

fn system(model: Molecule, beads: usize) -> System {
    System::new(
        vec![
            Axis::new("R", "bohr", 1.5, Boundary::Open),
            Axis::new("q", "mass-normalized", 1.0, Boundary::Open),
        ],
        model,
    )
    .with_correlation("Rq", Coordinate(0), Coordinate(1), 0)
    .with_correlation("Rq_half", Coordinate(0), Coordinate(1), beads / 2)
}

fn field(x: Option<f64>) -> String {
    x.map_or_else(|| "NA".to_string(), |v| v.to_string())
}

fn run(root: &Path, total: usize, model: Molecule, beta: f64, point: u64) -> Result<(), String> {
    let mut previous: Option<Vec<Estimate>> = None;
    for (level, beads) in [16, 32, 64].into_iter().enumerate() {
        let sys = system(model, beads);
        let dt = beta / beads as f64;
        let config = PimcConfig {
            beta,
            beads,
            local_step: 1.4 * dt.sqrt(),
            global_step: 1.0,
            warmup: 1000,
            stride: 2,
            seed: 20391,
            chain: 3 * point + level as u64,
        };
        let grid = [ScanPoint {
            system: &sys,
            config,
            initial: &[0.0, 0.0],
        }];
        let chains = scan_to(&grid, total, root)?;
        let chain = &chains[0];
        let values = vec![
            chain.connected("x:R", "x:R", "x2:R")?,
            chain.connected("x:q", "x:q", "x2:q")?,
            chain.connected("x:R", "x:q", "Rq")?,
            chain.connected("x:R", "x:q", "Rq_half")?,
        ];
        for (j, name) in ["var_R", "var_q", "cov_Rq_zero", "cov_Rq_half_beta"]
            .iter()
            .enumerate()
        {
            let est = &values[j];
            let coarse = previous.as_ref().map(|p| &p[j]);
            let delta = coarse.map(|p| est.mean - p.mean);
            let delta_error = coarse.and_then(|p| Some(p.stderr?.hypot(est.stderr?)));
            println!(
                "{beta},{},{},{},{beads},{dt},{total},{name},{},{},{},{},{}",
                model.coupling,
                model.quartic,
                model.curvature,
                est.mean,
                field(est.stderr),
                field(est.ess),
                field(delta),
                field(delta_error)
            );
        }
        previous = Some(values);
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let root = args
        .next()
        .ok_or("usage: cavity-equilibrium ARCHIVE_DIR TOTAL_SAMPLES")?;
    let total: usize = args
        .next()
        .ok_or("missing sample count")?
        .parse()
        .map_err(|_| "invalid sample count")?;
    if total < 8 || args.next().is_some() {
        return Err("expected directory and at least 8 samples".into());
    }
    println!("beta,lambda,quartic,dipole_curvature,beads,dt,samples,observable,mean,stderr,ess,fine_minus_coarse,difference_stderr");
    let mut point = 0;
    for beta in [1.0, 3.0] {
        for (quartic, curvature) in [(0.0, 0.0), (0.12, 0.2)] {
            for coupling in [0.0, 0.4, 0.8] {
                let model = Molecule {
                    stiffness: 1.0,
                    quartic,
                    curvature,
                    omega: 1.2,
                    coupling,
                };
                run(Path::new(&root), total, model, beta, point)?;
                point += 1;
            }
        }
    }
    Ok(())
}
