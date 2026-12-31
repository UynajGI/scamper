use qmc_rs::quantum::{
    scan_to, Axis, Boundary, Identity, JointPotential, Model, Operator, PimcConfig, ScanPoint,
    Site, System, ThermalScan,
};
use std::path::Path;

struct Springs(f64);

impl JointPotential for Springs {
    fn value(&self, x: &[f64]) -> f64 {
        0.5 * (x[0].powi(2) + 1.3 * x[1].powi(2) + self.0 * (x[0] - x[1]).powi(2))
    }

    fn identity(&self) -> Identity {
        let mut id = Identity::new("coupled springs", "1");
        id.parameters = [
            ("left".into(), 1.0),
            ("right".into(), 1.3),
            ("spring".into(), self.0),
        ]
        .into();
        id
    }
}

fn oscillators(root: &Path, samples: usize) -> Result<(), String> {
    let axes = vec![
        Axis::new("A", "length", 1.0, Boundary::Open),
        Axis::new("B", "length", 2.0, Boundary::Open),
    ];
    let systems = [0.0, 0.35].map(|k| System::new(axes.clone(), Springs(k)));
    let config = PimcConfig {
        beta: 2.0,
        beads: 32,
        local_step: 0.35,
        global_step: 1.0,
        warmup: 1000,
        stride: 2,
        seed: 37585,
        chain: 0,
    };
    let points = systems.each_ref().map(|system| ScanPoint {
        system,
        config,
        initial: &[0.0, 0.0],
    });
    for (k, chain) in [0.0, 0.35]
        .into_iter()
        .zip(scan_to(&points, samples, root)?)
    {
        for (key, value) in chain.report()? {
            println!(
                "spring={k} observable={key} mean={} stderr={:?} ess={:?}",
                value.mean, value.stderr, value.ess
            );
        }
    }
    Ok(())
}

fn light_matter(cutoff: usize) -> Model {
    let omega: f64 = 1.2;
    let coupling = 0.4;
    let excited = Operator::matrix_unit(0, 1, 1);
    let transition = Operator::matrix_unit(0, 0, 1);
    let dipole = transition.clone() + transition.dagger() + 0.2 * excited.clone();
    let q = Operator::position(1) * (1.0 / omega.sqrt());
    let photons = Operator::number(1);
    let h = excited.clone()
        + omega * (photons.clone() + Operator::scalar(0.5))
        + (-omega * coupling) * q.clone() * dipole.clone()
        + (0.5 * coupling * coupling) * dipole.clone() * dipole;
    Model {
        axes: vec![],
        sites: vec![Site::finite("electronic", 2), Site::boson("photon", cutoff)],
        hamiltonian: h,
        observables: vec![
            ("excited".into(), excited),
            ("photons".into(), photons),
            ("q".into(), q),
            (
                "q2".into(),
                Operator::projected_position_squared(1) * (1.0 / omega),
            ),
        ],
    }
}

fn spectra(root: &Path) -> Result<(), String> {
    let betas = [1.0, 3.0];
    let mut previous: Option<Vec<f64>> = None;
    for cutoff in [4, 8, 16, 32] {
        let model = light_matter(cutoff);
        let path = root.join(format!("electronic-photon-{cutoff}.json"));
        let mut scan = if path.try_exists().map_err(|e| e.to_string())? {
            ThermalScan::restore(&model, 128, &path)?
        } else {
            ThermalScan::new(&model, 128)?
        };
        let done = scan.results().len();
        if done > betas.len()
            || scan
                .results()
                .iter()
                .zip(betas)
                .any(|(state, beta)| state.beta != beta)
        {
            return Err("temperature grid changed".into());
        }
        if done < betas.len() {
            scan.append(&model, &betas[done..])?;
            scan.save(&path)?;
        }
        for (i, result) in scan.results().iter().enumerate() {
            let delta = previous.as_ref().map(|v| result.energy - v[i]);
            let q = result.observables["q"].re;
            let variance = result.observables["q2"].re - q * q;
            println!("max_occupation={cutoff} beta={} energy={} cutoff_difference={delta:?} excited={} photons={} var_q={variance}",result.beta,result.energy,result.observables["excited"].re,result.observables["photons"].re);
        }
        previous = Some(scan.results().iter().map(|r| r.energy).collect());
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let root = args
        .next()
        .ok_or("usage: quantum-matter ARCHIVE_DIR TOTAL_SAMPLES")?;
    let total: usize = args
        .next()
        .ok_or("missing sample count")?
        .parse()
        .map_err(|_| "invalid sample count")?;
    if total < 8 || args.next().is_some() {
        return Err("expected directory and at least 8 samples".into());
    }
    oscillators(Path::new(&root), total)?;
    spectra(Path::new(&root))
}
