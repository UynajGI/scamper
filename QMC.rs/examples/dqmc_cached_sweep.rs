use qmc_rs::capabilities::determinant::{DeterminantPath, MatrixError};
use qmc_rs::fermion::dqmc::{stabilized_configuration, DqmcSampler, ThermalDqmcSampler};
use qmc_rs::fermion::HubbardModel;
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn model(beta: f64, interaction: f64, slices: usize) -> HubbardModel {
    let graph = CsrGraph::square(8, 8, true).expect("8x8 periodic torus");
    HubbardModel::new(graph, 1.0, interaction, 0.0, beta, slices).expect("half-filled model")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let interaction = std::env::var("DQMC_DIAGNOSTIC_U")
        .map_or(Ok(1.0), |value| value.parse::<f64>())
        .expect("numeric DQMC_DIAGNOSTIC_U");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xA11CE);
    let model = model(32.0, interaction, 1024);
    let mut initial = rng.clone();
    let mut sampler = match DqmcSampler::with_update_path(
        model.clone(),
        &mut rng,
        DeterminantPath::Cached,
        8,
        true,
    ) {
        Ok(sampler) => sampler,
        Err(error @ MatrixError::WeightOutOfRange { .. }) => {
            eprintln!("U={interaction} cached initialization rejected: {error}");
            let thermal = ThermalDqmcSampler::new(model.clone(), &mut initial)?;
            let reference = stabilized_configuration(&model, thermal.fields())?;
            let (sign, log_weight) = reference.sign_and_log_abs_weight();
            let (density, double) = reference.density_and_double_occupancy();
            let measured = thermal.measure();
            eprintln!(
                "fixed sign={sign} log_weight={log_weight} density={density} double={double}"
            );
            eprintln!("thermal initial {measured:?}");
            assert_eq!(sign, measured.sign);
            assert!((density - measured.density).abs() < 1e-8);
            assert!((double - measured.double_occupancy).abs() < 1e-8);
            assert!((log_weight - measured.log_abs_weight).abs() < 1e-8);
            return Ok(());
        }
        Err(error) => return Err(error.into()),
    };
    eprintln!(
        "U={interaction}: legacy initial {:?}",
        sampler.try_measure()?
    );
    let start = std::time::Instant::now();
    let sweep = sampler.sweep(&mut rng);
    eprintln!(
        "U={interaction}: legacy first sweep {sweep:?}, {:?}, {:?}, elapsed {:?}",
        sampler.try_measure()?,
        sampler.counters(),
        start.elapsed()
    );
    Ok(())
}
