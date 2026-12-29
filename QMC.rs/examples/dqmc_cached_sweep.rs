use qmc_rs::capabilities::determinant::DeterminantPath;
use qmc_rs::fermion::dqmc::DqmcSampler;
use qmc_rs::fermion::HubbardModel;
use qmc_rs::graph::CsrGraph;
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn model(beta: f64, interaction: f64, slices: usize) -> HubbardModel {
    let graph = CsrGraph::square(8, 8, true).expect("8x8 periodic torus");
    HubbardModel::new(graph, 1.0, interaction, 0.0, beta, slices).expect("half-filled model")
}

fn main() {
    let interaction = std::env::var("DQMC_DIAGNOSTIC_U")
        .map_or(Ok(1.0), |value| value.parse::<f64>())
        .expect("numeric DQMC_DIAGNOSTIC_U");
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xA11CE);
    let mut sampler = DqmcSampler::with_update_path(
        model(32.0, interaction, 1024),
        &mut rng,
        DeterminantPath::Cached,
        8,
        true,
    )
    .expect("legacy sampler initialization");
    eprintln!("U={interaction}: legacy initial {:?}", sampler.measure());
    let start = std::time::Instant::now();
    let sweep = sampler.sweep(&mut rng);
    eprintln!(
        "U={interaction}: legacy first sweep {sweep:?}, {:?}, {:?}, elapsed {:?}",
        sampler.measure(),
        sampler.counters(),
        start.elapsed()
    );
}
