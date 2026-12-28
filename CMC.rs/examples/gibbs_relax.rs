mod gibbs_common;
use cmc_rs::particle::{
    CutoffTreatment, LennardJones, OrthorhombicCell, ParticleConfiguration, ParticleError,
};
use gibbs_common::{initial, snapshot, sweep, State};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use serde_json::json;
use std::io::{BufWriter, Write};

fn equal(orientation: usize) -> Result<State, ParticleError> {
    let length = 380_f64.cbrt();
    let lattice = |holes: [usize; 4]| {
        let positions = (0..80)
            .filter(|i| !holes.contains(i))
            .map(|i| {
                let [x, y, z] = [i % 4, i / 4 % 4, i / 16].map(|j| j as f64 + 0.5);
                [x * length / 4., y * length / 4., z * length / 5.]
            })
            .collect();
        ParticleConfiguration::new(positions, vec![0; 76], OrthorhombicCell::new([length; 3])?)
    };
    let mut boxes = [lattice([0, 26, 53, 79])?, lattice([3, 25, 54, 76])?];
    boxes.swap(0, orientation);
    let potential = LennardJones::with_treatment(1., 1., 2.5, CutoffTreatment::ShiftedPotential)?;
    State::new(boxes, potential, 1. / 0.91, 0.15, 0.08)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let seed: u64 = args.next().ok_or("missing seed")?.parse()?;
    let orientation = (seed % 2) as usize;
    let start = args.next().ok_or("missing start")?;
    let mut state = match (start.as_str(), args.next()) {
        ("equal", None) => equal(orientation)?,
        ("separated", None) => initial(orientation)?,
        _ => return Err("expected SEED equal|separated".into()),
    };
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut out = BufWriter::new(std::io::stdout().lock());
    let header =
        json!({"seed":seed,"start":start,"warmup":81920,"steps":196608,"initial":snapshot(&state)});
    writeln!(out, "{header}")?;
    for step in 0..81920 + 196608 {
        sweep(&mut state, &mut rng);
        let [(n, v), (m, w)] = snapshot(&state);
        writeln!(out, "[{step},[[{n},{v}],[{m},{w}]]]")?;
    }
    for system in state.boxes() {
        system.validate(state.potential())?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paired_starts_preserve_the_constraints() {
        for dense in [0, 1] {
            let control = initial(dense).unwrap();
            let fluid = equal(dense).unwrap();
            assert_eq!(snapshot(&control)[dense].0, 125);
            assert_eq!(snapshot(&fluid)[0], snapshot(&fluid)[1]);
            for (n, v) in snapshot(&fluid) {
                assert_eq!(n, 76);
                assert!((v - 380.).abs() < 1e-10);
            }
            assert_ne!(
                fluid.boxes()[0].configuration().positions(),
                fluid.boxes()[1].configuration().positions()
            );
            for system in fluid.boxes() {
                system.validate(fluid.potential()).unwrap();
            }
        }
    }
}
