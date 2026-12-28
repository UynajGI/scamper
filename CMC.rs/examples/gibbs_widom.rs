//! Frozen R16 prefix with a read-only independent observation stream.
use cmc_rs::particle::{
    gibbs::GibbsEnsemble, CutoffTreatment, LennardJones, OrthorhombicCell, PairPotential,
    ParticleConfiguration, ParticleError, SimulationCell,
};
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde_json::json;
const T: f64 = 0.91;
const WARM: usize = 81920;
const PROBES: usize = 512;
fn cubic(n: usize, v: f64) -> Result<ParticleConfiguration<3>, ParticleError> {
    let l = v.cbrt();
    let positions = (0..n.pow(3))
        .map(|i| [i % n, i / n % n, i / (n * n)].map(|k| (k as f64 + 0.5) * l / n as f64))
        .collect();
    ParticleConfiguration::new(positions, vec![0; n.pow(3)], OrthorhombicCell::new([l; 3])?)
}
fn potential() -> Result<LennardJones, ParticleError> {
    LennardJones::with_treatment(1., 1., 2.5, CutoffTreatment::ShiftedPotential)
}
fn factor(v: f64, n: usize, w: f64) -> f64 {
    v / (n + 1) as f64 * w
}
fn weight(c: &ParticleConfiguration<3>, lj: &LennardJones, x: [f64; 3]) -> f64 {
    let du: f64 = c
        .positions()
        .iter()
        .map(|p| lj.energy(0, 0, c.cell().distance_squared(&x, p)))
        .sum();
    (-du / T).exp()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let seed: u64 = std::env::args().nth(1).ok_or("expected seed")?.parse()?;
    if !(1700000..1700008).contains(&seed) {
        return Err("outside frozen seeds".into());
    }
    let v = 125. / if seed % 4 < 2 { 0.625 } else { 0.42 };
    let mut initial = [cubic(5, v)?, cubic(4, 945. - v)?];
    if seed % 2 == 1 {
        initial.swap(0, 1)
    }
    let mut e = GibbsEnsemble::new(initial, potential()?, 1. / T, 0.15, 0.08)?;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut obs = Xoshiro256PlusPlus::seed_from_u64(seed ^ 0x5749444f4d000000);
    let trials = std::num::NonZeroUsize::new(4).expect("four trials");
    for i in 0..WARM + 32768 {
        e.translate(&mut rng);
        for _ in 0..16 {
            e.attempt_biased_transfer(trials, &mut rng);
        }
        e.attempt_volume_exchange(&mut rng);
        if i < WARM || !(i - WARM).is_multiple_of(16) {
            continue;
        }
        let boxes = e.boxes().each_ref();
        let n = boxes.map(|b| b.len());
        let v = boxes.map(|b| b.configuration().cell().volume());
        let mut a = [0.; 2];
        let mut peak = [0.; 2];
        for j in 0..2 {
            let c = boxes[j].configuration();
            let mut sum = 0.;
            let mut max = 0_f64;
            for _ in 0..PROBES {
                let x = c.cell().lengths().map(|l| obs.random::<f64>() * l);
                let w = weight(c, e.potential(), x);
                sum += w;
                max = max.max(w);
            }
            a[j] = factor(v[j], n[j], sum / PROBES as f64);
            peak[j] = factor(v[j], n[j], max / PROBES as f64);
            if !a[j].is_finite() {
                return Err("invalid insertion factor".into());
            }
        }
        println!(
            "{}",
            json!({"seed":seed,"step":i-WARM,"n":n,"v":v,"a":a,"peak":peak})
        );
    }
    for b in e.boxes() {
        b.validate(e.potential())?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ideal_boundary() {
        // One particle, volumes 1 and 3. Occupancies are Bernoulli(V/4).
        for v in [1., 3.] {
            let p = v / 4.;
            let mean = (1. - p) * factor(v, 0, 1.) + p * factor(v, 1, 1.);
            assert_eq!(mean, 2. * (1. - (1. - p) * (1. - p)));
        }
    }

    #[test]
    fn shifted_lj() {
        let c = cubic(1, 1000.).unwrap();
        let lj = potential().unwrap();
        let shift = 4. * (2.5_f64.powi(-12) - 2.5_f64.powi(-6));
        assert!((weight(&c, &lj, [6., 5., 5.]) - (shift / T).exp()).abs() < 1e-12);
        assert_eq!(weight(&c, &lj, [8., 5., 5.]), 1.);
        assert_eq!(weight(&c, &lj, [5., 5., 5.]), 0.);
    }
}
