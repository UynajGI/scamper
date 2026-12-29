//! R17 trajectory replay with independent direct pair sums at fixed fractions.
use cmc_rs::particle::{
    gibbs::GibbsEnsemble, CutoffTreatment, LennardJones, OrthorhombicCell, ParticleConfiguration,
    ParticleError, SimulationCell,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use serde_json::json;
const T: f64 = 0.91;
const A: f64 = 125.;
const V: f64 = 945.;
const RC: f64 = 2.5;
const WARM: usize = 81920;
const GRID: usize = 2780;

fn cubic(n: usize, v: f64) -> Result<ParticleConfiguration<3>, ParticleError> {
    let l = v.cbrt();
    let positions = (0..n.pow(3))
        .map(|i| [i % n, i / n % n, i / (n * n)].map(|k| (k as f64 + 0.5) * l / n as f64))
        .collect();
    ParticleConfiguration::new(positions, vec![0; n.pow(3)], OrthorhombicCell::new([l; 3])?)
}

// For fractional distance d, r^-6=d^-6/v^2. A pair contributes up to
// v=(rc/d)^3. Accumulate coefficients by last active grid point.
#[derive(Default, Clone, Copy)]
struct Pairs {
    rep: f64,
    att: f64,
    count: f64,
}
impl Pairs {
    fn add(&mut self, other: Self) {
        self.rep += other.rep;
        self.att += other.att;
        self.count += other.count;
    }
    fn energy_virial(self, v: f64) -> (f64, f64) {
        let b = self.att / v.powi(2);
        let a = self.rep / v.powi(4);
        let shift = 4. * (RC.powi(-12) - RC.powi(-6));
        (4. * (a - b) - self.count * shift, 24. * (2. * a - b))
    }
}
fn measure(c: &ParticleConfiguration<3>) -> (f64, Vec<f64>) {
    let l = c.cell().lengths()[0];
    let v = c.cell().volume();
    let mut bins = vec![Pairs::default(); GRID + 1];
    let mut current = Pairs::default();
    for (i, x) in c.positions().iter().enumerate() {
        for y in &c.positions()[..i] {
            let mut d2 = 0.;
            for k in 0..3 {
                let d = (x[k] - y[k]) / l;
                d2 += (d - d.round()).powi(2);
            }
            if d2 >= 0.25 {
                continue;
            }
            let inv6 = 1. / d2.powi(3);
            let pair = Pairs {
                rep: inv6 * inv6,
                att: inv6,
                count: 1.,
            };
            if d2 * l * l < RC * RC {
                current.add(pair);
            }
            let last = (((RC.powi(3) * inv6.sqrt() - A) * 4.) as usize).min(GRID);
            bins[last].add(pair);
        }
    }
    let p = (c.positions().len() as f64 * T + current.energy_virial(v).1 / 3.) / v;
    let mut sum = Pairs::default();
    let mut logq = vec![0.; GRID + 1];
    for i in (0..=GRID).rev() {
        sum.add(bins[i]);
        let w = A + i as f64 / 4.;
        logq[i] = c.positions().len() as f64 * w.ln() - sum.energy_virial(w).0 / T;
    }
    (p, logq)
}
fn conditional(n: usize, left: &[f64], right: &[f64], stride: usize) -> f64 {
    let logq = |i: usize| left[i] + right[GRID - i];
    let peak = (0..=GRID)
        .step_by(stride)
        .map(logq)
        .fold(f64::NEG_INFINITY, f64::max);
    let (mut norm, mut rho) = (0., 0.);
    for i in (0..=GRID).step_by(stride) {
        let w = (logq(i) - peak).exp() * if i == 0 || i == GRID { 0.5 } else { 1. };
        norm += w;
        rho += w * n as f64 / (A + i as f64 / 4.);
    }
    rho / norm
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let seed: u64 = std::env::args().nth(1).ok_or("expected seed")?.parse()?;
    if !(1700000..1700008).contains(&seed) {
        return Err("outside frozen seeds".into());
    }
    let liquid = (seed % 2) as usize;
    let v = 125. / if seed % 4 < 2 { 0.625 } else { 0.42 };
    let mut initial = [cubic(5, v)?, cubic(4, V - v)?];
    initial.swap(0, liquid);
    let lj = LennardJones::with_treatment(1., 1., RC, CutoffTreatment::ShiftedPotential)?;
    let mut e = GibbsEnsemble::new(initial, lj, 1. / T, 0.15, 0.08)?;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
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
        let data = boxes.map(|b| measure(b.configuration()));
        let p = data.each_ref().map(|d| d.0);
        let rb = [2, 1].map(|s| conditional(n[liquid], &data[liquid].1, &data[1 - liquid].1, s));
        if !p.iter().chain(&rb).all(|x| x.is_finite()) {
            return Err("invalid observation".into());
        }
        println!(
            "{}",
            json!({"seed":seed,"step":i-WARM,"n":n,"v":v,"p":p,"rb":rb})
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

    // Across a periodic face. The known separation is d times the box length.
    fn periodic_pair(v: f64, d: f64) -> ParticleConfiguration<3> {
        let l = v.cbrt();
        ParticleConfiguration::new(
            vec![[0.; 3], [(1. - d) * l, 0., 0.]],
            vec![0; 2],
            OrthorhombicCell::new([l; 3]).unwrap(),
        )
        .unwrap()
    }

    fn direct_log(v: f64, d: f64) -> f64 {
        let r = (d * v.cbrt()).min(RC);
        let bare = |x: f64| 4. * (x.powi(-12) - x.powi(-6));
        2. * v.ln() - (bare(r) - bare(RC)) / T
    }

    #[test]
    fn central_difference_and_cutoff() {
        for (v, a, b) in [(216., 0.16, 0.15), (512., 0.35, 0.14), (300., 0.22, 0.4)] {
            let (pl, grid) = measure(&periodic_pair(v, a));
            let (pg, _) = measure(&periodic_pair(V - v, b));
            let log = |x| direct_log(x, a) + direct_log(V - x, b);
            let h = 0.001;
            let fd = (log(v + h) - log(v - h)) / (2. * h);
            assert!((fd - (pl - pg) / T).abs() < 1e-9);
            for (i, value) in grid.iter().enumerate() {
                assert!((value - direct_log(A + i as f64 / 4., a)).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn one_particle_conditional_density() {
        let (_, grid) = measure(&cubic(1, 216.).unwrap());
        let empty = vec![0.; GRID + 1];
        for stride in [1, 2] {
            assert!((conditional(1, &grid, &empty, stride) - 2. / V).abs() < 1e-14);
        }
    }
}
