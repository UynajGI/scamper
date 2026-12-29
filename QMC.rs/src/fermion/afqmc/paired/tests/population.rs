//! Attribute long-window error without changing the production RNG stream.
use super::attribution::state;
use super::*;
use crate::fermion::afqmc::PopulationControl;
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::BTreeMap;

#[derive(Default)]
struct Window {
    families: BTreeMap<usize, (f64, f64)>,
    square_mass: f64,
    descendants: usize,
}

// Each insertion creates a distinct Arc per walker, even for identical
// orbitals. Its address identifies a family only within that live window.
thread_local! {
    static WINDOW: RefCell<Option<Window>> = const { RefCell::new(None) };
}

pub(in crate::fermion::afqmc::paired) fn record(id: usize, z: f64, e: f64) {
    WINDOW.with_borrow_mut(|slot| {
        if let Some(window) = slot {
            let family = window.families.entry(id).or_default();
            family.0 += z;
            family.1 += e;
            window.square_mass += z * z;
            window.descendants += 1;
        }
    });
}

impl Window {
    fn metrics(&self, energy: f64) -> [f64; 5] {
        let z = self.families.values().map(|f| f.0).sum::<f64>();
        let e = self.families.values().map(|f| f.1).sum::<f64>();
        assert!((e / z - energy).abs() < 1e-10);
        let mut concentration = 0.0;
        let mut largest: f64 = 0.0;
        let mut influence: f64 = 0.0;
        for &(mass, numerator) in self.families.values() {
            let p = mass / z;
            concentration += p * p;
            largest = largest.max(p);
            // Centered contribution, including near-zero overlap numerators.
            influence = influence.max(((numerator - energy * mass) / z).abs());
        }
        let walker_ess = z * z / self.square_mass;
        let family_ess = 1.0 / concentration;
        assert!(family_ess <= walker_ess + 1e-8);
        assert!(family_ess <= self.families.len() as f64 + 1e-8);
        [
            self.families.len() as f64,
            walker_ess,
            family_ess,
            largest,
            influence,
        ]
    }
}

fn run(seed: u64, n: usize, warm: usize, depth: usize) -> [f64; 11] {
    let mut s = AfqmcSampler::with_paired_norm_guide(model(1), n, 0.5)
        .unwrap()
        .with_population_control(PopulationControl::Resample);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let (transfer, _, kinetic, doubles) = sector(0.025);
    // Use the sampler's global determinant orientation for both spins.
    let mut bra = state(&s.trial_up).kronecker(&state(&s.trial_down));
    for _ in 0..depth {
        bra = (&transfer * bra).normalize();
    }
    let d_bra = doubles.component_mul(&bra);
    let e_bra = kinetic * &bra / 4.0 + 2.0 * &d_bra - 0.5 * &bra;
    for _ in 0..warm {
        s.sweep(&mut rng);
    }
    let mut row = [0.0; 11];
    for _ in 0..16 {
        // Integrate the bra before taking the ratio. This is the infinite
        // descendant limit for this empirical ket, not E[finite-sample ratio].
        let mut ket = DVector::zeros(36);
        for w in &s.walkers {
            ket += state(&w.up).kronecker(&state(&w.down)) * w.weight;
        }
        let z = bra.dot(&ket);
        assert!(z > 0.0);
        let ce = e_bra.dot(&ket) / z;
        let cd = d_bra.dot(&ket) / z;
        WINDOW.set(Some(Window::default()));
        let bp = s
            .sample_back_propagated(&mut rng, depth, &[])
            .unwrap()
            .back_propagated;
        let window = WINDOW.take().unwrap();
        assert_eq!(window.descendants, n);
        assert_eq!(s.path_acceptance(), 1.0);
        let e = bp.energy / 4.0;
        let d = bp.double_occupancy;
        for (out, value) in row.iter_mut().zip(
            [e, d, ce, cd, e - ce, d - cd]
                .into_iter()
                .chain(window.metrics(e)),
        ) {
            assert!(value.is_finite());
            *out += value / 16.0;
        }
    }
    row
}

#[test]
fn family_weights_include_all_descendants() {
    WINDOW.set(Some(Window::default()));
    record(7, 1.0, -2.0);
    record(8, 1.0, -1.0);
    record(7, 2.0, -1.0);
    let metrics = WINDOW.take().unwrap().metrics(-1.0);
    assert_eq!(metrics, [2.0, 16.0 / 6.0, 1.6, 0.75, 0.0]);
    run(12001, 32, 8, 4);
}

#[test]
#[ignore = "eight original replicas per paired BP population and window"]
fn paired_bp_population_scan() {
    const E0: f64 = -1.207_106_781_186_548;
    const D0: f64 = 0.113_270_459_830_493;
    let mut baseline = Vec::new();
    for (n, warm, depth) in [(512, 120, 48), (512, 480, 192), (1024, 480, 192)] {
        let start = std::time::Instant::now();
        let times: Vec<_> = (0..16).map(|i| warm + i * depth).collect();
        let (d, e) = exact(0.025, depth, &times);
        let runs: Vec<_> = (12001..12009u64)
            .into_par_iter()
            .map(|seed| run(seed, n, warm, depth))
            .collect();
        let stats: Vec<_> = (0..11).map(|i| summary(&runs, i)).collect();
        println!("N={n} warm={warm} depth={depth} {:?} exact E,D={e:.10},{d:.10} BP E,D / integrated E,D / replay minus integrated E,D / families, walker ESS, family ESS, max share, max centered E {stats:.9?}",start.elapsed());
        // The conditional oracle has the same finite-window target. Keep
        // this check separate from the ground-state bounds on public BP.
        assert!((stats[2].0 - e).abs() < 3.0 * stats[2].1);
        assert!((stats[3].0 - d).abs() < 3.0 * stats[3].1);
        if n == 512 && depth == 192 {
            assert!((stats[0].0 + 1.19843685).abs() < 1e-8);
            assert!((stats[1].0 - 0.11627172).abs() < 1e-8);
            assert!(stats[0].0 - E0 >= 0.008);
            baseline.extend_from_slice(&runs);
        } else {
            assert!((stats[0].0 - E0).abs() < 0.008);
        }
        if n == 1024 {
            let differences: Vec<[f64; 6]> = runs
                .iter()
                .zip(&baseline)
                .map(|(a, b)| std::array::from_fn(|i| a[i] - b[i]))
                .collect();
            println!(
                "paired N=1024 minus 512 {:?}",
                (0..6).map(|i| summary(&differences, i)).collect::<Vec<_>>()
            );
        }
        assert!((stats[1].0 - D0).abs() < 0.008);
    }
}
