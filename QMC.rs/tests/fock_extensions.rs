#[path = "fock_extensions/hande.rs"]
mod hande;
#[path = "fock_extensions/signed.rs"]
mod signed;

use nalgebra::DMatrix;
use qmc_rs::variational::kernel::{
    fciqmc::{FciqmcOptions, FockHamiltonian, FockState, ProjectedEnergy, ShiftControl},
    fock_extensions::{
        ccmc::CoupledCluster,
        dmqmc::DensityMatrix,
        initiator::{Replica, Rule},
        Sector,
    },
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus as Rng;

struct Ring {
    sites: u8,
    u: f64,
    up: u32,
    down: u32,
}
impl Ring {
    fn sector(&self) -> Sector {
        let mut basis = Vec::new();
        for up in 0..1u64 << self.sites {
            for down in 0..1u64 << self.sites {
                let s = FockState { up, down };
                if self.contains(s) {
                    basis.push(s);
                }
            }
        }
        Sector::new(self, basis).unwrap()
    }
}
impl FockHamiltonian for Ring {
    fn contains(&self, s: FockState) -> bool {
        s.up.count_ones() == self.up
            && s.down.count_ones() == self.down
            && (s.up | s.down) >> self.sites == 0
    }
    fn diagonal(&self, s: FockState) -> f64 {
        self.u * (s.up & s.down).count_ones() as f64
    }
    fn off_diagonal(&self, s: FockState, out: &mut Vec<(FockState, f64)>) {
        for spin in [0, 64] {
            for i in 0..self.sites {
                if self.sites == 2 && i == 1 {
                    continue;
                }
                let a = spin + i;
                let b = spin + (i + 1) % self.sites;
                for (src, dst) in [(a, b), (b, a)] {
                    if let Some((t, phase)) = s.one_body(src, dst) {
                        out.push((t, -f64::from(phase)));
                    }
                }
            }
        }
    }
}
// Build independently in site coordinates, without visiting Fock columns.
fn dense(n: usize, u: f64) -> DMatrix<f64> {
    DMatrix::from_fn(n * n, n * n, |i, j| {
        let (a, b, c, d) = (i / n, i % n, j / n, j % n);
        if i == j {
            if a == b {
                u
            } else {
                0.0
            }
        } else if (a == c && [1, n - 1].contains(&b.abs_diff(d)))
            || (b == d && [1, n - 1].contains(&a.abs_diff(c)))
        {
            -1.0
        } else {
            0.0
        }
    })
}
const REF: FockState = FockState { up: 1, down: 2 };
fn options(n: u64) -> FciqmcOptions {
    FciqmcOptions {
        time_step: 0.02,
        initial_shift: 0.0,
        shift_control: ShiftControl::DoubleLog {
            target_walkers: n,
            damping: 0.08,
            restoring: 0.0016,
        },
    }
}

#[derive(Default, Clone, Copy)]
struct Sum(f64, f64);
impl Sum {
    fn add(&mut self, e: ProjectedEnergy) {
        self.0 += e.numerator;
        self.1 += e.denominator;
    }
}
// Independent trajectories are the statistical units. Linearized ratio error
// keeps the covariance of numerator and denominator within each trajectory.
fn ratio(rows: &[Sum]) -> (f64, f64) {
    let den = rows.iter().map(|r| r.1).sum::<f64>();
    let r = rows.iter().map(|r| r.0).sum::<f64>() / den;
    let ss = rows.iter().map(|x| (x.0 - r * x.1).powi(2)).sum::<f64>();
    (
        r,
        (ss * rows.len() as f64 / (rows.len() - 1) as f64).sqrt() / den.abs(),
    )
}
#[test]
fn threshold_and_independent_streams() {
    let sector = Ring {
        sites: 2,
        u: 0.0,
        up: 1,
        down: 1,
    }
    .sector();
    let opt = FciqmcOptions {
        time_step: 0.5,
        shift_control: ShiftControl::Fixed,
        ..options(3)
    };
    let make = |n, seed| Replica::new(&sector, REF, n, opt, Rule::Simple(3), seed).unwrap();
    let mut a = make(3, 1);
    a.step().unwrap();
    assert_eq!(a.population(), 3);
    let mut b = make(4, 2);
    let mut replay = make(4, 2);
    b.step().unwrap();
    a.step().unwrap();
    replay.step().unwrap();
    assert_eq!(b.walkers(), replay.walkers());
    assert_eq!(b.population(), 8);
    assert!(b.overlap_energy(&replay).is_err());
    let cross = a.overlap_energy(&b).unwrap();
    assert_eq!((cross.numerator, cross.denominator), (-12.0, 12.0));
    assert!(Sector::new(
        &Ring {
            sites: 2,
            u: 0.0,
            up: 1,
            down: 1
        },
        vec![REF]
    )
    .is_err());
}

#[test]
fn population_bias() {
    let sector = Ring {
        sites: 3,
        u: 4.0,
        up: 1,
        down: 1,
    }
    .sector();
    let exact = dense(3, 4.0).symmetric_eigen().eigenvalues.min();
    let mut bias = Vec::new();
    // Upstream integer column measurements from fock_extensions/rimu.jl (64 pairs).
    for (n, threshold, jp, jpe, jr, jre) in [
        (12, 3, -2.169066, 0.061453, -2.585594, 0.033182),
        (24, 3, -2.921458, 0.048212, -3.089016, 0.020167),
        (64, 3, -3.132680, 0.017723, -3.124993, 0.002183),
        (256, 3, -3.125474, 0.005345, -3.123459, 0.000345),
        (12, 0, -3.097943, 0.046179, -3.135254, 0.012334),
        (24, 0, -3.076007, 0.025583, -3.136098, 0.006206),
        (64, 0, -3.137536, 0.011840, -3.121835, 0.001831),
        (256, 0, -3.122925, 0.006568, -3.122973, 0.000330),
    ] {
        let mut proj = Vec::new();
        let mut rep = Vec::new();
        let mut population = 0u64;
        for run in 0..16 {
            let make = |seed| {
                Replica::new(
                    &sector,
                    REF,
                    n,
                    options(n as u64),
                    Rule::Simple(threshold),
                    seed,
                )
                .unwrap()
            };
            let mut a = make(100 + 2 * run);
            let mut b = make(101 + 2 * run);
            let (mut p, mut r) = (Sum::default(), Sum::default());
            for step in 0..1200 {
                a.step().unwrap();
                b.step().unwrap();
                if step >= 400 {
                    p.add(a.projected());
                    p.add(b.projected());
                    r.add(a.overlap_energy(&b).unwrap());
                    population += a.population() + b.population();
                }
            }
            proj.push(p);
            rep.push(r);
        }
        let (p, pe) = ratio(&proj);
        let (r, re) = ratio(&rep);
        println!(
            "threshold={threshold} N={n} actual={:.3} ED={exact:.7} proj={p:.7} se={pe:.7} replica={r:.7} se={re:.7}",
            population as f64 / 25600.0
        );
        assert!((p - jp).abs() < 4.0 * pe.hypot(jpe));
        assert!((r - jr).abs() < 4.0 * re.hypot(jre));
        bias.push(((r - exact).abs(), re));
        if n == 256 {
            assert!((r - exact).abs() < 0.01 && (p - exact).abs() < 0.06);
        }
    }
    // Resolve the low-population effect against both large N and no cutoff.
    for j in [3, 4] {
        assert!(bias[0].0 - bias[j].0 > 3.0 * (bias[0].1 + bias[j].1));
    }
}

#[test]
fn canonical_density_against_ed() {
    let sector = Ring {
        sites: 2,
        u: 2.0,
        up: 1,
        down: 1,
    }
    .sector();
    let h = dense(2, 2.0);
    let ed = h.clone().symmetric_eigen();
    let mut energies = vec![Vec::new(); 4];
    let mut matrices = vec![DMatrix::<f64>::zeros(4, 4); 4];
    for seed in 0..32 {
        let mut rng = Rng::seed_from_u64(400 + seed);
        let mut dm = DensityMatrix::identity(&sector, 2000, &mut rng).unwrap();
        for k in 0..4 {
            if k > 0 {
                for _ in 0..50 {
                    dm.step(0.005, 0.0, &mut rng).unwrap();
                }
            }
            assert!((dm.beta() - 0.25 * k as f64).abs() < 1e-12);
            energies[k].push(dm.energy());
            for (&ij, &n) in dm.entries() {
                matrices[k][ij] += n as f64;
            }
        }
    }
    for (k, m) in matrices.iter().enumerate() {
        let beta = 0.25 * k as f64;
        let rho = &ed.eigenvectors
            * DMatrix::from_diagonal(&ed.eigenvalues.map(|v| (-beta * v).exp()))
            * ed.eigenvectors.transpose();
        let exact = (&h * &rho).trace() / rho.trace();
        let err = (m / m.trace() - &rho / rho.trace()).amax();
        let (e, se) = ratio(
            &energies[k]
                .iter()
                .map(|x| Sum(x.numerator, x.denominator))
                .collect::<Vec<_>>(),
        );
        println!("dimer beta={beta} E={e:.6} se={se:.6} ED={exact:.6} max_rho_error={err:.6}");
        assert!(err < 0.012 && (e - exact).abs() < 0.04);
    }
}

#[test]
fn disconnected_cluster_and_ground_energy() {
    let sector = Ring {
        sites: 2,
        u: 0.5,
        up: 1,
        down: 1,
    }
    .sector();
    let mut rng = Rng::seed_from_u64(6);
    let mut singles = CoupledCluster::new(&sector, REF, 1, 1000).unwrap();
    singles.step(0.1, 0.0, 10, &mut rng).unwrap();
    assert_eq!(singles.excitors(), &[100, 1000, 0, 100]);
    let wave = singles.sample_wave(10000, &mut rng).unwrap();
    assert!((wave[2] - 10.0).abs() < 0.5);
    let exact = dense(2, 0.5).symmetric_eigen().eigenvalues.min();
    let mut results = Vec::new();
    for seed in 0..16 {
        let mut rng = Rng::seed_from_u64(seed);
        let mut cc = CoupledCluster::new(&sector, REF, 2, 1000).unwrap();
        let mut e = Sum::default();
        let mut shift = 0.0;
        for i in 0..800 {
            let point = cc.step(0.01, shift, 64, &mut rng).unwrap();
            shift = point.numerator / point.denominator;
            if i >= 400 {
                e.add(point);
            }
        }
        results.push(e);
    }
    let (e, se) = ratio(&results);
    println!("CCSD dimer E={e:.7} se={se:.7} ED={exact:.7}");
    assert!((e - exact).abs() < 0.02);
}
