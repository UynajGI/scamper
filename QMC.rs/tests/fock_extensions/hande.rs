//! HANDE 9b7bf35e6c, test_suite/*/np1. Values below are from the
//! benchmark.out.9712b5a3 files shipped alongside the Lua inputs.
use super::*;

#[test]
#[ignore = "4900 determinants, 10 independent 500-step beta loops"]
fn hubbard_real_1d() {
    // dmqmc/np1/hubbard_real_1d. Sums across loops and linearized SE.
    let reference = [
        (200384., 100000., 0.002612),
        (77131., 74297., 0.005882),
        (3865., 47662., 0.010384),
        (-23575., 28658., 0.017435),
        (-28984., 17067., 0.020283),
        (-25731., 10204., 0.036625),
    ];
    let sector = Ring {
        sites: 8,
        u: 1.,
        up: 4,
        down: 4,
    }
    .sector();
    assert_eq!(sector.states().len(), 4900);
    let mut rows = vec![Vec::new(); reference.len()];
    for seed in 7..17 {
        let mut rng = Rng::seed_from_u64(seed);
        let mut dm = DensityMatrix::identity(&sector, 10000, &mut rng).unwrap();
        let mut shift = 0.;
        let mut old = 10000.;
        for report in 0..=50 {
            if report > 0 {
                for _ in 0..10 {
                    dm.step(0.001, shift, &mut rng).unwrap();
                }
                let pop = dm.entries().values().map(|n| n.unsigned_abs()).sum::<u64>() as f64;
                shift -= 0.05 / 0.01 * (pop / old).ln();
                old = pop;
            }
            if report % 10 == 0 {
                let e = dm.energy();
                rows[report / 10].push(Sum(e.numerator, e.denominator));
            }
        }
    }
    for (i, (x, y, s)) in reference.into_iter().enumerate() {
        let (e, se) = ratio(&rows[i]);
        println!(
            "HANDE DM beta={:.1} E={e:.7} se={se:.7} upstream={:.7} se={s:.7}",
            i as f64 / 10.,
            x / y
        );
        assert!((e - x / y).abs() < 4. * se.hypot(s));
    }
}

#[test]
fn hubbard_real_1d_ccmc_even_selection() {
    // ccmc/np1/hubbard_real_1d_ccmc_even_selection. One noisy trajectory,
    // ten pre-step samples per report. Compare to predictive spread, not SE.
    let upstream = [
        (-1.3, 10.),
        (-3.4, 10.),
        (-7.9, 10.),
        (-13.5, 10.7),
        (-20.2, 12.7),
        (-22.8, 15.7),
        (-31.8, 16.),
        (-43.1, 18.2),
        (-60.6, 25.7),
        (-84.9, 30.7),
    ];
    let sector = Ring {
        sites: 6,
        u: 10.,
        up: 2,
        down: 1,
    }
    .sector();
    // HANDE orbitals 2,3,5 in one-based alternating spin order.
    let reference = FockState { up: 6, down: 1 };
    let mut rows = vec![Vec::new(); 10];
    for seed in 7..71 {
        let mut rng = Rng::seed_from_u64(seed);
        let mut cc = CoupledCluster::new(&sector, reference, 2, 10).unwrap();
        let mut shift = 0.;
        let mut old = 10.;
        let mut varying = false;
        for block in &mut rows {
            let mut e = Sum::default();
            for _ in 0..10 {
                e.add(cc.step(0.01, shift, 64, &mut rng).unwrap());
            }
            block.push(e);
            let pop = cc.excitors().iter().map(|n| n.unsigned_abs()).sum::<u64>() as f64;
            if varying {
                shift -= 0.06 / 0.1 * (pop / old).ln();
            }
            varying |= pop >= 550.;
            old = pop;
        }
    }
    for (k, (a, b)) in upstream.into_iter().enumerate() {
        let (e, se) = ratio(&rows[k]);
        let mean = rows[k].iter().map(|r| r.0 / r.1).sum::<f64>() / 64.;
        let sd = (rows[k]
            .iter()
            .map(|r| (r.0 / r.1 - mean).powi(2))
            .sum::<f64>()
            / 63.)
            .sqrt();
        println!(
            "HANDE CC block={} E={e:.6} se={se:.6} mean={mean:.6} sd={sd:.6} upstream={:.6}",
            k + 1,
            a / b
        );
        assert!((mean - a / b).abs() < 4. * sd);
    }
}
