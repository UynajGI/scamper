use super::*;
use crate::fermion::afqmc::C;
use rand::seq::SliceRandom;
use rayon::prelude::*;

fn population(s: &AfqmcSampler) -> DVector<f64> {
    let mut sum = DVector::zeros(36);
    for w in &s.phase_walkers {
        let minors =
            |q: &DMatrix<C>| PAIRS.map(|(a, b)| q[(a, 0)] * q[(b, 1)] - q[(a, 1)] * q[(b, 0)]);
        let (up, down) = (minors(&w.up), minors(&w.down));
        for (k, x) in sum.iter_mut().enumerate() {
            *x += w.weight * (up[k / 6] * down[k % 6]).re;
        }
    }
    sum.normalize()
}

fn replica(seed: u64) -> [[f64; 2]; 4] {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut other = rng.clone();
    other.jump();
    let initial = AfqmcSampler::with_phase_norm_guide(model(1), 4096, 2, 2).unwrap();
    let mut ket = initial.clone();
    let (transfer, _, kinetic, doubles) = sector(0.025);
    let mut right = population(&initial);
    let mut left = right.clone();
    for _ in 0..96 {
        left = (&transfer * left).normalize();
    }
    let mut out = [[0.; 2]; 4];
    for t in 1..=1680 {
        ket.sweep(&mut rng);
        right = (&transfer * right).normalize();
        if t < 240 || (t - 240) % 96 != 0 {
            continue;
        }
        let mut bra = initial.clone();
        for _ in 0..96 {
            bra.sweep(&mut other);
        }
        bra.phase_walkers.shuffle(&mut other);
        let l = population(&bra);
        let r = population(&ket);
        for (row, (a, b)) in
            out.iter_mut()
                .zip([(&left, &right), (&left, &r), (&l, &right), (&l, &r)])
        {
            let z = a.dot(b);
            let d = a.dot(&doubles.component_mul(b)) / z;
            row[0] += (a.dot(&(&kinetic * b)) / (4. * z) + 2. * d - 0.5) / 16.;
            row[1] += d / 16.;
        }
    }
    println!("{seed} exact, ket only, bra only, both {out:?}");
    out
}

#[test]
#[ignore = "original eight Phase replicas with exact left and right controls"]
fn phase_projection_side_errors() {
    let rows: Vec<_> = (12001..=12008).into_par_iter().map(replica).collect();
    for i in 0..4 {
        for j in 0..2 {
            let avg = rows.iter().map(|r| r[i][j]).sum::<f64>() / 8.;
            let se = (rows.iter().map(|r| (r[i][j] - avg).powi(2)).sum::<f64>() / 56.).sqrt();
            let residual = avg - rows[0][0][j];
            println!("mode={i} column={j} mean={avg:.12} se={se:.12} residual={residual:.12}");
            if i == 0 {
                assert!((avg - [-1.207093766162191, 0.113328786001302][j]).abs() < 1e-11);
            }
            if i == 3 {
                assert!((avg - [-1.2070691662317645, 0.11316593163646212][j]).abs() < 1e-11);
            }
        }
    }
}
