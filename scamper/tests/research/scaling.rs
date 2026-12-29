use scamper::cmc_rs::observables::scaling::{crossings, ising_row};

pub fn run() -> crate::Fallible<()> {
    let mut table = Vec::new();
    let mut reference = Vec::new();
    for l in [2usize, 3] {
        let n = l * l;
        // Periodic J=1, h=0. Each broken bond costs 2 and their count is even.
        // At beta=ln(q)/4 the exact Boltzmann weights have integer ratios.
        for q in [1usize, 4, 9] {
            let beta = (q as f64).ln() / 4.0;
            let mut samples = Vec::new();
            let mut sums = [0.0; 4];
            let mut z = 0.0;
            for state in 0usize..(1 << n) {
                let spin = |i: usize| (state >> i) & 1;
                let mut broken = 0;
                for i in 0..n {
                    let right = i / l * l + (i + 1) % l;
                    broken += spin(i) ^ spin(right);
                    broken += spin(i) ^ spin((i + l) % n);
                }
                // Each of the 2L periodic lines admits at most 2 floor(L/2) walls.
                let copies = q.pow((2 * l * (l / 2) - broken / 2) as u32);
                let total = 2 * i64::from(state.count_ones()) - n as i64;
                samples.resize(samples.len() + copies, total);
                let m = total as f64 / n as f64;
                let weight = (-2.0 * beta * broken as f64).exp();
                z += weight;
                for (sum, value) in sums.iter_mut().zip([m, m.abs(), m * m, m.powi(4)]) {
                    *sum += weight * value;
                }
            }
            let row = ising_row(l, beta, &samples)?;
            assert_eq!(row.count, samples.len());
            for (actual, sum) in [row.mean, row.abs_mean, row.m2, row.m4]
                .into_iter()
                .zip(sums)
            {
                assert!((actual - sum / z).abs() < 1e-12);
            }
            let binder = 1.0 - z * sums[3] / (3.0 * sums[2].powi(2));
            assert!((row.binder - binder).abs() < 1e-12);
            reference.push(binder);
            table.push(row.binder_point());
        }
    }
    let (a, b) = table.split_at(3);
    let roots = crossings(a, b)?;
    let mut expected = Vec::new();
    for i in 0..2 {
        let d0 = reference[i] - reference[i + 3];
        let d1 = reference[i + 1] - reference[i + 4];
        if d0 * d1 < 0.0 {
            let bracket = [a[i].beta, a[i + 1].beta];
            let beta = (bracket[1] * d0 - bracket[0] * d1) / (d0 - d1);
            expected.push((bracket, beta));
        }
    }
    assert_eq!(expected.len(), 1);
    assert_eq!(roots.len(), expected.len());
    for (root, (bracket, beta)) in roots.iter().zip(expected) {
        assert_eq!(root.bracket, bracket);
        assert!((root.beta.ok_or("expected isolated crossing")? - beta).abs() < 1e-12);
    }
    println!("scaling table={table:?} crossings={roots:?}");
    Ok(())
}
