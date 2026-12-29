use carlo_rs::{evaluable::paired_ratio, Context, Run, RunConfig, RunId, TaskId};

#[path = "auxiliary_projected/gauge_mixing.rs"]
mod gauge_mixing;
#[path = "auxiliary_projected/heat_bath.rs"]
mod heat_bath;
#[path = "auxiliary_projected/kondo_segments.rs"]
mod kondo_segments;
#[path = "auxiliary_projected/link_bath.rs"]
mod link_bath;

#[test]
fn cold_kondo_atom_commuting_slices() {
    use rand::RngExt;
    let atom = HubbardModel::new(base(1, 2).graph().clone(), 1., 0., 0., 800., 1600).unwrap();
    let model = ProjectedModel::kondo(atom, J).unwrap();
    let mut chain = ProjectedChain::new(model.clone(), vec![0; 1600]).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(244002);
    for _ in 0..131 {
        chain.step(&mut rng).unwrap();
    }
    let mut proposal = rng.clone();
    let _ = proposal.random_range(0..1600usize);
    assert_eq!(proposal.random_range(0..10), 0);
    let mut fields: Vec<i8> = (0..1600).map(|_| proposal.random_range(-1..=1)).collect();
    assert_eq!(fields.iter().filter(|&&s| s != 0).count(), 1067);
    assert_eq!(fields.iter().map(|&s| i32::from(s)).sum::<i32>(), -89);
    for _ in 0..2 {
        let (t, scale) = model.scaled_trace(&fields).unwrap();
        close(scale + t.weight.ln(), -2445.540402204532, 1e-10);
        fields.sort_unstable();
    }
    chain.step(&mut rng).unwrap();
    fields.fill(1);
    fields[..800].fill(-1);
    let (t, scale) = model.scaled_trace(&fields).unwrap();
    let r = 0.25_f64.exp();
    close(
        scale + t.weight.ln(),
        8f64.ln() - 400. - 1600. * (r * r + 2. * r + 3.).ln(),
        1e-10,
    );
    close(t.double / t.weight, 0.25, 1e-14);
    fields[800] = 0;
    let (t, _) = model.scaled_trace(&fields).unwrap();
    let c = (r.powi(3) + r * r + r - 1.) / 2.;
    close(t.double / t.weight, c / (1. + c).powi(2), 1e-14);
    let pair = HubbardModel::new(base(2, 2).graph().clone(), 0., 0., 0., 800., 1600).unwrap();
    let pair = ProjectedModel::kondo(pair, J).unwrap();
    let path: Vec<_> = fields.iter().flat_map(|&s| [s, 0]).collect();
    let (both, scale) = pair.scaled_trace(&path).unwrap();
    let (_, single) = model.scaled_trace(&fields).unwrap();
    let (_, empty) = model.scaled_trace(&vec![0; 1600]).unwrap();
    close(
        scale + both.weight.ln(),
        single + empty + t.weight.ln(),
        1e-10,
    );
    close(
        both.double / both.weight,
        (t.double / t.weight + 0.25) / 2.,
        1e-14,
    );
}

#[test]
fn cold_z2_reversals_cancel_the_hopping_but_keep_the_electric_kinks() {
    let band = HubbardModel::new(base(2, 2).graph().clone(), 1., 0., MU, 800., 1600).unwrap();
    let gauge = ProjectedModel::z2(band, H, 0., &[], vec![1, 1]).unwrap();
    let a = H / 2.;
    for width in [800, 100, 1] {
        let fields: Vec<_> = (0..1600)
            .map(|i| if i / width % 2 == 0 { 1 } else { -1 })
            .collect();
        let (trace, scale) = gauge.scaled_trace(&fields).unwrap();
        let changes = (1600 / width - 1) as f64;
        let same = 1599. - changes;
        let log_w = 4. * MU * 800. - 2f64.ln() + a + same * a.cosh().ln() + changes * a.sinh().ln();
        close(scale + trace.weight.ln(), log_w, 1e-10);
        close(trace.double / trace.weight, 1., 1e-12);
        close(
            trace.electric / trace.weight,
            (same * a.tanh() + changes / a.tanh() + 1.) / 1600.,
            1e-12,
        );
    }
}

#[test]
fn cold_projected_paths() {
    let beta = 800.;
    let l = 1600;
    let atom = HubbardModel::new(base(1, 2).graph().clone(), 1., 0., 0., beta, l).unwrap();
    let kondo = ProjectedModel::kondo(atom, J).unwrap();
    let band = HubbardModel::new(base(2, 2).graph().clone(), 1., 0., MU, beta, l).unwrap();
    let gauge = ProjectedModel::z2(band, H, 0., &[], vec![1, 1]).unwrap();
    let dt = beta / l as f64;
    let u = dt * J / 4.;
    let r = u.exp();
    let a = ((r.powi(3) + r * r + r - 1.) / 2.).acosh();
    let lk = l as f64 * (2. * a - u - (r * r + 2. * r + 3.).ln()) - 2f64.ln();
    close(
        kondo.trace(&vec![1; l]).unwrap().weight.ln() / lk,
        1.,
        1e-12,
    );
    let p = 2. / (r * r + 2. * r + 3.);
    let zero = vec![0; l];
    assert!(kondo.trace(&zero).is_err());
    let chain = ProjectedChain::new(kondo.clone(), zero).unwrap();
    let expected = 8f64.ln() + l as f64 * ((-p).ln_1p() - u);
    close(chain.log_abs_weight() / expected, 1., 1e-12);
    let t = chain.trace();
    close(t.double / t.weight, 0.25, 1e-12);
    eprintln!("zero logW={} expected={expected}", chain.log_abs_weight());
    let lg = 2. * beta * (1. + MU) + l as f64 * (dt * H).cosh().ln() - 2f64.ln();
    // One occupied bonding orbital per spin. Each single-site twist
    // has zero overlap but <+|S n_i|+> = ±1/2. Its squared contribution
    // survives in the numerator with seam weight sinh instead of cosh.
    let electric = (dt * H).tanh();
    for (m, expected, d, e) in [
        (kondo, lk, 0., 0.),
        (gauge, lg, (1. + electric) / 4., electric),
    ] {
        let x = vec![1; l];
        if expected > f64::MAX.ln() {
            assert!(m.trace(&x).is_err());
        }
        let mut chain = ProjectedChain::new(m, x).unwrap();
        let t = chain.trace();
        eprintln!(
            "cold logW={} expected={expected} D={} X={}",
            chain.log_abs_weight(),
            t.double / t.weight,
            t.electric / t.weight
        );
        close(chain.log_abs_weight() / expected, 1., 1e-12);
        close(t.double / t.weight, d, 1e-12);
        close(t.electric / t.weight, e, 1e-12);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(219);
        for _ in 0..8 {
            chain.step(&mut rng).unwrap();
            assert!(chain.log_abs_weight().is_finite());
        }
    }
}

#[test]
fn projected_invalid_inputs() {
    for j in [-1., f64::NAN, f64::INFINITY] {
        assert!(ProjectedModel::kondo(base(2, 4), j).is_err());
    }
    for q in [vec![1], vec![1, 0], vec![2, -1]] {
        assert!(ProjectedModel::z2(base(2, 4), H, 0., &[], q).is_err());
    }
    for h in [0., -1., f64::NAN] {
        assert!(ProjectedModel::z2(base(2, 4), h, 0., &[], vec![1; 2]).is_err());
    }
    for q in [&[][..], &[1, 1]] {
        let m = model(4, q);
        let n = m.field_count();
        assert!(m.scaled_trace(&[1]).is_err());
        assert!(m.trace(&vec![2; n]).is_err());
        assert!(ProjectedChain::new(m, vec![1; n])
            .unwrap()
            .with_binsize(0)
            .is_err());
    }
    assert!(model(4, &[1, 1]).trace(&[0; 4]).is_err());
}

#[cfg(feature = "hdf5")]
#[test]
fn projected_resume() {
    use carlo_rs::MonteCarlo;
    for q in [&[][..], &[1, 1], &[1, -1]] {
        let build = |m: ProjectedModel, size| {
            let n = m.field_count();
            ProjectedChain::new(m, vec![1; n])
                .unwrap()
                .with_binsize(size)
                .unwrap()
        };
        let cfg = RunConfig {
            thermalization_sweeps: 10,
            measurement_sweeps: 100,
            binsize: 10,
            base_seed: 11,
            ..Default::default()
        };
        let ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(11), 10, 10);
        let mut run = Run::from_parts(
            ctx,
            build(model(4, q), 10),
            TaskId::new(0),
            RunId::new(11),
            cfg.clone(),
        );
        run.run(43);
        let path = std::env::temp_dir().join(format!("qmc-projected-{}.h5", std::process::id()));
        assert!(!path.exists());
        run.write_checkpoint(&path).unwrap();
        let other = if q.is_empty() {
            ProjectedModel::kondo(base(2, 4), J + 0.1).unwrap()
        } else {
            model(4, &[-1, q[1]])
        };
        let wrong = Run::resume_from_parts(&path, build(other, 10), &cfg);
        let saved = Run::resume_from_parts(&path, build(model(4, q), 10), &cfg);
        std::fs::remove_file(path).unwrap();
        assert!(wrong.is_err());
        let bytes = run.mc().checkpoint_bytes().unwrap();
        assert!(build(model(4, q), 11)
            .restore_checkpoint_bytes(&bytes)
            .is_err());
        let mut probe = build(model(4, q), 10);
        let before = probe.checkpoint_bytes().unwrap();
        for (i, v) in [
            (1, serde_json::json!([5])),
            (2, serde_json::json!(10)),
            (3, serde_json::json!([f64::NAN.to_bits(), 0, 0])),
        ] {
            let mut bad: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            bad[i] = v;
            assert!(probe
                .restore_checkpoint_bytes(&serde_json::to_vec(&bad).unwrap())
                .is_err());
            assert_eq!(before, probe.checkpoint_bytes().unwrap());
        }
        let mut resumed = saved.unwrap().unwrap();
        assert_eq!(resumed.sweeps_done(), 33);
        for _ in 0..67 {
            run.step();
            resumed.step();
            assert_eq!(
                run.mc().checkpoint_bytes().unwrap(),
                resumed.mc().checkpoint_bytes().unwrap()
            );
        }
        assert_eq!(resumed.mc().joint_bins().len(), 10);
        let a = run.finalize(11);
        let b = resumed.finalize(11);
        for name in [
            "ProjectedSign",
            "ProjectedDoubleSigned",
            "ProjectedElectricSigned",
        ] {
            let x = a.get(name).unwrap();
            let y = b.get(name).unwrap();
            assert_eq!(y.n_bins, 10);
            assert_eq!(x.mean.to_bits(), y.mean.to_bits());
            assert_eq!(x.stderr.to_bits(), y.stderr.to_bits());
        }
    }
}
use nalgebra::DMatrix;
use qmc_rs::fermion::{
    auxiliary::{ProjectedChain, ProjectedModel},
    HubbardModel,
};
use qmc_rs::graph::{CsrGraph, EdgeSpec};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;
use std::collections::BTreeMap;

const J: f64 = 2.;
const H: f64 = 0.7;
const MU: f64 = 0.3;
const K: f64 = 0.4;
fn base(n: usize, l: usize) -> HubbardModel {
    let edges = (0..match n {
        1 => 0,
        2 => 1,
        _ => n,
    })
        .map(|i| EdgeSpec::new(i, (i + 1) % n));
    HubbardModel::new(CsrGraph::from_edges(n, edges).unwrap(), 1., 0., MU, 1., l).unwrap()
}
fn model(l: usize, q: &[i8]) -> ProjectedModel {
    if q.is_empty() {
        ProjectedModel::kondo(base(2, l), J).unwrap()
    } else if q.len() == 4 {
        ProjectedModel::z2(base(4, l), H, K, &[[0, 1, 2, 3]], q.to_vec()).unwrap()
    } else {
        ProjectedModel::z2(base(2, l), H, 0., &[], q.to_vec()).unwrap()
    }
}
fn close(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() < t, "{a} vs {b}, tolerance {t}");
}
fn sum_paths(model: &ProjectedModel, radix: usize) -> (f64, f64, f64) {
    let mut x = vec![0; model.field_count()];
    let (mut z, mut d, mut electric) = (0., 0., 0.);
    for mut code in 0..radix.pow(x.len() as u32) {
        for v in &mut x {
            *v = ((code % radix) * 2 / (radix - 1)) as i8 - 1;
            code /= radix;
        }
        let trace = model.trace(&x).unwrap();
        z += trace.weight;
        d += trace.double;
        electric += trace.electric;
    }
    (z, d / z, electric / z)
}

// Physical ED. Interleaved spin orbitals, followed by actual local spins
// or X eigenvalues. No f fermions, boundary twists or HS quadrature.
fn bit(x: usize, i: usize) -> usize {
    (x >> i) & 1
}
fn parity(x: usize) -> i8 {
    if x.count_ones().is_multiple_of(2) {
        1
    } else {
        -1
    }
}
fn ed(q: &[i8], steps: Option<usize>) -> (f64, f64, f64) {
    let kondo = q.is_empty();
    let n = q.len().max(2);
    let m = if n == 2 { 1 } else { 4 };
    let mut blocks = BTreeMap::new();
    for c in 0..1usize << (2 * n) {
        for s in 0..1usize << if kondo { n } else { m } {
            if !kondo
                && (0..n).any(|i| {
                    let mut p = parity((c >> (2 * i)) & 3);
                    for e in 0..m {
                        if i == e || i == (e + 1) % n {
                            p *= parity(bit(s, e));
                        }
                    }
                    p != q[i]
                })
            {
                continue;
            }
            let key = if kondo {
                (0, 0)
            } else {
                ((c & 0x55).count_ones(), (c & 0xaa).count_ones())
            };
            blocks.entry(key).or_insert_with(Vec::new).push((c, s));
        }
    }
    let (mut z, mut d, mut electric) = (0., 0., 0.);
    for basis in blocks.values() {
        let dim = basis.len();
        let mut a = DMatrix::<f64>::zeros(dim, dim);
        let mut b = a.clone();
        let row = |c, s| basis.binary_search(&(c, s)).unwrap();
        for (col, &(c, s)) in basis.iter().enumerate() {
            a[(col, col)] -= MU * c.count_ones() as f64;
            for e in 0..m {
                for spin in 0..2 {
                    let i = 2 * e + spin;
                    let j = 2 * ((e + 1) % n) + spin;
                    if bit(c, i) != bit(c, j) {
                        let between = (1usize << i.max(j)) - (2usize << i.min(j));
                        let r = row(
                            c ^ (1 << i) ^ (1 << j),
                            if kondo { s } else { s ^ (1 << e) },
                        );
                        a[(r, col)] -= parity(c & between) as f64;
                    }
                }
            }
            if kondo {
                for i in 0..n {
                    let local = (c >> (2 * i)) & 3;
                    if local == 1 || local == 2 {
                        let parallel = local == bit(s, i) + 1;
                        b[(col, col)] += if parallel { J / 4. } else { -J / 4. };
                        if !parallel {
                            b[(row(c ^ (3 << (2 * i)), s ^ (1 << i)), col)] += J / 2.;
                        }
                    }
                }
            } else {
                b[(col, col)] -= H * (m as f64 - 2. * s.count_ones() as f64);
                if n == 4 {
                    a[(row(c, s ^ 15), col)] += K;
                }
            }
        }
        let rho = if let Some(l) = steps {
            // D is inserted at a conduction half-step for Kondo and an
            // electric half-step for gauge fields (D commutes with X).
            let (a, b) = if kondo { (a, b) } else { (b, a) };
            let half = (a * (-0.5 / l as f64)).exp();
            let slice = &half * (b * (-1. / l as f64)).exp() * half;
            slice.pow(l as u32)
        } else {
            let eig = (a + b).symmetric_eigen();
            &eig.eigenvectors
                * DMatrix::from_diagonal(&eig.eigenvalues.map(|e| (-e).exp()))
                * eig.eigenvectors.transpose()
        };
        z += rho.trace();
        for (i, &(c, s)) in basis.iter().enumerate() {
            if !kondo {
                electric += rho[(i, i)] * (1. - 2. * s.count_ones() as f64 / m as f64);
            }
            d += rho[(i, i)] * (c & (c >> 1) & 0x55).count_ones() as f64 / n as f64;
        }
    }
    (z, d / z, electric / z)
}

#[test]
fn physical_sectors_and_time_steps() {
    for q in [&[][..], &[1, 1], &[1, -1], &[-1, -1], &[1, 1, 1, 1]] {
        let exact = ed(q, None);
        eprintln!("q={q:?} ED={exact:?}");
        let mut errors = vec![];
        let mut observable_errors = vec![];
        for &l in if q.len() == 4 {
            &[2][..]
        } else {
            &[2, 3, 4][..]
        } {
            let reference = ed(q, Some(l));
            let result = sum_paths(&model(l, q), if q.is_empty() { 3 } else { 2 });
            eprintln!("q={q:?} L={l} Z,D,X={result:?}");
            close(result.0 / reference.0, 1., 2e-11);
            close(result.1, reference.1, 2e-11);
            close(result.2, reference.2, 2e-11);
            if q == [1, -1] {
                close(result.1, 0.5 / (1. + (-2. * MU).exp()), 2e-11);
            }
            observable_errors.push(if q == [1, -1] {
                result.2 - exact.2
            } else {
                result.1 - exact.1
            });
            errors.push(result.0 / exact.0 - 1.);
        }
        for errors in [errors, observable_errors] {
            if errors.len() != 3 {
                continue;
            }
            assert!(errors[0].abs() > 1e-7 && errors.windows(2).all(|p| p[1].abs() < p[0].abs()));
            assert!(((4. * errors[2] - errors[0]) / 3.).abs() < errors[2].abs());
        }
    }
}

#[test]
fn constraints_and_atomic_spectrum() {
    for j in [0., J] {
        let (z, d, _) = sum_paths(&ProjectedModel::kondo(base(1, 3), j).unwrap(), 3);
        let target =
            2. * (1. + (2. * MU).exp()) + MU.exp() * ((0.75 * j).exp() + 3. * (-0.25 * j).exp());
        close(z, target, 1e-11);
        close(d, 2. * (2. * MU).exp() / target, 1e-12);
    }
    assert!(ProjectedModel::kondo(base(2, 2), -1.).is_err());
    assert!(ProjectedModel::z2(base(2, 2), H, 0., &[], vec![1, 0]).is_err());
    assert!(
        ProjectedModel::z2(base(4, 2), H, K, &[[0, 1, 2, 3], [3, 2, 1, 0]], vec![1; 4]).is_err()
    );
    assert!(ProjectedModel::z2(base(4, 2), H, K, &[[0, 2, 1, 3]], vec![1; 4]).is_err());
    assert!(model(2, &[1, 1]).trace(&[1, 0]).is_err());
    assert!(model(2, &[]).trace(&[1, 1, 2, 1]).is_err());
}

// ALF 4c690b04, Fields_mod.F90:274-285 and Hamiltonian_Z2_Matter_smod.F90:841-850.
// The Kondo numbers use ALF's four-node quadrature in the physical atomic
// spectrum. They include exp(-beta J/4) and are not finite-Uf simulation data.
#[test]
fn alf_local_weights() {
    let mut previous = f64::INFINITY;
    for (l, tau, flux, z4) in [
        (
            2,
            0.3363755443363322,
            2.2255409284924674,
            14.082055578562283,
        ),
        (
            4,
            0.17323515783466012,
            1.4918246976412703,
            14.138993964242928,
        ),
        (
            8,
            0.08727737447415773,
            1.221_402_758_160_17,
            14.148495088699228,
        ),
    ] {
        let z = sum_paths(&ProjectedModel::kondo(base(1, l), J).unwrap(), 3).0;
        eprintln!("ALF L={l} atomic Z={z} quadrature deficit={}", z - z4);
        assert!(z > z4 && z - z4 < previous / 4.);
        previous = z - z4;
        // Sum all Gauss sectors to remove the seam twist. At t=0 a
        // single link flip creates two temporal mismatches only.
        let mut pair = [0.; 2];
        for q in [[1, 1], [1, -1], [-1, 1], [-1, -1]] {
            let free = HubbardModel::new(base(2, l).graph().clone(), 0., 0., MU, 1., l).unwrap();
            let gauge = ProjectedModel::z2(free, H, 0., &[], q.to_vec()).unwrap();
            let mut x = vec![1; l];
            pair[0] += gauge.trace(&x).unwrap().weight;
            x[0] = -1;
            pair[1] += gauge.trace(&x).unwrap().weight;
        }
        close((pair[1] / pair[0]).sqrt(), tau, 1e-12);
        // Flip the common edge of two squares. Divide out the identical
        // fermion and temporal factors using the K=0 ratio.
        let graph = CsrGraph::from_edges(
            6,
            [(0, 1), (1, 2), (2, 3), (0, 3), (1, 4), (4, 5), (2, 5)]
                .map(|(a, b)| EdgeSpec::new(a, b)),
        )
        .unwrap();
        let shared = graph
            .edges()
            .iter()
            .position(|e| e.source == 1 && e.target == 2)
            .unwrap();
        let band = HubbardModel::new(graph, 1., 0., MU, 1., l).unwrap();
        let ratio = |k| {
            let gauge = ProjectedModel::z2(
                band.clone(),
                H,
                k,
                &[[0, 1, 2, 3], [1, 4, 5, 2]],
                vec![1; 6],
            )
            .unwrap();
            let mut x = vec![1; gauge.field_count()];
            let w = gauge.trace(&x).unwrap().weight;
            x[shared] = -1;
            gauge.trace(&x).unwrap().weight / w
        };
        close(ratio(K) / ratio(0.), flux, 1e-12);
    }
}

#[test]
#[ignore = "release multi-start experiment"]
fn projected_chains() {
    for q in [&[][..], &[1, 1], &[1, -1]] {
        for l in [4, 8] {
            let reference = ed(q, Some(l));
            let target = if q.is_empty() {
                reference.1
            } else {
                reference.2
            };
            let model = model(l, q);
            let mut runs = vec![];
            for index in 0..3 {
                let seed = 427 + index + 10 * l as u64;
                let x = (0..model.field_count())
                    .map(|i| match index {
                        0 => 1,
                        1 => -1,
                        _ if q.is_empty() => 0,
                        _ => parity(i),
                    })
                    .collect();
                let chain = ProjectedChain::new(model.clone(), x)
                    .unwrap()
                    .with_binsize(1000)
                    .unwrap();
                let cfg = RunConfig {
                    thermalization_sweeps: 3000,
                    measurement_sweeps: 100000,
                    binsize: 1000,
                    base_seed: seed,
                    ..Default::default()
                };
                let ctx =
                    Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(seed), 3000, 1000);
                let mut run = Run::from_parts(ctx, chain, TaskId::new(0), RunId::new(0), cfg);
                run.run(103000);
                run.mc().status().unwrap();
                let i = usize::from(!q.is_empty());
                let bins: Vec<_> = run
                    .mc()
                    .joint_bins()
                    .iter()
                    .map(|b| [b[i], 0., b[2], 0.])
                    .collect();
                assert_eq!(bins.len(), 100);
                let output = run.finalize(seed);
                let obs = output
                    .get(if i == 0 {
                        "ProjectedDoubleSigned"
                    } else {
                        "ProjectedElectricSigned"
                    })
                    .unwrap();
                assert_eq!(obs.n_bins, 100);
                close(
                    obs.mean,
                    bins.iter().map(|b| b[0]).sum::<f64>() / 100.,
                    1e-12,
                );
                let r = paired_ratio(&bins, 1e-12).unwrap();
                let (d, se) = (r.mean[0], r.covariance[0][0].sqrt());
                eprintln!(
                    "q={q:?} L={l} start={index} obs={d:.9} SE={se:.9} ref={target:.9} sign={:.6}",
                    r.denominator[0]
                );
                assert!(r.denominator[0] > 5. * r.denominator_error);
                close(d, target, 4. * se);
                for &(other, err) in &runs {
                    close(d, other, 4. * se.hypot(err));
                }
                runs.push((d, se));
            }
        }
    }
}
