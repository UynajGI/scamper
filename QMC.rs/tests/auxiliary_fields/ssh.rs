use super::*;
use nalgebra::Matrix4;

const RING: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 3), (3, 0)];
const CSR: [(usize, usize); 4] = [(0, 1), (1, 2), (2, 3), (0, 3)];
const X: [f64; 16] = [
    0., 1., 0., 2., 1., 0., -1., 1., -1., 0., 1., 0., 0., 1., 2., 1.,
];

fn base() -> HubbardModel {
    let graph = CsrGraph::from_edges(4, RING.map(|(i, j)| EdgeSpec::new(i, j))).unwrap();
    HubbardModel::new(graph, 1., 0., 0., 1., 4).unwrap()
}

fn model(alpha: f64) -> Phonons {
    Phonons::new(base(), 1., 1., alpha, 0.).unwrap()
}

fn direct(alpha: f64, bonds: [(usize, usize); 4]) -> (f64, f64) {
    let mut p = Matrix4::identity();
    for x in X.as_chunks::<4>().0 {
        let mut h = Matrix4::zeros();
        for (i, j) in bonds {
            h[(i, j)] = 1. - alpha * (x[j] - x[i]);
            h[(j, i)] = h[(i, j)];
        }
        let e = h.symmetric_eigen();
        let d = Matrix4::from_diagonal(&e.eigenvalues.map(|a| (a / 4.).exp()));
        p = e.eigenvectors * d * e.eigenvectors.transpose() * p;
    }
    let action: f64 = X
        .iter()
        .enumerate()
        .map(|(k, x)| 2. * (x - X[(k + 4) % 16]).powi(2) + x * x / 8.)
        .sum();
    let f = Matrix4::identity() + p;
    let g = f.try_inverse().unwrap();
    (
        2. * f.determinant().abs().ln() - action,
        -2. * (g[(0, 3)] + g[(3, 0)]),
    )
}

#[test]
fn closing_bond() {
    for alpha in [0., 0.3] {
        let default = model(alpha);
        let ring = default.clone().with_ssh_bond_directions(RING).unwrap();
        for (m, bonds) in [(default, CSR), (ring, RING)] {
            let (log_w, q) = direct(alpha, bonds);
            let c = evaluate(&m, &X).unwrap();
            let g = c.spins.up.green;
            let actual = -2. * (g[(0, 3)] + g[(3, 0)]);
            eprintln!(
                "alpha={alpha} closing={:?} log|W|={} Q={actual}",
                bonds[3], c.log_abs_weight
            );
            close(c.log_abs_weight, log_w, 1e-12);
            close(actual, q, 1e-12);
        }
    }
}

#[test]
fn directions_cover_each_edge_once() {
    for bad in [&RING[..3], &[(0, 1), (1, 2), (2, 3), (3, 0), (0, 3)]] {
        assert!(matches!(
            model(0.3).with_ssh_bond_directions(bad),
            Err(FieldError::Invalid)
        ));
    }
    for bad in [(0, 1), (1, 0), (0, 2), (4, 0), (3, 3)] {
        let mut bonds = RING;
        bonds[3] = bad;
        assert!(matches!(
            model(0.3).with_ssh_bond_directions(bonds),
            Err(FieldError::Invalid)
        ));
    }
}

#[test]
fn directions_survive_mu_changes() {
    let ring = model(0.3).with_ssh_bond_directions(RING).unwrap();
    let expected = model(0.3)
        .with_mu(0.25)
        .unwrap()
        .with_ssh_bond_directions(RING)
        .unwrap();
    for m in [
        ring.with_mu(0.25).unwrap(),
        ring.retune(0.5, 1., 0.5).unwrap(),
    ] {
        assert_eq!(m.identity(), expected.identity());
        assert_eq!(m.blocks(&X, 0), expected.blocks(&X, 0));
    }
}

fn sampler(m: Phonons) -> FieldSampler<Phonons> {
    FieldSampler::new(m, X.to_vec(), 2).unwrap()
}

#[test]
fn default_identity_and_trajectory() {
    let default = model(0.3);
    assert_eq!(
        default.identity(),
        format!("Optical/{}/1.0/1.0/0.3/0.0", base().identity())
    );
    let explicit = default
        .clone()
        .with_ssh_bond_directions(RING)
        .unwrap()
        .with_ssh_bond_directions(CSR)
        .unwrap();
    let mut a = sampler(default);
    let mut b = sampler(explicit);
    let mut rng = Stream::seed_from_u64(218);
    let mut other = rng.clone();
    for _ in 0..12 {
        assert_eq!(a.step(&mut rng).unwrap(), b.step(&mut other).unwrap());
        assert_eq!(a.checkpoint().unwrap(), b.checkpoint().unwrap());
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn carlo_resume_requires_same_directions() {
    let mut a = sampler(model(0.3).with_ssh_bond_directions(RING).unwrap());
    let mut ctx = Context::new(Stream::seed_from_u64(218), 0);
    for _ in 0..5 {
        a.sweep(&mut ctx);
    }
    let saved = a.checkpoint_bytes().unwrap();
    let opposite = RING.map(|(i, j)| (j, i));
    for m in [
        model(0.3),
        model(0.3).with_ssh_bond_directions(opposite).unwrap(),
    ] {
        let mut wrong = sampler(m);
        assert!(wrong.restore_checkpoint_bytes(&saved).is_err());
        assert_eq!(wrong.fields(), &X);
    }
    let mut reordered = RING;
    reordered.reverse();
    let mut b = sampler(model(0.3).with_ssh_bond_directions(reordered).unwrap());
    b.restore_checkpoint_bytes(&saved).unwrap();
    let mut other = Context::restore_from_checkpoint(ctx.checkpoint_state(), ctx.rng.clone(), 1);
    for _ in 0..12 {
        a.sweep(&mut ctx);
        b.sweep(&mut other);
        assert_eq!(a.checkpoint_bytes().unwrap(), b.checkpoint_bytes().unwrap());
    }
}
