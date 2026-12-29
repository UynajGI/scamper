use nalgebra::{Complex as C, DMatrix};
use qmc_rs::impurity::{
    fermionic::{
        local_matrix_trace::{LocalOperator, LocalOperatorKind::*},
        LocalMatrixTrace,
    },
    two_particle::*,
};
use std::f64::consts::PI;

#[test]
fn atomic_trace_order_and_density() {
    let energies = [0., -1., -1., 0.];
    let atom = LocalMatrixTrace::new(
        2.,
        2,
        DMatrix::from_diagonal(&nalgebra::DVector::from_column_slice(&energies)),
    )
    .unwrap();
    let op = |tau, flavour, kind| LocalOperator { tau, flavour, kind };
    let mut ops = [
        op(0., 0, Annihilate),
        op(0.25, 0, Create),
        op(0.5, 1, Annihilate),
        op(0.75, 1, Create),
    ];
    let double = 0.5 / (1. + 2f64.exp());
    let expected = double * 0.5f64.exp();
    assert!((atomic_four_point(&atom, ops).unwrap() - expected).abs() < 1e-12);
    ops.swap(1, 2);
    assert!((atomic_four_point(&atom, ops).unwrap() + expected).abs() < 1e-12);
    ops[0].tau = ops[1].tau;
    assert!(atomic_four_point(&atom, ops).is_err());
    let n = |bit: usize| {
        DMatrix::from_fn(
            4,
            4,
            |i, j| if i == j { ((i >> bit) & 1) as f64 } else { 0. },
        )
    };
    assert!(
        (density_response(2., 1., &energies, &n(0), &n(1)).unwrap() - double + 0.25).abs() < 1e-12
    );
}

#[test]
fn bonding_antibonding_density() {
    let n = DMatrix::from_element(2, 2, 0.5);
    let response = |t| density_response(2., t, &[-1., 1.], &n, &n).unwrap();
    assert!((response(1.) - 0.25 / 2f64.cosh()).abs() < 1e-13);
    assert!((response(0.25) - response(1.75)).abs() < 1e-13);
    assert!(density_response(2., -1., &[-1., 1.], &n, &n).is_err());
}

#[test]
fn hubbard_atom_vertex_and_wick_limit() {
    // U=2, mu=1. At +/-i the two equally likely spectator sectors have
    // |G_sector|^2=1/2 while |<G>|^2=1/4.
    let atom = [0., -1., -1., 0.];
    let ph = atomic_particle_hole(PI, &atom, 0, -1, 0, 0).unwrap();
    assert!((ph.connected - 0.25).norm() < 1e-13);
    assert!((ph.vertex + 4. * PI).norm() < 1e-12);
    let crossed = atomic_particle_hole(PI, &atom, 0, -1, -1, 1).unwrap();
    assert!((crossed.vertex + ph.vertex).norm() < 1e-12);
    let free = atomic_particle_hole(PI, &[0., -1., -1., -2.], 0, -1, 0, 0).unwrap();
    assert!(free.vertex.norm() < 1e-12);
    assert!(atomic_particle_hole(PI, &atom, 2, -1, 0, 0).is_err());
}

#[test]
fn w2dynamics_particle_hole_and_amputation() {
    let g = |_: usize, n: i32| Some(C::new(-0.5, (2 * n + 1) as f64).inv());
    let raw = C::new(0.12, 0.03);
    let ph = |right, w| particle_hole(PI, (0, -1), right, w, raw, g).unwrap();
    let diag = ph((0, -1), 0);
    assert!((diag.chi - C::new(0.6, 0.67)).norm() < 1e-13);
    assert!((diag.connected - raw).norm() < 1e-13);
    assert!((ph((0, 0), 0).connected - C::new(-0.68, 0.03)).norm() < 1e-13);
    assert!((ph((0, -1), -1).connected - C::new(-0.11783784, -0.14297297)).norm() < 1e-8);
    assert!((ph((0, -1), 1).vertex + PI * C::new(0.92, 0.03) / 0.64).norm() < 1e-12);
    assert_eq!(ph((1, -1), 1).connected, raw);
    assert!(particle_hole(PI, (0, 0), (0, 0), 0, raw, |_, _| Some(C::default())).is_err());
}
