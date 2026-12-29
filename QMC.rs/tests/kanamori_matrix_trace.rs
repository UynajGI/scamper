use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::impurity::fermionic::local_matrix_trace::{
    LocalMatrixTrace, LocalOperator,
    LocalOperatorKind::{Annihilate, Create},
};
use qmc_rs::impurity::fermionic::KanamoriInteraction;

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual={actual:.12e}, expected={expected:.12e}, tolerance={tolerance:.2e}"
    );
}

#[test]
fn two_orbital_kanamori_atomic_multiplets_and_thermal_observables() {
    let (u, j, epsilon, beta) = (4.0, 0.65, -0.8, 1.7);
    let interaction = KanamoriInteraction::new(u, u - 2.0 * j, j, j).unwrap();
    let atom = LocalMatrixTrace::kanamori(beta, &[epsilon; 2], interaction).unwrap();
    let two_particle = [0b0011, 0b0101, 0b0110, 0b1001, 0b1010, 0b1100];
    let subspace = DMatrix::from_fn(6, 6, |i, k| {
        atom.hamiltonian()[(two_particle[i], two_particle[k])]
    });
    let mut levels = SymmetricEigen::new(subspace)
        .eigenvalues
        .as_slice()
        .to_vec();
    levels.sort_by(f64::total_cmp);
    let expected = [u - 3.0 * j, u - 3.0 * j, u - 3.0 * j, u - j, u - j, u + j];
    for (level, interaction_energy) in levels.into_iter().zip(expected) {
        close(level, 2.0 * epsilon + interaction_energy, 4e-14);
    }

    let one = (-beta * epsilon).exp();
    let triplet = (-beta * (2.0 * epsilon + u - 3.0 * j)).exp();
    let singlet = (-beta * (2.0 * epsilon + u - j)).exp();
    let upper_singlet = (-beta * (2.0 * epsilon + u + j)).exp();
    let three = (-beta * (3.0 * epsilon + 3.0 * u - 5.0 * j)).exp();
    let four = (-beta * (4.0 * epsilon + 6.0 * u - 10.0 * j)).exp();
    let two = 3.0 * triplet + 2.0 * singlet + upper_singlet;
    let partition = 1.0 + 4.0 * one + two + 4.0 * three + four;
    let occupancy = (one + two / 2.0 + 3.0 * three + four) / partition;
    let double = ((singlet + upper_singlet) / 2.0 + 2.0 * three + four) / partition;
    close(atom.log_partition(), partition.ln(), 2e-14);
    for (&value, expected) in atom
        .atomic_occupations()
        .iter()
        .zip([occupancy; 4].into_iter().chain([double; 2]))
    {
        close(value, expected, 2e-14);
    }
    close(atom.atomic_green(0, 0.0).unwrap(), occupancy - 1.0, 2e-14);
    close(atom.atomic_green(0, beta).unwrap(), -occupancy, 2e-14);
}

#[test]
fn time_ordered_fermion_strings_distinguish_spin_exchange_and_pair_hopping() {
    let (u, j, beta) = (3.0, 0.5, 2.0);
    let full = LocalMatrixTrace::kanamori(
        beta,
        &[0.0; 2],
        KanamoriInteraction::new(u, u - 2.0 * j, j, j).unwrap(),
    )
    .unwrap();
    let mut diagonal = full.hamiltonian().clone();
    for i in 0..16 {
        for k in 0..16 {
            if i != k {
                diagonal[(i, k)] = 0.0;
            }
        }
    }
    let projected = LocalMatrixTrace::new(beta, 4, diagonal).unwrap();
    for (flavours, expected) in [
        ([0, 1, 3, 2], -(-beta * u).exp() * (beta * j).sinh()),
        (
            [0, 3, 2, 1],
            (-beta * (u - 2.0 * j)).exp() * (beta * j).sinh(),
        ),
    ] {
        let operators: Vec<_> = flavours
            .into_iter()
            .zip([Annihilate, Annihilate, Create, Create])
            .enumerate()
            .map(|(i, (flavour, kind))| LocalOperator {
                tau: 1.0 + i as f64 * 1e-8,
                flavour,
                kind,
            })
            .collect();
        let trace = full.operator_trace(&operators).unwrap();
        let value = trace.sign * (trace.log_abs - beta * full.energy_origin()).exp();
        close(value, expected, 3e-9);
        assert_eq!(projected.operator_trace(&operators).unwrap().sign, 0.0);
    }
}

#[test]
fn local_trace_keeps_rare_weights_in_log_space() {
    let beta = 2.0;
    let atom = LocalMatrixTrace::kanamori(
        beta,
        &[2000.0],
        KanamoriInteraction::from_slater(0.0, 0.0).unwrap(),
    )
    .unwrap();
    let mut operators = [
        LocalOperator {
            tau: 0.2,
            flavour: 0,
            kind: Create,
        },
        LocalOperator {
            tau: 1.0,
            flavour: 0,
            kind: Annihilate,
        },
    ];
    let trace = atom.operator_trace(&operators).unwrap();
    assert_eq!(trace.sign, 1.0);
    close(trace.log_abs, -1600.0, 1e-12);
    close(
        atom.atomic_green_bin(0, 0., beta).unwrap(),
        -1. / 4000.,
        1e-15,
    );
    assert!(atom.atomic_green_bin(0, beta, beta).is_err());
    operators.swap(0, 1);
    assert!(atom.operator_trace(&operators).is_err());
}

#[test]
fn custom_local_hamiltonian_rejects_incompatible_blocks() {
    let mut hamiltonian = DMatrix::zeros(4, 4);
    hamiltonian[(1, 2)] = 1.0;
    hamiltonian[(2, 1)] = 1.0;
    let error = LocalMatrixTrace::new(1.0, 2, hamiltonian).unwrap_err();
    assert!(error.to_string().contains("spin populations"));
}
