use super::common::{assert_close, exact_ising_moments};
use cmc_rs::{
    build_chain, canonical_reweight, enumerate_ising_density_of_states, DiscreteAxis,
    LogDensityOfStates,
};

const OFFSET: f64 = (1_u64 << 30) as f64;

fn assert_shifted_moments(
    result: &cmc_rs::CanonicalReweighting,
    shift: f64,
    log_z: f64,
    mean: f64,
    second: f64,
) {
    // Subtracting the offset cannot recover bits lost when storing the raw moments.
    let spacing = 4.0 * f64::EPSILON * shift.abs();
    assert_close(
        result.log_partition_function() - log_z,
        -result.beta() * shift,
        spacing,
    );
    assert_close(result.mean_energy() - mean, shift, spacing);
    assert_close(
        result.mean_energy_squared(),
        shift * shift + 2.0 * shift * mean + second,
        spacing * shift.abs(),
    );
}

#[test]
fn extreme_reweighting_preserves_resolvable_splittings() {
    let p = 1.0 / (1.0 + 1.0_f64.exp());
    for (gap, gauge) in [(1.0, 1e24), (1e-180, 0.0)] {
        let axis = DiscreteAxis::with_tolerance(vec![0.0, gap], 0.0, 0.0).unwrap();
        let dos = LogDensityOfStates::from_values(vec![gauge; 2], vec![true; 2]).unwrap();
        let result = canonical_reweight(&axis, &dos, 1.0 / gap).unwrap();
        assert_close(result.probabilities()[1], p, 1e-14);
        assert_close(result.heat_capacity(), p * (1.0 - p), 1e-14);
    }
}

#[test]
fn extreme_reweighting_rejects_unrepresentable_raw_moments() {
    let dos = LogDensityOfStates::from_values(vec![0.0; 2], vec![true; 2]).unwrap();
    let axis = DiscreteAxis::new(vec![1e200, 2e200]).unwrap();
    assert!(canonical_reweight(&axis, &dos, 0.0).is_err());
}

#[test]
fn two_level_reweighting_is_independent_of_energy_origin() {
    let dos = LogDensityOfStates::from_values(vec![0.0; 2], vec![true; 2]).unwrap();
    for beta in [0.0_f64, 0.37, 1.0] {
        let p = 1.0 / (1.0 + beta.exp());
        let log_z = (-beta).exp().ln_1p();
        for shift in [0.0, OFFSET, -OFFSET] {
            let axis = DiscreteAxis::new(vec![shift, shift + 1.0]).unwrap();
            let result = canonical_reweight(&axis, &dos, beta).unwrap();
            assert_close(result.probabilities()[0], 1.0 - p, 1e-12);
            assert_close(result.probabilities()[1], p, 1e-12);
            assert_close(result.heat_capacity(), beta * beta * p * (1.0 - p), 1e-12);
            if shift == 0.0 {
                assert_close(result.log_partition_function(), log_z, 1e-14);
                assert_close(result.mean_energy(), p, 1e-14);
                assert_close(result.mean_energy_squared(), p, 1e-14);
            } else {
                assert_shifted_moments(&result, shift, log_z, p, p);
            }
        }
    }
}

#[test]
fn only_visited_level_has_unit_probability_and_zero_heat_capacity() {
    let axis = DiscreteAxis::new(vec![-OFFSET, OFFSET, OFFSET + 1.0]).unwrap();
    let dos =
        LogDensityOfStates::from_values(vec![0.0, 2.0, 0.0], vec![false, true, false]).unwrap();
    for beta in [0.0, 1.0] {
        let result = canonical_reweight(&axis, &dos, beta).unwrap();
        assert_eq!(result.probabilities(), &[0.0, 1.0, 0.0]);
        assert_eq!(result.heat_capacity(), 0.0);
        assert_eq!(result.log_partition_function(), 2.0 - beta * OFFSET);
        assert_eq!(result.mean_energy(), OFFSET);
        assert_eq!(result.mean_energy_squared(), OFFSET * OFFSET);
    }
}

#[test]
fn exact_ising_dos_counts_every_microstate_once() {
    for n in 2..=8 {
        let exact =
            enumerate_ising_density_of_states(&build_chain(n, true), &cmc_rs::IsingModel::new(1.0))
                .unwrap();
        assert_eq!(exact.states(), 1u64 << n);
        assert_eq!(exact.degeneracies().iter().sum::<u64>(), 1u64 << n);
    }
}

#[test]
fn discrete_dos_reweighting_matches_direct_microstate_enumeration() {
    let lattice = build_chain(6, true);
    let exact = enumerate_ising_density_of_states(&lattice, &cmc_rs::IsingModel::new(1.0)).unwrap();
    let axis = exact.axis().unwrap();
    let dos = exact.log_density().unwrap();
    for beta in [0.0, 0.17, 0.63, 1.4] {
        let reweighted = canonical_reweight(&axis, &dos, beta).unwrap();
        let (z, mean_e, mean_e2, _) = exact_ising_moments(&lattice, 1.0, beta);
        assert_close(reweighted.log_partition_function(), z.ln(), 3e-13);
        for shift in [OFFSET, -OFFSET] {
            let shifted_axis =
                DiscreteAxis::new(exact.energies().iter().map(|e| e + shift).collect()).unwrap();
            let shifted = canonical_reweight(&shifted_axis, &dos, beta).unwrap();
            assert_shifted_moments(&shifted, shift, z.ln(), mean_e, mean_e2);
            for (&p, &q) in shifted
                .probabilities()
                .iter()
                .zip(reweighted.probabilities())
            {
                assert_close(p, q, 1e-12);
            }
            assert_close(
                shifted.heat_capacity(),
                beta * beta * (mean_e2 - mean_e * mean_e),
                4e-12,
            );
        }
        assert_close(reweighted.mean_energy(), mean_e, 3e-13);
        assert_close(reweighted.mean_energy_squared(), mean_e2, 3e-12);
        assert_close(reweighted.probabilities().iter().sum(), 1.0, 3e-15);
        assert_close(
            reweighted.heat_capacity(),
            beta * beta * (mean_e2 - mean_e * mean_e),
            4e-12,
        );
    }
}

#[test]
fn dos_additive_gauge_does_not_change_canonical_probabilities() {
    let lattice = build_chain(4, true);
    let exact = enumerate_ising_density_of_states(&lattice, &cmc_rs::IsingModel::new(1.0)).unwrap();
    let axis = exact.axis().unwrap();
    let original = exact.log_density().unwrap();
    let shifted = LogDensityOfStates::from_values(
        original
            .values()
            .iter()
            .map(|value| value + 1_000.0)
            .collect(),
        vec![true; original.bins()],
    )
    .unwrap();
    let left = canonical_reweight(&axis, &original, 0.71).unwrap();
    let right = canonical_reweight(&axis, &shifted, 0.71).unwrap();
    for (&a, &b) in left.probabilities().iter().zip(right.probabilities()) {
        assert_close(a, b, 2e-14);
    }
    assert_close(left.mean_energy(), right.mean_energy(), 2e-13);
}

#[test]
fn wang_landau_lifecycle_and_checkpoint_are_exact_state_machine_properties() {
    use cmc_rs::{WangLandauConfig, WangLandauPhase, WangLandauState, WangLandauTermination};
    let config = WangLandauConfig {
        initial_log_f: 1.0,
        final_log_f: 0.25,
        flatness: 1.0,
        flatness_check_interval: 1,
        discovery_sweeps: 0,
        one_over_t_threshold: 0.0,
        max_adaptation_sweeps: 100,
        minimum_visited_fraction: 1.0,
    };
    let mut state = WangLandauState::new(2, config).unwrap();
    assert_eq!(state.phase(), WangLandauPhase::Adaptation);
    for _ in 0..2 {
        state.record_visit(0);
        state.record_visit(1);
        state.finish_sweep();
    }
    assert_eq!(state.phase(), WangLandauPhase::FrozenProduction);
    assert_eq!(state.termination(), Some(WangLandauTermination::Converged));
    let snapshot = state.save_snapshot();
    let restored = WangLandauState::load_snapshot(&snapshot).unwrap();
    assert_eq!(restored, state);
}

#[test]
fn exact_dos_preserves_the_four_physically_distinct_weighted_levels() {
    use cmc_rs::{Bond, BondType, CsrLattice, IsingModel};
    let epsilon = 1e-11;
    let lattice = CsrLattice::from_edges(
        3,
        vec![
            Bond::new(0, 1, BondType::Generic, 1.0),
            Bond::new(1, 2, BondType::Generic, 1.0 + epsilon),
        ],
    );
    let exact = enumerate_ising_density_of_states(&lattice, &IsingModel::new(1.0)).unwrap();

    // E = -(s0*s1 + (1+epsilon)*s1*s2), so the exact physical
    // levels are ±(2+epsilon) and ±epsilon.  The small middle levels
    // are real splittings caused by the unequal bond weights, not roundoff
    // that may be merged into E=0.
    let expected = [-2.0 - epsilon, -epsilon, epsilon, 2.0 + epsilon];
    assert_eq!(
        exact.energies().len(),
        expected.len(),
        "levels={:?}",
        exact.energies()
    );
    for (&actual, &target) in exact.energies().iter().zip(&expected) {
        assert_close(actual, target, 2e-15);
    }
    assert_eq!(exact.degeneracies(), &[2, 2, 2, 2]);
    assert_eq!(exact.states(), 8);
}
