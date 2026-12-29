//! Controls for the scale-separated fixed-field evaluator.
#![cfg(not(debug_assertions))]

use nalgebra::DMatrix;
use qmc_rs::fermion::dqmc::stabilized_configuration;
use qmc_rs::fermion::HubbardModel;
use qmc_rs::graph::CsrGraph;
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;

#[test]
fn asymmetric_products_match_the_dense_shifted_inverse() {
    let model =
        HubbardModel::new(CsrGraph::chain(5, true).unwrap(), 1.0, 3.0, 0.25, 1.5, 13).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(40513);
    let fields: Vec<i8> = (0..model.field_count())
        .map(|_| if rng.random::<bool>() { 1 } else { -1 })
        .collect();
    let configuration = stabilized_configuration(&model, &fields).unwrap();
    let sites = model.site_count();
    for (spin, result) in [(1.0, configuration.up), (-1.0, configuration.down)] {
        let mut product = DMatrix::identity(sites, sites);
        for slice in 0..model.slices() {
            let matrix = model.slice_matrix(spin, slice, &fields);
            product = DMatrix::from_fn(sites, sites, |row, column| matrix[(row, column)]) * product;
        }
        let shifted = DMatrix::identity(sites, sites) + product;
        let determinant = shifted.determinant();
        let reference = shifted.try_inverse().unwrap();
        assert_eq!(result.sign, determinant.signum());
        assert!((result.log_abs_det - determinant.abs().ln()).abs() < 1e-10);
        for row in 0..sites {
            for column in 0..sites {
                assert!((result.green[(row, column)] - reference[(row, column)]).abs() < 1e-10);
            }
        }
    }
}

#[test]
fn low_temperature_fixed_fields_match_particle_hole_invariants() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x2173);
    for interaction in [1.0, 20.0] {
        let model = HubbardModel::new(
            CsrGraph::square(8, 8, true).unwrap(),
            1.0,
            interaction,
            0.0,
            32.0,
            1024,
        )
        .unwrap();
        let fields: Vec<i8> = (0..model.field_count())
            .map(|_| if rng.random::<bool>() { 1 } else { -1 })
            .collect();
        let configuration = stabilized_configuration(&model, &fields).unwrap();
        let (sign, log_abs) = configuration.sign_and_log_abs_weight();
        let (density, double) = configuration.density_and_double_occupancy();
        let reference_difference =
            model.lambda() * fields.iter().map(|&spin| f64::from(spin)).sum::<f64>();
        let log_difference = configuration.up.log_abs_det - configuration.down.log_abs_det;
        let mut green_error = 0.0_f64;
        let sublattice = |site: usize| {
            if (site / 8 + site % 8).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
        };
        for row in 0..model.site_count() {
            for column in 0..model.site_count() {
                let reference = f64::from(row == column)
                    - sublattice(row) * sublattice(column) * configuration.up.green[(column, row)];
                green_error =
                    green_error.max((reference - configuration.down.green[(row, column)]).abs());
            }
        }
        eprintln!("U={interaction} sign={sign} log_weight={log_abs} density={density} D={double} Green error={green_error} log difference error={}", (log_difference - reference_difference).abs());
        assert_eq!(sign, 1.0);
        assert!(log_abs.is_finite());
        assert!((density - 1.0).abs() < 1e-8);
        assert!(green_error < 1e-7);
        assert!((log_difference - reference_difference).abs() < 1e-7);
    }
}
