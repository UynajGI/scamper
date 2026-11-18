//! Validation of the electron-phonon CT-INT sampler for the Holstein chain.
//!
//! The reference values come from three independent places:
//!
//! * the free-fermion limit `g = 0`, where every observable is a single
//!   determinant of bare propagators and is known to machine precision;
//! * the closed-form single-site trace, which is exact because one phonon mode
//!   couples to a density that can only be `0`, `1` or `2` (two flavours), so
//!   the phonon trace of every charge sector is a shifted oscillator;
//! * exact diagonalization of the joint fermion-phonon Fock space with the
//!   local phonon space truncated at `phonons` states, which is the method used
//!   by `holstein.rs` and by the second-order tests.

use nalgebra::{DMatrix, SymmetricEigen};
use qmc_rs::diagrammatic::{DiagrammaticError, EpCtintSampler, HolsteinLattice};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

// ── Exact diagonalization in the truncated fermion-phonon Fock space ──────

/// Exact expectation values of the Holstein chain, per site.
struct FockExact {
    energy: f64,
    density: f64,
    double_occupancy: f64,
    kinetic_energy: f64,
    phonon_number: f64,
    electron_phonon_energy: f64,
}

/// Mixed-radix bookkeeping for `sites * flavours` spin orbitals and `sites`
/// local phonon modes truncated at `phonons` states.
struct Fock {
    sites: usize,
    flavors: usize,
    phonons: usize,
}

impl Fock {
    fn fermion_dim(&self) -> usize {
        1usize << (self.sites * self.flavors)
    }

    fn phonon_dim(&self) -> usize {
        self.phonons.pow(self.sites as u32)
    }

    fn dim(&self) -> usize {
        self.fermion_dim() * self.phonon_dim()
    }

    fn index(&self, fermion: usize, phonon: usize) -> usize {
        fermion + self.fermion_dim() * phonon
    }

    /// Occupations of the `sites` local phonon modes.
    fn occupations(&self, mut phonon: usize) -> Vec<usize> {
        let mut occupations = vec![0; self.sites];
        for occupation in occupations.iter_mut() {
            *occupation = phonon % self.phonons;
            phonon /= self.phonons;
        }
        occupations
    }

    fn phonon_index(&self, occupations: &[usize]) -> usize {
        let mut index = 0;
        for (site, &occupation) in occupations.iter().enumerate() {
            index += occupation * self.phonons.pow(site as u32);
        }
        index
    }

    fn occupied(&self, fermion: usize, site: usize, flavor: usize) -> bool {
        (fermion >> (flavor * self.sites + site)) & 1 == 1
    }
}

/// Parity of the occupied spin orbitals strictly between two positions.
fn hopping_sign(fermion: usize, low: usize, high: usize) -> f64 {
    let mut occupied = 0;
    for position in (low + 1)..high {
        occupied += (fermion >> position) & 1;
    }
    if occupied % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Exact diagonalization of the truncated Holstein chain.
#[allow(clippy::too_many_arguments)]
fn fock_exact(
    sites: usize,
    flavors: usize,
    hopping: f64,
    epsilon: f64,
    omega: f64,
    coupling: f64,
    beta: f64,
    phonons: usize,
) -> FockExact {
    let space = Fock {
        sites,
        flavors,
        phonons,
    };
    let dim = space.dim();
    let mut hamiltonian = DMatrix::<f64>::zeros(dim, dim);
    let mut kinetic_operator = DMatrix::<f64>::zeros(dim, dim);
    let mut phonon_operator = DMatrix::<f64>::zeros(dim, dim);
    let mut phonon_number = vec![0.0; dim];
    let mut fermion_number = vec![0.0; dim];
    let mut doubles = vec![0.0; dim];

    for fermion in 0..space.fermion_dim() {
        let mut particles = 0.0;
        for site in 0..sites {
            for flavor in 0..flavors {
                if space.occupied(fermion, site, flavor) {
                    particles += 1.0;
                }
            }
        }
        let mut double_occupancy = 0.0;
        if flavors == 2 {
            for site in 0..sites {
                if space.occupied(fermion, site, 0) && space.occupied(fermion, site, 1) {
                    double_occupancy += 1.0;
                }
            }
        }
        for phonon in 0..space.phonon_dim() {
            let index = space.index(fermion, phonon);
            let occupations = space.occupations(phonon);
            let bosons: f64 = occupations
                .iter()
                .map(|&occupation| occupation as f64)
                .sum();
            fermion_number[index] = particles;
            phonon_number[index] = bosons;
            doubles[index] = double_occupancy;
            hamiltonian[(index, index)] += epsilon * particles + omega * bosons;
            for site in 0..sites {
                let density: f64 = (0..flavors)
                    .map(|flavor| {
                        if space.occupied(fermion, site, flavor) {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .sum();
                if density == 0.0 {
                    continue;
                }
                let occupation = occupations[site];
                if occupation + 1 < phonons {
                    let mut raised = occupations.clone();
                    raised[site] += 1;
                    let target = space.index(fermion, space.phonon_index(&raised));
                    let element = coupling * density * ((occupation + 1) as f64).sqrt();
                    hamiltonian[(target, index)] = element;
                    hamiltonian[(index, target)] = element;
                    phonon_operator[(target, index)] = element;
                    phonon_operator[(index, target)] = element;
                }
                if occupation > 0 {
                    let mut lowered = occupations.clone();
                    lowered[site] -= 1;
                    let target = space.index(fermion, space.phonon_index(&lowered));
                    let element = coupling * density * (occupation as f64).sqrt();
                    hamiltonian[(target, index)] = element;
                    hamiltonian[(index, target)] = element;
                    phonon_operator[(target, index)] = element;
                    phonon_operator[(index, target)] = element;
                }
            }
        }
        for flavor in 0..flavors {
            for site in 0..sites.saturating_sub(1) {
                if !space.occupied(fermion, site, flavor)
                    || space.occupied(fermion, site + 1, flavor)
                {
                    continue;
                }
                let low = flavor * sites + site;
                let high = low + 1;
                let element = -hopping * hopping_sign(fermion, low, high);
                let target_fermion = fermion ^ (1 << low) ^ (1 << high);
                for phonon in 0..space.phonon_dim() {
                    let source = space.index(fermion, phonon);
                    let target = space.index(target_fermion, phonon);
                    hamiltonian[(target, source)] = element;
                    hamiltonian[(source, target)] = element;
                    kinetic_operator[(target, source)] = element;
                    kinetic_operator[(source, target)] = element;
                }
            }
        }
    }

    let eigen = SymmetricEigen::new(hamiltonian);
    let minimum = eigen
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let weights: Vec<f64> = eigen
        .eigenvalues
        .iter()
        .map(|&energy| (-beta * (energy - minimum)).exp())
        .collect();
    let partition: f64 = weights.iter().sum();
    let mut energy = 0.0;
    let mut kinetic_energy = 0.0;
    let mut electron_phonon_energy = 0.0;
    let mut phonons_mean = 0.0;
    let mut density = 0.0;
    let mut double_occupancy = 0.0;
    for (mode, &weight) in weights.iter().enumerate() {
        let probability = weight / partition;
        let vector = eigen.eigenvectors.column(mode);
        energy += probability * eigen.eigenvalues[mode];
        kinetic_energy += probability * vector.dot(&(&kinetic_operator * vector));
        electron_phonon_energy += probability * vector.dot(&(&phonon_operator * vector));
        for index in 0..dim {
            let population = probability * vector[index] * vector[index];
            phonons_mean += population * phonon_number[index];
            density += population * fermion_number[index];
            double_occupancy += population * doubles[index];
        }
    }
    let scale = sites as f64;
    FockExact {
        energy: energy / scale,
        density: density / scale,
        double_occupancy: double_occupancy / scale,
        kinetic_energy: kinetic_energy / scale,
        phonon_number: phonons_mean / scale,
        electron_phonon_energy: electron_phonon_energy / scale,
    }
}

/// `1/(e^{beta energy} + 1)` without overflow.
fn fermi(energy: f64, beta: f64) -> f64 {
    let exponent = beta * energy;
    1.0 / (1.0 + exponent.exp())
}

/// One-site, two-flavour model at zero on-site energy.
fn single_site(coupling: f64, omega: f64, beta: f64) -> HolsteinLattice {
    HolsteinLattice::new(1, 2, 0.0, 0.0, omega, coupling, beta).expect("model")
}

fn seeded(seed: u64) -> Xoshiro256PlusPlus {
    Xoshiro256PlusPlus::seed_from_u64(seed)
}

/// Assert that `mc` agrees with `reference` within `tolerance` and print the gap.
fn report(quantity: &str, mc: f64, error: f64, reference: f64, tolerance: f64) {
    let z = if error > 0.0 {
        (mc - reference) / error
    } else {
        f64::NAN
    };
    println!(
        "{quantity:<22} mc {mc:.6} +/- {error:.6}  reference {reference:.6}  gap {:+.3e}  z {z:+.2}",
        mc - reference
    );
    assert!(
        (mc - reference).abs() <= tolerance,
        "{quantity}: mc {mc} reference {reference} gap {} tolerance {tolerance}",
        mc - reference
    );
}

/// Assert a quantity against a reference and print the gap.
fn assert_close(quantity: &str, value: f64, reference: f64, tolerance: f64) {
    println!(
        "{quantity:<22} value {value:.8}  reference {reference:.8}  gap {:+.3e}",
        value - reference
    );
    assert!(
        (value - reference).abs() <= tolerance,
        "{quantity}: value {value} reference {reference} gap {} tolerance {tolerance}",
        value - reference
    );
}

// ── Anchor 1: the free-fermion limit is exact ────────────────────────────

#[test]
fn free_fermion_limit_is_exact() {
    let beta = 4.0;
    let sites = 6;
    let flavors = 2;
    let hopping = 1.0;
    let epsilon = -0.35;
    let model =
        HolsteinLattice::new(sites, flavors, hopping, epsilon, 1.0, 0.0, beta).expect("model");
    let mut sampler = EpCtintSampler::new(model.clone(), 16).expect("sampler");
    let mut rng = seeded(11);
    let run = sampler.run(20, 400, &mut rng);

    // At zero coupling every proposal to insert a line has weight zero, so the
    // chain stays in the empty configuration and every measurement is exact.
    assert_eq!(sampler.order(), 0);
    assert!((run.average_sign - 1.0).abs() < 1.0e-15);

    let mut density = 0.0;
    let mut energy = 0.0;
    for &mode in model.eigenvalues() {
        let occupation = fermi(mode, beta);
        density += occupation;
        energy += mode * occupation;
    }
    let density = flavors as f64 * density / sites as f64;
    // The sampler reports the total energy, including the free phonon energy
    // `omega0 * n_B` per site, which survives at `g = 0`.
    let energy = flavors as f64 * energy / sites as f64 + model.omega() * model.boson_occupation();

    assert!(
        (run.density - density).abs() < 1.0e-9,
        "{} vs {density}",
        run.density
    );
    assert!(
        (run.energy - energy).abs() < 1.0e-9,
        "{} vs {energy}",
        run.energy
    );
    assert!((run.density - density).abs() < 1.0e-9);
    println!(
        "free limit: density {density:.12} energy {energy:.12} order {}",
        run.average_order
    );
}

// ── Anchor 2: the single-site polaron against the closed form ────────────

#[test]
fn single_site_matches_closed_form() {
    for &(coupling, omega, beta) in &[(0.1, 1.0, 4.0), (0.3, 1.0, 4.0), (0.3, 0.5, 6.0)] {
        let model = single_site(coupling, omega, beta);
        let exact = model.exact_single_site().expect("single site");
        let mut sampler = EpCtintSampler::new(model.clone(), 20).expect("sampler");
        let mut rng = seeded(23);
        let run = sampler.run(1_000, 20_000, &mut rng);
        println!(
            "g {coupling} omega {omega} beta {beta}: order {:.3} sign {:.4} acceptance {:.3}",
            run.average_order, run.average_sign, run.acceptance
        );
        report(
            "density",
            run.density,
            run.density_error,
            exact.density,
            5.0 * run.density_error + 2.0e-3,
        );
        report(
            "double occupancy",
            run.double_occupancy,
            run.double_occupancy_error,
            exact.double_occupancy,
            5.0 * run.double_occupancy_error + 2.0e-3,
        );
        report(
            "energy",
            run.energy,
            run.energy_error,
            exact.energy,
            5.0 * run.energy_error + 2.0e-3,
        );
        report(
            "phonon number",
            run.phonon_number,
            run.phonon_number_error,
            exact.phonon_number,
            5.0 * run.phonon_number_error + 2.0e-3,
        );
    }
}

// ── Anchor 2b: Fock-space exact diagonalization and its truncation error ─

#[test]
fn single_site_matches_fock_ed() {
    let (coupling, omega, beta) = (0.3, 1.0, 4.0);
    let closed = single_site(coupling, omega, beta)
        .exact_single_site()
        .expect("single site");
    let coarse = fock_exact(1, 2, 0.0, 0.0, omega, coupling, beta, 6);
    let fine = fock_exact(1, 2, 0.0, 0.0, omega, coupling, beta, 12);
    println!(
        "Fock truncation: 6 states density {:.10} energy {:.10}; 12 states density {:.10} energy {:.10}",
        coarse.density, coarse.energy, fine.density, fine.energy
    );
    // The closed form is exact for one site, so the difference is the Fock
    // truncation error of the 12-state calculation.
    assert_close("fock density (12)", fine.density, closed.density, 1.0e-9);
    assert_close("fock energy (12)", fine.energy, closed.energy, 1.0e-9);
    assert_close(
        "fock double (12)",
        fine.double_occupancy,
        closed.double_occupancy,
        1.0e-9,
    );
    assert_close(
        "fock phonons (12)",
        fine.phonon_number,
        closed.phonon_number,
        1.0e-9,
    );
    assert_close(
        "fock e-ph (12)",
        fine.electron_phonon_energy,
        fine.energy - omega * fine.phonon_number,
        1.0e-9,
    );

    let model = single_site(coupling, omega, beta);
    let mut sampler = EpCtintSampler::new(model, 20).expect("sampler");
    let mut rng = seeded(29);
    let run = sampler.run(1_000, 20_000, &mut rng);
    report(
        "ed density",
        run.density,
        run.density_error,
        fine.density,
        5.0 * run.density_error + 2.0e-3,
    );
    report(
        "ed energy",
        run.energy,
        run.energy_error,
        fine.energy,
        5.0 * run.energy_error + 2.0e-3,
    );
    report(
        "ed double",
        run.double_occupancy,
        run.double_occupancy_error,
        fine.double_occupancy,
        5.0 * run.double_occupancy_error + 2.0e-3,
    );
}

// ── Anchor 2c: a two-site chain, where the hopping enters the determinants ─

#[test]
fn two_site_chain_matches_fock_ed() {
    let (sites, flavors, hopping, epsilon, omega, coupling, beta) = (2, 2, 1.0, 0.0, 1.0, 0.2, 2.0);
    let fine = fock_exact(sites, flavors, hopping, epsilon, omega, coupling, beta, 6);
    let coarse = fock_exact(sites, flavors, hopping, epsilon, omega, coupling, beta, 5);
    println!(
        "two-site Fock: 6 states density {:.8} energy {:.8} kinetic {:.8} double {:.8} phonons {:.8}",
        fine.density, fine.energy, fine.kinetic_energy, fine.double_occupancy, fine.phonon_number
    );
    println!(
        "two-site Fock truncation (6 vs 5): density {:+.3e} energy {:+.3e} phonons {:+.3e}",
        fine.density - coarse.density,
        fine.energy - coarse.energy,
        fine.phonon_number - coarse.phonon_number
    );
    let model = HolsteinLattice::new(sites, flavors, hopping, epsilon, omega, coupling, beta)
        .expect("model");
    let mut sampler = EpCtintSampler::new(model, 16).expect("sampler");
    let mut rng = seeded(31);
    let run = sampler.run(1_000, 20_000, &mut rng);
    println!(
        "two-site MC: order {:.3} sign {:.4} acceptance {:.3}",
        run.average_order, run.average_sign, run.acceptance
    );
    report(
        "density",
        run.density,
        run.density_error,
        fine.density,
        5.0 * run.density_error + 3.0e-3,
    );
    report(
        "energy",
        run.energy,
        run.energy_error,
        fine.energy,
        5.0 * run.energy_error + 3.0e-3,
    );
    report(
        "kinetic energy",
        run.kinetic_energy,
        run.kinetic_energy_error,
        fine.kinetic_energy,
        5.0 * run.kinetic_energy_error + 3.0e-3,
    );
    report(
        "double occupancy",
        run.double_occupancy,
        run.double_occupancy_error,
        fine.double_occupancy,
        5.0 * run.double_occupancy_error + 3.0e-3,
    );
    report(
        "phonon number",
        run.phonon_number,
        run.phonon_number_error,
        fine.phonon_number,
        5.0 * run.phonon_number_error + 3.0e-3,
    );
}

// ── Anchor 3: the g^2 coefficient of the perturbative expansion ──────────

#[test]
fn second_order_coefficient_matches_perturbation_theory() {
    let (omega, beta) = (1.0, 4.0);
    let base = single_site(0.0, omega, beta)
        .exact_single_site()
        .expect("single site");
    let step = 1.0e-3;
    let shifted = single_site(step, omega, beta)
        .exact_single_site()
        .expect("single site");
    let squared = step * step;
    // dn/dg^2 = beta/omega0, dd/dg^2 = 5/8 beta/omega0, dE/dg^2 = -<n^2>_0/omega0
    // with <n^2>_0 = 3/2 for two flavours at half filling.
    assert_close(
        "density slope",
        (shifted.density - base.density) / squared,
        beta / omega,
        5.0e-3,
    );
    assert_close(
        "double occupancy slope",
        (shifted.double_occupancy - base.double_occupancy) / squared,
        0.625 * beta / omega,
        5.0e-3,
    );
    assert_close(
        "energy slope",
        (shifted.energy - base.energy) / squared,
        -1.5 / omega,
        5.0e-3,
    );

    // The Monte Carlo chain must reproduce the same coefficient at small but
    // non-zero coupling, where the O(g^4) remainder is below the error bar.
    let small = 0.05;
    let model = single_site(small, omega, beta);
    let exact = model.exact_single_site().expect("single site");
    let mut sampler = EpCtintSampler::new(model, 20).expect("sampler");
    let mut rng = seeded(37);
    let run = sampler.run(1_000, 20_000, &mut rng);
    report(
        "small-g density",
        run.density,
        run.density_error,
        exact.density,
        5.0 * run.density_error + 2.0e-3,
    );
    report(
        "small-g double",
        run.double_occupancy,
        run.double_occupancy_error,
        exact.double_occupancy,
        5.0 * run.double_occupancy_error + 2.0e-3,
    );
    // <m> = beta g^2 <n^2>_0 / omega0 + O(g^4).
    assert_close(
        "average order",
        run.average_order,
        beta * small * small * 1.5 / omega,
        1.0e-2,
    );
}

// ── Anchor 4: sign statistics ────────────────────────────────────────────

#[test]
fn average_sign_is_reported() {
    let mut table = Vec::new();
    for &(coupling, omega, beta) in &[(0.1, 1.0, 4.0), (0.3, 1.0, 4.0), (0.6, 1.0, 8.0)] {
        let model = single_site(coupling, omega, beta);
        let mut sampler = EpCtintSampler::new(model, 20).expect("sampler");
        let mut rng = seeded(41);
        let run = sampler.run(1_000, 6_000, &mut rng);
        println!(
            "sign: 1 site g {coupling} omega {omega} beta {beta} -> {:.6} (order {:.3})",
            run.average_sign, run.average_order
        );
        assert!(run.average_sign > 0.0 && run.average_sign <= 1.0 + 1.0e-12);
        table.push((coupling, run.average_sign));
    }
    for &(sites, flavors, epsilon, coupling, beta) in &[
        (4, 2, 0.0, 0.2, 4.0),
        (4, 1, 0.0, 0.5, 6.0),
        (4, 1, 0.6, 0.5, 6.0),
        (2, 2, 0.0, 0.6, 8.0),
    ] {
        let model =
            HolsteinLattice::new(sites, flavors, 1.0, epsilon, 1.0, coupling, beta).expect("model");
        let mut sampler = EpCtintSampler::new(model, 16).expect("sampler");
        let mut rng = seeded(43);
        let run = sampler.run(500, 3_000, &mut rng);
        println!(
            "sign: {sites} sites {flavors} flavour(s) eps {epsilon} g {coupling} beta {beta} -> {:.6} (order {:.3} acceptance {:.3})",
            run.average_sign, run.average_order, run.acceptance
        );
        assert!(run.average_sign > 0.0 && run.average_sign <= 1.0 + 1.0e-12);
        table.push((coupling, run.average_sign));
    }
    assert!(table.iter().all(|&(_, sign)| sign > 0.0));
}

// ── Anchor 5: reproducibility and parameter validation ───────────────────

#[test]
fn same_seed_is_bitwise_reproducible() {
    let model = single_site(0.3, 1.0, 4.0);
    let mut first = EpCtintSampler::new(model.clone(), 16).expect("sampler");
    let mut second = EpCtintSampler::new(model, 16).expect("sampler");
    let run_first = first.run(500, 5_000, &mut seeded(53));
    let run_second = second.run(500, 5_000, &mut seeded(53));
    assert_eq!(run_first.samples, run_second.samples);
    for (left, right) in [
        (run_first.density, run_second.density),
        (run_first.double_occupancy, run_second.double_occupancy),
        (run_first.energy, run_second.energy),
        (run_first.average_order, run_second.average_order),
        (run_first.average_sign, run_second.average_sign),
        (run_first.phonon_number, run_second.phonon_number),
    ] {
        assert_eq!(left.to_bits(), right.to_bits(), "{left} vs {right}");
    }
    assert_eq!(first.order(), second.order());
    assert_eq!(
        first
            .lines()
            .iter()
            .map(|line| line.tau.to_bits())
            .collect::<Vec<_>>(),
        second
            .lines()
            .iter()
            .map(|line| line.tau.to_bits())
            .collect::<Vec<_>>()
    );
}

fn expect_parameter<T>(result: Result<T, DiagrammaticError>, field: &str) {
    match result {
        Err(DiagrammaticError::InvalidParameter { field: got, reason }) => {
            assert_eq!(got, field);
            assert!(!reason.is_empty());
            let shown = DiagrammaticError::InvalidParameter { field: got, reason };
            assert!(shown.to_string().contains(&format!("`{field}`")));
        }
        Ok(_) => panic!("expected an invalid-parameter error for {field}"),
    }
}

#[test]
fn invalid_parameters_are_rejected() {
    expect_parameter(HolsteinLattice::new(0, 2, 1.0, 0.0, 1.0, 0.1, 4.0), "sites");
    expect_parameter(
        HolsteinLattice::new(2, 0, 1.0, 0.0, 1.0, 0.1, 4.0),
        "flavors",
    );
    expect_parameter(
        HolsteinLattice::new(2, 3, 1.0, 0.0, 1.0, 0.1, 4.0),
        "flavors",
    );
    expect_parameter(
        HolsteinLattice::new(2, 2, f64::NAN, 0.0, 1.0, 0.1, 4.0),
        "hopping",
    );
    expect_parameter(
        HolsteinLattice::new(2, 2, 1.0, f64::INFINITY, 1.0, 0.1, 4.0),
        "epsilon",
    );
    expect_parameter(HolsteinLattice::new(2, 2, 1.0, 0.0, 0.0, 0.1, 4.0), "omega");
    expect_parameter(
        HolsteinLattice::new(2, 2, 1.0, 0.0, -1.0, 0.1, 4.0),
        "omega",
    );
    expect_parameter(
        HolsteinLattice::new(2, 2, 1.0, 0.0, f64::NAN, 0.1, 4.0),
        "omega",
    );
    expect_parameter(
        HolsteinLattice::new(2, 2, 1.0, 0.0, 1.0, -0.1, 4.0),
        "coupling",
    );
    expect_parameter(
        HolsteinLattice::new(2, 2, 1.0, 0.0, 1.0, f64::NAN, 4.0),
        "coupling",
    );
    expect_parameter(HolsteinLattice::new(2, 2, 1.0, 0.0, 1.0, 0.1, 0.0), "beta");
    expect_parameter(
        HolsteinLattice::new(2, 2, 1.0, 0.0, 1.0, 0.1, f64::NAN),
        "beta",
    );
    let model = single_site(0.1, 1.0, 4.0);
    expect_parameter(EpCtintSampler::new(model, 0), "proposals_per_sweep");
}

// ── Anchor 6: custom one-body matrices ──────────────────────────────────

/// Explicit open-chain tridiagonal matrix, written out independently of the
/// parameter constructor.
fn chain_matrix(sites: usize, hopping: f64, epsilon: f64) -> DMatrix<f64> {
    let mut matrix = DMatrix::<f64>::zeros(sites, sites);
    for site in 0..sites {
        matrix[(site, site)] = epsilon;
        if site + 1 < sites {
            matrix[(site, site + 1)] = -hopping;
            matrix[(site + 1, site)] = -hopping;
        }
    }
    matrix
}

/// Periodic ring: the bonds close around the ring, a geometry the parameter
/// constructor cannot express.
fn ring_matrix(sites: usize, hopping: f64) -> DMatrix<f64> {
    let mut matrix = DMatrix::<f64>::zeros(sites, sites);
    for row in 0..sites {
        for column in 0..sites {
            if (row + 1) % sites == column || (column + 1) % sites == row {
                matrix[(row, column)] = -hopping;
            }
        }
    }
    matrix
}

/// The parameter constructor is the open chain: `new` and an explicit
/// tridiagonal matrix hand back the same spectrum, occupations, propagators
/// and kernels.
#[test]
fn parameter_path_matches_explicit_matrix_path() {
    let tolerance = 1.0e-12;
    // (sites, flavors, hopping, epsilon, omega, coupling, beta)
    let cases = [
        (1usize, 1usize, 0.0, 0.2, 1.0, 0.0, 4.0),
        (4, 2, 1.0, -0.35, 1.0, 0.3, 4.0),
        (5, 1, 0.6, 0.1, 0.9, 0.5, 6.0),
    ];
    for &(sites, flavors, hopping, epsilon, omega, coupling, beta) in &cases {
        let parameters =
            HolsteinLattice::new(sites, flavors, hopping, epsilon, omega, coupling, beta)
                .expect("parameter model");
        let matrix = chain_matrix(sites, hopping, epsilon);
        let matrices = HolsteinLattice::from_matrix(matrix.clone(), flavors, omega, coupling, beta)
            .expect("matrix model");
        assert_eq!(parameters.hopping(), Some(hopping));
        assert_eq!(parameters.epsilon(), Some(epsilon));
        assert_eq!(matrices.hopping(), None);
        assert_eq!(matrices.epsilon(), None);

        let mut worst = (parameters.free_density() - matrices.free_density()).abs();
        worst = worst.max((parameters.boson_occupation() - matrices.boson_occupation()).abs());
        for row in 0..sites {
            for column in 0..sites {
                worst =
                    worst.max((parameters.one_body()[(row, column)] - matrix[(row, column)]).abs());
                worst =
                    worst.max((parameters.eigenvalues()[row] - matrices.eigenvalues()[row]).abs());
                worst = worst.max(
                    (parameters.free_density_matrix(row, column)
                        - matrices.free_density_matrix(row, column))
                    .abs(),
                );
                for &(tau_a, tau_b) in &[(0.0, 0.0), (0.7, 0.2), (0.2, 0.7), (0.0, beta)] {
                    worst = worst.max(
                        (parameters.free_green(row, tau_a, column, tau_b)
                            - matrices.free_green(row, tau_a, column, tau_b))
                        .abs(),
                    );
                }
            }
        }
        for &delta in &[0.0, 0.4, 1.3] {
            worst = worst.max((parameters.kernel(delta) - matrices.kernel(delta)).abs());
            worst = worst.max(
                (parameters.kernel_log_derivative(delta) - matrices.kernel_log_derivative(delta))
                    .abs(),
            );
        }
        println!("{sites} sites: explicit-chain difference {worst:.3e}");
        assert!(worst <= tolerance, "{sites} sites: difference {worst:.3e}");
    }
}

/// Periodic ring at zero coupling: the geometry is not the chain, yet every
/// observable is still the exact free-fermion value.
#[test]
fn periodic_ring_free_limit_is_exact() {
    let sites = 4;
    let flavors = 2;
    let beta = 4.0;
    let hopping = 0.5;
    let omega = 1.3;
    let model =
        HolsteinLattice::from_matrix(ring_matrix(sites, hopping), flavors, omega, 0.0, beta)
            .expect("ring model");

    // the ring spectrum is the analytic dispersion -2 t cos(2 pi k / M)
    let mut expected: Vec<f64> = (0..sites)
        .map(|mode| -2.0 * hopping * (std::f64::consts::TAU * mode as f64 / sites as f64).cos())
        .collect();
    expected.sort_by(f64::total_cmp);
    for (level, energy) in expected.iter().enumerate() {
        let gap = (model.eigenvalues()[level] - energy).abs();
        println!(
            "ring level {level}: {} vs {energy} (gap {gap:.3e})",
            model.eigenvalues()[level]
        );
        assert!(
            gap < 1.0e-13,
            "level {level}: {} vs {energy}",
            model.eigenvalues()[level]
        );
    }

    // half filling: one particle per site and flavour
    assert!((model.free_density() - 1.0).abs() < 1.0e-13);

    let mut kinetic = 0.0;
    for &energy in &expected {
        kinetic += energy * fermi(energy, beta);
    }
    let kinetic = flavors as f64 * kinetic / sites as f64;
    let phonon = omega * model.boson_occupation();

    let mut sampler = EpCtintSampler::new(model.clone(), 16).expect("sampler");
    let mut rng = seeded(53);
    let run = sampler.run(50, 500, &mut rng);
    assert_eq!(sampler.order(), 0);
    println!(
        "ring g=0: density {:.15} energy {:.15} (free {:.15})",
        run.density,
        run.energy,
        kinetic + phonon
    );
    assert!((run.average_sign - 1.0).abs() < 1.0e-15);
    assert!(
        (run.density - 1.0).abs() < 1.0e-12,
        "density {}",
        run.density
    );
    assert!(
        (run.kinetic_energy - kinetic).abs() < 1.0e-12,
        "kinetic {} vs {kinetic}",
        run.kinetic_energy
    );
    assert!(
        (run.energy - (kinetic + phonon)).abs() < 1.0e-12,
        "energy {} vs {}",
        run.energy,
        kinetic + phonon
    );
}

/// The second-order coefficient is a local property, so the periodic ring
/// reproduces the same `beta g^2 <n^2>_0 / omega` average order as the chain.
#[test]
fn periodic_ring_second_order_coefficient_is_unchanged() {
    let sites = 4;
    let flavors = 2;
    let beta = 2.0;
    let hopping = 0.5;
    let omega = 1.0;
    let coupling = 0.05;
    let model =
        HolsteinLattice::from_matrix(ring_matrix(sites, hopping), flavors, omega, coupling, beta)
            .expect("ring model");
    let mut sampler = EpCtintSampler::new(model, 16).expect("sampler");
    let mut rng = seeded(59);
    let run = sampler.run(1_000, 6_000, &mut rng);
    // <m> = M beta g^2 <n^2>_0 / omega with <n^2>_0 = 3/2 at half filling.
    let expected = sites as f64 * beta * coupling * coupling * 1.5 / omega;
    println!(
        "ring g^2 order: mc {:.6}, expected {expected:.6}",
        run.average_order
    );
    assert!(
        (run.average_order - expected).abs() < 1.0e-2,
        "average order {} vs {expected}",
        run.average_order
    );
}

/// Malformed one-body matrices are reported as invalid parameters.
#[test]
fn invalid_matrices_are_rejected() {
    let good = chain_matrix(3, 1.0, 0.0);
    expect_parameter(
        HolsteinLattice::from_matrix(DMatrix::zeros(3, 4), 1, 1.0, 0.0, 4.0),
        "fermion_one_body",
    );
    let mut asymmetric = good.clone();
    asymmetric[(0, 1)] = 0.5;
    expect_parameter(
        HolsteinLattice::from_matrix(asymmetric, 1, 1.0, 0.0, 4.0),
        "fermion_one_body",
    );
    let mut not_finite = good.clone();
    not_finite[(2, 2)] = f64::NAN;
    expect_parameter(
        HolsteinLattice::from_matrix(not_finite, 1, 1.0, 0.0, 4.0),
        "fermion_one_body",
    );
    expect_parameter(
        HolsteinLattice::from_matrix(DMatrix::zeros(0, 0), 1, 1.0, 0.0, 4.0),
        "fermion_one_body",
    );
    // the scalar parameters are validated on the matrix path too
    expect_parameter(
        HolsteinLattice::from_matrix(good.clone(), 3, 1.0, 0.0, 4.0),
        "flavors",
    );
    expect_parameter(
        HolsteinLattice::from_matrix(good.clone(), 1, 0.0, 0.0, 4.0),
        "omega",
    );
    expect_parameter(
        HolsteinLattice::from_matrix(good.clone(), 1, 1.0, -1.0, 4.0),
        "coupling",
    );
    expect_parameter(HolsteinLattice::from_matrix(good, 1, 1.0, 0.0, 0.0), "beta");
}

// ── Anchor: a wider coupling/temperature grid against Fock ED ────────────

#[test]
fn single_site_wide_coupling_grid_matches_fock_ed() {
    let omega = 1.0;
    // The g = 1, beta >= 4 points are fully occupied (density = 2 to
    // machine precision); they live in the release-mode reproducer below
    // because the O(m^3) determinant rebuild makes them slow in debug.
    for &(coupling, beta) in &[
        (0.5f64, 2.0f64),
        (0.5, 4.0),
        (0.5, 6.0),
        (0.5, 8.0),
        (0.5, 10.0),
        (1.0, 2.0),
    ] {
        let reference = fock_exact(1, 2, 0.0, 0.0, omega, coupling, beta, 16);
        let model = single_site(coupling, omega, beta);
        let mut sampler = EpCtintSampler::new(model, 16).expect("sampler");
        let mut rng = seeded(101 + (10.0 * beta) as u64 + (100.0 * coupling) as u64);
        let run = sampler.run(1_000, 10_000, &mut rng);
        println!(
            "grid g={coupling} beta={beta}: order {:.3} sign {:.5}",
            run.average_order, run.average_sign
        );
        report(
            "grid density",
            run.density,
            run.density_error,
            reference.density,
            5.0 * run.density_error + 2.0e-3,
        );
        report(
            "grid double",
            run.double_occupancy,
            run.double_occupancy_error,
            reference.double_occupancy,
            5.0 * run.double_occupancy_error + 2.0e-3,
        );
        report(
            "grid energy",
            run.energy,
            run.energy_error,
            reference.energy,
            5.0 * run.energy_error + 3.0e-3,
        );
        report(
            "grid phonons",
            run.phonon_number,
            run.phonon_number_error,
            reference.phonon_number,
            5.0 * run.phonon_number_error + 3.0e-3,
        );
        assert!(run.average_sign > 0.0);
    }
}

/// Release-mode reproducer for the `g = 1.5-2` corner, where the mean
/// expansion order reaches O(10^2) and the O(m^3) determinant rebuild
/// makes this too slow for the default debug test run.
#[test]
#[ignore = "release-only: O(m^3) determinant cost at g=2, beta<=6"]
fn strong_coupling_grid_matches_fock_ed_release() {
    let omega = 1.0;
    // The Fock cutoff must cover the displaced oscillator: alpha = g n/omega
    // and <N> = n_B + alpha^2.  At g=2, n=2 this is <N> = 16, so cutoff 8-16
    // is NOT converged (cutoff 24 still biases <N> by ~10%); we use 40.
    // At g=1, <N> = 4, so cutoff 20 is safe.
    for &(sites, coupling, beta, cutoff) in &[
        (1usize, 1.0f64, 4.0f64, 20usize),
        (1, 1.0, 6.0, 20),
        (1, 1.0, 10.0, 20),
        (1, 2.0, 2.0, 40),
        (1, 2.0, 4.0, 40),
        (1, 2.0, 6.0, 40),
        (2, 0.6, 4.0, 10),
        (2, 1.0, 4.0, 16),
    ] {
        let reference = fock_exact(sites, 2, 1.0, 0.0, omega, coupling, beta, cutoff);
        let model = HolsteinLattice::new(sites, 2, 1.0, 0.0, omega, coupling, beta).expect("model");
        let mut sampler = EpCtintSampler::new(model, 20).expect("sampler");
        let mut rng = seeded(303 + sites as u64);
        let run = sampler.run(1_000, 6_000, &mut rng);
        println!(
            "strong sites={sites} g={coupling} beta={beta} cutoff={cutoff}: order {:.2} sign {:.5} acceptance {:.3}",
            run.average_order, run.average_sign, run.acceptance
        );
        report(
            "strong density",
            run.density,
            run.density_error,
            reference.density,
            5.0 * run.density_error + 3.0e-3,
        );
        report(
            "strong double",
            run.double_occupancy,
            run.double_occupancy_error,
            reference.double_occupancy,
            5.0 * run.double_occupancy_error + 3.0e-3,
        );
        report(
            "strong energy",
            run.energy,
            run.energy_error,
            reference.energy,
            5.0 * run.energy_error + 5.0e-3,
        );
        report(
            "strong phonons",
            run.phonon_number,
            run.phonon_number_error,
            reference.phonon_number,
            5.0 * run.phonon_number_error + 5.0e-3,
        );
    }
}
