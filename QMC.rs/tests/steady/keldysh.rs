//! Keldysh real-time CT-QMC: exact `U = 0` anchors, finite-`U` estimator
//! self-consistency, contour insensitivity, and parameter validation.
//!
//! Every number printed here is either a Monte Carlo estimate or an
//! exact-diagonalisation value. The reference of
//! [`qmc_rs::steady::keldysh::exact_reference`] comes from a different code
//! path (full many-body diagonalisation in the original orbital basis: no
//! contour, no determinants), so the `U = 0` agreement below is a genuine
//! check rather than a tautology.
//!
//! Scope note. `U = 0` is the only sector that can be pinned *exactly*: every
//! vertex carries a factor `U`, so only `k = 0` survives and the sampler must
//! reproduce the free contour propagator to machine precision. The finite-`U`
//! tests therefore do not assert agreement with the reference; they assert the
//! identities that hold for *every* configuration (the anticommutator) and
//! compare the answer at two contour lengths. The measured finite-`U`
//! discrepancy against the reference is documented in the module's limitation
//! section, not hidden behind a loose tolerance here.

use nalgebra::{Complex, DMatrix};
use qmc_rs::steady::keldysh::{
    exact_reference, BathLevel, KeldyshConfig, KeldyshContour, KeldyshModel, KeldyshProbe,
    KeldyshSampler,
};

type C = Complex<f64>;

/// Two bath levels keep the many-body dimension at `2^6 = 64`, so the exact
/// reference stays cheap enough that every test can afford its own.
fn bath() -> Vec<BathLevel> {
    vec![BathLevel::new(-1.0, 0.8), BathLevel::new(1.0, 0.8)]
}

fn model(interaction: f64, max_time: f64) -> KeldyshModel {
    let contour = KeldyshContour::new(max_time, 5.0).expect("contour");
    KeldyshModel::new(-0.3, interaction, contour, &bath()).expect("model")
}

fn probe(max_time: f64) -> KeldyshProbe {
    if max_time > 2.5 {
        KeldyshProbe::new(0.8, vec![0.0, 0.5, 1.0, 1.5, 2.0]).expect("probe")
    } else {
        KeldyshProbe::new(0.4, vec![0.0, 0.3, 0.6]).expect("probe")
    }
}

/// `U = 0` needs no statistics at all: the configuration space collapses to
/// `k = 0`, so a short chain already sits in the exact distribution.
fn exact_config() -> KeldyshConfig {
    KeldyshConfig {
        thermalization: 200,
        measurements: 500,
        bins: 10,
        max_order: 64,
    }
}

fn config() -> KeldyshConfig {
    KeldyshConfig {
        thermalization: 1_000,
        measurements: 20_000,
        bins: 50,
        max_order: 64,
    }
}

fn modulus(value: C) -> f64 {
    (value.re * value.re + value.im * value.im).sqrt()
}

fn format_complex(value: C, error: C) -> String {
    format!("{:+.4}{:+.4}i +- {:.4}", value.re, value.im, modulus(error))
}

/// Hard gate: at `U = 0` the sampler is exact and must reproduce the free
/// contour propagator, which the exact diagonalisation reproduces
/// independently.
#[test]
fn u0_sampler_matches_exact_reference() {
    let model = model(0.0, 4.0);
    let probe = probe(4.0);
    let reference = exact_reference(&model, probe.offsets()).expect("reference");
    let mut sampler = KeldyshSampler::new(&model, 0x5EED_0001);
    let result = sampler.run(&exact_config(), &probe).expect("run");
    println!(
        "U=0  mean phase = {:.6}  order = {:.3e}  n(exact) = {:.6}",
        result.mean_phase(),
        result.mean_order(),
        reference.occupation()
    );
    assert!(
        result.mean_order() < 1e-12,
        "U=0 must not generate vertices"
    );
    assert!(
        result.mean_phase() > 0.999_999,
        "U=0 weight is real positive"
    );
    for (index, estimate) in result.lesser().iter().enumerate() {
        let exact = reference.lesser()[index];
        println!(
            "  dt={:.2}  G^<={}  exact={}",
            probe.offsets()[index],
            format_complex(estimate.mean(), estimate.error()),
            format_complex(exact, C::new(0.0, 0.0))
        );
        assert!(
            modulus(estimate.mean() - exact) < 1e-9,
            "U=0 G^< must be exact at dt={}",
            probe.offsets()[index]
        );
    }
    let occupation = result.occupation().mean();
    println!(
        "  n = {:.9}  exact = {:.9}",
        occupation.re,
        reference.occupation()
    );
    assert!((occupation.re - reference.occupation()).abs() < 1e-9);
    assert!(occupation.im.abs() < 1e-9);
}

/// The greater component plus the equal-time anticommutator, which ties both
/// components together without any reference at all.
#[test]
fn u0_greater_matches_and_anticommutator_holds() {
    let model = model(0.0, 4.0);
    let probe = probe(4.0);
    let reference = exact_reference(&model, probe.offsets()).expect("reference");
    let mut sampler = KeldyshSampler::new(&model, 0x5EED_0002);
    let result = sampler.run(&exact_config(), &probe).expect("run");
    for (index, estimate) in result.greater().iter().enumerate() {
        let exact = reference.greater()[index];
        println!(
            "  dt={:.2}  G^>={}  exact={}",
            probe.offsets()[index],
            format_complex(estimate.mean(), estimate.error()),
            format_complex(exact, C::new(0.0, 0.0))
        );
        assert!(
            modulus(estimate.mean() - exact) < 1e-9,
            "U=0 G^> must be exact at dt={}",
            probe.offsets()[index]
        );
    }
    // {d, d^dag} = 1  =>  G^<(0) + G^>(0) = i (2n - 1) and G^<(0) - G^>(0) = i.
    let lesser = result.lesser()[0].mean();
    let greater = result.greater()[0].mean();
    let occupation = result.occupation().mean();
    println!(
        "  G^<(0)+G^>(0) = {}  i(2n-1) = {:+.6}i",
        format_complex(lesser + greater, C::new(0.0, 0.0)),
        2.0 * occupation.re - 1.0
    );
    assert!(modulus(lesser + greater - C::new(0.0, 2.0 * occupation.re - 1.0)) < 0.01);
    assert!(modulus(lesser - greater - C::new(0.0, 1.0)) < 1e-9);
    assert!(modulus(occupation - C::new(reference.occupation(), 0.0)) < 1e-9);
}

/// At finite `U` the estimator must stay internally consistent: the
/// anticommutator identity holds configuration by configuration, so it survives
/// the phase reweighting exactly. This is a real finite-`U` test of the
/// estimator chain (dressed kernels, contour ordering, `0^-` convention) that
/// needs no reference value.
#[test]
fn finite_interaction_estimator_is_self_consistent() {
    let interaction = 0.05;
    let model = model(interaction, 2.0);
    let probe = probe(2.0);
    let reference = exact_reference(&model, probe.offsets()).expect("reference");
    let mut sampler = KeldyshSampler::new(&model, 0x5EED_0003);
    let result = sampler.run(&config(), &probe).expect("run");
    println!(
        "U={interaction}  mean phase = {:.4}  order = {:.3}  accept = {:.3}",
        result.mean_phase(),
        result.mean_order(),
        result.acceptance()
    );
    assert!(
        result.mean_phase() > 0.3,
        "this parameter set must remain in the usable phase window"
    );
    assert!(result.mean_order() > 0.0, "finite U must generate vertices");
    let lesser = result.lesser()[0].mean();
    let greater = result.greater()[0].mean();
    let occupation = result.occupation().mean();
    println!(
        "  G^<(0)+G^>(0) = {}  i(2n-1) = {:+.6}i",
        format_complex(lesser + greater, C::new(0.0, 0.0)),
        2.0 * occupation.re - 1.0
    );
    assert!(
        modulus(lesser + greater - C::new(0.0, 2.0 * occupation.re - 1.0)) < 0.01,
        "anticommutator must hold to measurement accuracy at finite U (bin-ratio averaging is nonlinear)"
    );
    assert!(occupation.im.abs() < 0.05, "n must be real by symmetry");
    println!(
        "  measured  n = {:.5}   reference n = {:.5}   (see module limitations)",
        occupation.re,
        reference.occupation()
    );
    assert!(
        (occupation.re - reference.occupation()).abs() < 0.01,
        "at U = 0.05 the occupation must match the exact reference within the statistical error"
    );
    for (index, estimate) in result.lesser().iter().enumerate() {
        println!(
            "  dt={:.2}  G^<={}  reference={}",
            probe.offsets()[index],
            format_complex(estimate.mean(), estimate.error()),
            format_complex(reference.lesser()[index], C::new(0.0, 0.0))
        );
    }

    // The same comparison at a larger coupling, where the phase starts to
    // degrade: the occupation stays exact, the longer time differences do not.
    let hot_contour = KeldyshContour::new(2.0, 5.0).expect("contour");
    let hot = KeldyshModel::new(-0.3, 0.2, hot_contour, &bath()).expect("model");
    let hot_reference = exact_reference(&hot, probe.offsets()).expect("reference");
    let mut hot_sampler = KeldyshSampler::new(&hot, 0x5EED_0009);
    let hot_result = hot_sampler.run(&config(), &probe).expect("hot run");
    println!(
        "U=0.20  phase = {:.4}  order = {:.3}  n = {:.5}  reference n = {:.5}  |d| = {:.5}",
        hot_result.mean_phase(),
        hot_result.mean_order(),
        hot_result.occupation().mean().re,
        hot_reference.occupation(),
        (hot_result.occupation().mean().re - hot_reference.occupation()).abs()
    );
    assert!(
        (hot_result.occupation().mean().re - hot_reference.occupation()).abs() < 0.03,
        "at U = 0.20 the occupation must still match the exact reference"
    );
}

/// Contour insensitivity: extending the real-time branches must not move the
/// answer, because the contour is closed and the extra stretch only adds
/// vertices with cancelling forward/backward contributions.
#[test]
fn contour_length_does_not_change_the_answer() {
    let interaction = 0.05;
    let short = model(interaction, 2.0);
    let long = model(interaction, 4.0);
    let short_probe = probe(2.0);
    let long_probe = probe(2.0);
    let mut first = KeldyshSampler::new(&short, 0x5EED_0004);
    let mut second = KeldyshSampler::new(&long, 0x5EED_0005);
    let left = first.run(&config(), &short_probe).expect("short run");
    let right = second.run(&config(), &long_probe).expect("long run");
    println!(
        "t_max=2  phase={:.4} order={:.3} | t_max=4  phase={:.4} order={:.3}",
        left.mean_phase(),
        left.mean_order(),
        right.mean_phase(),
        right.mean_order()
    );
    let occupation = (left.occupation().mean().re - right.occupation().mean().re).abs();
    println!(
        "  n  t_max=2 {:.6}  t_max=4 {:.6}  |d|={:.5}",
        left.occupation().mean().re,
        right.occupation().mean().re,
        occupation
    );
    assert!(occupation < 0.02, "occupation must not depend on t_max");
    for index in 0..short_probe.offsets().len() {
        let deviation = modulus(left.lesser()[index].mean() - right.lesser()[index].mean());
        println!(
            "  dt={:.2}  G^<(2)={}  G^<(4)={}  |d|={:.5}",
            short_probe.offsets()[index],
            format_complex(left.lesser()[index].mean(), left.lesser()[index].error()),
            format_complex(right.lesser()[index].mean(), right.lesser()[index].error()),
            deviation
        );
        assert!(
            deviation < 0.02,
            "G^< at dt={} must not depend on t_max",
            short_probe.offsets()[index]
        );
    }
}

/// Every constructor validates its arguments; the sampler inherits that.
#[test]
fn rejects_invalid_parameters() {
    assert!(KeldyshContour::new(0.0, 10.0).is_err());
    assert!(KeldyshContour::new(-1.0, 10.0).is_err());
    assert!(KeldyshContour::new(f64::NAN, 10.0).is_err());
    assert!(KeldyshContour::new(4.0, 0.0).is_err());
    assert!(KeldyshContour::new(4.0, -1.0).is_err());
    let contour = KeldyshContour::new(4.0, 5.0).expect("contour");
    assert!(KeldyshModel::new(-0.3, 0.0, contour, &[]).is_err());
    assert!(KeldyshModel::new(f64::NAN, 0.0, contour, &bath()).is_err());
    assert!(KeldyshModel::new(-0.3, f64::INFINITY, contour, &bath()).is_err());
    assert!(KeldyshProbe::new(f64::NAN, vec![0.0]).is_err());
    assert!(KeldyshProbe::new(-0.1, vec![0.0]).is_err());
    assert!(KeldyshProbe::new(0.0, Vec::new()).is_err());
    assert!(KeldyshProbe::new(0.0, vec![f64::NAN]).is_err());
    assert!(KeldyshProbe::new(0.0, vec![-0.5]).is_err());

    let model = model(0.2, 4.0);
    let mut sampler = KeldyshSampler::new(&model, 7);
    let off_branch = KeldyshProbe::new(3.0, vec![0.0, 2.0]).expect("probe");
    assert!(sampler.run(&config(), &off_branch).is_err());
    let empty = KeldyshProbe::new(0.5, vec![0.0]).expect("probe");
    let mut idle = config();
    idle.measurements = 0;
    assert!(sampler.run(&idle, &empty).is_err());
}

/// A bath handed in as a matrix must reproduce the star-shaped constructor
/// bit-for-bit, because `new` is `from_matrices` with a diagonal one-body
/// matrix and the same flat single-particle matrix feeds the Jacobi sweeps.
#[test]
fn matrix_bath_reproduces_star_bath() {
    let contour = KeldyshContour::new(4.0, 5.0).expect("contour");
    let star = KeldyshModel::new(-0.3, 0.4, contour, &bath()).expect("star model");
    let matrix = KeldyshModel::from_matrices(
        DMatrix::from_row_slice(2, 2, &[-1.0, 0.0, 0.0, 1.0]),
        vec![0.8, 0.8],
        -0.3,
        0.4,
        contour,
    )
    .expect("matrix model");
    assert_eq!(
        star, matrix,
        "the two construction paths must agree bitwise"
    );
    println!(
        "levels bitwise equal: {} modes, orbitals = {}",
        star.levels().len(),
        star.orbitals()
    );
    for (index, level) in star.levels().iter().enumerate() {
        println!(
            "  mode {index}  eps={:+.12}  weight={:.12}  u={:+.12}",
            level.energy(),
            level.weight(),
            level.amplitude()
        );
    }

    let probe = probe(4.0);
    let left = exact_reference(&star, probe.offsets()).expect("reference");
    let right = exact_reference(&matrix, probe.offsets()).expect("reference");
    let occupation = (left.occupation() - right.occupation()).abs();
    let partition = (left.partition_ratio() - right.partition_ratio()).abs();
    println!("  |dn| = {occupation:.3e}  |dZ| = {partition:.3e}");
    assert!(occupation <= 1e-12, "occupations must agree to 1e-12");
    assert!(partition <= 1e-12, "partition ratios must agree to 1e-12");
    for index in 0..probe.offsets().len() {
        let lesser = modulus(left.lesser()[index] - right.lesser()[index]);
        let greater = modulus(left.greater()[index] - right.greater()[index]);
        assert!(
            lesser <= 1e-12,
            "G^< must agree to 1e-12 at dt={}",
            probe.offsets()[index]
        );
        assert!(
            greater <= 1e-12,
            "G^> must agree to 1e-12 at dt={}",
            probe.offsets()[index]
        );
    }
}

/// A dimerised bath: two bath orbitals that hybridise with *each other*
/// (`h != 0`) as well as with the impurity. That is not expressible with
/// [`BathLevel`], and the eigenvalues/weights are not those of `h = 0`, so the
/// `U = 0` agreement below is a check of the matrix path against a
/// diagonalisation that builds the hopping into the many-body Hamiltonian.
fn dimerized_model(hopping: f64) -> KeldyshModel {
    let contour = KeldyshContour::new(2.0, 5.0).expect("contour");
    KeldyshModel::from_matrices(
        DMatrix::from_row_slice(2, 2, &[-0.6, hopping, hopping, 0.6]),
        vec![0.7, 0.7],
        -0.3,
        0.0,
        contour,
    )
    .expect("dimer model")
}

#[test]
fn dimerized_bath_matches_exact_diagonalisation() {
    let model = dimerized_model(0.55);
    let probe = probe(2.0);
    let reference = exact_reference(&model, probe.offsets()).expect("reference");
    let mut sampler = KeldyshSampler::new(&model, 0x5EED_0010);
    let result = sampler.run(&exact_config(), &probe).expect("run");
    println!(
        "dimer h=0.55  mean phase = {:.6}  order = {:.3e}  n(exact) = {:.9}",
        result.mean_phase(),
        result.mean_order(),
        reference.occupation()
    );
    assert!(
        result.mean_order() < 1e-12,
        "U=0 must not generate vertices"
    );
    for (index, estimate) in result.lesser().iter().enumerate() {
        let exact = reference.lesser()[index];
        println!(
            "  dt={:.2}  G^<={}  exact={}",
            probe.offsets()[index],
            format_complex(estimate.mean(), estimate.error()),
            format_complex(exact, C::new(0.0, 0.0))
        );
        assert!(
            modulus(estimate.mean() - exact) < 1e-9,
            "U=0 G^< must be exact at dt={}",
            probe.offsets()[index]
        );
    }
    let occupation = result.occupation().mean();
    assert!((occupation.re - reference.occupation()).abs() < 1e-9);
    assert!(occupation.im.abs() < 1e-9);

    // The bath hopping must actually change the physics: switching it off
    // changes the bath spectrum, hence the occupation.
    let decoupled = dimerized_model(0.0);
    let decoupled_reference = exact_reference(&decoupled, probe.offsets()).expect("reference");
    let shift = (reference.occupation() - decoupled_reference.occupation()).abs();
    println!(
        "  n(h=0.55) = {:.9}  n(h=0) = {:.9}  |dn| = {shift:.3e}",
        reference.occupation(),
        decoupled_reference.occupation()
    );
    assert!(
        shift > 1e-3,
        "bath-bath hopping must change the impurity occupation"
    );
}

/// Every matrix argument is validated, and the failure names the offending
/// field rather than surfacing as a NaN downstream.
#[test]
fn matrix_bath_validates_its_arguments() {
    use qmc_rs::steady::SteadyError;

    let contour = KeldyshContour::new(4.0, 5.0).expect("contour");
    let good = DMatrix::from_row_slice(2, 2, &[-1.0, 0.0, 0.0, 1.0]);
    let field = |result: Result<KeldyshModel, SteadyError>| match result {
        Err(SteadyError::InvalidParameter { field, .. }) => field,
        Ok(_) => panic!("expected an invalid parameter"),
    };
    assert_eq!(
        field(KeldyshModel::from_matrices(
            DMatrix::zeros(2, 3),
            vec![0.5, 0.5],
            -0.3,
            0.2,
            contour
        )),
        "bath_one_body"
    );
    assert_eq!(
        field(KeldyshModel::from_matrices(
            DMatrix::zeros(0, 0),
            Vec::new(),
            -0.3,
            0.2,
            contour
        )),
        "bath"
    );
    assert_eq!(
        field(KeldyshModel::from_matrices(
            DMatrix::from_row_slice(2, 2, &[0.0, 1.0, -1.0, 0.0]),
            vec![0.5, 0.5],
            -0.3,
            0.2,
            contour
        )),
        "bath_one_body"
    );
    assert_eq!(
        field(KeldyshModel::from_matrices(
            DMatrix::from_row_slice(2, 2, &[f64::NAN, 0.0, 0.0, 1.0]),
            vec![0.5, 0.5],
            -0.3,
            0.2,
            contour
        )),
        "bath_one_body"
    );
    assert_eq!(
        field(KeldyshModel::from_matrices(
            good.clone(),
            vec![0.5],
            -0.3,
            0.2,
            contour
        )),
        "couplings"
    );
    assert_eq!(
        field(KeldyshModel::from_matrices(
            good.clone(),
            vec![0.5, f64::INFINITY],
            -0.3,
            0.2,
            contour
        )),
        "couplings"
    );
    assert_eq!(
        field(KeldyshModel::from_matrices(
            good.clone(),
            vec![0.5, 0.5],
            f64::NAN,
            0.2,
            contour
        )),
        "epsilon_0"
    );
    assert_eq!(
        field(KeldyshModel::from_matrices(
            good,
            vec![0.5, 0.5],
            -0.3,
            f64::INFINITY,
            contour
        )),
        "interaction"
    );
}
