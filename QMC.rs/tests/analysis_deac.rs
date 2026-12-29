//! Cross-check with the SmoQyDEAC.jl 92599e051a time_fermionic core.
use qmc_rs::analysis::{
    deac::{deac, deac_jackknife, whiten_covariance, DeacOptions},
    maximum_entropy, maximum_entropy_svd, MaxEntInput,
};

#[path = "analysis_deac/nnls.rs"]
mod nnls;

const TRUTH: [f64; 5] = [0.08, 0.96, 0.12, 0.76, 0.08];
const JULIA: [f64; 5] = [
    0.07999721180759913,
    0.9600020763561924,
    0.11999963095422392,
    0.7600009809934439,
    0.08000009988854052,
];

fn forward(kernel: &[f64], spectrum: &[f64]) -> Vec<f64> {
    kernel
        .chunks_exact(spectrum.len())
        .map(|row| row.iter().zip(spectrum).map(|(k, a)| k * a).sum())
        .collect()
}

fn fixture() -> (MaxEntInput, Vec<f64>) {
    let omega = vec![-1.0, -0.5, 0., 0.5, 1.];
    let mut kernel = Vec::new();
    for i in 0..16 {
        let tau = i as f64 * 0.5;
        for &w in &omega {
            kernel.push(0.5 * (-w * tau).exp() / (1. + (-8.0_f64 * w).exp()));
        }
    }
    let values = forward(&kernel, &TRUTH);
    let covariance = (0_i32..256)
        .map(|i| 1e-6 * 0.4_f64.powi((i / 16 - i % 16).abs()))
        .collect();
    (
        MaxEntInput {
            omega,
            kernel,
            values,
            errors: vec![1e-3; 16],
            default: vec![0.4; 5],
            alphas: vec![0.1],
        },
        covariance,
    )
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs()
        })
        .fold(0., f64::max)
}

#[test]
fn known_double_peak_matches_upstream_and_entropy_solvers() {
    let (raw, cov) = fixture();
    let input = whiten_covariance(&raw, &cov, 1e-12).unwrap();
    assert_eq!(input.values.len(), 16);
    let options = DeacOptions {
        population: 48,
        generations: 600,
        crossover: 0.9,
        weight: 0.8,
        adaptation: 0.1,
        integral: 1.,
        seed: 218,
    };
    let de = deac(&input, options).unwrap();
    assert!((0.5 * de.spectral.iter().sum::<f64>() - 1.).abs() < 1e-12);
    let upstream_chi: f64 = forward(&input.kernel, &JULIA)
        .iter()
        .zip(&input.values)
        .map(|(x, y)| (x - y).powi(2))
        .sum();
    assert!((upstream_chi / 32. - 1.0264372551584076e-8).abs() < 1e-15);
    let me = maximum_entropy(&input).unwrap();
    let bryan = maximum_entropy_svd(&input, 1e-10).unwrap();
    for (name, a, chi) in [
        ("DEAC", &de.spectral, de.chi_squared),
        ("MaxEnt", &me.spectral, me.chi_squared),
        ("Bryan", &bryan.spectral, bryan.chi_squared),
    ] {
        let residual = distance(&forward(&raw.kernel, a), &raw.values);
        let err = distance(a, &TRUTH);
        let ref_err = distance(a, &JULIA);
        eprintln!("{name} A={a:?}, chi2={chi:e}, max ΔG={residual:e}, max ΔA={err:e}, max ΔJulia={ref_err:e}");
        assert!(a.iter().all(|&x| x >= 0.));
        assert!(err < 1e-3 && ref_err < 1e-3 && residual < 1e-5 && chi < 1e-3);
    }
}

#[test]
fn correlated_noise_matches_ar1_precision_in_original_coordinates() {
    let (mut raw, cov) = fixture();
    let mut noise = 0.;
    for (i, y) in raw.values.iter_mut().enumerate() {
        noise = 0.4 * noise + 0.84_f64.sqrt() * (1.7 * i as f64).cos();
        *y += 1e-3 * noise;
    }
    let input = whiten_covariance(&raw, &cov, 1e-12).unwrap();
    let weighted = deac(&input, DeacOptions::default()).unwrap();
    let diagonal = deac(&raw, DeacOptions::default()).unwrap();
    // The AR(1) innovation sum is independent of the eigensolver.
    let chi = |a: &[f64]| {
        let r: Vec<_> = forward(&raw.kernel, a)
            .iter()
            .zip(&raw.values)
            .map(|(x, y)| (x - y) / 1e-3)
            .collect();
        r[0].powi(2)
            + r.windows(2)
                .map(|w| (w[1] - 0.4 * w[0]).powi(2) / 0.84)
                .sum::<f64>()
    };
    let error = distance(&weighted.spectral, &TRUTH);
    eprintln!(
        "AR(1) full={}, diagonal={}, truth={}, max ΔA={error}",
        weighted.chi_squared,
        chi(&diagonal.spectral),
        chi(&TRUTH)
    );
    assert!((weighted.chi_squared - chi(&weighted.spectral)).abs() < 1e-9);
    assert!(weighted.chi_squared < chi(&diagonal.spectral));
    assert!(weighted.chi_squared < chi(&TRUTH));
    assert!(error < 0.05);
}

#[test]
fn whitening_matches_inverse_and_truncates_null_modes() {
    let mut input = fixture().0;
    input.values = vec![2., -1.];
    input.kernel = vec![1., 0., 0., 0., 0., 0., 1., 0., 0., 0.];
    let weighted = whiten_covariance(&input, &[2., 1., 1., 2.], 0.).unwrap();
    let model = forward(&weighted.kernel, &[1., 1., 0., 0., 0.]);
    // r = (1,-2), C^-1 = [2,-1; -1,2]/3.
    let chi: f64 = model
        .iter()
        .zip(weighted.values)
        .map(|(x, y)| (x - y).powi(2))
        .sum();
    assert!((chi - 14. / 3.).abs() < 1e-12);
    let reduced = whiten_covariance(&input, &[1., 1., 1., 1.], 1e-10).unwrap();
    assert_eq!(reduced.errors, vec![1.]);
    assert!((reduced.values[0].abs() - 0.5).abs() < 1e-12);
    assert_eq!(
        whiten_covariance(&input, &[1., 0., 0., 1e-12], 1e-9)
            .unwrap()
            .values
            .len(),
        1
    );
    for bad in [
        &[0.; 4][..],
        &[1., 2., 2., 1.],
        &[1., 0., 1., 1.],
        &[f64::NAN; 4],
        &[1.],
    ] {
        assert!(whiten_covariance(&input, bad, 1e-10).is_err());
    }
    assert!(whiten_covariance(&input, &[1., 0., 0., 1.], 1.).is_err());
}

#[test]
fn reproducible_without_entropy_prior_and_rejects_invalid_inputs() {
    let mut input = fixture().0;
    input.default.clear();
    input.alphas.clear();
    let options = DeacOptions {
        population: 4,
        generations: 5,
        ..Default::default()
    };
    let first = deac(&input, options).unwrap();
    assert_eq!(first, deac(&input, options).unwrap());
    for bad in [
        DeacOptions {
            population: 3,
            ..options
        },
        DeacOptions {
            generations: 0,
            ..options
        },
        DeacOptions {
            weight: f64::NAN,
            ..options
        },
        DeacOptions {
            crossover: 1.1,
            ..options
        },
        DeacOptions {
            adaptation: -0.1,
            ..options
        },
        DeacOptions {
            integral: 0.,
            ..options
        },
    ] {
        assert!(deac(&input, bad).is_err());
    }
    input.errors[0] = 0.;
    assert!(deac(&input, options).is_err());
    input.errors[0] = 1e-3;
    input.omega[0] = -2.;
    assert!(deac(&input, options).is_err());
    input.omega[0] = -1.;
    input.kernel.pop();
    assert!(deac(&input, options).is_err());
    input.kernel.push(f64::INFINITY);
    assert!(deac(&input, options).is_err());
}

fn two_point() -> MaxEntInput {
    MaxEntInput {
        omega: vec![0., 0.5],
        kernel: vec![1., 0., 0., 1.],
        values: vec![],
        errors: vec![],
        default: vec![],
        alphas: vec![],
    }
}

#[test]
fn jackknife_matches_constrained_gls_for_correlated_bins() {
    let bins = vec![
        vec![1.1, 3.2],
        vec![0.9, 3.],
        vec![1.2, 3.1],
        vec![0.8, 2.8],
        vec![1., 3.2],
    ];
    let options = DeacOptions {
        integral: 2.,
        population: 20,
        generations: 180,
        ..Default::default()
    };
    let run = || deac_jackknife(&two_point(), &bins, 1e-12, options).unwrap();
    let fit = run();
    assert_eq!(fit, run());
    // For A1 + A2 = 4 the GLS correction to x is proportional to cov(x, x+y).
    let exact = |omit: usize| {
        let rows: Vec<_> = bins
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != omit)
            .map(|(_, r)| (r[0], r[0] + r[1]))
            .collect();
        let n = rows.len() as f64;
        let x = rows.iter().map(|r| r.0).sum::<f64>() / n;
        let s = rows.iter().map(|r| r.1).sum::<f64>() / n;
        let cross = rows.iter().map(|r| (r.0 - x) * (r.1 - s)).sum::<f64>();
        let scatter = rows.iter().map(|r| (r.1 - s).powi(2)).sum::<f64>();
        (
            x - cross * (s - 4.) / scatter,
            (s - 4.).powi(2) * n * (n - 1.) / scatter,
        )
    };
    let (x, chi) = exact(bins.len());
    let samples: Vec<_> = (0..bins.len()).map(|i| exact(i).0).collect();
    let avg = samples.iter().sum::<f64>() / 5.;
    let se = (0.8 * samples.iter().map(|a| (a - avg).powi(2)).sum::<f64>()).sqrt();
    eprintln!("GLS x={x}, chi²={chi}, SE={se}, DEAC={fit:?}");
    assert!(distance(&fit.solution.spectral, &[x, 4. - x]) < 1e-7);
    assert!((fit.solution.chi_squared - chi).abs() < 1e-10);
    assert!(distance(&fit.spectral_errors, &[se, se]) < 1e-7);
}

#[test]
fn jackknife_rank_one_noise_scales_like_standard_error_of_mean() {
    let options = DeacOptions {
        population: 16,
        generations: 160,
        ..Default::default()
    };
    for scale in [0.01, 0.1] {
        let bins: Vec<_> = [-2., -1., 1., 2.]
            .iter()
            .map(|z| vec![1. + scale * z, 1. - scale * z])
            .collect();
        let fit = deac_jackknife(&two_point(), &bins, 1e-10, options).unwrap();
        let se = scale * (10_f64 / 12.).sqrt();
        assert!(distance(&fit.spectral_errors, &[se, se]) < 1e-8);
        assert!(distance(&fit.solution.spectral, &[1., 1.]) < 1e-8);
    }
}

#[test]
fn jackknife_rejects_degenerate_bins_including_singular_deletions() {
    let run = |bins: &[Vec<f64>]| {
        deac_jackknife(
            &two_point(),
            bins,
            1e-10,
            DeacOptions {
                population: 4,
                generations: 2,
                ..Default::default()
            },
        )
    };
    let a = vec![0.1, 0.2];
    let b = vec![0.2, 0.1];
    assert!(run(&[]).is_err());
    assert!(run(&[a.clone(), b.clone()]).is_err());
    assert!(run(&vec![a.clone(); 4]).is_err());
    for bad in [
        a.clone(),
        vec![1.],
        vec![1., f64::NAN],
        vec![f64::INFINITY, 0.],
    ] {
        assert!(run(&[a.clone(), b.clone(), bad]).is_err());
    }
}

#[test]
#[ignore = "requires the local SmoQyDEAC.jl 92599e05 example checkout"]
fn upstream_holstein_bins() {
    use std::io::{BufRead, BufReader};
    let path = std::path::PathBuf::from(std::env::var_os("QMC_REFERENCE_ROOT").expect("set QMC_REFERENCE_ROOT")).join("SmoQyDEAC.jl/docs/src/examples/SmoQyDQMC_sim-1/time-displaced/greens/greens_momentum_time-displaced_bins.csv");
    let mut bins = vec![vec![f64::NAN; 3]; 100];
    for line in BufReader::new(std::fs::File::open(path).unwrap())
        .lines()
        .skip(1)
    {
        let line = line.unwrap();
        let mut fields = line.split_whitespace();
        let bin: usize = fields.next().unwrap().parse().unwrap();
        assert_eq!(fields.next(), Some("0"));
        let index: usize = fields.next().unwrap().parse().unwrap();
        if let Some(j) = [9, 3209, 6409].iter().position(|&i| i == index) {
            assert!(bins[bin - 1][j].is_nan());
            bins[bin - 1][j] = fields.next().unwrap().parse().unwrap();
        }
    }
    check_holstein(&bins);
}

#[test]
fn generated_holstein_bins() {
    // Orthogonal sign pairs give the reference standard errors of the mean
    // for 100 bins. Fermionic endpoints sum to one on every sample.
    let bins: Vec<_> = (0..100)
        .map(|i| {
            let a = if i % 2 == 0 { 1. } else { -1. };
            let b = if i % 4 < 2 { 1. } else { -1. };
            let g0 = 0.49983126 + a * 99_f64.sqrt() * 0.00023819;
            let mid = 0.00157802 + b * 99_f64.sqrt() * 0.00012587;
            vec![g0, mid, 1. - g0]
        })
        .collect();
    check_holstein(&bins);
}

fn check_holstein(bins: &[Vec<f64>]) {
    assert_eq!(bins.len(), 100);
    let mut means = vec![];
    for (j, (expected, err)) in [
        (0.49983126, 0.00023819),
        (0.00157802, 0.00012587),
        (0.50016874, 0.00023819),
    ]
    .into_iter()
    .enumerate()
    {
        let mean = bins.iter().map(|b| b[j]).sum::<f64>() / 100.;
        let se = (bins.iter().map(|b| (b[j] - mean).powi(2)).sum::<f64>() / 9900.).sqrt();
        assert!((mean - expected).abs() < 5.1e-9 && (se - err).abs() < 5.1e-9);
        means.push(mean);
    }
    let mut input = two_point();
    input.omega = vec![-1., 0., 1.];
    input.kernel.clear();
    for tau in [0., 10., 20.] {
        for &w in &input.omega {
            input
                .kernel
                .push(1. / ((w * tau).exp() + (-w * (20. - tau)).exp()));
        }
    }
    let options = DeacOptions {
        population: 32,
        generations: 300,
        ..Default::default()
    };
    let start = std::time::Instant::now();
    let fit = deac_jackknife(&input, bins, 1e-10, options).unwrap();
    let elapsed = start.elapsed();
    let residual = distance(&forward(&input.kernel, &fit.solution.spectral), &means);
    eprintln!("Holstein {elapsed:?} G={means:?} max ΔG={residual:e} {fit:?}");
    assert!(residual < 1e-6);
    assert!((fit.solution.spectral.iter().sum::<f64>() - 1.).abs() < 1e-12);
    // G(beta/2) = k + (1/2-k) A(0) by normalization.
    let expected = 0.00012587 / (0.5 - input.kernel[3]);
    assert!((fit.spectral_errors[1] - expected).abs() < 1e-7);
}
