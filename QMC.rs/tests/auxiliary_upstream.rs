use qmc_rs::fermion::auxiliary::{evaluate, AuxiliaryModel, Phonons};
use qmc_rs::fermion::{HubbardModel, ThermalDqmcSampler};
use qmc_rs::graph::{CsrGraph, EdgeSpec};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

// ALF testsuite/test_vs_ed/{test_specs.yaml,analysis.py}, hubbard_finT_chain.
#[test]
#[ignore = "five million release sweeps"]
fn alf_chain() {
    let graph = CsrGraph::from_edges(4, (0..4).map(|i| EdgeSpec::new(i, (i + 1) % 4))).unwrap();
    let mut sums = [0.; 5];
    for l in [40, 20, 14, 11, 10] {
        let m = HubbardModel::new(graph.clone(), 1., 4., 0., 2., l).unwrap();
        let mut bins = Vec::new();
        for (c, start) in [-1, 1].into_iter().enumerate() {
            let mut rng = Xoshiro256PlusPlus::seed_from_u64((9182 + l * 10 + c) as u64);
            let mut sampler =
                ThermalDqmcSampler::from_fields(m.clone(), vec![start; 4 * l]).unwrap();
            for _ in 0..2000 {
                sampler.sweep(&mut rng).unwrap();
            }
            for _ in 0..500 {
                let mut energy = 0.;
                for _ in 0..1000 {
                    sampler.sweep(&mut rng).unwrap();
                    energy += sampler.measure().energy;
                }
                // ALF Hubbard_smod.F90 755–786 sums U n_up n_down over the chain.
                // ThermalDqmcSampler returns shifted energy per site at half filling.
                bins.push(m.site_count() as f64 * (energy / 1000. + m.interaction() / 4.));
                // Compare the generic consumer with the fast sampler on each final state.
                let x: Vec<_> = sampler.fields().iter().map(|&v| f64::from(v)).collect();
                let g = evaluate(&m, &x).unwrap();
                assert!((g.log_abs_weight - sampler.log_abs_weight()).abs() < 1e-7);
                assert!(
                    (g.spins.density_and_double_occupancy().1 - sampler.measure().double_occupancy)
                        .abs()
                        < 1e-7
                );
            }
        }
        let estimate = carlo_rs::Estimate::from_bins(&bins);
        let (y, err) = (estimate.mean, estimate.stderr);
        let diff = (bins[..500].iter().sum::<f64>() - bins[500..].iter().sum::<f64>()) / 500.;
        eprintln!("ALF L={l} E={y:.9} stderr={err:.9} start_diff={diff:.9}");
        assert!(diff.abs() < 8. * err);
        let x = m.delta_tau().powi(2);
        for (sum, v) in sums.iter_mut().zip([1., x, x * x, y, x * y]) {
            *sum += v / err.powi(2);
        }
    }
    let [a, b, c, d, e] = sums;
    let det = a * c - b * b;
    let intercept = (c * d - b * e) / det;
    let sigma = (c / det).sqrt();
    let delta = (intercept + 1.47261997).abs();
    eprintln!(
        "ALF E0={intercept:.9} sigma={sigma:.9} delta={delta:.9} z={}",
        delta / sigma
    );
    assert!(delta <= 0.001 && delta <= 3. * sigma);
}

// Execute the original Julia function bodies with lightweight parameter containers.
#[test]
#[ignore = "requires local SmoQyDQMC.jl e187caa7d1 and julia"]
fn smoqy_optical() {
    let result=std::process::Command::new("julia").args(["--startup-file=no","-e",r#"
    root=joinpath(ENV["QMC_REFERENCE_ROOT"],"SmoQyDQMC.jl","src","ElectronPhonon")
    struct PhononParameters{T}; M::Vector{T}; Ω::Vector{T}; end
    struct FermionPathIntegral{H,T}; t::Matrix{H}; Lτ::Int; end
    struct SSHParameters{T}; Nssh::Int; α::Vector{T}; α2; α3; α4; coupling_to_phonon; coupling_to_hopping; end
    for (file,r) in [("bosonic_action.jl",42:68),("SSHParameters.jl",230:260)]
        include_string(Main,join(readlines(joinpath(root,file))[r],"\n"))
    end
    x=[0.1 -0.4 0.8; 0.3 0.7 -0.2]; f=FermionPathIntegral{Float64,Float64}(ones(1,3),3)
    update!(f,SSHParameters(1,[0.4],[0.],[0.],[0.],reshape([1,2],2,1),[1]),x,1)
    println(join([eval_qho_action(x,0.25,PhononParameters(fill(1.3,2),fill(0.9,2)));vec(f.t)]," "))
    "#]).output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let reference: Vec<f64> = String::from_utf8(result.stdout)
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    eprintln!("SmoQy action, hoppings {reference:?}");
    check_optical(&reference);
}

#[test]
fn optical_three_slice_action_and_hopping() {
    // Periodic paths have sum (Δx)^2 = 3.4 and sum x^2 = 1.43.
    let action = 0.65 * (3.4 / 0.25 + 0.25 * 0.81 * 1.43);
    check_optical(&[action, 0.92, 0.56, 1.4]);
}

fn check_optical(reference: &[f64]) {
    assert_eq!(reference.len(), 4);
    let g = CsrGraph::from_edges(2, [EdgeSpec::new(0, 1)]).unwrap();
    let m = Phonons::new(
        HubbardModel::new(g, 1., 0., 0., 0.75, 3).unwrap(),
        1.3,
        0.9,
        0.4,
        0.,
    )
    .unwrap();
    let x = [0.1, 0.3, -0.4, 0.7, 0.8, -0.2];
    assert!((m.action(&x).unwrap() - reference[0]).abs() < 1e-12);
    for l in 0..3 {
        assert!((m.blocks(&x, l)[0][(0, 1)].asinh() * 4. - reference[l + 1]).abs() < 1e-12);
    }
}
