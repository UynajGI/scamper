use std::collections::BTreeMap;

use carlo_rs::{Context, Estimate, Run, RunConfig, RunId, TaskId};
use nalgebra::DMatrix;
use qmc_rs::variational::kernel::fciqmc::{
    FciqmcError, FciqmcKernel, FciqmcOptions, FockHamiltonian, FockState, ShiftControl, POPULATION,
    PROJECTED_DENOMINATOR, PROJECTED_NUMERATOR, SHIFT,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

const HUBBARD_REFERENCE: FockState = FockState {
    up: 0b0011,
    down: 0b0100,
};
const PAIR_REFERENCE: FockState = FockState {
    up: 0b0011,
    down: 0b0011,
};
const SEEDS: [u64; 12] = [
    241, 719, 1327, 3571, 4001, 5003, 6007, 7001, 8009, 9001, 10007, 11003,
];

#[derive(Clone, Copy)]
struct HubbardRing {
    repulsion: f64,
    hopping: f64,
    onsite: [f64; 4],
}

impl FockHamiltonian for HubbardRing {
    fn contains(&self, state: FockState) -> bool {
        state.up < 16
            && state.down < 16
            && state.up.count_ones() == 2
            && state.down.count_ones() == 1
    }

    fn diagonal(&self, state: FockState) -> f64 {
        let potential: f64 = self
            .onsite
            .into_iter()
            .enumerate()
            .map(|(site, energy)| {
                let population = ((state.up >> site) & 1) + ((state.down >> site) & 1);
                energy * population as f64
            })
            .sum();
        potential + self.repulsion * f64::from((state.up & state.down).count_ones())
    }

    fn off_diagonal(&self, state: FockState, targets: &mut Vec<(FockState, f64)>) {
        for offset in [0, 64] {
            for site in 0..4 {
                for neighbor in [(site + 1) % 4, (site + 3) % 4] {
                    if let Some((target, phase)) = state.one_body(offset + site, offset + neighbor)
                    {
                        targets.push((target, -self.hopping * f64::from(phase)));
                    }
                }
            }
        }
    }
}

/// Build the ring's many-body matrix independently by dense orbital
/// creation matrices in contiguous eight-orbital order.
fn hubbard_ed(h: HubbardRing) -> (Vec<FockState>, DMatrix<f64>) {
    let basis: Vec<u8> = (0..=u8::MAX)
        .filter(|&bits| (bits & 15).count_ones() == 2 && (bits >> 4).count_ones() == 1)
        .collect();
    let lower: Vec<DMatrix<f64>> = (0..8)
        .map(|orbital| {
            let bit = 1_u8 << orbital;
            DMatrix::from_fn(256, 256, |row, column| {
                let ket = column as u8;
                if ket & bit != 0 && row == usize::from(ket - bit) {
                    (-1.0_f64).powi((ket % bit).count_ones() as i32)
                } else {
                    0.0
                }
            })
        })
        .collect();
    let mut hopping = DMatrix::zeros(256, 256);
    for offset in [0, 4] {
        for site in 0..4 {
            let a = &lower[offset + site];
            let b = &lower[offset + (site + 1) % 4];
            let directed = a.transpose() * b;
            hopping -= h.hopping * (&directed + directed.transpose());
        }
    }
    let matrix = DMatrix::from_fn(basis.len(), basis.len(), |row, column| {
        let ket = basis[column];
        let double = (ket & (ket >> 4) & 15).count_ones();
        hopping[(usize::from(basis[row]), usize::from(ket))]
            + if row == column {
                let potential: f64 = h
                    .onsite
                    .into_iter()
                    .enumerate()
                    .map(|(site, energy)| {
                        energy * f64::from((ket & ((0b0001_0001_u8) << site)).count_ones())
                    })
                    .sum();
                h.repulsion * f64::from(double) + potential
            } else {
                0.0
            }
    });
    let states = basis
        .into_iter()
        .map(|bits| FockState {
            up: u64::from(bits & 15),
            down: u64::from(bits >> 4),
        })
        .collect();
    (states, matrix)
}

/// Three levels with two time-reversed pairs and repulsive pair transfer.
struct Pairing;

impl FockHamiltonian for Pairing {
    fn checkpoint_id(&self) -> String {
        "two-pairs:0,0.7,1.6:g=0.55".into()
    }

    fn contains(&self, state: FockState) -> bool {
        state.up == state.down && state.up < 8 && state.up.count_ones() == 2
    }

    fn diagonal(&self, state: FockState) -> f64 {
        [0.0, 0.7, 1.6]
            .into_iter()
            .enumerate()
            .filter(|(level, _)| state.up & (1 << level) != 0)
            .map(|(_, energy)| 2.0 * energy)
            .sum()
    }

    fn off_diagonal(&self, state: FockState, targets: &mut Vec<(FockState, f64)>) {
        let hole = 0b111 ^ state.up;
        for occupied in [1, 2, 4].into_iter().filter(|&bit| state.up & bit != 0) {
            let new = (state.up ^ occupied) | hole;
            targets.push((FockState { up: new, down: new }, 0.55));
        }
    }
}

fn pairing_ed() -> (Vec<FockState>, DMatrix<f64>) {
    let states = [0b0011, 0b0101, 0b0110]
        .into_iter()
        .map(|bits| FockState {
            up: bits,
            down: bits,
        })
        .collect();
    let matrix =
        DMatrix::from_row_slice(3, 3, &[1.4, 0.55, 0.55, 0.55, 3.2, 0.55, 0.55, 0.55, 4.6]);
    (states, matrix)
}

fn check_columns(model: &impl FockHamiltonian, states: &[FockState], matrix: &DMatrix<f64>) {
    for (source, &state) in states.iter().enumerate() {
        let mut targets = Vec::new();
        assert!(model.contains(state));
        model.off_diagonal(state, &mut targets);
        assert_eq!(
            targets.len(),
            (0..states.len())
                .filter(|&row| row != source && matrix[(row, source)] != 0.0)
                .count()
        );
        for (row, target) in states.iter().enumerate() {
            let supplied = if row == source {
                model.diagonal(state)
            } else {
                targets
                    .iter()
                    .find(|(connected, _)| connected == target)
                    .map_or(0.0, |&(_, element)| element)
            };
            assert!((supplied - matrix[(row, source)]).abs() < 1e-12);
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct RunSummary {
    num: f64,
    den: f64,
    population: f64,
    shift: f64,
}

fn run_population(
    model: impl FockHamiltonian,
    reference: FockState,
    target: u64,
    initial_shift: f64,
    seed: u64,
    production: u64,
) -> RunSummary {
    let options = FciqmcOptions {
        time_step: 0.02,
        initial_shift,
        shift_control: ShiftControl::DoubleLog {
            target_walkers: target,
            damping: 0.08,
            restoring: 0.08_f64.powi(2) / 4.0,
        },
    };
    let kernel = FciqmcKernel::new(
        model,
        reference,
        options,
        BTreeMap::from([(reference, target as i64)]),
    )
    .unwrap();
    let config = RunConfig {
        thermalization_sweeps: 1_500,
        measurement_sweeps: production,
        binsize: 100,
        base_seed: seed,
        ..RunConfig::default()
    };
    let context = Context::new_with_binsize(
        Xoshiro256PlusPlus::seed_from_u64(seed),
        config.thermalization_sweeps,
        config.binsize,
    );
    let sweeps = config.thermalization_sweeps + production;
    let mut run = Run::from_parts(context, kernel, TaskId::new(0), RunId::new(seed), config);
    run.run(sweeps);
    assert_eq!(run.mc().status(), Ok(()));
    assert_eq!(run.sweeps_done(), production);
    let results = run.finalize(seed);
    let output: serde_json::Value = serde_json::from_str(&results.to_json().unwrap()).unwrap();
    let estimate = |name| {
        assert!(output["observables"][name]["mean"].is_number());
        let observable = results.get(name).unwrap();
        assert_eq!(observable.n_bins, production as usize / 100);
        observable.mean
    };
    RunSummary {
        num: estimate(PROJECTED_NUMERATOR),
        den: estimate(PROJECTED_DENOMINATOR),
        population: estimate(POPULATION),
        shift: estimate(SHIFT),
    }
}

fn ground_energy(matrix: DMatrix<f64>) -> f64 {
    matrix.symmetric_eigen().eigenvalues.min()
}

fn projected_estimate(runs: &[RunSummary]) -> Option<(f64, f64)> {
    if runs.len() < 2 {
        return None;
    }
    let n = runs.len() as f64;
    let num = runs.iter().map(|run| run.num).sum::<f64>() / n;
    let den = runs.iter().map(|run| run.den).sum::<f64>() / n;
    let den_error = Estimate::from_bins(&runs.iter().map(|run| run.den).collect::<Vec<_>>()).stderr;
    if den.abs() <= 6.0 * den_error {
        return None;
    }
    let projected = num / den;
    // Linearize the ratio of pooled means across independent whole-run
    // blocks. Subtract on each block to retain numerator/denominator covariance.
    let influences: Vec<_> = runs
        .iter()
        .map(|run| (run.num - projected * run.den) / den)
        .collect();
    let stderr = Estimate::from_bins(&influences).stderr;
    (projected.is_finite() && stderr.is_finite()).then_some((projected, stderr))
}

// Independent absolute error and precision budgets prevent a noisy estimate
// from passing just because its confidence interval is wide.
fn resolved(value: f64, stderr: f64, exact: f64, tolerance: f64) -> bool {
    stderr > 0.0
        && stderr < tolerance / 2.0
        && (value - exact).abs() < tolerance
        && (value - exact).abs() < 4.0 * stderr
}

fn check_ensemble(model: &str, target: u64, energy: f64, runs: &[RunSummary], tolerance: f64) {
    let (projected, stderr) = projected_estimate(runs).expect("unresolved reference overlap");
    let n = runs.len() as f64;
    let population = runs.iter().map(|run| run.population).sum::<f64>() / n;
    let shift = runs.iter().map(|run| run.shift).sum::<f64>() / n;
    let pop_se = Estimate::from_bins(&runs.iter().map(|r| r.population).collect::<Vec<_>>()).stderr;
    let shift_se = Estimate::from_bins(&runs.iter().map(|r| r.shift).collect::<Vec<_>>()).stderr;
    println!("{model} target={target} population={population:.6} +/- {pop_se:.6} projected={projected:.10} stderr={stderr:.10} residual={:+.10} shift={shift:.8} +/- {shift_se:.8} ED={energy:.13}",projected-energy);
    assert!(resolved(projected, stderr, energy, tolerance), "{runs:?}");
    assert!((shift - energy).abs() < tolerance, "{runs:?}");
    // Deliberate normalization error, on the same real Carlo samples.
    let wrong = runs
        .iter()
        .map(|r| RunSummary {
            den: 2.0 * r.den,
            ..*r
        })
        .collect::<Vec<_>>();
    let (biased, error) = projected_estimate(&wrong).unwrap();
    assert!(!resolved(biased, error, energy, tolerance));
    assert!(
        (population - target as f64).abs() < 0.12 * target as f64,
        "{runs:?}"
    );
}

// Four periodic sites, canonical (2 up, 1 down), energies in units of t.
const RING: HubbardRing = HubbardRing {
    repulsion: 2.0,
    hopping: 1.0,
    onsite: [0.0, 0.32, 0.71, 1.41],
};

#[test]
fn hubbard_ring_matches_independent_ed_and_controls_population() {
    let model = RING;
    let (states, matrix) = hubbard_ed(model);
    check_columns(&model, &states, &matrix);
    assert_eq!(matrix.nrows(), 24);
    assert!(matrix.iter().any(|&element| (element - 1.0).abs() < 1e-12));
    let energy = ground_energy(matrix);
    for target in [128, 512] {
        let runs =
            SEEDS.map(|seed| run_population(model, HUBBARD_REFERENCE, target, -3.0, seed, 6_000));
        check_ensemble("Hubbard ring", target, energy, &runs, 0.055);
    }
}

// HANDE test_suite/fci/hubbard_k_1d, sym=4 (K=pi), momenta in units of pi/2.
#[derive(Clone, Copy)]
struct HandeRing;

impl FockHamiltonian for HandeRing {
    fn contains(&self, state: FockState) -> bool {
        let momentum = |bits: u64| (0..4).filter(|k| bits & (1 << k) != 0).sum::<u32>();
        [state.up, state.down]
            .iter()
            .all(|&bits| bits < 16 && bits.count_ones() == 2)
            && (momentum(state.up) + momentum(state.down)) % 4 == 2
    }

    fn diagonal(&self, state: FockState) -> f64 {
        // q=0 interaction U*N_up*N_down/L plus -2t cos(k).
        1.0 + [state.up, state.down]
            .iter()
            .map(|bits| 2.0 * (((bits >> 2) & 1) as f64 - (bits & 1) as f64))
            .sum::<f64>()
    }

    fn off_diagonal(&self, state: FockState, targets: &mut Vec<(FockState, f64)>) {
        for q in 1..4 {
            for k in 0..4 {
                if let Some((half, a)) = state.one_body(k, (k + q) % 4) {
                    for p in 0..4 {
                        if let Some((dest, b)) = half.one_body(64 + p, 64 + (p + 4 - q) % 4) {
                            targets.push((dest, 0.25 * f64::from(a * b)));
                        }
                    }
                }
            }
        }
    }
}

fn hande_ed() -> (Vec<FockState>, DMatrix<f64>) {
    // Enumerate sorted orbital pairs independently. A single substitution
    // changes sign iff the spectator changes position in the sorted pair.
    let pairs = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
    let mut basis = Vec::new();
    for up in pairs {
        for down in pairs {
            if (up[0] + up[1] + down[0] + down[1]) % 4 == 2 {
                basis.push([up, down]);
            }
        }
    }
    assert_eq!(basis.len(), 10);
    let mask = |[a, b]: [usize; 2]| (1_u64 << a) | (1_u64 << b);
    let states: Vec<_> = basis
        .iter()
        .map(|&[u, d]| FockState {
            up: mask(u),
            down: mask(d),
        })
        .collect();
    let sign = |a: [usize; 2], b: [usize; 2]| {
        if a == b {
            0.0
        } else if a[0] == b[0] || a[1] == b[1] {
            1.0
        } else if a[0] == b[1] || a[1] == b[0] {
            -1.0
        } else {
            0.0
        }
    };
    let matrix = DMatrix::from_fn(10, 10, |i, j| {
        if i == j {
            1.0 + basis[i]
                .iter()
                .flatten()
                .map(|&k| [-2., 0., 2., 0.][k])
                .sum::<f64>()
        } else {
            0.25 * sign(basis[i][0], basis[j][0]) * sign(basis[i][1], basis[j][1])
        }
    });
    check_columns(&HandeRing, &states, &matrix);
    let mut spectrum = matrix.clone().symmetric_eigen().eigenvalues;
    spectrum.as_mut_slice().sort_by(f64::total_cmp);
    for (actual, expected) in spectrum.iter().zip([
        -3.340847617248,
        -2.785260864830,
        0.,
        1.,
        1.,
        1.,
        1.476971278179,
        1.492309484133,
        4.863876339070,
        5.292951380696,
    ]) {
        assert!((actual - expected).abs() < 1e-11);
    }
    (states, matrix)
}

#[derive(Clone, Copy)]
struct Hydrogen;

impl FockHamiltonian for Hydrogen {
    fn contains(&self, state: FockState) -> bool {
        matches!(state.up, 1 | 2) && matches!(state.down, 1 | 2)
    }

    fn diagonal(&self, state: FockState) -> f64 {
        // Rimu.jl test/examples/h2.FCIDUMP, Hartree including Ecore.
        let h = |bit| {
            if bit == 1 {
                -1.256335366583385
            } else {
                -0.4719232923140859
            }
        };
        let coulomb = match (state.up, state.down) {
            (1, 1) => 0.6756971779654384,
            (2, 2) => 0.6985091692569315,
            _ => 0.6645713473057908,
        };
        0.7199652872587109 + h(state.up) + h(state.down) + coulomb
    }

    fn off_diagonal(&self, state: FockState, targets: &mut Vec<(FockState, f64)>) {
        targets.push((
            FockState {
                up: 3 ^ state.up,
                down: 3 ^ state.down,
            },
            0.1809125852904265,
        ));
    }
}

fn hydrogen_ed() -> (Vec<FockState>, DMatrix<f64>) {
    let states = vec![
        FockState { up: 1, down: 1 },
        FockState { up: 1, down: 2 },
        FockState { up: 2, down: 1 },
        FockState { up: 2, down: 2 },
    ];
    let diagonal = [
        -1.1170082679426208,
        -0.34372202433296906,
        -0.34372202433296906,
        0.4746278718874706,
    ];
    let matrix = DMatrix::from_fn(4, 4, |i, j| {
        if i == j {
            diagonal[i]
        } else if i + j == 3 {
            0.1809125852904265
        } else {
            0.0
        }
    });
    check_columns(&Hydrogen, &states, &matrix);
    assert!((ground_energy(matrix.clone()) + 1.137312593210905).abs() < 1e-10);
    (states, matrix)
}

const HANDE_REF: FockState = FockState { up: 3, down: 3 };
const H2_REF: FockState = FockState { up: 1, down: 1 };

#[test]
fn upstream_population_curves() {
    let ring = ground_energy(hande_ed().1);
    let h2 = ground_energy(hydrogen_ed().1);
    for target in [128, 512] {
        let runs = SEEDS.map(|seed| run_population(HandeRing, HANDE_REF, target, -3., seed, 6000));
        check_ensemble("HANDE ring", target, ring, &runs, 0.025);
        let runs = SEEDS.map(|seed| run_population(Hydrogen, H2_REF, target, -1., seed, 6000));
        check_ensemble("H2", target, h2, &runs, 0.005);
    }
}

/// Source-level comparison, without Rimu's DVec, MPI or simulation driver.
/// Run `cargo test -p qmc-rs --test fciqmc rimu -- --ignored --nocapture`.
/// Source ranges refer to Rimu.jl a4c1f1a7ba. Supply dense column access,
/// additive deposits and parameter unpacking around upstream integer kernels.
#[test]
#[ignore = "requires Julia and a trusted pinned Rimu.jl checkout"]
fn rimu_integer_columns_on_independent_hubbard_matrix() {
    compare_rimu(
        "Rimu original",
        RING,
        hubbard_ed(RING),
        HUBBARD_REFERENCE,
        -3.0,
        0.055,
    );
    compare_rimu(
        "Rimu HANDE ring",
        HandeRing,
        hande_ed(),
        HANDE_REF,
        -3.0,
        0.025,
    );
    compare_rimu("Rimu H2", Hydrogen, hydrogen_ed(), H2_REF, -1.0, 0.005);
}

fn compare_rimu(
    name: &str,
    model: impl FockHamiltonian + Copy,
    (states, matrix): (Vec<FockState>, DMatrix<f64>),
    reference_state: FockState,
    shift: f64,
    tolerance: f64,
) {
    let reference = states.iter().position(|&s| s == reference_state).unwrap() + 1;
    let script = r#"
using Random, LinearAlgebra
function source(path, lines)
    code = join(readlines(path)[lines], "\n")
    Base.include_string(Main, code, path)
end
abstract type SpawningStrategy end
abstract type StochasticStyle{T} end
abstract type PostStepStrategy end
abstract type ShiftStrategy end
source("StochasticStyles/spawning.jl", 1:93)
source("StochasticStyles/spawning.jl", 210:227)
source("StochasticStyles/styles.jl", 29:30)
source("StochasticStyles/styles.jl", 39:43)
source("strategies_and_params/poststepstrategy.jl", 82:88)
source("strategies_and_params/poststepstrategy.jl", 116:121)
source("strategies_and_params/shiftstrategy.jl", 173:184)
macro unpack(ex)
    esc(:((shift, pnorm, time_step) = (sp.shift, sp.pnorm, sp.time_step)))
end
macro pack!(ex)
    esc(:((sp.shift, sp.pnorm) = (shift, pnorm)))
end
source("strategies_and_params/shiftstrategy.jl", 189:196)
mutable struct Parameters
    shift::Float64
    pnorm::Int
    time_step::Float64
end
deposit!(w, i, val, parent) = w[i] += val
starting_address(c) = c.i
diagonal_element(c) = c.diag
function random_offdiagonal(c)
    i, element = rand(c.edges)
    (i, inv(length(c.edges)), element)
end
function simulate(H, ref, target, seed)
    Random.seed!(seed)
    dt = 0.02
    s = DoubleLogUpdate(target_walkers=target)
    sp = Parameters(parse(Float64,ARGS[5]), target, dt)
    v = zeros(Int, size(H,1))
    w = similar(v)
    v[ref] = target
    p = ProjectedEnergy(:v, :h, H, Float64.(v) / target, H[:,ref])
    links = [[(j,-dt*H[j,i]) for j in eachindex(v) if i != j && H[j,i] != 0] for i in eachindex(v)]
    sums = zeros(4)
    for step in 1:7500
        fill!(w, 0)
        for i in eachindex(v)
            iszero(v[i]) && continue
            col = (;i, diag=1+dt*(sp.shift-H[i,i]), edges=links[i])
            apply_column!(IsStochasticInteger(), w, col, v[i])
        end
        v,w = w,v
        pop = sum(abs,v)
        update_shift_parameters!(s,sp,pop)
        if step > 1500
            den,num = post_step_action(p,(;v),nothing)
            sums .+= (last(num),last(den),pop,sp.shift)
        end
    end
    println(join(sums ./ 6000, ' '))
end
dim = parse(Int,ARGS[4])
H = reshape(parse.(Float64,split(ARGS[1],',')),dim,dim)
for target in (128,512), seed in parse.(Int,split(ARGS[3],','))
    simulate(H,parse(Int,ARGS[2]),target,seed)
end
"#;
    let output = std::process::Command::new("julia")
        .current_dir(
            std::path::Path::new(
                &std::env::var_os("QMC_REFERENCE_ROOT").expect("set QMC_REFERENCE_ROOT"),
            )
            .join("Rimu.jl/src"),
        )
        .args(["--startup-file=no", "-e", script, "--"])
        .arg(
            matrix
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
        )
        .arg(reference.to_string())
        .arg(SEEDS.map(|s| s.to_string()).join(","))
        .arg(states.len().to_string())
        .arg(shift.to_string())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let rows: Vec<_> = std::str::from_utf8(&output.stdout)
        .unwrap()
        .lines()
        .map(|line| {
            let fields: Vec<f64> = line
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            RunSummary {
                num: fields[0],
                den: fields[1],
                population: fields[2],
                shift: fields[3],
            }
        })
        .collect();
    assert_eq!(rows.len(), 2 * SEEDS.len());
    let energy = ground_energy(matrix);
    let (blocks, _) = rows.as_chunks::<{ SEEDS.len() }>();
    for (target, runs) in [128, 512].into_iter().zip(blocks) {
        check_ensemble(name, target, energy, runs, tolerance);
        let rust =
            SEEDS.map(|seed| run_population(model, reference_state, target, shift, seed, 6_000));
        let (a, da) = projected_estimate(runs).unwrap();
        let (b, db) = projected_estimate(&rust).unwrap();
        assert!((a - b).abs() < 4.0 * da.hypot(db));
        let mean_pop =
            |r: &[RunSummary]| r.iter().map(|x| x.population).sum::<f64>() / r.len() as f64;
        assert!((mean_pop(runs) - mean_pop(&rust)).abs() < 0.01 * target as f64);
    }
}

#[test]
fn repulsive_pairing_uses_the_same_fock_contract() {
    let (states, matrix) = pairing_ed();
    check_columns(&Pairing, &states, &matrix);
    let energy = ground_energy(matrix);
    let target = 256;
    let runs = SEEDS.map(|seed| run_population(Pairing, PAIR_REFERENCE, target, 1.0, seed, 6_000));
    check_ensemble("repulsive pairing", target, energy, &runs, 0.025);
}

#[test]
fn ratio_requires_significance_and_retains_covariance() {
    let sample = |num, den| RunSummary {
        num,
        den,
        population: 100.0,
        shift: 2.0,
    };
    assert!(projected_estimate(&[sample(1.0, 1.0), sample(2.0, -0.99)]).is_none());
    let correlated = [sample(17.0, 9.0), sample(23.0, 11.0)];
    let (value, error) = projected_estimate(&correlated).unwrap();
    assert_eq!(value, 2.0);
    assert!((error - 0.1).abs() < 1e-14);
    assert!(!resolved(value, error, 2.0, 0.05));
    assert!(!resolved(value, 0.001, 2.01, 0.05));
    assert!(!resolved(value, 0.02, 2.06, 0.05));
}

#[test]
fn checkpoint_replays_with_carlo_rng_and_rejects_corruption_atomically() {
    use carlo_rs::MonteCarlo;
    let build = || {
        FciqmcKernel::new(
            Pairing,
            PAIR_REFERENCE,
            FciqmcOptions {
                time_step: 0.02,
                initial_shift: 1.0,
                shift_control: ShiftControl::DoubleLog {
                    target_walkers: 128,
                    damping: 0.08,
                    restoring: 0.0016,
                },
            },
            BTreeMap::from([(PAIR_REFERENCE, 128)]),
        )
        .unwrap()
    };
    let mut original = build();
    let mut ctx = Context::new(Xoshiro256PlusPlus::seed_from_u64(241), 0);
    for _ in 0..75 {
        original.sweep(&mut ctx);
    }
    let id = "pairing:0,0.7,1.6:g=0.55";
    let saved = original.checkpoint(id).unwrap();
    let mut resumed = build();
    let initial = resumed.checkpoint(id).unwrap();
    assert!(resumed.restore("other", &saved).is_err());
    for field in ["config", "walkers", "population", "shift_bits"] {
        let mut corrupt = saved.clone();
        corrupt[field] = serde_json::Value::Null;
        assert!(resumed.restore(id, &corrupt).is_err());
        assert_eq!(resumed.checkpoint(id).unwrap(), initial);
    }
    for (field, value) in [
        ("shift_bits", serde_json::json!(f64::NAN.to_bits())),
        ("population", serde_json::json!(original.population() + 1)),
        ("walkers", serde_json::json!([[3, 3, 1], [3, 3, -1]])),
        ("walkers", serde_json::json!([[3, 3, 0]])),
        ("walkers", serde_json::json!([[3, 5, 1]])),
    ] {
        let mut corrupt = saved.clone();
        if field == "walkers" {
            // Keep the L1 sum consistent so it cannot mask malformed entries.
            let mut entries = value.as_array().unwrap().clone();
            entries.push(serde_json::json!([6, 6, 1]));
            corrupt["population"] = serde_json::json!(entries
                .iter()
                .map(|e| e[2].as_i64().unwrap().unsigned_abs())
                .sum::<u64>());
            corrupt[field] = serde_json::Value::Array(entries);
        } else {
            corrupt[field] = value;
        }
        assert!(resumed.restore(id, &corrupt).is_err());
        assert_eq!(resumed.checkpoint(id).unwrap(), initial);
    }
    resumed
        .restore(id, &serde_json::from_str(&saved.to_string()).unwrap())
        .unwrap();
    let mut other = Context::restore_from_checkpoint(ctx.checkpoint_state(), ctx.rng.clone(), 1);
    for _ in 0..200 {
        original.sweep(&mut ctx);
        resumed.sweep(&mut other);
        assert_eq!(original.status(), Ok(()));
        assert_eq!(resumed.status(), Ok(()));
        assert_eq!(original.walkers(), resumed.walkers());
        assert_eq!(original.shift().to_bits(), resumed.shift().to_bits());
        assert_eq!(original.projected_energy(), resumed.projected_energy());
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn carlo_hdf5_resumes_mid_bin_with_physical_state() {
    let build = |time_step| {
        FciqmcKernel::new(
            Pairing,
            PAIR_REFERENCE,
            FciqmcOptions {
                time_step,
                initial_shift: 1.0,
                shift_control: ShiftControl::DoubleLog {
                    target_walkers: 128,
                    damping: 0.08,
                    restoring: 0.0016,
                },
            },
            BTreeMap::from([(PAIR_REFERENCE, 128)]),
        )
        .unwrap()
    };
    let cfg = RunConfig {
        thermalization_sweeps: 25,
        measurement_sweeps: 200,
        binsize: 10,
        base_seed: 241,
        ..RunConfig::default()
    };
    let ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(241), 25, 10);
    let mut run = Run::from_parts(ctx, build(0.02), TaskId::new(2), RunId::new(3), cfg.clone());
    run.run(78);
    let path = std::env::temp_dir().join(format!("qmc-fciqmc-{}.h5", std::process::id()));
    assert!(!path.exists());
    run.write_checkpoint(&path).unwrap();
    let mismatch = Run::resume_from_parts(&path, build(0.03), &cfg);
    let restored = Run::resume_from_parts(&path, build(0.02), &cfg);
    std::fs::remove_file(path).unwrap();
    assert!(mismatch.is_err());
    let mut resumed = restored.unwrap().unwrap();
    assert_eq!(resumed.sweeps_done(), 53);
    for _ in 0..147 {
        run.step();
        resumed.step();
        assert_eq!(run.mc().status(), Ok(()));
        assert_eq!(resumed.mc().status(), Ok(()));
        assert_eq!(run.mc().walkers(), resumed.mc().walkers());
        assert_eq!(run.mc().shift().to_bits(), resumed.mc().shift().to_bits());
    }
    let expected = run.finalize(241);
    let actual = resumed.finalize(241);
    for name in [
        PROJECTED_NUMERATOR,
        PROJECTED_DENOMINATOR,
        POPULATION,
        SHIFT,
    ] {
        let a = actual.get(name).unwrap();
        let b = expected.get(name).unwrap();
        assert_eq!(a.n_bins, 20);
        assert_eq!(a.mean.to_bits(), b.mean.to_bits());
        assert_eq!(a.stderr.to_bits(), b.stderr.to_bits());
    }
}

#[test]
fn direct_step_failure_requires_restore_before_sampling() {
    use carlo_rs::MonteCarlo;
    let options = FciqmcOptions {
        time_step: 0.5,
        initial_shift: 0.0,
        shift_control: ShiftControl::Fixed,
    };
    let build = |state| {
        FciqmcKernel::new(
            Pairing,
            PAIR_REFERENCE,
            options,
            BTreeMap::from([(state, 128)]),
        )
        .unwrap()
    };
    let mut kernel = build(FockState { up: 6, down: 6 });
    let mut ctx = Context::new(Xoshiro256PlusPlus::seed_from_u64(719), 0);
    let error = kernel.step(&mut ctx.rng).unwrap_err();
    assert!(matches!(error, FciqmcError::UnstableTimeStep { .. }));
    assert_eq!(kernel.status(), Err(&error));
    assert!(kernel.checkpoint("pair").is_err());
    let valid = build(PAIR_REFERENCE).checkpoint("pair").unwrap();
    assert!(kernel.restore("wrong", &valid).is_err());
    assert_eq!(kernel.status(), Err(&error));
    kernel.restore("pair", &valid).unwrap();
    kernel.sweep(&mut ctx);
    assert_eq!(kernel.status(), Ok(()));
    assert_ne!(kernel.checkpoint("pair").unwrap(), valid);
}

#[test]
fn fermion_sign_and_failure_are_observable() {
    let state = FockState {
        up: 0b0011,
        down: 0b0001,
    };
    assert_eq!(
        state.one_body(0, 3),
        Some((
            FockState {
                up: 0b1010,
                down: 1
            },
            -1
        ))
    );
    assert_eq!(
        state.one_body(1, 65),
        Some((FockState { up: 1, down: 3 }, -1))
    );
    assert_eq!(state.one_body(1, 1), Some((state, 1)));
    assert_eq!(state.one_body(0, 1), None);
    assert_eq!(state.one_body(0, 128), None);

    let options = FciqmcOptions {
        time_step: 1.0,
        initial_shift: 0.0,
        shift_control: ShiftControl::Fixed,
    };
    let walkers = BTreeMap::from([(PAIR_REFERENCE, 1)]);
    let kernel = FciqmcKernel::new(Pairing, PAIR_REFERENCE, options, walkers.clone()).unwrap();
    let config = RunConfig {
        thermalization_sweeps: 0,
        ..RunConfig::default()
    };
    let mut run = Run::from_parts(
        Context::new(Xoshiro256PlusPlus::seed_from_u64(11), 0),
        kernel,
        TaskId::new(0),
        RunId::new(0),
        config,
    );
    run.run(2);
    assert_eq!((run.sweep_count(), run.sweeps_done()), (0, 0));
    let error = run.try_step().unwrap_err().to_string();
    assert!(error.contains("FCIQMC.runtime") && error.contains("death probability"));
    assert_eq!(run.try_run(2).unwrap_err().to_string(), error);
    assert_eq!(run.step(), 0);
    assert_eq!((run.sweep_count(), run.sweeps_done()), (0, 0));
    assert!(run.context().finalize_measurements().is_empty());
    assert!(
        matches!(run.mc().status(), Err(FciqmcError::UnstableTimeStep { state, .. }) if *state == PAIR_REFERENCE)
    );
    assert_eq!(run.mc().walkers(), &walkers);
    assert!(run.finalize(11).get(PROJECTED_NUMERATOR).is_none());
}
