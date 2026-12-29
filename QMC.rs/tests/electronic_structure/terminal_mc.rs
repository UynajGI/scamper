use super::*;
#[cfg(feature = "hdf5")]
use carlo_rs::{MonteCarlo, Run};

const PAIR: [&str; 2] = ["TerminalNumeratorHa", "TerminalDenominator"];
const PHYSICAL: [&str; 6] = [
    "EnergyHa",
    "ImaginaryEnergyHa",
    "EffectivePopulation",
    "KilledWalkers",
    "MinimumOverlap",
    "PhaseCosine",
];

fn projected(time: f64, step: f64) -> TerminalAfqmc {
    TerminalAfqmc::new(basis_population(), time, step).unwrap()
}

#[test]
fn terminal_carlo_tracks_direct_pairs_and_default_rng() {
    assert!(TerminalAfqmc::new(basis_population(), 1., 0.).is_err());
    let mut plain = run(basis_population());
    let mut terminal = run(projected(0.5, 0.125));
    let mut direct = basis_population();
    let f = Integrals::fcidump(H2).unwrap();
    let left = Propagator::new(f.clone(), f.reference(), 0.01)
        .unwrap()
        .terminal_projection(0.5, 0.125)
        .unwrap();
    let mut rng = terminal.context().rng.clone();
    let mut expected = Vec::new();
    for _ in 0..20 {
        let (_, pair) = direct.step_with_terminal(&mut rng, &left).unwrap();
        plain.step();
        if terminal.step() == 1 {
            expected.push([pair.numerator, pair.denominator]);
        }
        assert_eq!(plain.context().rng, terminal.context().rng);
        assert_eq!(
            plain.mc().solver().walkers(),
            terminal.mc().solver().walkers()
        );
    }
    assert_eq!(expected.len(), 16);
    let data = terminal.context().measurements();
    assert!(plain
        .context()
        .measurements()
        .complex_observables()
        .is_empty());
    for name in PHYSICAL {
        assert_eq!(
            data.observables()[name].bins(),
            plain.context().measurements().observables()[name].bins()
        );
    }
    for (i, name) in PAIR.iter().enumerate() {
        let (re, im) = data.complex_observables()[*name].rebin_means();
        assert_eq!(re.len(), 8);
        for (j, bin) in expected.as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(Complex::new(re[j], im[j]), (bin[0][i] + bin[1][i]) * 0.5);
        }
    }
}

#[cfg(feature = "hdf5")]
#[test]
fn terminal_carlo_hdf5_partial_bin_and_identity() {
    let path = std::env::temp_dir().join(format!(
        "terminal-{}-{}.h5",
        std::process::id(),
        rand::random::<u64>()
    ));
    let mut full = run(projected(0.5, 0.125));
    let mut plain = run(basis_population());
    for _ in 0..9 {
        full.step();
        plain.step();
    }
    assert_ne!(plain.mc().name(), full.mc().name());
    let resume = |time, step| {
        Run::resume_from_parts(
            &path,
            ElectronicRun::new(projected(time, step)),
            &run_config(),
        )
    };
    plain.write_checkpoint(&path).unwrap();
    assert!(resume(0.5, 0.125).is_err());
    full.write_checkpoint(&path).unwrap();
    assert!(
        Run::resume_from_parts(&path, ElectronicRun::new(basis_population()), &run_config())
            .is_err()
    );
    assert!(resume(0.75, 0.125).is_err());
    assert!(resume(0.5, 0.1).is_err());
    let mut resumed = resume(0.5, 0.125).unwrap().unwrap();
    std::fs::remove_file(&path).unwrap();
    for name in PAIR {
        let acc = &resumed.context().measurements().complex_observables()[name];
        assert_eq!((acc.total_count(), acc.num_bins()), (5, 2));
    }
    for _ in 9..20 {
        full.step();
        resumed.step();
    }
    assert_eq!(full.context().rng, resumed.context().rng);
    assert_eq!(
        full.mc().solver().walkers(),
        resumed.mc().solver().walkers()
    );
    let a = full.context().measurements();
    let b = resumed.context().measurements();
    for name in PHYSICAL {
        assert_eq!(a.observables()[name].bins(), b.observables()[name].bins());
    }
    for name in PAIR {
        assert_eq!(
            a.complex_observables()[name].rebin_means(),
            b.complex_observables()[name].rebin_means()
        );
    }
}
