use super::*;

#[test]
fn turbo_dual_stencil() {
    let h = atom(1., 1., 1);
    let x = positions(&[[0.7, 0.2, 0.1]]);
    // TurboRVB t_lrdmc (Rydberg), indvic=1,7, plat=(mix,1,1).
    for (mix, fine, coarse) in [
        (-2., 13.22721199341861, 0.276_876_326_149_262_2),
        (2., 9.084457061745919, 0.821_596_244_131_455_3),
    ] {
        let mesh = DualMesh {
            fine: 0.25,
            coarse: 0.6,
            mix,
        };
        let moves = h.dual_lattice_moves(&x, mesh).unwrap();
        assert_eq!(moves.len(), 12);
        for (i, expected) in [(0, fine), (6, coarse)] {
            let y = positions(&[moves[i].target]);
            let ratio = h.amplitude(&y).unwrap() / h.amplitude(&x).unwrap();
            close(moves[i].element, -0.5 * expected * ratio, 1e-13);
            let reverse = h.dual_lattice_moves(&y, mesh).unwrap();
            close(
                reverse[i + 1].element * ratio,
                moves[i].element / ratio,
                1e-13,
            );
        }
        let mut pop = Population::new(
            h.clone(),
            Method::DualLrdmc { dt: 0.1, mesh },
            vec![x.clone(); 16],
        )
        .unwrap();
        let s = pop
            .step(&mut Xoshiro256PlusPlus::seed_from_u64(98))
            .unwrap();
        assert!(s.jumps > 0);
        close(s.energy, -0.5, 1e-13);
    }
}

#[test]
fn qmcpack_sho_mass_scaled_local() {
    // r' = sqrt(m) r. Evaluate the open-space identity at interior points.
    let orbital = GtoOrbital::new(0.15, vec![(1., [0; 3])]).unwrap();
    let model = Molecule::new(
        product(
            vec![(
                1.,
                Primitive::Gaussian {
                    center: [0.; 3],
                    orbital,
                },
            )],
            1,
        ),
        vec![],
        None,
    )
    .unwrap();
    for r in [[0.; 3], [0.7, -0.2, 0.4], [1.3, 0.5, -0.8]] {
        let x = positions(&[r.map(|v| v * 5f64.sqrt())]);
        let v = 0.5 * 5. * 0.3 * 0.3 * distance(r, [0.; 3]).powi(2);
        close(model.local(&x).unwrap().kinetic + v, 0.45, 4e-8);
    }
}

#[test]
fn cholesky_roundtrip() {
    let h = DMatrix::identity(2, 2);
    let l = DMatrix::from_row_slice(2, 2, &[0.5, 0.3, 0.3, -0.1]);
    let f = Integrals::from_cholesky([2, 1], 0.4, h.clone(), vec![l.clone()]).unwrap();
    let t = f.reference();
    let [one, two] = f.mixed_components(&t, &t).unwrap();
    close(one.re, 3.4, 1e-14);
    // Two opposite-spin direct terms and one antisymmetrized same-spin term.
    close(two.re, 0.25 - 0.05 - 0.05 - 0.09, 1e-14);
    assert!(Integrals::from_cholesky([2, 1], 0., h, vec![l.upper_triangle()]).is_err());
}

#[test]
fn nonorthogonal_cholesky_energy() {
    let h = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![-1., -0.5, 0.25]));
    let factors = vec![
        DMatrix::from_row_slice(3, 3, &[0.5, 0.25, 0.25, 0.25, 0.25, 0., 0.25, 0., 0.75]),
        DMatrix::from_row_slice(3, 3, &[0.25, 0., 0., 0., -0.25, 0.25, 0., 0.25, 0.]),
    ];
    let f = Integrals::from_cholesky([2, 1], 0.25, h, factors).unwrap();
    let t = [
        DMatrix::from_row_slice(3, 2, &[2., 1., 0., 1., 0., 1.]),
        DMatrix::from_row_slice(3, 1, &[3., 0., 0.]),
    ]
    .map(|m| m.map(|x| Complex::new(x, 0.)));
    // Occupied orbitals are a=|0> (both spins), b=(|1>+|2>)/sqrt(2) (up).
    // Each factor contributes L_aa² + 2 L_aa L_bb - L_ab².
    let direct_exchange = (0.25 + 0.5 - 0.125) + (0.0625 + 0.0625);
    let [one, two] = f.mixed_components(&t, &t).unwrap();
    close(one.re, -1.875, 1e-12);
    close(two.re, direct_exchange, 1e-12);
    close((one + two).re, -1.125, 1e-12);
}

#[test]
#[ignore = "requires local ipie 17d36727 checkout and Python with NumPy"]
fn ipie_seed7() {
    // Execute only the upstream NumPy fixture generators. No estimator code
    // is used to produce the matrices or the Rust result.
    let script = r#"
import ast, numpy, pathlib, sys, time
root = pathlib.Path(sys.argv[1]) / 'ipie/utils'
for name in ['linalg','testing']:
    tree = ast.parse((root / (name+'.py')).read_text())
    tree.body = [f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in ('modified_cholesky','generate_hamiltonian','get_random_nomsd')]
    exec(compile(tree,name,'exec'))
numpy.random.seed(7)
h,L,c,_ = generate_hamiltonian(24,(4,2),cplx=False)
_,w = get_random_nomsd(4,2,24,ndet=1,cplx=False)
# The random h is nonsymmetric. Its antisymmetric part has zero trace
# against this real trial's symmetric density.
for a in [[c],w,(h+h.T)/2,L]:
    sys.stdout.buffer.write(numpy.asarray(a,dtype='<f8').tobytes())
"#;
    let out =
        std::process::Command::new(std::env::var("PYTHON").unwrap_or_else(|_| "python3".into()))
            .env("OPENBLAS_NUM_THREADS", "1")
            .args(["-c", script, &std::env::var("IPIE_ROOT").unwrap()])
            .output()
            .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let (bytes, remainder) = out.stdout.as_chunks::<8>();
    assert!(remainder.is_empty());
    let a: Vec<_> = bytes.iter().copied().map(f64::from_le_bytes).collect();
    let trial = DMatrix::from_row_slice(24, 6, &a[1..145]).map(|v| Complex::new(v, 0.));
    let t = [
        trial.columns(0, 4).into_owned(),
        trial.columns(4, 2).into_owned(),
    ];
    let mut matrices = a[145..]
        .chunks(576)
        .map(|v| DMatrix::from_row_slice(24, 24, v));
    let f = Integrals::from_cholesky([4, 2], a[0], matrices.next().unwrap(), matrices.collect())
        .unwrap();
    let [one, two] = f.mixed_components(&t, &t).unwrap();
    eprintln!(
        "ipie rank={} total={} one={} two={}",
        f.rank(),
        one + two,
        one,
        two
    );
    close(one.re, 23.0173528796140, 1e-10);
    close(two.re, -2.3347281779866, 1e-10);
    close((one + two).re, 20.6826247016273, 1e-10);
}
