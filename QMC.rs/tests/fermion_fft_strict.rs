//! Public strict-modulus regressions for Kong Eq. (21).
use qmc_rs::fermion::fft::{
    CoupledWorldlineSampler, FieldUpdate, FourierKernel, MomentumGrid, C64,
};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

#[test]
fn long_cycle_cannot_tunnel_through_a_forbidden_link() {
    // A spatially uniform Hirsch field keeps T diagonal for any U.
    for u in [0., 1., 20.] {
        // At k=(pi,pi), a detour to (0,0) earns exp(8 beta p). Even two
        // factors of 1e-300 cannot suppress it once the cycle has six lines.
        let grid = MomentumGrid::square(8, 8).unwrap();
        let k = grid.index(&[4, 4]);
        let kernel = FourierKernel::new(grid, 1., 0., u, 32., 1024).unwrap();
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(218);
        let mut old =
            CoupledWorldlineSampler::new(kernel, 32, FieldUpdate::Fixed, &mut rng).unwrap();
        let mut image: Vec<_> = (0..32).cycle().take(64).collect();
        for row in image.as_chunks_mut::<32>().0 {
            row[..6].rotate_left(1);
        }
        old.set_configuration(&[1; 65536], &vec![vec![k; 1024]; 64], &image)
            .unwrap();
        let mut strict = old.clone();
        strict.enable_strict_modulus().unwrap();
        let mut same = rng.clone();
        old.sweep(&mut rng);
        strict.sweep(&mut same);
        let jumps = |s: &CoupledWorldlineSampler| {
            (0..2)
                .map(|spin| {
                    let paths = s.momenta(spin);
                    paths
                        .iter()
                        .enumerate()
                        .map(|(p, path)| {
                            path.windows(2).filter(|w| w[0] != w[1]).count()
                                + usize::from(path[1023] != paths[s.image(spin)[p]][0])
                        })
                        .sum::<usize>()
                })
                .sum::<usize>()
        };
        println!(
            "U={u} forbidden jumps old={} strict={}",
            jumps(&old),
            jumps(&strict)
        );
        assert!(jumps(&old) > 0);
        assert_eq!(old.configuration_weight().signed_phase().abs(), 0.);
        assert_eq!(jumps(&strict), 0);
        assert!((strict.configuration_weight().signed_phase().abs() - 1.).abs() < 1e-10);
        assert!(old.enable_strict_modulus().is_err());
    }
}

#[test]
fn opposite_eighth_roots_cancel_in_both_spins_and_gibbs() {
    let grid = MomentumGrid::square(8, 8).unwrap();
    let q = grid.index(&[1, 1]);
    let site = grid.index(&[1, 3]);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(218);
    for u in [1., 20.] {
        let kernel = FourierKernel::new(grid.clone(), 1., 0., u, 1. / 16., 2).unwrap();
        let mut s = CoupledWorldlineSampler::new(kernel, 1, FieldUpdate::Gibbs, &mut rng).unwrap();
        let mut fields = [-1; 128];
        fields[0] = 1;
        fields[64] = 1;
        let paths = [vec![0, q], vec![0, 0]];
        s.set_configuration(&fields, &paths, &[0, 0]).unwrap();
        let prob = |s: &CoupledWorldlineSampler| {
            s.kernel()
                .field_gibbs_probability(0, site, &[(0, q, 0), (1, 0, 0)])
        };
        let old = prob(&s);
        s.enable_strict_modulus().unwrap();
        println!("U={u} forbidden Gibbs old={old:e} strict={}", prob(&s));
        assert!(old > 0.);
        assert_eq!(prob(&s), 0.);
        fields[site] = 1;
        assert!(s.set_configuration(&fields, &paths, &[0, 0]).is_err());
        assert_eq!(s.fields()[site], -1);
        s.set_configuration(&fields, &[vec![0; 2], vec![0; 2]], &[0, 0])
            .unwrap();
        for spin in 0..2 {
            assert_eq!(s.kernel().modulus_element(0, spin, q, 0), 0.);
            for momentum in 0..64 {
                let mut direct = C64::default();
                for (r, &field) in fields[..64].iter().enumerate() {
                    let sigma = if spin == 0 { 1. } else { -1. };
                    direct += grid
                        .plane_phase(momentum, r)
                        .scale((sigma * s.kernel().lambda() * f64::from(field)).exp());
                }
                assert!((direct - s.kernel().potential_transform(0, spin)[momentum]).abs() < 2e-13);
            }
        }
    }
}

#[test]
fn two_link_bridge_frequencies_match_real_space_weights() {
    // t=0 and one exceptional site per slice. Each off-diagonal transfer
    // has the same modulus. Uniform cycle shifts leave the jump unchanged.
    let kernel = FourierKernel::new(MomentumGrid::chain(8).unwrap(), 0., 0., 2., 1., 2).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(218);
    let mut sampler =
        CoupledWorldlineSampler::new(kernel, 1, FieldUpdate::Fixed, &mut rng).unwrap();
    let mut fields = [-1; 16];
    fields[1] = 1;
    fields[11] = 1;
    sampler
        .set_configuration(&fields, &[vec![0; 2], vec![0; 2]], &[0, 0])
        .unwrap();
    sampler.enable_strict_modulus().unwrap();
    let mut jumps = [0; 2];
    let samples = 16384;
    for _ in 0..samples {
        sampler.sweep(&mut rng);
        for (spin, count) in jumps.iter_mut().enumerate() {
            let path = &sampler.momenta(spin)[0];
            *count += i32::from(path[0] != path[1]);
        }
    }
    for (spin, count) in jumps.into_iter().enumerate() {
        let sigma = if spin == 0 { 1. } else { -1. };
        let a = (sigma * 0.5_f64.exp().acosh()).exp();
        let diagonal = (a + 7. / a).powi(2);
        let off = 7. * (a - 1. / a).powi(2);
        let p = off / (diagonal + off);
        let se = (p * (1. - p) / f64::from(samples)).sqrt();
        let observed = f64::from(count) / f64::from(samples);
        println!(
            "spin={spin} jumps={count}/{samples} exact={p} deviation={} sigma",
            (observed - p) / se
        );
        assert!((observed - p).abs() < 3. * se);
    }
}

#[test]
fn atomic_trace_and_staggered_spin_from_all_supported_paths() {
    // One particle per spin, t=0. In real space there are four doublons
    // of relative weight 1 and twelve separated pairs of weight exp(beta U).
    // Eight opposite-sublattice pairs have Szz(pi)=1/4, all others zero.
    let z = 4. + 12. * 2_f64.exp();
    let spin = 2. * 2_f64.exp() / z;
    let kernel = FourierKernel::new(MomentumGrid::chain(4).unwrap(), 0., 0., 2., 1., 2).unwrap();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(218);
    let mut s = CoupledWorldlineSampler::new(kernel, 1, FieldUpdate::Gibbs, &mut rng).unwrap();
    s.set_configuration(&[1; 8], &[vec![0; 2], vec![0; 2]], &[0, 0])
        .unwrap();
    s.enable_strict_modulus().unwrap();
    let mut sum = C64::default();
    let mut numerator = C64::default();
    let mut kept = 0;
    for mask in 0..256 {
        let fields: [i8; 8] = std::array::from_fn(|i| if mask & (1 << i) == 0 { -1 } else { 1 });
        for a in 0..16 {
            for b in 0..16 {
                let paths = [vec![a / 4, a % 4], vec![b / 4, b % 4]];
                if s.set_configuration(&fields, &paths, &[0, 0]).is_err() {
                    continue;
                }
                kept += 1;
                let w = s.configuration_weight();
                let signed = w.signed_phase().scale(w.log_modulus.exp() / 256.);
                sum += signed;
                numerator += signed.scale(s.spin_structure_factor_z(2).unwrap());
            }
        }
    }
    println!(
        "atomic kept={kept} Z={} Szz={} errors={:e} {:e}",
        sum.re,
        numerator.re / sum.re,
        (sum - C64::real(z)).abs(),
        (numerator.scale(z.recip()) - C64::real(spin)).abs()
    );
    assert!((sum - C64::real(z)).abs() < 1e-10);
    assert!((numerator.scale(z.recip()) - C64::real(spin)).abs() < 1e-12);
}
