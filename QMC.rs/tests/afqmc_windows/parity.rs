use super::{model, AfqmcSampler};
use nalgebra::DMatrix;

struct Fixed {
    ids: Vec<u32>,
    site: usize,
    steps: usize,
}

impl Fixed {
    fn new(ids: Vec<u32>) -> Self {
        Self {
            ids,
            site: 0,
            steps: 0,
        }
    }

    fn check(&self) {
        assert_eq!((self.steps, self.site), (self.ids.len(), 0));
    }
}

impl rand::TryRng for Fixed {
    type Error = std::convert::Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        assert!(self.site < 4);
        let bit = (self.ids[self.steps] >> (3 - self.site)) & 1;
        self.site += 1;
        Ok(bit << 31)
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        assert_eq!(self.site, 4);
        self.site = 0;
        self.steps += 1;
        Ok(1 << 63)
    }

    fn try_fill_bytes(&mut self, _: &mut [u8]) -> Result<(), Self::Error> {
        unreachable!()
    }
}

// In the even basis (03, 12) the kinetic off-diagonal is -2. The occupied
// odd state is supported on 12 for up and 03 for down. Skip the first norm.
fn reference(id: u32, depth: usize) -> f64 {
    assert!(matches!(id, 0 | 6 | 9 | 15));
    let lam = 0.025_f64.exp().acosh();
    let field = |bit: u32| if id & bit != 0 { lam } else { -lam };
    let (c, s) = (0.025_f64.cosh(), 0.025_f64.sinh());
    let half = |x, y| (c * x + s * y, s * x + c * y);
    let mut total = 0.;
    for spin in [1., -1.] {
        let (a, b) = (spin * field(8), spin * field(4));
        let odd = if spin > 0. { b } else { a };
        let (mut x, mut y) = (2., 4.25_f64.sqrt() + spin * 0.5);
        for t in 0..=depth {
            let (u, v) = half(x, y);
            let (p, q) = half(a.exp() * u, b.exp() * v);
            let r = p.hypot(q);
            if t > 0 {
                total += r.ln() + odd;
            }
            (x, y) = (p / r, q / r);
        }
    }
    total
}

#[test]
fn fixed_field_growth_preserves_both_parities_across_windows() {
    for id in [0, 6, 15, 9] {
        let mut rng = Fixed::new(vec![id; 193]);
        let windows = [1, 25, 97, 193];
        let g =
            AfqmcSampler::paired_projection_with_growth(model(0.), 1, 0.5, 0, &windows, &mut rng)
                .unwrap();
        rng.check();
        for (i, end) in windows.into_iter().enumerate().skip(1) {
            let actual = g[i].1[0] - g[0].1[0];
            let expected = reference(id, end - 1);
            assert!(
                (actual - expected).abs() < 1e-10,
                "id={id} end={end} actual={actual} expected={expected}"
            );
        }
        let mut rng = Fixed::new(vec![id; 193]);
        let direct =
            AfqmcSampler::paired_projection_with_growth(model(0.), 1, 0.5, 0, &[1, 193], &mut rng)
                .unwrap();
        rng.check();
        assert!((direct[1].1[0] - direct[0].1[0] - reference(id, 192)).abs() < 1e-10);
        check_replay(&vec![id; 193]);
    }
}

// For one walker the common replay weight cancels. Contract the same
// ancestor with an independently projected bra in reversed field order.
fn check_replay(ids: &[u32]) -> [f64; 2] {
    let mut rng = Fixed::new(ids.to_vec());
    let mut sampler = AfqmcSampler::with_paired_norm_guide(model(0.), 1, 0.5).unwrap();
    sampler.sweep(&mut rng);
    let result = sampler
        .sample_back_propagated(&mut rng, ids.len() - 1, &[])
        .unwrap();
    rng.check();
    let mut reversed = ids.to_vec();
    reversed[1..].reverse();
    let mut rng = Fixed::new(reversed);
    let estimate =
        AfqmcSampler::paired_projection(model(0.), 1, 0.5, ids.len() - 1, &[1], &mut rng).unwrap()
            [0];
    rng.check();
    assert!(
        (result.back_propagated.energy - 4. * estimate.energy).abs() < 1e-10,
        "replay={} direct={} overlap={} first={} last={}",
        result.back_propagated.energy,
        4. * estimate.energy,
        estimate.mean_overlap,
        ids[1],
        ids[ids.len() - 1]
    );
    assert!((result.back_propagated.double_occupancy - estimate.double_occupancy).abs() < 1e-10);
    [result.back_propagated.energy, 4. * estimate.energy]
}

// Start from the analytic occupied orbitals and retain the full four-site
// slice after a symmetry-breaking field, even on later symmetric slices.
fn dense_growth(ids: &[u32]) -> f64 {
    let model = model(0.);
    let mut growth = 0.;
    for spin in [1., -1.] {
        let y = 4.25_f64.sqrt() + spin * 0.5;
        let odd = if spin > 0. {
            [0., 1., -1., 0.]
        } else {
            [1., 0., 0., -1.]
        };
        let mut q =
            DMatrix::from_column_slice(4, 2, &[2., y, y, 2., odd[0], odd[1], odd[2], odd[3]])
                .qr()
                .q();
        for id in ids {
            let fields = [8, 4, 2, 1].map(|bit| if id & bit == 0 { -1 } else { 1 });
            let b = model.slice_matrix(spin, 0, &fields);
            let (next, r) = (DMatrix::from_row_slice(4, 4, b.data()) * q).qr().unpack();
            growth += r.diagonal().product().abs().ln();
            q = next;
        }
    }
    growth
}

#[test]
fn asymmetric_fields_keep_the_full_state_in_both_directions() {
    let mut path = vec![10];
    path.extend([9; 96]);
    path.extend([12, 6, 15]);
    // Independent 100-digit propagation in the six-dimensional exterior square.
    for (energy, growth) in [
        (-85.83704379840502, 75.751_614_584_870_3),
        (-474.3346797192511, 76.80199501636447),
    ] {
        let mut rng = Fixed::new(path.clone());
        let rows = AfqmcSampler::paired_projection_with_growth(
            model(0.),
            1,
            0.5,
            0,
            &[3, path.len()],
            &mut rng,
        )
        .unwrap();
        rng.check();
        assert!((rows[1].1[0] - dense_growth(&path)).abs() < 1e-10);
        let mut ids = vec![5];
        ids.extend_from_slice(&path);
        assert!((rows[1].1[0] - growth).abs() < 1e-10);
        for measured in check_replay(&ids) {
            assert!(
                (measured - energy).abs() < 1e-10,
                "first={} measured={measured:.16} expected={energy:.16}",
                path[0]
            );
        }
        path.reverse();
    }
}
