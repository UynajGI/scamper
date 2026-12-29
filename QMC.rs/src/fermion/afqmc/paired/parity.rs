use super::{DMatrix, HubbardModel};
use crate::graph::CsrGraph;
use std::f64::consts::FRAC_1_SQRT_2;

// On the open plaquette, reversal exchanges 0 with 3 and 1 with 2.
// The even block of K has off-diagonal -2t, and K annihilates both odd
// differences. A positive staggered trial occupies one even eigenvector
// and the odd difference on the lower-energy sublattice for each spin.
pub(super) struct Parity<'a> {
    trial: [&'a DMatrix<f64>; 2],
    field: f64,
    hopping: f64,
    c: f64,
    s: f64,
    lambda: f64,
}

impl<'a> Parity<'a> {
    pub(super) fn new(
        model: &HubbardModel,
        field: Option<f64>,
        trial: [&'a DMatrix<f64>; 2],
    ) -> Option<Self> {
        let field = field?;
        if model.site_count() != 4 || model.graph() != &CsrGraph::square(2, 2, false).ok()? {
            return None;
        }
        let hopping = model.hopping();
        let angle = model.delta_tau() * hopping;
        Some(Self {
            trial,
            field,
            hopping,
            c: angle.cosh(),
            s: angle.sinh(),
            lambda: model.lambda(),
        })
    }

    // B = H D H is symmetric, so this also applies to a reversed bra slice.
    // Only recognize the untouched trial or the exact representation we emit.
    // A tolerance here could erase a physical odd component after a long path.
    pub(super) fn step(
        &self,
        fields: &[i8],
        up: &mut DMatrix<f64>,
        down: &mut DMatrix<f64>,
    ) -> Option<[f64; 2]> {
        if fields[0] != fields[3] || fields[1] != fields[2] {
            return None;
        }
        let initial = up == self.trial[0] && down == self.trial[1];
        // The dominant two-row minor fixes the orientation of each trial determinant.
        let amplitude = |q: &DMatrix<f64>, a: usize, b: usize| {
            let minor = q[(a, 0)] * q[(b, 1)] - q[(a, 1)] * q[(b, 0)];
            -FRAC_1_SQRT_2.copysign(minor)
        };
        let u = amplitude(self.trial[0], 1, 2);
        let d = amplitude(self.trial[1], 0, 3);
        let odd = [0., u, -u, 0.];
        let other = [d, 0., 0., -d];
        if !initial {
            for (q, expected) in [(&*up, odd), (&*down, other)] {
                if q[(0, 0)] != q[(3, 0)]
                    || q[(1, 0)] != q[(2, 0)]
                    || q.column(1).as_slice() != expected
                {
                    return None;
                }
            }
        }
        let half = |x, y| (self.c * x + self.s * y, self.s * x + self.c * y);
        let mut norms = [0.; 2];
        for (i, (q, spin, difference)) in
            [(up, 1., odd), (down, -1., other)].into_iter().enumerate()
        {
            let (x, y) = if initial {
                // Use the larger eigenvector component to avoid cancellation.
                let t = 2. * self.hopping;
                let major = self.field.hypot(t) + self.field;
                let scale = FRAC_1_SQRT_2 / t.hypot(major);
                if i == 0 {
                    (t * scale, major * scale)
                } else {
                    (major * scale, t * scale)
                }
            } else {
                (q[(0, 0)], q[(1, 0)])
            };
            let a = (spin * self.lambda * f64::from(fields[0])).exp();
            let b = (spin * self.lambda * f64::from(fields[1])).exp();
            let (u, v) = half(x, y);
            let (p, r) = half(a * u, b * v);
            let even_norm = std::f64::consts::SQRT_2 * p.hypot(r);
            norms[i] = even_norm * if i == 0 { b } else { a };
            let (x, y) = (p / even_norm, r / even_norm);
            q.column_mut(0).copy_from_slice(&[x, y, y, x]);
            q.column_mut(1).copy_from_slice(&difference);
        }
        Some(norms)
    }
}
