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

    fn half_hop(&self, v: &mut [f64]) {
        let a = 0.5 * (v[0] + v[3]);
        let b = 0.5 * (v[1] + v[2]);
        let da = (self.c - 1.).mul_add(a, self.s * b);
        let db = (self.c - 1.).mul_add(b, self.s * a);
        v[0] += da;
        v[3] += da;
        v[1] += db;
        v[2] += db;
    }

    // After a symmetry-breaking field both columns need all four components.
    fn full_step(&self, q: &mut DMatrix<f64>, fields: &[i8], spin: f64) -> f64 {
        let diagonal = [0, 1, 2, 3].map(|i| (spin * self.lambda * f64::from(fields[i])).exp());
        for mut col in q.column_iter_mut() {
            let v = col.as_mut_slice();
            self.half_hop(v);
            for (entry, scale) in v.iter_mut().zip(diagonal) {
                *entry *= scale;
            }
            self.half_hop(v);
        }
        let (first, second) = q.as_mut_slice().split_at_mut(4);
        let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let a = norm(first);
        for x in first.iter_mut() {
            *x /= a;
        }
        for _ in 0..2 {
            let dot = first
                .iter()
                .zip(second.iter())
                .map(|(x, y)| x * y)
                .sum::<f64>();
            for (&x, y) in first.iter().zip(second.iter_mut()) {
                *y = (-dot).mul_add(x, *y);
            }
        }
        let b = norm(second);
        for y in second {
            *y /= b;
        }
        a * b
    }

    // A tolerance here could erase a physical odd component after a long path.
    pub(super) fn step(
        &self,
        fields: &[i8],
        up: &mut DMatrix<f64>,
        down: &mut DMatrix<f64>,
    ) -> [f64; 2] {
        if up == self.trial[0] && down == self.trial[1] {
            self.initialize(up, down);
        }
        [
            self.full_step(up, fields, 1.),
            self.full_step(down, fields, -1.),
        ]
    }

    fn initialize(&self, up: &mut DMatrix<f64>, down: &mut DMatrix<f64>) {
        // The dominant two-row minor fixes the orientation of each trial determinant.
        let amplitude = |q: &DMatrix<f64>, a: usize, b: usize| {
            let minor = q[(a, 0)] * q[(b, 1)] - q[(a, 1)] * q[(b, 0)];
            -FRAC_1_SQRT_2.copysign(minor)
        };
        let u = amplitude(self.trial[0], 1, 2);
        let d = amplitude(self.trial[1], 0, 3);
        let t = 2. * self.hopping;
        let major = self.field.hypot(t) + self.field;
        let scale = FRAC_1_SQRT_2 / t.hypot(major);
        let (x, y) = (t * scale, major * scale);
        up.column_mut(0).copy_from_slice(&[x, y, y, x]);
        up.column_mut(1).copy_from_slice(&[0., u, -u, 0.]);
        down.column_mut(0).copy_from_slice(&[y, x, x, y]);
        down.column_mut(1).copy_from_slice(&[d, 0., 0., -d]);
    }
}
