use super::{FieldError, ProjectedModel, Sector, Xoshiro256PlusPlus};
use rand::RngExt;

pub(super) struct LinkBath {
    cumulative: Vec<f64>,
    // For each component and first spin, P(s_i = +1 | s_{i-1}).
    tables: Vec<Vec<[f64; 2]>>,
}

fn log_add(a: f64, b: f64) -> f64 {
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

impl LinkBath {
    pub(super) fn new(model: &ProjectedModel) -> Result<Self, FieldError> {
        let Sector::Gauge { h, charges, .. } = &model.sector else {
            return Err(FieldError::Invalid);
        };
        let base = &model.base;
        if base.site_count() != 2
            || base.graph().edges().len() != 1
            || charges != &[1, 1]
            || *h <= 0.
        {
            return Err(FieldError::Invalid);
        }
        Self::build(
            base.slices(),
            base.beta(),
            *h,
            base.hopping(),
            base.chemical_potential(),
        )
    }

    fn build(l: usize, beta: f64, h: f64, hopping: f64, mu: f64) -> Result<Self, FieldError> {
        let dt = beta / l as f64;
        // Divide every transfer by cosh(dt h), including the closing seam.
        let flip = (dt * h).tanh().ln();
        let tilt = 2. * (dt * hopping);
        let m = beta * mu.abs();
        if !flip.is_finite() || !tilt.is_finite() || !m.is_finite() {
            return Err(FieldError::Numerical);
        }
        // Factor out max(1, exp(4 beta mu)). The remaining seam coefficients
        // are 1 + 4q + q², q, q and (1-q)², q = exp(-2 |beta mu|).
        let log_q = -2. * m;
        let q = log_q.exp();
        let terms = [
            (0., false, (q * (4. + q)).ln_1p()),
            (tilt, false, log_q),
            (-tilt, false, log_q),
            (0., true, 2. * (-log_q.exp_m1()).ln()),
        ];
        let mut cumulative = Vec::with_capacity(8);
        let mut tables = Vec::with_capacity(8);
        for (bias, twist, scale) in terms {
            if scale == f64::NEG_INFINITY {
                continue;
            }
            for first in 0..2 {
                // Propagate suffix weights backwards, saving only conditional
                // probabilities. The first spin fixes the seam boundary.
                let mut tail = [0., 0.];
                tail[first ^ usize::from(!twist)] = flip;
                let mut table = vec![[0.; 2]; l - 1];
                for row in table.iter_mut().rev() {
                    let [minus, plus] = [tail[0] - bias, tail[1] + bias];
                    let odds = plus - minus;
                    *row = [odds + flip, odds - flip]
                        .map(|x| x.min(0.).exp() / (1. + (-x.abs()).exp()));
                    tail = [log_add(minus, plus + flip), log_add(minus + flip, plus)];
                }
                let mass = scale + tail[first] + if first == 0 { -bias } else { bias };
                if !mass.is_finite() {
                    return Err(FieldError::Numerical);
                }
                cumulative.push(mass);
                tables.push(table);
            }
        }
        let max = cumulative.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0.;
        for mass in &mut cumulative {
            total += (*mass - max).exp();
            *mass = total;
        }
        for mass in &mut cumulative {
            *mass /= total;
        }
        Ok(Self { cumulative, tables })
    }

    pub(super) fn draw(&self, rng: &mut Xoshiro256PlusPlus) -> Vec<i8> {
        let u = rng.random::<f64>();
        let index = self.cumulative.partition_point(|&p| p <= u);
        let mut spin = index % 2;
        let mut fields = Vec::with_capacity(self.tables[index].len() + 1);
        fields.push(2 * spin as i8 - 1);
        for row in &self.tables[index] {
            spin = usize::from(rng.random::<f64>() < row[spin]);
            fields.push(2 * spin as i8 - 1);
        }
        fields
    }
}

#[test]
fn cold_paths_mix_both_polarizations() {
    use rand::SeedableRng;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(36);
    // exp(-2 |beta mu|) underflows, yet hopping makes both tilted terms dominant.
    for mu in [-0.6, 0.6] {
        let bath = LinkBath::build(1600, 800., 0.7, 1., mu).unwrap();
        let mut positive = 0;
        for _ in 0..128 {
            let sum: i32 = bath.draw(&mut rng).into_iter().map(i32::from).sum();
            assert!(sum.abs() > 1200);
            positive += usize::from(sum > 0);
        }
        assert!((32..96).contains(&positive));
    }
}

// HubbardModel currently requires L >= 2. Exercise the seam-only case here.
#[test]
fn single_slice() {
    use rand::SeedableRng;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(35);
    for mu in [-1., 0., 1.] {
        let bath = LinkBath::build(1, 800., 1., 1., mu).unwrap();
        let mut sum = 0;
        for _ in 0..4096 {
            let fields = bath.draw(&mut rng);
            assert_eq!(fields.len(), 1);
            sum += i32::from(fields[0]);
        }
        assert!(sum.abs() < 320);
    }
}
