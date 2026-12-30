use crate::Fallible;
use scamper::qmc_rs::lattice::sse_bond_matrix::{
    BondMatrixModel, SseConfiguration, SseMeasureView, SseObservable, SseOperator,
};
use scamper::qmc_rs::lattice::{LatticeQmcError, PositiveOperatorModel, SpinSpace};

type Model = BondMatrixModel<SpinSpace>;

pub(super) struct BondContrast;

impl SseObservable<Model> for BondContrast {
    fn name(&self) -> &'static str {
        "BondContrast"
    }

    fn measure(&mut self, view: &SseMeasureView<'_, Model>) -> Result<f64, LatticeQmcError> {
        // Sz(0) Sz(1) - Sz(1) Sz(2), with Sz = state - 1/2.
        Ok(view.diagonal_mean(|s| (f64::from(s[1]) - 0.5) * (f64::from(s[0]) - f64::from(s[2]))))
    }
}

// Product states 000..111, site 0 most significant. Independent action of
// -J_i (S_i^+ S_{i+1}^- + S_i^- S_{i+1}^+) / 2 for J = (1, 2).
const H: [[f64; 8]; 8] = [
    [0.0; 8],
    [0., 0., -1., 0., 0., 0., 0., 0.],
    [0., -1., 0., 0., -0.5, 0., 0., 0.],
    [0., 0., 0., 0., 0., -0.5, 0., 0.],
    [0., 0., -0.5, 0., 0., 0., 0., 0.],
    [0., 0., 0., -0.5, 0., 0., -1., 0.],
    [0., 0., 0., 0., 0., -1., 0., 0.],
    [0.0; 8],
];
const CONTRAST: [f64; 8] = [0., 0.5, 0., -0.5, -0.5, 0., 0.5, 0.];

pub(super) fn verify(model: &Model, beta: f64) -> Fallible<f64> {
    let mut diagonal = [0.; 8];
    for (input, value) in diagonal.iter_mut().enumerate() {
        let states = bits(input);
        let empty = SseConfiguration::from_slots(model, beta, states.to_vec(), vec![None])?;
        *value = BondContrast.measure(&SseMeasureView::new(model, &empty)?)?;
        if *value != CONTRAST[input] {
            return Err(format!("incorrect Sz bond contrast for {states:?}").into());
        }
        for (output, row) in H.iter().enumerate() {
            let out = bits(output);
            let mut h = if input == output {
                model.constant_shift()
            } else {
                0.
            };
            for term in model.terms() {
                let &[a, b] = term.sites() else {
                    return Err("expected a two-site operator".into());
                };
                if states[3 - a - b] == out[3 - a - b] {
                    let legs = [states[a], out[a], states[b], out[b]];
                    if let Some(k) = term.kind_for_legs(&legs) {
                        h -= term.kind(k).weight();
                    }
                }
            }
            if h != row[input] {
                return Err(format!("H[{output},{input}]={h}, expected {}", row[input]).into());
            }
        }
    }
    // Closed exchange path 100 -> 010 -> 100. Padding and the repeated
    // endpoint must contribute no additional weight to the cyclic mean.
    let exchange = |legs: &[u16]| -> Fallible<_> {
        let kind = model
            .term(0)
            .kind_for_legs(legs)
            .ok_or("missing exchange")?;
        Ok(Some(SseOperator { term: 0, kind }))
    };
    let slots = vec![exchange(&[1, 0, 0, 1])?, None, exchange(&[0, 1, 1, 0])?];
    let path = SseConfiguration::from_slots(model, beta, vec![1, 0, 0], slots)?;
    if BondContrast.measure(&SseMeasureView::new(model, &path)?)? != -0.25 {
        return Err("incorrect cyclic bond contrast".into());
    }
    exact_contrast(beta, diagonal)
}

fn bits(i: usize) -> [u16; 3] {
    [(i >> 2) as u16, ((i >> 1) & 1) as u16, (i & 1) as u16]
}

// Exact diagonalization in the one-up block and its spin-reversed copy.
// The two polarized states both have E = contrast = 0.
fn exact_contrast(beta: f64, diagonal: [f64; 8]) -> Fallible<f64> {
    let r = 1.25_f64.sqrt();
    let mut z = 2.;
    let mut numerator = 0.;
    for block in [[1, 2, 4], [6, 5, 3]] {
        for energy in [-r, 0., r] {
            let v = if energy == 0. {
                [0.5, 0., -1.]
            } else {
                [1., -energy, 0.5]
            };
            let norm = v.iter().map(|x| x * x).sum::<f64>();
            let weight = (-beta * energy).exp();
            z += weight;
            for (&i, x) in block.iter().zip(v) {
                let hv = block.iter().zip(v).map(|(&j, y)| H[i][j] * y).sum::<f64>();
                if (hv - energy * x).abs() > 1e-14 {
                    return Err("incorrect XY eigenpair".into());
                }
                numerator += weight * x * x * diagonal[i] / norm;
            }
        }
    }
    let mean = numerator / z;
    let expected = 0.15 * (beta * r / 2.).tanh().powi(2);
    if !mean.is_finite() || (mean - expected).abs() > 1e-14 {
        return Err(format!("bond contrast ED={mean}, expected {expected}").into());
    }
    Ok(mean)
}
