use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Convention {
    FermionGreen,
    BosonCorrelation,
    BosonResponse,
}

/// hbar = 1. Quadrature widths use the same units as the nodes. Spectral
/// densities are always per unit energy, even for cycles per unit time.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Frequency {
    Angular,
    Cycles,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    pub convention: Convention,
    pub frequency: Frequency,
    pub beta: f64,
    pub tau: Vec<f64>,
    pub omega: Vec<f64>,
    pub widths: Vec<f64>,
    pub spectrum: Option<Vec<f64>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Transform {
    pub grid: Grid,
    pub endpoints: String,
    pub normalization: String,
    /// Row-major, includes quadrature and frequency Jacobian.
    pub matrix: Vec<Vec<f64>>,
    pub forward: Option<Vec<f64>>,
    pub spectral_integral: Option<f64>,
}

fn ordered(x: &[f64]) -> bool {
    !x.is_empty() && x.iter().all(|v| v.is_finite()) && x.windows(2).all(|w| w[0] < w[1])
}

impl Grid {
    pub(super) fn components(&self) -> Vec<String> {
        self.omega
            .iter()
            .map(|w| format!("{:?}[{:?}={w}].re", self.convention, self.frequency))
            .collect()
    }

    fn validate_grid(&self) -> Result<(), String> {
        let n = self.omega.len();
        if !self.beta.is_finite()
            || self.beta <= 0.0
            || !ordered(&self.tau)
            || self.tau.iter().any(|&t| t < 0.0 || t > self.beta)
            || !ordered(&self.omega)
            || self.widths.len() != n
            || self.widths.iter().any(|&w| !w.is_finite() || w <= 0.0)
            || self
                .spectrum
                .as_ref()
                .is_some_and(|a| a.len() != n || !a.iter().all(|v| v.is_finite()))
        {
            return Err("need beta > 0, increasing tau in [0,beta], increasing frequencies, matching positive widths and finite spectrum".into());
        }
        Ok(())
    }

    pub(super) fn transform(&self) -> Result<Transform, String> {
        self.validate_grid()?;
        let (endpoints, normalization) = match self.convention {
            Convention::FermionGreen => (
                "0+, beta-; antiperiodic extension; G(0+) + G(beta-) = -integral A",
                "A(E) = -Im G^R(E)/pi, signed energy axis, unit integral for canonical diagonal G",
            ),
            Convention::BosonCorrelation => {
                if self.omega[0] < 0.0 {
                    return Err("boson correlation needs E >= 0".into());
                }
                ("periodic, C(0) = C(beta)", "positive-energy S(E), negative branch by detailed balance; zero mode counted once")
            }
            Convention::BosonResponse => {
                if self.omega[0] <= 0.0 {
                    return Err("response needs E > 0; remove elastic weight separately".into());
                }
                ("periodic, C(0) = C(beta)", "positive-energy dissipative chi''(E) = pi (1-exp(-beta E)) S(E); elastic term excluded")
            }
        };
        let scale = match self.frequency {
            Frequency::Angular => 1.0,
            Frequency::Cycles => std::f64::consts::TAU,
        };
        let mut matrix = Vec::new();
        for &t in &self.tau {
            let mut row = Vec::new();
            for (&node, &width) in self.omega.iter().zip(&self.widths) {
                let e = node * scale;
                let de = width * scale;
                let a = (-t * e.abs()).exp();
                let b = (-(self.beta - t) * e.abs()).exp();
                let k = match self.convention {
                    Convention::FermionGreen => {
                        -(if e >= 0.0 { a } else { b }) / (1.0 + (-self.beta * e.abs()).exp())
                    }
                    Convention::BosonCorrelation if e == 0.0 => 1.0,
                    Convention::BosonCorrelation => a + b,
                    Convention::BosonResponse => {
                        (a + b) / (-(-self.beta * e).exp_m1() * std::f64::consts::PI)
                    }
                };
                if !e.is_finite() || !(de * k).is_finite() {
                    return Err("kernel entry out of range".into());
                }
                row.push(de * k);
            }
            matrix.push(row);
        }
        let mut forward = None;
        let mut spectral_integral = None;
        if let Some(s) = &self.spectrum {
            let dot = |row: &[f64]| row.iter().zip(s).map(|(a, b)| a * b).sum::<f64>();
            let y: Vec<_> = matrix.iter().map(|row| dot(row)).collect();
            let integral = dot(&self.widths) * scale;
            if !integral.is_finite() || !y.iter().all(|v| v.is_finite()) {
                return Err("spectral quadrature overflow".into());
            }
            forward = Some(y);
            spectral_integral = Some(integral);
        }
        Ok(Transform {
            grid: self.clone(),
            endpoints: endpoints.into(),
            normalization: normalization.into(),
            matrix,
            forward,
            spectral_integral,
        })
    }
}
