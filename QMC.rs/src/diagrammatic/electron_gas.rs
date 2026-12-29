//! Three-dimensional continuum gas, hbar = 1. All bubbles are per spin.

use super::{skeleton::integrate_box, DiagrammaticError as Error};
use std::f64::consts::PI;

/// Parabolic dispersion at fixed positive chemical potential kF²/(2m).
#[derive(Clone, Copy, Debug)]
pub struct ElectronGas3d {
    mass: f64,
    kf: f64,
}

impl ElectronGas3d {
    /// `kf` is the zero-temperature Fermi momentum.
    pub fn new(mass: f64, kf: f64) -> Result<Self, Error> {
        let mu = kf * kf / (2. * mass);
        if !(mass > 0. && kf > 0. && mu.is_finite() && mu > 0.) {
            return Err(Error::parameter(
                "gas",
                "expected positive finite mass, momentum and Fermi energy",
            ));
        }
        Ok(Self { mass, kf })
    }

    /// Bare unscreened exchange for V(q)=4π e²/q², at T=0.
    pub fn exchange(&self, k: f64, e_squared: f64) -> Result<f64, Error> {
        if !(k.is_finite() && k >= 0. && e_squared.is_finite() && e_squared >= 0.) {
            return Err(Error::parameter(
                "exchange",
                "expected nonnegative finite momentum and charge squared",
            ));
        }
        let x = k / self.kf;
        let factor = if x == 0. {
            2.
        } else if x == 1. {
            1.
        } else if x > 1e3 {
            let r = x.recip().powi(2);
            2. * r * (1. / 3. + r / 15.)
        } else {
            1. + (1. - x * x) * (2. * x.min(1.) / (1. - x).abs()).ln_1p() / (2. * x)
        };
        let result = -e_squared * self.kf / PI * factor;
        if !result.is_finite() {
            return Err(Error::parameter("exchange", "out of range"));
        }
        Ok(result)
    }

    /// Density bubble at imaginary frequency iω (real `omega`). T=0 uses
    /// a sharp Fermi sphere. At T>0 integrate to 40 T above μ at fixed μ.
    /// `panels` applies to each side of the logarithmic point k=|q|/2.
    pub fn bubble(
        &self,
        q: f64,
        omega: f64,
        temperature: f64,
        panels: usize,
    ) -> Result<f64, Error> {
        if !(q.is_finite()
            && omega.is_finite()
            && temperature.is_finite()
            && temperature >= 0.
            && panels > 0)
        {
            return Err(Error::parameter(
                "bubble",
                "invalid momentum, frequency, temperature or resolution",
            ));
        }
        let q = q.abs();
        let m = self.mass;
        let end = (self.kf * self.kf + 80. * m * temperature).sqrt();
        let split = (q * 0.5).min(end);
        let mut sum = 0.;
        for width in [-split, end - split] {
            if width == 0. {
                continue;
            }
            // k = split ± length*u² resolves the logarithmic endpoint.
            sum += integrate_box(&[(0., 1., panels)], |u| {
                let k = split + width * u[0] * u[0];
                let occupation = if temperature == 0. {
                    1.
                } else {
                    1. / (1. + ((k * k - self.kf * self.kf) / (2. * m * temperature)).exp())
                };
                let angular = if q == 0. {
                    if omega == 0. {
                        2.
                    } else {
                        0.
                    }
                } else {
                    let denom = (2. * m * omega / q).powi(2) + (q - 2. * k).powi(2);
                    k / q * (8. * k * q / denom).ln_1p()
                };
                (-m / (4. * PI * PI) * occupation * angular * 2. * width.abs() * u[0]).into()
            })?
            .re;
        }
        Ok(sum)
    }
}
