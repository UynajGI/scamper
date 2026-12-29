//! Shared complex arithmetic and projection labels for weighted samples.

const WEIGHT_FLOOR: f64 = 1e-300;

/// Minimal `f64` complex number.
///
/// A local type keeps the module dependency-free and lets the hot convolution
/// loops work directly on two `f64` fields.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct C64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl C64 {
    /// Construct from parts.
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Real number.
    pub const fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// Complex conjugate.
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// Squared modulus.
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Modulus.
    pub fn abs(self) -> f64 {
        self.norm_sqr().sqrt()
    }

    /// Multiply by a real scalar.
    pub fn scale(self, factor: f64) -> Self {
        Self::new(self.re * factor, self.im * factor)
    }

    /// Unit-modulus phase, or `1` for a vanishing value.
    pub fn unit_phase(self) -> Self {
        let magnitude = self.abs();
        if magnitude < WEIGHT_FLOOR {
            Self::real(1.0)
        } else {
            self.scale(1.0 / magnitude)
        }
    }

    /// `e^{i angle}`.
    pub fn exp_i(angle: f64) -> Self {
        Self::new(angle.cos(), angle.sin())
    }
}

impl std::ops::Add for C64 {
    type Output = C64;

    fn add(self, other: C64) -> C64 {
        C64::new(self.re + other.re, self.im + other.im)
    }
}

impl std::ops::AddAssign for C64 {
    fn add_assign(&mut self, other: C64) {
        self.re += other.re;
        self.im += other.im;
    }
}

impl std::ops::Sub for C64 {
    type Output = C64;

    fn sub(self, other: C64) -> C64 {
        C64::new(self.re - other.re, self.im - other.im)
    }
}

impl std::ops::Mul for C64 {
    type Output = C64;

    fn mul(self, other: C64) -> C64 {
        C64::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }
}

impl std::ops::Div for C64 {
    type Output = C64;

    /// Division, returning `0` for a vanishing denominator.
    fn div(self, other: C64) -> C64 {
        let denominator = other.norm_sqr();
        if denominator < WEIGHT_FLOOR {
            C64::default()
        } else {
            (self * other.conj()).scale(1.0 / denominator)
        }
    }
}

impl std::iter::Sum for C64 {
    fn sum<I: Iterator<Item = C64>>(iter: I) -> C64 {
        iter.fold(C64::default(), |accumulator, value| accumulator + value)
    }
}

/// Constraint applied to the auxiliary-field projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Constraint {
    /// Hirsch spin channel with real fields; sign-changing moves are rejected.
    ///
    /// Frozen: reproduces the pre-CPMC arithmetic bit for bit.
    #[default]
    Path,
    /// Charge channel with complex fields and the phaseless `cos(dtheta)`
    /// constraint, i.e. constrained-phase Monte Carlo.
    Phase,
}
