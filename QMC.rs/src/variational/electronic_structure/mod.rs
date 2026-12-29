//! Small-system electronic structure in atomic units. Spatial coordinates are
//! ordered spin up first, then spin down. All RNGs are supplied by the caller.
mod mc;
pub use mc::{ElectronicRun, TerminalAfqmc};
mod basis;
mod sampling;
mod space;
mod trial;

use super::{
    wavefunction::{Point, Positions},
    VariationalError as Error,
};
pub use basis::*;
use rand::{Rng, RngExt};
pub use sampling::*;
pub use space::*;
use std::f64::consts::{PI, TAU};
pub use trial::*;

type Result<T> = std::result::Result<T, Error>;
fn check(ok: bool, reason: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(Error::invalid("electronic_structure", reason))
    }
}
fn dot(a: Point, b: Point) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}
fn sub(a: Point, b: Point) -> Point {
    std::array::from_fn(|i| a[i] - b[i])
}
fn normal(rng: &mut impl Rng) -> f64 {
    (-2.0 * (-rng.random::<f64>()).ln_1p()).sqrt() * (TAU * rng.random::<f64>()).cos()
}
