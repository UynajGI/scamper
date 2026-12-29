use super::*;
use nalgebra::{Matrix3, Quaternion, UnitQuaternion};

/// All-electron Gaussian proposal variance or imaginary time in atomic units.
#[derive(Clone, Copy, Debug)]
pub enum Method {
    Vmc { variance: f64 },
    Dmc { dt: f64 },
    Lrdmc { dt: f64, spacing: f64 },
    DualLrdmc { dt: f64, mesh: DualMesh },
}

/// Open-boundary two-scale kinetic stencil. At each link midpoint use
/// p=1/(1+mix*r²) for positive mix and exp(r²/mix) for negative mix,
/// where r measures distance to the nearest ion. The coarse weight is 1-p.
#[derive(Clone, Copy, Debug)]
pub struct DualMesh {
    pub fine: f64,
    pub coarse: f64,
    pub mix: f64,
}
impl DualMesh {
    fn validate(self, model: &Molecule) -> Result<()> {
        check(
            model.cell.is_none()
                && !model.ions.is_empty()
                && self.fine > 0.0
                && self.coarse > self.fine
                && self.coarse.is_finite()
                && self.mix.is_finite()
                && self.mix != 0.0,
            "dual mesh requires open ions, ordered positive spacings and nonzero mixing",
        )
    }
}
#[derive(Clone, Debug, Default)]
pub struct Statistics {
    /// Mean local energy after propagation, before population resampling.
    pub energy: f64,
    pub imaginary: f64,
    pub effective_population: f64,
    pub attempts: u64,
    pub accepts: u64,
    pub nodes: u64,
    pub jumps: u64,
}

fn rotation(rng: &mut impl Rng) -> Matrix3<f64> {
    let q = Quaternion::new(normal(rng), normal(rng), normal(rng), normal(rng));
    UnitQuaternion::new_normalize(q)
        .to_rotation_matrix()
        .into_inner()
}

/// Return normalized branching probabilities and the effective population.
pub(super) fn weights(logs: &[f64]) -> Result<(Vec<f64>, f64)> {
    let max = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    check(max.is_finite(), "extinct population or weight overflow")?;
    let mut w: Vec<_> = logs.iter().map(|v| (v - max).exp()).collect();
    let total: f64 = w.iter().sum();
    check(total.is_finite(), "invalid weights")?;
    for v in &mut w {
        *v /= total;
    }
    let ess = 1.0 / w.iter().map(|v| v * v).sum::<f64>();
    Ok((w, ess))
}

pub(super) fn branch<T: Clone>(walkers: &[T], w: &[f64], rng: &mut impl Rng) -> Vec<T> {
    let offset = rng.random::<f64>();
    // The last point can round to 1, or the cumulative mass to just below 1.
    // Assign any rounding remainder to the last positive interval.
    let last = w
        .iter()
        .rposition(|&p| p > 0.0)
        .expect("normalized weights");
    let mut j = 0;
    let mut sum = w[0];
    (0..w.len())
        .map(|i| {
            let u = (i as f64 + offset) / w.len() as f64;
            while j < last && u >= sum {
                j += 1;
                sum += w[j];
            }
            walkers[j].clone()
        })
        .collect()
}

#[test]
fn branch_never_revives_zero_weight_walkers() {
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    // Xoshiro256++ starts with s0 + s3 = 0, so its first output is u64::MAX.
    let mut seed = [0; 32];
    seed[..8].fill(0xff);
    seed[24] = 1;
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let offset = rng.clone().random::<f64>();
    assert_eq!((1.0 + offset) / 2.0, 1.0);

    let dead = f64::NEG_INFINITY;
    let (w, _) = weights(&[0.0, dead]).unwrap();
    assert_eq!(branch(&[0, 1], &w, &mut rng.clone()), vec![0, 0]);
    let (w, _) = weights(&[dead, 0.0, dead, dead]).unwrap();
    assert_eq!(branch(&[0, 1, 2, 3], &w, &mut rng), vec![1; 4]);
    assert!(weights(&[dead, dead]).is_err());
}

impl Local {
    /// One Casula T-move. Return the selected jump, with unit stay weight.
    pub fn t_move(&self, dt: f64, uniform: f64) -> Result<Option<&Transition>> {
        Error::require_positive("dt", dt)?;
        check((0.0..1.0).contains(&uniform), "invalid random variate")?;
        let norm = 1.0 + dt * rate(&self.nonlocal);
        check(norm.is_finite(), "T-move overflow")?;
        let u = uniform * norm;
        if u < 1.0 {
            Ok(None)
        } else {
            Ok(select(&self.nonlocal, (u - 1.0) / dt))
        }
    }
}
fn rate(moves: &[Transition]) -> f64 {
    moves.iter().map(|m| (-m.element).max(0.0)).sum()
}
fn select(moves: &[Transition], mut u: f64) -> Option<&Transition> {
    moves.iter().filter(|m| m.element < 0.0).find(|m| {
        u += m.element;
        u < 0.0
    })
}

impl Molecule {
    /// Six-point kinetic stencil per electron. The compensating local term
    /// makes the lattice and continuum local energies agree on the guide.
    pub fn lattice_moves(&self, x: &Positions, spacing: f64) -> Result<Vec<Transition>> {
        self.stencil(x, spacing, &Matrix3::identity())
    }
    pub fn dual_lattice_moves(&self, x: &Positions, mesh: DualMesh) -> Result<Vec<Transition>> {
        mesh.validate(self)?;
        self.dual_stencil(x, mesh, &Matrix3::identity())
    }
    fn dual_stencil(
        &self,
        x: &Positions,
        mesh: DualMesh,
        axes: &Matrix3<f64>,
    ) -> Result<Vec<Transition>> {
        let mut moves = Vec::with_capacity(12 * x.n_particles());
        for a in [mesh.fine, mesh.coarse] {
            for mut m in self.stencil(x, a, axes)? {
                let r = x.particle(m.electron);
                let mid = std::array::from_fn(|k| 0.5 * (r[k] + m.target[k]));
                let r2 = self
                    .ions
                    .iter()
                    .map(|ion| {
                        let d = sub(mid, ion.center);
                        dot(d, d)
                    })
                    .fold(f64::INFINITY, f64::min);
                let p = if mesh.mix > 0. {
                    (1. + mesh.mix * r2).recip()
                } else {
                    (r2 / mesh.mix).exp()
                };
                m.element *= if a == mesh.fine { p } else { 1. - p };
                moves.push(m);
            }
        }
        Ok(moves)
    }
    fn stencil(&self, x: &Positions, a: f64, axes: &Matrix3<f64>) -> Result<Vec<Transition>> {
        Error::require_positive("spacing", a)?;
        let psi = self.amplitude(x)?;
        check(psi.is_normal(), "lattice guide at node")?;
        let mut moves = Vec::with_capacity(6 * x.n_particles());
        let mut moved = x.clone();
        for i in 0..x.n_particles() {
            let r = x.particle(i);
            for j in 0..3 {
                for sign in [-1.0, 1.0] {
                    let target = std::array::from_fn(|k| r[k] + sign * a * axes[(k, j)]);
                    moved.set_particle(i, target);
                    let element = -0.5 * self.amplitude(&moved)? / psi / (a * a);
                    check(element.is_finite(), "lattice rate overflow")?;
                    moves.push(Transition {
                        electron: i,
                        target,
                        element,
                    });
                }
            }
            moved.set_particle(i, r);
        }
        Ok(moves)
    }
}

/// Fixed-size population. Each sweep uses an independent Haar orientation for
/// angular quadrature and lattice axes. A failed sweep leaves walkers intact.
#[derive(Clone, Debug)]
pub struct Population {
    pub(super) model: Molecule,
    pub(super) method: Method,
    walkers: Vec<Positions>,
}
impl Population {
    pub fn new(model: Molecule, method: Method, walkers: Vec<Positions>) -> Result<Self> {
        check(!walkers.is_empty(), "empty population")?;
        match method {
            Method::Vmc { variance } => Error::require_positive("variance", variance)?,
            Method::Dmc { dt } => Error::require_positive("time step", dt)?,
            Method::DualLrdmc { dt, mesh } => {
                Error::require_positive("time step", dt)?;
                mesh.validate(&model)?;
            }
            Method::Lrdmc { dt, spacing } => {
                Error::require_positive("time step", dt)?;
                Error::require_positive("spacing", spacing)?;
            }
        }
        for x in &walkers {
            model.local(x)?;
        }
        Ok(Self {
            model,
            method,
            walkers,
        })
    }
    pub fn walkers(&self) -> &[Positions] {
        &self.walkers
    }
    pub fn step(&mut self, rng: &mut impl Rng) -> Result<Statistics> {
        let mut next = self.walkers.clone();
        let mut stats = Statistics::default();
        let mut logs = Vec::with_capacity(next.len());
        let mut measurements = Vec::with_capacity(next.len());
        for x in &mut next {
            let grid = rotation(rng);
            let log = match self.method {
                Method::Vmc { variance } => {
                    let mut psi = self.model.amplitude(x)?;
                    for i in 0..x.n_particles() {
                        let r = x.particle(i);
                        x.set_particle(i, r.map(|v| v + variance.sqrt() * normal(rng)));
                        let proposed = self.model.amplitude(x)?;
                        stats.attempts += 1;
                        if rng.random::<f64>().ln() < 2.0 * (proposed.abs().ln() - psi.abs().ln()) {
                            psi = proposed;
                            stats.accepts += 1;
                        } else {
                            x.set_particle(i, r);
                        }
                    }
                    0.0
                }
                Method::Dmc { dt } => self.diffuse(x, dt, &grid, rng, &mut stats)?,
                Method::Lrdmc { dt, .. } | Method::DualLrdmc { dt, .. } => {
                    self.lattice(x, dt, &grid, rng, &mut stats)?
                }
            };
            let local = self.model.rotated_local(x, &grid)?;
            logs.push(log);
            measurements.push((local.energy(), local.imaginary));
        }
        let (w, ess) = weights(&logs)?;
        stats.effective_population = ess;
        for (p, (re, im)) in w.iter().zip(measurements) {
            stats.energy += p * re;
            stats.imaginary += p * im;
        }
        check(
            stats.energy.is_finite() && stats.imaginary.is_finite(),
            "divergent estimate",
        )?;
        self.walkers = if matches!(self.method, Method::Vmc { .. }) {
            next
        } else {
            branch(&next, &w, rng)
        };
        Ok(stats)
    }
    fn diffuse(
        &self,
        x: &mut Positions,
        dt: f64,
        grid: &Matrix3<f64>,
        rng: &mut impl Rng,
        stats: &mut Statistics,
    ) -> Result<f64> {
        let old = self.model.rotated_local(x, grid)?;
        let mut y = x.clone();
        let mut forward = 0.0;
        for (i, g) in old.derivatives.drift.iter().enumerate() {
            let noise = std::array::from_fn(|_| normal(rng));
            forward += dot(noise, noise);
            let r = x.particle(i);
            y.set_particle(
                i,
                std::array::from_fn(|k| r[k] + dt * g[k] + dt.sqrt() * noise[k]),
            );
        }
        stats.attempts += 1;
        let mut current = &old;
        let proposed;
        let amplitude = self.model.amplitude(&y)?;
        if amplitude.signum() != old.derivatives.value.signum() || amplitude == 0.0 {
            stats.nodes += 1;
        } else {
            proposed = self.model.rotated_local(&y, grid)?;
            let mut reverse = 0.0;
            for (i, g) in proposed.derivatives.drift.iter().enumerate() {
                let d = sub(sub(x.particle(i), y.particle(i)), g.map(|v| v * dt));
                reverse += dot(d, d) / dt;
            }
            let log = 2.0 * (amplitude.abs().ln() - old.derivatives.value.abs().ln())
                + 0.5 * (forward - reverse);
            if rng.random::<f64>().ln() < log {
                *x = y;
                current = &proposed;
                stats.accepts += 1;
            }
        }
        if let Some(m) = current.t_move(dt, rng.random())? {
            x.set_particle(m.electron, m.target);
            stats.jumps += 1;
        }
        // Symmetric branching for the local part, first-order nonlocal split.
        let smooth = 0.5 * (old.kinetic + old.potential + current.kinetic + current.potential);
        let positive = current
            .nonlocal
            .iter()
            .map(|m| m.element.max(0.0))
            .sum::<f64>();
        Ok(-dt * (smooth + positive) + (dt * rate(&current.nonlocal)).ln_1p())
    }
    fn lattice(
        &self,
        x: &mut Positions,
        mut time: f64,
        grid: &Matrix3<f64>,
        rng: &mut impl Rng,
        stats: &mut Statistics,
    ) -> Result<f64> {
        let axes = rotation(rng);
        let mut log = 0.0;
        for _ in 0..100_000 {
            let local = self.model.rotated_local(x, grid)?;
            let energy = local.energy();
            let mut moves = local.nonlocal;
            moves.extend(match self.method {
                Method::Lrdmc { spacing, .. } => self.model.stencil(x, spacing, &axes)?,
                Method::DualLrdmc { mesh, .. } => self.model.dual_stencil(x, mesh, &axes)?,
                _ => unreachable!("lattice propagation requires a mesh"),
            });
            let total = rate(&moves);
            check(total.is_finite(), "divergent jump rate")?;
            let wait = if total == 0.0 {
                f64::INFINITY
            } else {
                -(-rng.random::<f64>()).ln_1p() / total
            };
            log -= energy * wait.min(time);
            if wait >= time {
                return Ok(log);
            }
            time -= wait;
            let m = select(&moves, total * rng.random::<f64>())
                .ok_or_else(|| Error::invalid("rate", "lost jump probability"))?;
            x.set_particle(m.electron, m.target);
            stats.jumps += 1;
        }
        Err(Error::invalid(
            "LRDMC",
            "jump budget exhausted, decrease dt or increase spacing",
        ))
    }
}
