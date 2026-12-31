//! Stratified paired projection on the open 4 × 4 square.
use super::{
    insertion_fast, ordered_insertions, slice_matrix, AfqmcSampler, PairedEstimate, Walker,
};
use carlo_rs::ComputeContext;
use nalgebra::DMatrix;
use rand::{Rng, RngExt};

const WALKERS: usize = 512;
const SITES: usize = 16;
const SHIFTS: usize = 128;
pub(super) const IMAGES: usize = 4;

// The low 20 bits feed Fisher–Yates. The high 44 bits locate the sample
// within its assigned stratum, giving a 53-bit uniform variate in total.
fn stratify(site: &mut [u64; WALKERS]) -> Result<(), String> {
    let mut permutation = std::array::from_fn::<_, WALKERS, _>(|i| i as u64);
    let mut residual = 0_u64;
    let mut available = 0;
    let mut words = site.iter();
    for n in (2..=WALKERS as u64).rev() {
        let width = 64 - (n - 1).leading_zeros();
        let j = loop {
            if available < width {
                let word = words.next().ok_or("exhausted square permutation bits")?;
                residual |= (word & 0xfffff) << available;
                available += 20;
            }
            let value = residual & ((1 << width) - 1);
            residual >>= width;
            available -= width;
            if value < n {
                break value;
            }
        };
        permutation.swap(n as usize - 1, j as usize);
    }
    for (v, stratum) in site.iter_mut().zip(permutation) {
        *v = (stratum << 44) | (*v >> 20);
    }
    Ok(())
}

fn guide(q: &DMatrix<f64>, kinetic: &DMatrix<f64>) -> f64 {
    let p = q * q.transpose();
    let mut value = 0.;
    for i in 0..q.nrows() {
        for j in 0..i {
            if kinetic[(i, j)] == 0. {
                continue;
            }
            let spin = (2. * p[(i, i)] - 1.) * (2. * p[(j, j)] - 1.) - 4. * p[(i, j)].powi(2);
            value -= 0.16 * spin + 0.5 * kinetic[(i, j)] * p[(i, j)];
        }
    }
    value
}

fn sample_square_fields(
    fields: &mut [i8; SITES],
    density: &mut DMatrix<f64>,
    samples: &[[u64; WALKERS]],
    index: usize,
    coupling: f64,
    weight: &mut f64,
) -> Result<(), &'static str> {
    for (i, field) in fields.iter_mut().enumerate() {
        let m = 2. * density[(i, i)] - 1.;
        let bias = coupling * m;
        let p = 0.5 * (1. + bias);
        if !(p > 0. && p < 1.) {
            return Err("invalid spin field probability");
        }
        *field = if (samples[i][index] as f64) * 2_f64.powi(-53) < p {
            1
        } else {
            -1
        };
        let s = f64::from(*field);
        let ratio = 1. + s * bias;
        *weight /= ratio;
        // Condition the unvisited sites on this field, lower triangle only.
        let c = 2. * s * coupling / ratio;
        for j in i + 1..SITES {
            let factor = c * density[(j, i)];
            for k in j..SITES {
                density[(k, j)] -= factor * density[(k, i)];
            }
        }
    }
    Ok(())
}

impl AfqmcSampler {
    pub(in super::super) fn advance_square_window(
        &mut self,
        rng: &mut impl Rng,
        steps: usize,
        compute: Option<&ComputeContext>,
    ) -> Result<f64, String> {
        if !self.model.lambda().is_finite() {
            return Err("nonfinite spin coupling".into());
        }
        let coupling = self.model.lambda().tanh();
        let period = self.model.slices() as u64;
        let half = DMatrix::from_row_slice(SITES, SITES, self.model.half_hop().data());
        let mut growth = 0.;
        let mut samples = vec![[0_u64; WALKERS]; SITES];
        for _ in 0..steps {
            // Preserve walker-major draw order before permuting each site.
            for j in 0..WALKERS {
                for site in &mut samples {
                    site[j] = rng.random::<u64>();
                }
            }
            for site in &mut samples {
                stratify(site)?;
            }
            let advance = |index: usize, walker: &mut Walker| -> Result<(), &'static str> {
                let mut fields = [0; SITES];
                let initial = guide(&walker.up, &self.kinetic);
                let q = (&half * &walker.up).qr().q();
                let mut density = &q * q.transpose();
                sample_square_fields(
                    &mut fields,
                    &mut density,
                    &samples,
                    index,
                    coupling,
                    &mut walker.weight,
                )?;
                for (spin, orbitals) in [(1.0, &mut walker.up), (-1.0, &mut walker.down)] {
                    let (q, r) = (slice_matrix(&self.model, spin, &fields) * &*orbitals)
                        .qr()
                        .unpack();
                    walker.weight *= r.diagonal().product().abs();
                    *orbitals = q;
                }
                walker.weight *= (guide(&walker.up, &self.kinetic) - initial).exp();
                if !walker.weight.is_finite() || walker.weight <= 0.0 {
                    return Err("invalid paired Slater norm");
                }
                Ok(())
            };
            if let Some(ctx) = compute {
                let mut next = self.walkers.clone();
                let results = ctx.map_indexed_mut(&mut next, advance);
                // All draws precede propagation. Commit through the first
                // failing walker only, just as in the serial loop.
                for ((walker, updated), result) in self.walkers.iter_mut().zip(next).zip(results) {
                    *walker = updated;
                    result?;
                }
            } else {
                for (index, walker) in self.walkers.iter_mut().enumerate() {
                    advance(index, walker)?;
                }
            }
            self.control_square_population(rng, period, &mut growth)?;
        }
        Ok(growth)
    }

    fn control_square_population(
        &mut self,
        rng: &mut impl Rng,
        period: u64,
        growth: &mut f64,
    ) -> Result<(), String> {
        self.path_attempts = self
            .path_attempts
            .checked_add(WALKERS as u64)
            .ok_or("square path counter overflow")?;
        let ess = self.effective_samples();
        if !(1.0..=WALKERS as f64 + 1e-8).contains(&ess) {
            return Err("invalid square effective population".into());
        }
        self.record_effective(ess);
        let elapsed = self.path_attempts / WALKERS as u64;
        if !elapsed.is_multiple_of(period) && ess > 0.8 * WALKERS as f64 {
            // Reserve the systematic resampling draw even on skipped slices.
            let _ = rng.random::<f64>();
            return Ok(());
        }
        let total = self.walkers.iter().map(|w| w.weight).sum::<f64>();
        *growth += (total / WALKERS as f64).ln();
        if !growth.is_finite() {
            return Err("nonfinite paired log growth".into());
        }
        self.control_population(rng);
        if self.walkers.len() != WALKERS {
            return Err("lost square population".into());
        }
        Ok(())
    }

    pub(in super::super) fn join_square(
        &self,
        bra: &Self,
        compute: Option<&ComputeContext>,
    ) -> Result<PairedEstimate, String> {
        for pop in [self, bra] {
            if pop.walkers.iter().any(|w| w.weight != 1.) {
                return Err("square join requires resampled walkers".into());
            }
        }
        let origin = guide(&self.trial_up, &self.kinetic);
        let corrections = |pop: &Self| {
            pop.walkers
                .iter()
                .map(|w| (origin - guide(&w.up, &self.kinetic)).exp())
                .collect::<Vec<_>>()
        };
        let a = corrections(bra);
        let b = corrections(self);
        // Transposition and inversion preserve the staggered sublattices.
        let images: [Vec<_>; IMAGES] = std::array::from_fn(|g| {
            bra.walkers
                .iter()
                .map(|w| {
                    DMatrix::from_fn(SITES, SITES / 2, |i, j| {
                        let k = if g & 1 == 0 { i } else { i % 4 * 4 + i / 4 };
                        w.up[(if g & 2 == 0 { k } else { SITES - 1 - k }, j)]
                    })
                })
                .collect()
        });
        let (mut norm, mut kinetic, mut double) = (0.0, 0.0, 0.0);
        let (mut small, mut tail) = (0usize, 0.0);
        for shift in 0..SHIFTS {
            let offset = shift * (WALKERS / SHIFTS);
            for image in &images {
                ordered_insertions(
                    compute,
                    WALKERS,
                    |i| {
                        let left = (i + offset) % WALKERS;
                        insertion_fast(&image[left], &self.walkers[i].up, &self.kinetic)
                    },
                    |i, (weight, k, d)| {
                        let correction = a[(i + offset) % WALKERS] * b[i];
                        norm += correction * weight;
                        kinetic += correction * k;
                        double += correction * d;
                        if weight < 0.01 {
                            small += 1;
                            tail += correction * d;
                        }
                    },
                );
            }
        }
        let count = (WALKERS * SHIFTS * IMAGES) as f64;
        let double_occupancy = double / norm;
        let energy = kinetic / norm + self.model.interaction() * (double_occupancy - 0.25);
        if norm <= 0.0 || !norm.is_finite() || !energy.is_finite() || !double_occupancy.is_finite()
        {
            return Err("invalid paired projection ratio".into());
        }
        Ok(PairedEstimate {
            energy,
            double_occupancy,
            mean_overlap: norm / count,
            small_fraction: small as f64 / count,
            small_contribution: tail / norm,
        })
    }
}
