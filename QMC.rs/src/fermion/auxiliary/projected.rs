//! Small systems. Sum the 2^N temporal twists before sampling.
use super::LogScaleProduct;
mod heat_bath;
mod kondo_segments;
mod link_bath;
mod mc;
use super::models::{kinetic, validate_graph};
use super::FieldError;
use crate::fermion::HubbardModel;
use nalgebra::DMatrix;
use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;

#[derive(Clone, Debug)]
enum Sector {
    Kondo {
        half: DMatrix<f64>,
        u: f64,
        cosh: f64,
        probability: f64,
    },
    Gauge {
        h: f64,
        k: f64,
        loops: Vec<[usize; 4]>,
        charges: Vec<i8>,
    },
}

/// Spin-degenerate, grand canonical conduction band. The supplied Hubbard
/// geometry must have U=0, unit edge weights and at most eight sites.
#[derive(Clone, Debug)]
pub struct ProjectedModel {
    base: HubbardModel,
    sector: Sector,
}

/// Unnormalized contributions, including all field-independent constants.
/// Sum over paths before taking ratios. A singular twist needs no inverse.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProjectedTrace {
    pub weight: f64,
    /// Trace with the site-averaged conduction double occupancy inserted.
    pub double: f64,
    /// Trace with X averaged over links and slices (zero for Kondo).
    pub electric: f64,
}

fn check(base: &HubbardModel) -> Result<(), FieldError> {
    validate_graph(base)?;
    if base.interaction() != 0.
        || base.site_count() > 8
        || base.delta_tau() == 0.
        || base
            .slices()
            .checked_mul(base.site_count().max(base.graph().edges().len()))
            .is_none()
    {
        return Err(FieldError::Invalid);
    }
    Ok(())
}

struct TraceGeometry<'a> {
    sites: usize,
    dt: f64,
    edges: &'a [crate::graph::Edge],
    offset: usize,
}

impl ProjectedModel {
    /// J s_c · S_f, J>=0. Odd f parity enforces exactly one spin-1/2
    /// per site. Slice-major fields in {-1,0,1}, one per site.
    pub fn kondo(base: HubbardModel, j: f64) -> Result<Self, FieldError> {
        check(&base)?;
        if !j.is_finite() || j < 0. {
            return Err(FieldError::Invalid);
        }
        let n = base.site_count();
        let mut half = DMatrix::identity(2 * n, 2 * n);
        half.view_mut((0, 0), (n, n))
            .copy_from(&DMatrix::from_row_slice(n, n, base.half_hop().data()));
        // A=c†f+f†c has eigenvalues 0, ±1, ±2. Match exp(u A²)
        // exactly by (1-p)+p cosh(a A) at both nonzero magnitudes.
        let u = base.delta_tau() * j / 4.;
        let r = u.exp();
        let cosh = (r * r * r + r * r + r - 1.) / 2.;
        let probability = 2. / (r * r + 2. * r + 3.);
        if !(cosh * cosh).is_finite() || !half.iter().all(|v| v.is_finite()) {
            return Err(FieldError::Numerical);
        }
        Ok(Self {
            base,
            sector: Sector::Kondo {
                half,
                u,
                cosh,
                probability,
            },
        })
    }

    /// -t Z_ij (c†_i c_j+h.c.) - h Σ X + k Σ product(Z) around squares.
    /// charges[i] is the eigenvalue ±1 of (-1)^n_i product(X incident on i).
    /// Squares are ordered vertex cycles. Fields ±1 follow CSR edge order
    /// in each slice. There is no additional Ising matter species.
    pub fn z2(
        base: HubbardModel,
        h: f64,
        k: f64,
        squares: &[[usize; 4]],
        charges: Vec<i8>,
    ) -> Result<Self, FieldError> {
        check(&base)?;
        let edges = base.graph().edges();
        if !h.is_finite()
            || h <= 0.
            || !k.is_finite()
            || edges.is_empty()
            || (k != 0. && squares.is_empty())
            || charges.len() != base.site_count()
            || charges.iter().any(|q| !matches!(q, -1 | 1))
        {
            return Err(FieldError::Invalid);
        }
        let mut loops = Vec::new();
        for sites in squares {
            let mut ids = [0; 4];
            for i in 0..4 {
                let (a, b) = (sites[i], sites[(i + 1) % 4]);
                if sites[..i].contains(&a) {
                    return Err(FieldError::Invalid);
                }
                ids[i] = edges
                    .iter()
                    .position(|e| (e.source, e.target) == (a.min(b), a.max(b)))
                    .ok_or(FieldError::Invalid)?;
            }
            ids.sort_unstable();
            if loops.contains(&ids) {
                return Err(FieldError::Invalid);
            }
            loops.push(ids);
        }
        Ok(Self {
            base,
            sector: Sector::Gauge {
                h,
                k,
                loops,
                charges,
            },
        })
    }

    fn is_atomic_kondo(&self) -> bool {
        matches!(self.sector, Sector::Kondo { .. })
            && self.base.chemical_potential() == 0.
            && (self.base.graph().edges().is_empty() || self.base.hopping() == 0.)
    }

    pub fn field_count(&self) -> usize {
        self.base.slices()
            * match self.sector {
                Sector::Kondo { .. } => self.base.site_count(),
                Sector::Gauge { .. } => self.base.graph().edges().len(),
            }
    }

    /// Full projected path weight. The twist acts at the time seam only,
    /// since the field-summed slice propagator commutes with each generator.
    pub fn trace(&self, x: &[i8]) -> Result<ProjectedTrace, FieldError> {
        let (t, scale) = self.scaled_trace(x)?;
        t.unscale(scale)
    }

    /// Multiply all three entries by exp(scale) to recover absolute traces.
    pub fn scaled_trace(&self, x: &[i8]) -> Result<(ProjectedTrace, f64), FieldError> {
        let n = self.base.site_count();
        let dt = self.base.delta_tau();
        let edges = self.base.graph().edges();
        let m = edges.len();
        let kondo = matches!(self.sector, Sector::Kondo { .. });
        self.validate_trace_fields(x, kondo)?;
        let offset = if kondo { n } else { 0 };
        let geometry = TraceGeometry {
            sites: n,
            dt,
            edges,
            offset,
        };
        let mut product = LogScaleProduct::new(n + offset);
        let mut link = None;
        let mut scalar = -(n as f64) * std::f64::consts::LN_2;
        let mut bulk_electric = 0.;
        match &self.sector {
            Sector::Kondo {
                half,
                u,
                cosh,
                probability,
            } => {
                if self.is_atomic_kondo() {
                    return atomic_kondo(x, n, *u, *cosh, *probability);
                }
                let sinh = (cosh * cosh - 1.).sqrt();
                for slice in x.chunks_exact(n) {
                    let mut v = DMatrix::identity(2 * n, 2 * n);
                    for (i, &s) in slice.iter().enumerate() {
                        // In the singly occupied sector s·S=(1-A²)/4.
                        scalar += -u
                            + if s == 0 {
                                (-probability).ln_1p()
                            } else {
                                (probability / 2.).ln()
                            };
                        if s != 0 {
                            v[(i, i)] = *cosh;
                            v[(n + i, n + i)] = *cosh;
                            v[(i, n + i)] = s as f64 * sinh;
                            v[(n + i, i)] = s as f64 * sinh;
                        }
                    }
                    product.push(&(half * v * half))?;
                }
            }
            Sector::Gauge { h, .. } if n == 2 && m == 1 => {
                link = Some(self.single_link_product(x, dt, h, &mut scalar, &mut bulk_electric));
            }
            Sector::Gauge { h, k, loops, .. } => {
                for (l, slice) in x.chunks_exact(m).enumerate() {
                    for ids in loops {
                        let flux = ids.iter().map(|&i| slice[i]).product::<i8>();
                        scalar -= dt * k * flux as f64;
                    }
                    if l > 0 {
                        for (i, &s) in slice.iter().enumerate() {
                            let same = s == x[(l - 1) * m + i];
                            let (log_w, ratio) = transfer(dt * h, same);
                            scalar += log_w;
                            bulk_electric += ratio;
                        }
                    }
                    product.push(&kinetic(
                        &self.base,
                        |_| 0.,
                        |e, _, _| self.base.hopping() * slice[e] as f64,
                    ))?;
                }
            }
        }
        // Left multiply I+S Q D T by D_big^-1 Q^T S. Squaring
        // removes orthogonal signs. Only the identity term carries S.
        let (q, logs, t) = match &link {
            Some((basis, logs)) => (basis, logs.as_slice(), basis),
            None => product.factors(),
        };
        let mut identity = q.transpose();
        let mut small = t.clone();
        for (i, &log) in logs.iter().enumerate() {
            scalar += 2. * log.max(0.);
            identity.row_mut(i).scale_mut((-log.max(0.)).exp());
            small.row_mut(i).scale_mut(log.min(0.).exp());
        }
        let (out, magnitude, seam_scale) =
            self.sum_twists(x, &geometry, bulk_electric, &identity, &small);
        scalar += seam_scale;
        Self::checked_trace(out, scalar, magnitude)
    }

    fn checked_trace(
        out: ProjectedTrace,
        scalar: f64,
        magnitude: f64,
    ) -> Result<(ProjectedTrace, f64), FieldError> {
        if !scalar.is_finite()
            || (magnitude > 0. && out.weight.abs() <= 64. * f64::EPSILON * magnitude)
            || !out.weight.is_finite()
            || !out.double.is_finite()
            || !out.electric.is_finite()
        {
            return Err(FieldError::Numerical);
        }
        Ok((out, scalar))
    }

    fn validate_trace_fields(&self, x: &[i8], kondo: bool) -> Result<(), FieldError> {
        if x.len() != self.field_count()
            || x.iter()
                .any(|&v| !matches!(v, -1 | 1) && !(v == 0 && kondo))
        {
            return Err(FieldError::Invalid);
        }
        Ok(())
    }

    fn single_link_product(
        &self,
        x: &[i8],
        dt: f64,
        h: &f64,
        scalar: &mut f64,
        bulk_electric: &mut f64,
    ) -> (DMatrix<f64>, [f64; 2]) {
        // Opposite long domains cancel exactly in the common hopping eigenbasis.
        let sum: i64 = x.iter().map(|&s| i64::from(s)).sum();
        let mu = self.base.beta() * self.base.chemical_potential();
        let hop = dt * self.base.hopping() * sum as f64;
        let r = std::f64::consts::FRAC_1_SQRT_2;
        let basis = DMatrix::from_row_slice(2, 2, &[r, r, r, -r]);
        let logs = [mu + hop, mu - hop];
        let changes = x.windows(2).filter(|w| w[0] != w[1]).count();
        for (same, count) in [(true, x.len() - 1 - changes), (false, changes)] {
            if count > 0 {
                let (log_w, ratio) = transfer(dt * h, same);
                *scalar += count as f64 * log_w;
                *bulk_electric += count as f64 * ratio;
            }
        }
        (basis, logs)
    }

    fn sum_twists(
        &self,
        x: &[i8],
        geometry: &TraceGeometry<'_>,
        bulk_electric: f64,
        identity: &DMatrix<f64>,
        small: &DMatrix<f64>,
    ) -> (ProjectedTrace, f64, f64) {
        let TraceGeometry {
            sites: n,
            dt,
            edges,
            offset,
        } = *geometry;
        let m = edges.len();
        let mut out = ProjectedTrace::default();
        let mut magnitude = 0.;
        let mut seam_scale = f64::NEG_INFINITY;
        for mask in 0..1usize << n {
            let twist = |i: usize| if mask & (1 << i) != 0 { -1i8 } else { 1 };
            let mut b = identity.clone();
            let mut factor = 1.;
            let mut seam = 0.;
            let mut electric = bulk_electric;
            for i in 0..n {
                if twist(i) < 0 {
                    b.column_mut(offset + i).scale_mut(-1.);
                    factor *= match &self.sector {
                        Sector::Kondo { .. } => -1.,
                        Sector::Gauge { charges, .. } => charges[i] as f64,
                    };
                }
            }
            if let Sector::Gauge { h, .. } = &self.sector {
                for (i, e) in edges.iter().enumerate() {
                    let first = x[i] * twist(e.source) * twist(e.target);
                    let same = first == x[x.len() - m + i];
                    let (log_w, ratio) = transfer(dt * h, same);
                    seam += log_w;
                    electric += ratio;
                }
                electric /= x.len() as f64;
            }
            if seam > seam_scale {
                let r = (seam_scale - seam).exp();
                out.weight *= r;
                out.double *= r;
                out.electric *= r;
                magnitude *= r;
                seam_scale = seam;
            }
            factor *= (seam - seam_scale).exp();
            b += small;
            let weight = factor * b.determinant().powi(2);
            magnitude += weight.abs();
            out.weight += weight;
            out.electric += weight * electric;
            // Omit identity column i for Tr(n_i B), including singular twists.
            for i in 0..n {
                let old = b.column(i).into_owned();
                b.set_column(i, &small.column(i));
                out.double += factor * b.determinant().powi(2) / n as f64;
                b.set_column(i, &old);
            }
        }
        (out, magnitude, seam_scale)
    }
}

fn atomic_kondo(
    fields: &[i8],
    sites: usize,
    u: f64,
    cosh: f64,
    probability: f64,
) -> Result<(ProjectedTrace, f64), FieldError> {
    // Combine commuting boosts before exponentiation so opposite fields cancel exactly.
    let mut sums = [0_i64; 8];
    let mut active = 0;
    for slice in fields.chunks_exact(sites) {
        for (sum, &s) in sums.iter_mut().zip(slice) {
            *sum += i64::from(s);
            active += usize::from(s != 0);
        }
    }
    let mut scale = -(fields.len() as f64) * u
        + active as f64 * (probability / 2.).ln()
        + (fields.len() - active) as f64 * (-probability).ln_1p();
    let a = cosh.acosh();
    let mut double = 0.;
    for &sum in &sums[..sites] {
        let z = a * (sum as f64).abs();
        let q = (-z).exp();
        scale += 2. * z + 4. * q.ln_1p() - std::f64::consts::LN_2;
        double += 2. * q * (1. + q * q) / (1. + q).powi(4);
    }
    if !scale.is_finite() {
        return Err(FieldError::Numerical);
    }
    Ok((
        ProjectedTrace {
            weight: 1.,
            double: double / sites as f64,
            electric: 0.,
        },
        scale,
    ))
}

impl ProjectedTrace {
    fn unscale(self, scale: f64) -> Result<Self, FieldError> {
        let restore = |v: f64| {
            if v == 0. {
                return Ok(0.);
            }
            let r = (scale + v.abs().ln()).exp().copysign(v);
            if r.is_finite() && r != 0. {
                Ok(r)
            } else {
                Err(FieldError::Numerical)
            }
        };
        Ok(Self {
            weight: restore(self.weight)?,
            double: restore(self.double)?,
            electric: restore(self.electric)?,
        })
    }
}

fn transfer(a: f64, same: bool) -> (f64, f64) {
    let common = a - std::f64::consts::LN_2;
    if same {
        (common + (-2. * a).exp().ln_1p(), a.tanh())
    } else {
        (common + (-(-2. * a).exp_m1()).ln(), a.tanh().recip())
    }
}

/// Metropolis chain sampling |projected weight|. Bin double/|weight| and
/// sign(weight) together and take their paired ratio.
pub struct ProjectedChain {
    model: ProjectedModel,
    fields: Vec<i8>,
    trace: ProjectedTrace,
    scale: f64,
    error: Option<FieldError>,
    bins: mc::Bins,
    heat_bath: Option<heat_bath::AtomicHeatBath>,
    link_bath: Option<link_bath::LinkBath>,
    gauge_mixing: bool,
    kondo_segments: bool,
}
impl ProjectedChain {
    pub fn new(model: ProjectedModel, fields: Vec<i8>) -> Result<Self, FieldError> {
        let (trace, scale) = model.scaled_trace(&fields)?;
        if trace.weight == 0. {
            return Err(FieldError::Numerical);
        }
        Ok(Self {
            model,
            fields,
            trace,
            scale,
            error: None,
            bins: Default::default(),
            heat_bath: None,
            link_bath: None,
            gauge_mixing: false,
            kondo_segments: false,
        })
    }
    /// Absolute trace when representable, otherwise a common rescaling
    /// preserving ratios. Use log_abs_weight for absolute normalization.
    pub fn trace(&self) -> ProjectedTrace {
        self.trace.unscale(self.scale).unwrap_or(self.trace)
    }
    pub fn log_abs_weight(&self) -> f64 {
        self.scale + self.trace.weight.abs().ln()
    }
    pub fn status(&self) -> Result<(), FieldError> {
        self.error.clone().map_or(Ok(()), Err)
    }
    pub fn fields(&self) -> &[i8] {
        &self.fields
    }
    fn mixed_gauge_step(&mut self, rng: &mut Xoshiro256PlusPlus) -> Result<bool, FieldError> {
        self.status()?;
        let base = &self.model.base;
        let edges = base.graph().edges();
        let mut trial = self.fields.clone();
        let n = trial.len();
        // Match the audited probe: one i32 selector, one usize descriptor,
        // then one acceptance draw, including for gauge transformations.
        match rng.random_range(0..8) {
            0..=1 => trial[rng.random_range(0..n)] *= -1,
            2..=6 => {
                // The quotient picks length minus one, the remainder picks
                // a slice and link. All masks are state-independent involutions.
                let id = rng.random_range(0..n * base.slices());
                let mut pos = id % n;
                for _ in 0..=id / n {
                    trial[pos] *= -1;
                    pos = (pos + edges.len()) % n;
                }
            }
            _ => {
                let site = rng.random_range(0..base.site_count());
                for slice in trial.chunks_exact_mut(edges.len()) {
                    for (z, edge) in slice.iter_mut().zip(edges.iter()) {
                        if edge.source == site || edge.target == site {
                            *z *= -1;
                        }
                    }
                }
            }
        }
        let (trace, scale) = self.model.scaled_trace(&trial)?;
        let old = self.log_abs_weight();
        let new = scale + trace.weight.abs().ln();
        if !old.is_finite() || !(new.is_finite() || new == f64::NEG_INFINITY) {
            return Err(FieldError::Numerical);
        }
        if rng.random::<f64>().ln() < (new - old).min(0.) {
            self.fields = trial;
            self.trace = trace;
            self.scale = scale;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Metropolis targets the physical measure and cannot update a bridge chain.
    pub fn step(&mut self, rng: &mut Xoshiro256PlusPlus) -> Result<bool, FieldError> {
        if self.is_bridge() {
            return Err(FieldError::Invalid);
        }
        if self.kondo_segments {
            self.status()?;
            if rng.random_range(0..4) == 0 {
                return self.kondo_segment_step(rng);
            }
        }
        if self.gauge_mixing {
            return self.mixed_gauge_step(rng);
        }
        let mut trial = self.fields.clone();
        // Symmetric refresh, occasionally global to cross zero-weight paths.
        let start = rng.random_range(0..trial.len());
        let global = rng.random_range(0..10) == 0;
        match self.model.sector {
            Sector::Kondo { .. } => {
                let range = if global {
                    0..trial.len()
                } else {
                    start..start + 1
                };
                for v in &mut trial[range] {
                    *v = rng.random_range(-1..=1);
                }
            }
            Sector::Gauge { .. } if global => {
                for v in &mut trial {
                    *v = if rng.random() { 1 } else { -1 };
                }
            }
            Sector::Gauge { .. } => {
                // A segment flip moves both kinks without paying for extra
                // intermediate kinks as dt shrinks. It is its own inverse.
                let m = self.model.base.graph().edges().len();
                let len = trial.len();
                for l in 0..rng.random_range(1..=self.model.base.slices()) {
                    trial[(start + l * m) % len] *= -1;
                }
            }
        }
        self.status()?;
        let (trace, scale) = self.model.scaled_trace(&trial)?;
        if rng.random::<f64>().ln()
            < (scale - self.scale) + (trace.weight.abs().ln() - self.trace.weight.abs().ln())
        {
            self.scale = scale;
            self.fields = trial;
            self.trace = trace;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}
