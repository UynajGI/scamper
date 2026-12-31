use super::{scaling, Outcome, Point};
use scaling::{Correction, FitResult, FitSpec, Model};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Noise {
    Stderr(Vec<f64>),
    Covariance(Vec<Vec<f64>>),
}

pub(super) fn validate_errors(errors: &[f64], n: usize) -> Result<(), String> {
    if errors.len() != n || errors.iter().any(|s| !s.is_finite() || *s <= 0.0) {
        return Err(format!(
            "need {n} finite positive standard errors in component order"
        ));
    }
    Ok(())
}

impl Noise {
    fn matrix(&self, n: usize) -> Result<Vec<Vec<f64>>, String> {
        match self {
            Self::Stderr(s) => {
                validate_errors(s, n)?;
                let mut cov = vec![vec![0.0; n]; n];
                for (i, &v) in s.iter().enumerate() {
                    let variance = v * v;
                    if !variance.is_finite() || variance == 0.0 {
                        return Err("unrepresentable variance".into());
                    }
                    cov[i][i] = variance;
                }
                Ok(cov)
            }
            Self::Covariance(cov) => {
                if cov.len() != n
                    || cov.iter().any(|r| r.len() != n)
                    || cov.iter().enumerate().any(|(i, r)| {
                        r[i] <= 0.0
                            || r.iter()
                                .enumerate()
                                .any(|(j, v)| !v.is_finite() || *v != cov[j][i])
                    })
                {
                    return Err(format!(
                        "need a finite symmetric {n} by {n} covariance with positive diagonal"
                    ));
                }
                Ok(cov.clone())
            }
        }
    }
}

/// Increasing trial axes. A singleton fixes that parameter. None omits the correction.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grid {
    pub beta_c: Vec<f64>,
    pub nu: Vec<f64>,
    pub power: Vec<f64>,
    pub omega: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Estimate {
    pub value: f64,
    /// Envelope of sampled profile points with delta chi-square <= 1.
    /// None for a fixed parameter. Disconnected sets may have gaps inside.
    pub profile_range: Option<[f64; 2]>,
    pub touches_grid_edge: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fit {
    pub indices: Vec<usize>,
    /// Scaling: intercept, slope, optional correction. BKT: beta_c, drift amplitude.
    pub coefficients: Vec<f64>,
    pub stderr: Vec<f64>,
    pub covariance: Vec<Vec<f64>>,
    pub chi2: f64,
    /// Conditional on fixed grid coordinates and shift.
    pub conditional_dof: usize,
    /// Scaling: x and corrected y L^power. BKT: inverse squared log and pseudo-beta.
    pub collapsed: Vec<[f64; 2]>,
}

impl From<FitResult> for Fit {
    fn from(f: FitResult) -> Self {
        let stderr = f
            .covariance
            .iter()
            .enumerate()
            .map(|(i, row)| row[i].sqrt())
            .collect();
        Self {
            indices: f.indices,
            coefficients: f.coefficients,
            stderr,
            covariance: f.covariance,
            chi2: f.chi2,
            conditional_dof: f.dof,
            collapsed: f.collapsed,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowFit {
    pub beta_window: [f64; 2],
    pub omega: Option<f64>,
    pub best: Option<ScalingFit>,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScalingFit {
    pub beta_c: Estimate,
    pub nu: Estimate,
    pub power: Estimate,
    pub fit: Fit,
    /// Nominal residual degrees of freedom counting scanned axes as parameters.
    pub dof: usize,
}

fn linear(beta_window: [f64; 2], [beta_c, nu, power]: [f64; 3], omega: Option<f64>) -> FitSpec {
    FitSpec {
        beta_window,
        beta_c,
        nu,
        power,
        model: Model::Linear,
        correction: omega.map_or(Correction::None, |omega| Correction::Additive { omega }),
    }
}

fn fit(data: &[Point], cov: &[Vec<f64>], spec: FitSpec) -> Result<FitResult, String> {
    let f = scaling::fit(data, cov, spec).map_err(|e| e.to_string())?;
    if !f.chi2.is_finite()
        || f.coefficients
            .iter()
            .chain(f.covariance.iter().flatten())
            .chain(f.collapsed.iter().flatten())
            .any(|v| !v.is_finite())
        || f.covariance.iter().enumerate().any(|(i, r)| r[i] <= 0.0)
    {
        return Err("unrepresentable fit or coefficient covariance".into());
    }
    Ok(f)
}

pub(super) fn bkt(
    sizes: &[usize],
    beta: &[f64],
    noise: &Noise,
    shift: f64,
) -> Result<Outcome, String> {
    if sizes.len() < 3
        || sizes.len() != beta.len()
        || sizes.windows(2).any(|w| w[0] >= w[1])
        || sizes[0] == 0
        || !shift.is_finite()
    {
        return Err("BKT needs three or more increasing positive sizes, matching pseudo_beta and finite shift".into());
    }
    let mut data = Vec::new();
    for (&size, &value) in sizes.iter().zip(beta) {
        let log = (size as f64).ln() + shift;
        let x = log.recip().powi(2);
        if log <= 0.0 || !x.is_finite() || x == 0.0 || !value.is_finite() {
            return Err(
                "need finite pseudo_beta, positive ln(L)+shift and representable inverse square"
                    .into(),
            );
        }
        // Unit dummy length makes the shared GLS design exactly [1, x].
        data.push(Point {
            l: 1,
            beta: x,
            value,
        });
    }
    let spec = linear(
        [data[data.len() - 1].beta, data[0].beta],
        [0.0, 1.0, 0.0],
        None,
    );
    Ok(Outcome::Bkt {
        shift,
        fit: fit(&data, &noise.matrix(data.len())?, spec)?.into(),
    })
}

fn estimate(value: f64, axis: &[f64], profile: &[f64], minimum: f64) -> Estimate {
    let profile_range = if axis.len() == 1 {
        None
    } else {
        let mut accepted = axis
            .iter()
            .zip(profile)
            .filter_map(|(&x, &chi)| (chi - minimum <= 1.0).then_some(x));
        accepted
            .next()
            .map(|lo| [lo, accepted.next_back().unwrap_or(lo)])
    };
    let touches_grid_edge =
        profile_range.is_some_and(|[a, b]| a == axis[0] || b == axis[axis.len() - 1]);
    Estimate {
        value,
        profile_range,
        touches_grid_edge,
    }
}

impl Grid {
    fn axes(&self) -> [&[f64]; 3] {
        [&self.beta_c, &self.nu, &self.power]
    }

    fn window(
        &self,
        data: &[Point],
        cov: &[Vec<f64>],
        window: [f64; 2],
    ) -> Result<ScalingFit, String> {
        let axes = self.axes();
        let free = axes.iter().filter(|a| a.len() > 1).count();
        // Each size supplies at most an intercept and a slope. Across sizes the
        // slopes constrain only the amplitude and the combination 1/nu - power.
        let mut sizes = std::collections::BTreeMap::new();
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for p in data
            .iter()
            .filter(|p| (window[0]..=window[1]).contains(&p.beta))
        {
            *sizes.entry(p.l).or_insert(0_usize) += 1;
            lo = lo.min(p.beta);
            hi = hi.max(p.beta);
        }
        let parameters = 2 + usize::from(self.omega.is_some()) + free;
        let slopes = sizes.values().filter(|&&n| n > 1).count();
        let slope_rank = 1 + usize::from(self.nu.len() > 1 || self.power.len() > 1);
        if sizes.len() < 2 || sizes.len() + slopes.min(slope_rank) < parameters || lo >= hi {
            return Err(
                "insufficient independent sizes or beta variation for requested scaling parameters"
                    .into(),
            );
        }
        let mut profiles = axes.map(|a| vec![f64::INFINITY; a.len()]);
        let mut best: Option<FitResult> = None;
        for (i, &bc) in self.beta_c.iter().enumerate() {
            for (j, &nu) in self.nu.iter().enumerate() {
                for (k, &power) in self.power.iter().enumerate() {
                    let f = fit(data, cov, linear(window, [bc, nu, power], self.omega))?;
                    for (profile, index) in profiles.iter_mut().zip([i, j, k]) {
                        profile[index] = profile[index].min(f.chi2);
                    }
                    if best.as_ref().is_none_or(|prev| f.chi2 < prev.chi2) {
                        best = Some(f);
                    }
                }
            }
        }
        let f = best.ok_or("empty grid")?;
        let parameter = |v, i: usize| estimate(v, axes[i], &profiles[i], f.chi2);
        Ok(ScalingFit {
            beta_c: parameter(f.spec.beta_c, 0),
            nu: parameter(f.spec.nu, 1),
            power: parameter(f.spec.power, 2),
            dof: f.dof - free,
            fit: f.into(),
        })
    }
}

pub(super) fn scan(
    data: &[Point],
    noise: &Noise,
    windows: &[[f64; 2]],
    grid: &Grid,
) -> Result<Outcome, String> {
    if grid
        .axes()
        .iter()
        .any(|a| a.is_empty() || !super::increasing(a))
        || grid.nu[0] <= 0.0
        || grid.omega.is_some_and(|w| !w.is_finite() || w <= 0.0)
    {
        return Err("need nonempty finite increasing trial axes and positive nu and omega".into());
    }
    if windows.is_empty() || windows.iter().any(|w| !super::increasing(w)) {
        return Err("need finite increasing beta windows".into());
    }
    let cov = noise.matrix(data.len())?;
    let mut beta_c_range: Option<[f64; 2]> = None;
    let mut results = Vec::new();
    for &beta_window in windows {
        let (best, reason) = match grid.window(data, &cov, beta_window) {
            Ok(best) => {
                let b = best.beta_c.value;
                let range = beta_c_range.get_or_insert([b, b]);
                *range = [range[0].min(b), range[1].max(b)];
                (Some(best), None)
            }
            Err(reason) => (None, Some(reason)),
        };
        results.push(WindowFit {
            beta_window,
            omega: grid.omega,
            best,
            reason,
        });
    }
    Ok(Outcome::Scaling {
        windows: results,
        beta_c_range,
    })
}
