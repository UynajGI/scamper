//! Positive-frequency BAR and MBAR for reduced potentials.

/// One observation or a compressed group of identical observations.
#[derive(Clone, Debug)]
pub struct Sample {
    /// Index of the sampling ensemble.
    pub origin: usize,
    /// Positive frequency (multiplicity), never a signed estimator.
    pub weight: f64,
    /// Reduced potential at each state. Positive infinity excludes a state.
    pub reduced: Vec<f64>,
}

#[derive(Debug)]
pub struct Estimate {
    free: Vec<f64>,
    component: Vec<usize>,
    /// Row-stochastic MBAR overlap matrix, in input state order.
    pub overlap: Vec<Vec<f64>>,
    /// Kish effective sample counts, treating frequencies as repetitions.
    pub ess: Vec<f64>,
    /// Maximum absolute log normalization error over all states.
    pub residual: f64,
}

impl Estimate {
    /// Reduced free energy f_to - f_from, only within one connected component.
    pub fn difference(&self, from: usize, to: usize) -> Option<f64> {
        (self.component.get(from)? == self.component.get(to)?)
            .then(|| self.free[to] - self.free[from])
    }
}

/// Bennett acceptance ratio using a bracketed two-state balance equation.
pub fn bar(rows: &[Sample]) -> Result<Estimate, &'static str> {
    if rows.first().map(|r| r.reduced.len()) != Some(2) {
        return Err("BAR requires two states");
    }
    solve(rows, true)
}

/// Multistate Bennett acceptance ratio using self-consistent normalization.
pub fn mbar(rows: &[Sample]) -> Result<Estimate, &'static str> {
    solve(rows, false)
}

fn solve(rows: &[Sample], bennett: bool) -> Result<Estimate, &'static str> {
    let n = rows.first().ok_or("no samples")?.reduced.len();
    let mut counts = vec![0.; n];
    let mut reach = vec![vec![false; n]; n];
    accumulate_samples(rows, &mut counts, &mut reach)?;
    // One-way support alone has no finite likelihood optimum. Retain only
    // mutually reachable states, including indirect paths through other runs.
    closure(&mut reach);
    let mut out = Estimate {
        free: vec![0.; n],
        component: (0..n).collect(),
        overlap: vec![vec![0.; n]; n],
        ess: vec![0.; n],
        residual: 0.,
    };
    for root in 0..n {
        if out.component[root] != root {
            continue;
        }
        let states: Vec<_> = (0..n)
            .filter(|&i| reach[root][i] && reach[i][root])
            .collect();
        for &i in &states {
            out.component[i] = root;
        }
        let group: Vec<_> = rows.iter().filter(|r| states.contains(&r.origin)).collect();
        if bennett && states.len() == 2 {
            out.free[1] = balance(rows, counts[1].ln() - counts[0].ln())?;
        }
        fit(&group, &states, &counts, &mut out)?;
    }
    update_components(&mut out, &mut reach);
    Ok(out)
}

fn accumulate_samples(
    rows: &[Sample],
    counts: &mut [f64],
    reach: &mut [Vec<bool>],
) -> Result<(), &'static str> {
    let n = counts.len();
    for r in rows {
        if !r.weight.is_finite() || r.weight <= 0. {
            return Err("positive finite frequencies required; signed samples unsupported");
        }
        if r.origin >= n || r.reduced.len() != n || !r.reduced[r.origin].is_finite() {
            return Err("invalid origin or reduced potential dimensions");
        }
        counts[r.origin] += r.weight;
        for (j, &u) in r.reduced.iter().enumerate() {
            if u.is_nan() || u == f64::NEG_INFINITY {
                return Err("invalid reduced potential");
            }
            reach[r.origin][j] |= u.is_finite();
        }
    }
    if counts.contains(&0.) || !counts.iter().sum::<f64>().is_finite() {
        return Err("each state needs a positive finite sample count");
    }
    Ok(())
}

fn update_components(out: &mut Estimate, reach: &mut [Vec<bool>]) {
    // Finite potentials can still yield exactly zero overlap in f64.
    for (i, links) in reach.iter_mut().enumerate() {
        for (j, link) in links.iter_mut().enumerate() {
            *link = out.overlap[i][j] > 0. && out.overlap[j][i] > 0.;
        }
    }
    closure(reach);
    for (i, links) in reach.iter().enumerate() {
        out.component[i] = links.iter().position(|&x| x).unwrap_or(i);
    }
}

fn closure(links: &mut [Vec<bool>]) {
    for k in 0..links.len() {
        for i in 0..links.len() {
            if links[i][k] {
                for j in 0..links.len() {
                    links[i][j] = links[i][j] || links[k][j];
                }
            }
        }
    }
}

fn log_add(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
        return a.max(b);
    }
    a.max(b) + (-(a - b).abs()).exp().ln_1p()
}

fn balance(rows: &[Sample], ratio: f64) -> Result<f64, &'static str> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for r in rows {
        let d = r.reduced[1] - r.reduced[0];
        if d.is_finite() {
            lo = lo.min(d);
            hi = hi.max(d);
        }
    }
    // Hard exclusions can move the root outside the finite work range.
    let margin = 2048. + ratio.abs();
    lo -= margin;
    hi += margin;
    for _ in 0..1100 {
        let mid = lo * 0.5 + hi * 0.5;
        if !mid.is_finite() {
            break;
        }
        let mut flux = [f64::NEG_INFINITY; 2];
        for r in rows {
            let x = mid - (r.reduced[1] - r.reduced[0]) + ratio;
            let cost = log_add(0., if r.origin == 0 { -x } else { x });
            flux[r.origin] = log_add(flux[r.origin], r.weight.ln() - cost);
        }
        if flux[0] == flux[1] || mid == lo || mid == hi {
            return Ok(mid);
        }
        if flux[0] < flux[1] {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Err("BAR balance outside numerical range")
}

fn fit(
    rows: &[&Sample],
    states: &[usize],
    counts: &[f64],
    out: &mut Estimate,
) -> Result<(), &'static str> {
    let mut log_p = vec![0.; states.len()];
    let mut norm = vec![0.; states.len()];
    for _ in 0..10000 {
        norm.fill(f64::NEG_INFINITY);
        let mut flux = [f64::NEG_INFINITY; 2];
        for &i in states {
            out.overlap[i].fill(0.);
        }
        for r in rows {
            // Subtract a sample-local gauge before log-sum-exp so that large
            // common energy offsets never enter the normalization.
            let mut peak = f64::NEG_INFINITY;
            for (&i, p) in states.iter().zip(&mut log_p) {
                *p = (out.free[i] - out.free[r.origin]) - (r.reduced[i] - r.reduced[r.origin])
                    + counts[i].ln();
                peak = peak.max(*p);
            }
            let z = log_p.iter().map(|p| (p - peak).exp()).sum::<f64>().ln();
            for (a, p) in log_p.iter_mut().enumerate() {
                *p = (*p - peak) - z;
                norm[a] = log_add(norm[a], (r.weight.ln() - counts[states[a]].ln()) + *p);
                if states.len() == 2 && states[a] != r.origin {
                    flux[a] = log_add(flux[a], r.weight.ln() + *p);
                }
            }
            for (a, &i) in states.iter().enumerate() {
                let w = (r.weight.ln() - counts[i].ln() + log_p[a]).exp();
                for (b, &j) in states.iter().enumerate() {
                    out.overlap[i][j] += w * log_p[b].exp();
                }
            }
        }
        if norm.iter().any(|x| !x.is_finite()) {
            return Err("non-finite MBAR normalization");
        }
        let residual = norm.iter().fold(0_f64, |m, x| m.max(x.abs()));
        // In weakly overlapping pairs the diagonal probabilities round to
        // one. Balance the two off-diagonal flows directly in log space.
        if states.len() == 2 {
            let change = 0.5 * (flux[0] - flux[1]);
            if !change.is_finite() {
                return Err("non-finite two-state flux");
            }
            if change.abs() > 1e-12 {
                out.free[states[1]] += change;
                continue;
            }
        }
        if residual <= 1e-11 {
            out.residual = out.residual.max(residual);
            for &i in states {
                out.ess[i] = counts[i] / out.overlap[i][i];
            }
            return Ok(());
        }
        for (&i, &error) in states.iter().zip(&norm) {
            out.free[i] += norm[0] - error;
        }
    }
    Err("MBAR did not converge")
}
