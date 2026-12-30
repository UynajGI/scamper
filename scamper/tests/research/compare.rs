use crate::Fallible;

pub fn summarize(means: &[f64], exact: f64) -> Fallible<(f64, f64)> {
    const CHAINS: usize = 64;
    if means.len() != CHAINS || !exact.is_finite() {
        return Err(format!(
            "expected {CHAINS} chains and finite reference, got {} chains, exact={exact}",
            means.len()
        )
        .into());
    }
    let mut mean = 0.0;
    let mut sum_sq = 0.0;
    for (chain, &energy) in means.iter().enumerate() {
        if !energy.is_finite() {
            return Err(format!("chain={chain}, non-finite total energy={energy}").into());
        }
        let delta = energy - mean;
        mean += delta / (chain + 1) as f64;
        sum_sq += delta * (energy - mean);
    }
    let se = (sum_sq / (CHAINS - 1) as f64).sqrt() / 8.0;
    let error = (mean - exact).abs();
    if !(se > 0.0 && se <= 0.02 && error <= 3.0 * se) {
        return Err(format!(
            "chains={CHAINS}, mean={mean}, exact={exact}, |error|={error}, 3 SE={}, SE={se} (required 0 < SE <= 0.02)",
            3.0 * se
        ).into());
    }
    Ok((mean, se))
}
