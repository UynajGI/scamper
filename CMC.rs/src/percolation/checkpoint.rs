/// Select observation counts once, when constructing a trajectory adapter.
/// The adapter sorts and deduplicates the counts, rejects empty or out-of-range
/// selections, and never adds endpoints to a custom grid.
pub trait CheckpointGrid {
    fn points(self, limit: usize) -> Result<Vec<usize>, &'static str>;
}

impl<F: FnOnce(usize) -> Vec<usize>> CheckpointGrid for F {
    fn points(self, limit: usize) -> Result<Vec<usize>, &'static str> {
        Ok(self(limit))
    }
}

pub(super) fn every(limit: usize, step: usize) -> Result<Vec<usize>, &'static str> {
    if step == 0 {
        return Err("step must be >= 1");
    }
    let mut points: Vec<_> = (0..limit).step_by(step).collect();
    points.push(limit);
    Ok(points)
}

pub(super) fn resolve<E>(
    grid: impl CheckpointGrid,
    limit: usize,
    invalid: impl Fn(&'static str) -> E,
    outside: impl FnOnce(usize) -> E,
) -> Result<Vec<usize>, E> {
    let mut points = grid.points(limit).map_err(&invalid)?;
    if points.is_empty() {
        return Err(invalid("at least one checkpoint is required"));
    }
    points.sort_unstable();
    points.dedup();
    if let Some(&last) = points.last().filter(|&&p| p > limit) {
        return Err(outside(last));
    }
    Ok(points)
}
