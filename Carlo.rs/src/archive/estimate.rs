use super::{invalid, Result, StatisticsArchive, Tail};

#[derive(Debug, Clone)]
pub struct BlockEstimate {
    pub samples: u64,
    pub blocks: u64,
    pub excluded: usize,
    pub tail_sum: Vec<f64>,
    pub mean: Option<Vec<f64>>,
    pub stderr: Option<Vec<f64>>,
    pub all_sample_mean: Option<Vec<f64>>,
}

impl StatisticsArchive {
    /// Only equal-size blocks contribute to the paired mean and standard error.
    pub fn estimate(&self, name: &str, tail: Tail) -> Result<BlockEstimate> {
        let stats = self.statistics(name)?;
        let excluded = self.partial_len();
        if excluded != 0 && tail == Tail::Reject {
            return Err(invalid(format!(
                "incomplete final block: {excluded} of {} samples",
                self.block_size()
            )));
        }
        let range = self.checkpoint.range(name)?;
        let tail_sum = self.checkpoint.partial_mean[range]
            .iter()
            .map(|x| x * excluded as f64)
            .collect();
        Ok(BlockEstimate {
            samples: stats.samples,
            blocks: stats.blocks,
            excluded,
            tail_sum,
            mean: stats.block_mean,
            stderr: stats.stderr,
            all_sample_mean: stats.mean,
        })
    }

    /// Stitch consecutive (first sample index, archive) segments before applying the tail rule.
    pub fn reblock(
        segments: &[(u64, &Self)],
        name: &str,
        block_size: usize,
        tail: Tail,
    ) -> Result<BlockEstimate> {
        let &(mut next, first) = segments
            .first()
            .ok_or_else(|| invalid("no archive segments"))?;
        let field = first
            .observables()
            .iter()
            .find(|o| o.name == name)
            .ok_or_else(|| invalid("unknown observable"))?;
        let mut merged = Self::online(block_size, vec![field.clone()], 1)?;
        for &(start, part) in segments {
            if start != next {
                return Err(invalid(format!(
                    "sample overlap or gap: expected {next}, got {start}"
                )));
            }
            next = next
                .checked_add(part.samples())
                .ok_or_else(|| invalid("sample index overflow"))?;
            if !part
                .observables()
                .iter()
                .any(|o| o.name == name && o.shape == field.shape)
            {
                return Err(invalid(format!("incompatible observable {name}")));
            }
            part.append_samples(name, &mut merged)?;
        }
        merged.estimate(name, tail)
    }

    fn append_samples(&self, name: &str, target: &mut Self) -> Result<()> {
        self.writable()?;
        if !self.retains_blocks() || self.blocks() != self.committed_blocks() {
            return Err(invalid("reblocking requires retained, committed blocks"));
        }
        let range = self.checkpoint.range(name)?;
        for index in 0..self.committed_blocks() {
            let block = self.read_block(index, name)?;
            for row in block.samples.chunks_exact(range.len()) {
                target.push_flat(row)?;
            }
        }
        for row in self.checkpoint.partial.chunks_exact(self.width) {
            target.push_flat(&row[range.clone()])?;
        }
        Ok(())
    }
}
