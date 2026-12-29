//! Versioned Carlo model payload. Links, journal and propagated states are scratch.
use super::*;
use serde_json::{json, Value};

type Snapshot = (
    Value,
    Vec<BasisState>,
    Vec<Option<(usize, usize)>>,
    (usize, u64, u64, u64),
);
fn corrupt(reason: impl ToString) -> LatticeQmcError {
    LatticeQmcError::InvalidConfiguration(reason.to_string())
}

impl<M: PositiveOperatorModel> SseBondMatrixSampler<M> {
    // Compare the ordered, compiled physics, not just the model's display name.
    // Store floating point bits to avoid decimal round-trip tolerances.
    fn identity(&self) -> Value {
        let m = &self.model;
        let sites: Vec<_> = (0..m.graph().site_count())
            .map(|i| {
                (0..m.space().dimension(i))
                    .map(|s| m.site_magnetization(i, s as BasisState).to_bits())
                    .collect::<Vec<_>>()
            })
            .collect();
        let terms: Vec<_> = m
            .terms()
            .iter()
            .map(|term| {
                let kinds: Vec<_> = term
                    .kinds()
                    .iter()
                    .map(|kind| (kind.legs(), kind.weight().to_bits()))
                    .collect();
                (term.sites(), term.shift().to_bits(), kinds)
            })
            .collect();
        json!([
            m.name(),
            sites,
            terms,
            m.constant_shift().to_bits(),
            self.configuration.beta.to_bits(),
            self.settings.cutoff,
            self.settings.worms_per_sweep,
            self.settings.max_worm_steps
        ])
    }
    pub(in crate::lattice::sse_bond_matrix) fn checkpoint_bytes(
        &self,
    ) -> Result<Vec<u8>, LatticeQmcError> {
        let slots: Vec<_> = self
            .configuration
            .slots
            .iter()
            .map(|slot| slot.map(|op| (op.term, op.kind)))
            .collect();
        let d = self.diagnostics;
        serde_json::to_vec(&(
            self.identity(),
            self.configuration.initial_states(),
            slots,
            (
                d.max_order,
                d.saturated_sweeps,
                d.closed_worms,
                d.aborted_worms,
            ),
        ))
        .map_err(corrupt)
    }
    pub(in crate::lattice::sse_bond_matrix) fn restore_checkpoint_bytes(
        &mut self,
        bytes: &[u8],
    ) -> Result<(), LatticeQmcError> {
        let (identity, states, slots, counters): Snapshot =
            serde_json::from_slice(bytes).map_err(corrupt)?;
        let (max_order, saturated_sweeps, closed_worms, aborted_worms) = counters;
        if identity != self.identity() || slots.len() != self.settings.cutoff {
            return Err(corrupt("incompatible SSE model, beta or settings"));
        }
        let slots = slots
            .into_iter()
            .map(|slot| slot.map(|(term, kind)| SseOperator { term, kind }))
            .collect();
        let configuration =
            SseConfiguration::from_slots(&self.model, self.configuration.beta, states, slots)
                .map_err(corrupt)?;
        if !(configuration.order..=self.settings.cutoff).contains(&max_order)
            || (saturated_sweeps > 0 && max_order != self.settings.cutoff)
        {
            return Err(corrupt("inconsistent SSE order diagnostics"));
        }
        self.configuration = configuration;
        self.diagnostics = SseDiagnostics {
            max_order,
            saturated_sweeps,
            closed_worms,
            aborted_worms,
        };
        Ok(())
    }
}
