//! Fixed-length stochastic series expansion for positive operator catalogs.

use rand::{Rng, RngExt};

use crate::lattice::{BasisState, LatticeQmcError, LocalHilbertSpace, PositiveOperatorModel};

#[cfg(feature = "hdf5")]
mod checkpoint;

use super::model::validate_space;
use super::scattering::MatrixScattering;

/// A nonidentity operator in an SSE string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SseOperator {
    /// Term index in the model catalog.
    pub term: usize,
    /// Matrix-element index within the term.
    pub kind: usize,
}

/// Fixed production settings for the padded operator string and worm updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SseSettings {
    /// Number of padded slots. Increase it until the sampled order stays
    /// comfortably below this cutoff; the finite string truncates the series.
    pub cutoff: usize,
    /// Number of worm starts per sweep with at least one nonidentity.
    pub worms_per_sweep: usize,
    /// Maximum scatterings per worm. An unclosed worm is rolled back.
    pub max_worm_steps: usize,
}

impl SseSettings {
    /// Construct a fixed-length setting with eight attempts and a step limit
    /// proportional to the maximum number of occupied legs.
    pub fn new(cutoff: usize) -> Self {
        Self {
            cutoff,
            worms_per_sweep: 8,
            max_worm_steps: cutoff.saturating_mul(64).max(64),
        }
    }

    pub(super) fn validate(self) -> Result<(), LatticeQmcError> {
        for (field, value) in [
            ("cutoff", self.cutoff),
            ("worms_per_sweep", self.worms_per_sweep),
            ("max_worm_steps", self.max_worm_steps),
        ] {
            if value == 0 {
                return Err(LatticeQmcError::parameter(field, "must be positive"));
            }
        }
        Ok(())
    }
}

/// Occupation and update diagnostics for assessing an SSE run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SseDiagnostics {
    /// Maximum occupied order after any completed diagonal scan.
    pub max_order: usize,
    /// Number of diagonal scans ending with all slots occupied.
    pub saturated_sweeps: u64,
    /// Number of closed worms, including immediately reversed starts.
    pub closed_worms: u64,
    /// Number of worms rolled back at the configured step limit.
    pub aborted_worms: u64,
}

/// One padded SSE string and the product basis state at time zero.
#[derive(Debug, Clone, PartialEq)]
pub struct SseConfiguration {
    beta: f64,
    initial_states: Vec<BasisState>,
    slots: Vec<Option<SseOperator>>,
    order: usize,
}

impl SseConfiguration {
    /// Check an explicit string against the model and its periodic trace boundary.
    pub fn from_slots(
        model: &impl PositiveOperatorModel,
        beta: f64,
        initial_states: Vec<BasisState>,
        slots: Vec<Option<SseOperator>>,
    ) -> Result<Self, LatticeQmcError> {
        validate_beta(beta)?;
        if slots.is_empty() {
            return Err(LatticeQmcError::parameter("cutoff", "must be positive"));
        }
        let order = slots.iter().flatten().count();
        let configuration = Self {
            beta,
            initial_states,
            slots,
            order,
        };
        configuration.validate(model)?;
        Ok(configuration)
    }

    /// Inverse temperature.
    pub fn beta(&self) -> f64 {
        self.beta
    }

    /// Basis indices at the trace boundary before the first slot.
    pub fn initial_states(&self) -> &[BasisState] {
        &self.initial_states
    }

    /// Ordered operator string, with `None` for identities.
    pub fn slots(&self) -> &[Option<SseOperator>] {
        &self.slots
    }

    /// Number of nonidentity operators.
    pub fn order(&self) -> usize {
        self.order
    }

    /// Verify operator indices, state propagation, and trace closure.
    pub fn validate(&self, model: &impl PositiveOperatorModel) -> Result<(), LatticeQmcError> {
        validate_space(model.graph(), model.space())?;
        if self.initial_states.len() != model.graph().site_count() {
            return Err(invalid_configuration("unexpected number of initial states"));
        }
        for (site, &state) in self.initial_states.iter().enumerate() {
            model.space().validate_state(site, state)?;
        }
        let mut propagated = self.initial_states.clone();
        for (slot, operator) in self.slots.iter().enumerate() {
            let Some(operator) = operator else { continue };
            let term = model.terms().get(operator.term).ok_or_else(|| {
                invalid_configuration(format!("unknown term {} at slot {slot}", operator.term))
            })?;
            let vertex = term.kinds().get(operator.kind).ok_or_else(|| {
                invalid_configuration(format!("unknown matrix element at slot {slot}"))
            })?;
            for (local, &site) in term.sites().iter().enumerate() {
                let state = propagated.get_mut(site).ok_or_else(|| {
                    invalid_configuration(format!(
                        "site {site} at slot {slot} is outside the graph"
                    ))
                })?;
                if *state != vertex.state(2 * local) {
                    return Err(invalid_configuration(format!(
                        "slot {slot} has an inconsistent incoming state at site {site}"
                    )));
                }
                *state = vertex.state(2 * local + 1);
                model.space().validate_state(site, *state)?;
            }
        }
        if propagated != self.initial_states {
            return Err(invalid_configuration("operator string does not close"));
        }
        Ok(())
    }
}

/// A sign-free bond-matrix SSE chain, using uniformly proposed terms.
///
/// The fixed-length string of `M` slots samples weights
/// `β^n (M-n)!/M! × ∏ K_t[out,in]` with a periodic product state. A sweep
/// visits every slot for diagonal insertion/deletion, then updates the kinds
/// with directed loops on linked nonidentity legs.
pub struct SseBondMatrixSampler<M> {
    model: M,
    settings: SseSettings,
    configuration: SseConfiguration,
    scattering: Vec<MatrixScattering>,
    diagnostics: SseDiagnostics,
    propagated: Vec<BasisState>,
    links: Links,
    journal: Vec<(usize, usize)>,
}

impl<M: PositiveOperatorModel> SseBondMatrixSampler<M> {
    /// Start from an empty string and a uniform random product state.
    pub fn new<R: Rng + ?Sized>(
        model: M,
        beta: f64,
        settings: SseSettings,
        rng: &mut R,
    ) -> Result<Self, LatticeQmcError> {
        validate_beta(beta)?;
        settings.validate()?;
        validate_space(model.graph(), model.space())?;
        let initial_states: Vec<_> = (0..model.graph().site_count())
            .map(|site| rng.random_range(0..model.space().dimension(site)) as BasisState)
            .collect();
        let mut slots = Vec::new();
        slots.try_reserve_exact(settings.cutoff).map_err(|error| {
            LatticeQmcError::parameter("cutoff", format!("cannot allocate string: {error}"))
        })?;
        slots.resize(settings.cutoff, None);
        let scattering = compile_scattering(&model)?;
        let site_count = initial_states.len();
        Ok(Self {
            model,
            settings,
            configuration: SseConfiguration {
                beta,
                initial_states,
                slots,
                order: 0,
            },
            scattering,
            diagnostics: SseDiagnostics::default(),
            propagated: vec![0; site_count],
            links: Links::new(site_count),
            journal: Vec::new(),
        })
    }

    /// Compiled Hamiltonian and local basis.
    pub fn model(&self) -> &M {
        &self.model
    }

    /// Current padded operator string.
    pub fn configuration(&self) -> &SseConfiguration {
        &self.configuration
    }

    /// Settings used by this chain.
    pub fn settings(&self) -> SseSettings {
        self.settings
    }

    /// Occupation and update counters.
    pub fn diagnostics(&self) -> SseDiagnostics {
        self.diagnostics
    }

    /// Restore an explicit state for the same inverse temperature and cutoff.
    /// State validation completes before the current configuration is replaced.
    pub fn restore_configuration(
        &mut self,
        configuration: SseConfiguration,
    ) -> Result<(), LatticeQmcError> {
        if configuration.beta() != self.configuration.beta()
            || configuration.slots().len() != self.settings.cutoff
        {
            return Err(invalid_configuration(
                "state beta or cutoff differs from the sampler",
            ));
        }
        configuration.validate(&self.model)?;
        self.diagnostics.max_order = self.diagnostics.max_order.max(configuration.order());
        self.configuration = configuration;
        Ok(())
    }

    /// Instantaneous estimator of total energy `C - n/β`.
    pub fn energy(&self) -> f64 {
        self.model.constant_shift() - self.configuration.order as f64 / self.configuration.beta
    }

    /// Perform one full diagonal scan, a worm block and free-site updates.
    pub fn sweep<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        self.sweep_with_bias(rng, None);
    }

    pub(super) fn sweep_with_bias<R: Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        bias: Option<&mut super::wang_landau::OrderBias>,
    ) {
        self.diagonal_update(rng, bias);
        self.diagnostics.max_order = self.diagnostics.max_order.max(self.configuration.order);
        self.diagnostics.saturated_sweeps +=
            u64::from(self.configuration.order == self.settings.cutoff);
        self.links.build(&self.configuration, &self.model);
        if !self.links.legs.is_empty() {
            for _ in 0..self.settings.worms_per_sweep {
                self.worm(rng);
            }
        }
        for (site, first) in self.links.first.iter().enumerate() {
            self.configuration.initial_states[site] = if let Some(leg) = first {
                self.leg_state(*leg)
            } else {
                rng.random_range(0..self.model.space().dimension(site)) as BasisState
            };
        }
    }

    fn diagonal_update<R: Rng + ?Sized>(
        &mut self,
        rng: &mut R,
        mut bias: Option<&mut super::wang_landau::OrderBias>,
    ) {
        let terms = self.model.terms();
        if terms.is_empty() {
            return;
        }
        self.propagated
            .copy_from_slice(self.configuration.initial_states());
        let configuration = &mut self.configuration;
        let cutoff = configuration.slots.len();
        let beta = configuration.beta;
        for slot in &mut configuration.slots {
            if let Some(operator) = slot {
                let term = &terms[operator.term];
                let vertex = term.kind(operator.kind);
                if vertex.is_diagonal() {
                    let empty_in_reverse = cutoff - configuration.order + 1;
                    let ratio =
                        insertion_ratio(beta, terms.len(), vertex.weight(), empty_in_reverse);
                    if rng.random::<f64>()
                        < bias.as_ref().map_or_else(
                            || ratio.recip(),
                            |b| b.ratio(configuration.order, configuration.order - 1, -ratio.ln()),
                        )
                    {
                        *slot = None;
                        configuration.order -= 1;
                    }
                } else {
                    for (local, &site) in term.sites().iter().enumerate() {
                        self.propagated[site] = vertex.state(2 * local + 1);
                    }
                }
            } else {
                let term_id = rng.random_range(0..terms.len());
                let term = &terms[term_id];
                let mut states = [0; 2];
                for (local, &site) in term.sites().iter().enumerate() {
                    states[local] = self.propagated[site];
                }
                if let Some(kind) = term.diagonal_kind(&states[..term.sites().len()]) {
                    let ratio = insertion_ratio(
                        beta,
                        terms.len(),
                        term.kind(kind).weight(),
                        cutoff - configuration.order,
                    );
                    if rng.random::<f64>()
                        < bias.as_ref().map_or_else(
                            || ratio,
                            |b| b.ratio(configuration.order, configuration.order + 1, ratio.ln()),
                        )
                    {
                        *slot = Some(SseOperator {
                            term: term_id,
                            kind,
                        });
                        configuration.order += 1;
                    }
                }
            }
            if let Some(b) = bias.as_deref_mut() {
                b.visit(configuration.order);
            }
        }
    }

    fn leg_state(&self, leg: usize) -> BasisState {
        let leg = &self.links.legs[leg];
        let operator = self.configuration.slots[leg.slot].expect("linked operator");
        self.model
            .term(operator.term)
            .kind(operator.kind)
            .state(leg.local)
    }

    fn worm<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        let start = rng.random_range(0..self.links.legs.len());
        let start_dimension = self.links.legs[start].dimension;
        let start_shift = rng.random_range(1..start_dimension);
        let mut current = start;
        let mut shift = start_shift;
        self.journal.clear();
        for _ in 0..self.settings.max_worm_steps {
            let leg = &self.links.legs[current];
            let operator = self.configuration.slots[leg.slot]
                .as_mut()
                .expect("linked operator");
            let vertex = self.model.term(operator.term).kind(operator.kind);
            let requested =
                ((usize::from(vertex.state(leg.local)) + shift) % leg.dimension) as BasisState;
            let exit =
                self.scattering[operator.term].sample(vertex.legs(), leg.local, requested, rng);
            let exit_global = current - leg.local + exit.leg;
            let exit_dimension = self.links.legs[exit_global].dimension;
            let intermediate = if exit.leg == leg.local {
                requested
            } else {
                vertex.state(exit.leg)
            };
            shift = (usize::from(exit.state) + exit_dimension - usize::from(intermediate))
                % exit_dimension;
            self.journal.push((leg.slot, operator.kind));
            operator.kind = exit.kind;

            // A worm can close at the starting leg before crossing its link,
            // or after crossing back into it. Match the worm action as well
            // as the endpoint. Winding and repeated visits are allowed.
            current = self.links.legs[exit_global].partner;
            if (exit_global == start && shift == start_dimension - start_shift)
                || (current == start && shift == start_shift)
            {
                self.diagnostics.closed_worms += 1;
                return;
            }
        }
        for &(slot, kind) in self.journal.iter().rev() {
            self.configuration.slots[slot]
                .as_mut()
                .expect("linked operator")
                .kind = kind;
        }
        self.diagnostics.aborted_worms += 1;
    }
}

fn validate_beta(beta: f64) -> Result<(), LatticeQmcError> {
    if !beta.is_finite() || beta <= 0.0 {
        return Err(LatticeQmcError::parameter(
            "beta",
            "must be finite and positive",
        ));
    }
    Ok(())
}

fn invalid_configuration(reason: impl Into<String>) -> LatticeQmcError {
    LatticeQmcError::InvalidConfiguration(format!("SSE: {}", reason.into()))
}

fn compile_scattering(
    model: &impl PositiveOperatorModel,
) -> Result<Vec<MatrixScattering>, LatticeQmcError> {
    if !model.constant_shift().is_finite() {
        return Err(LatticeQmcError::InvalidModel(
            "constant SSE shift must be finite".into(),
        ));
    }
    model
        .terms()
        .iter()
        .map(|term| {
            if term
                .sites()
                .iter()
                .any(|&site| site >= model.graph().site_count())
                || matches!(term.sites(), [left, right] if left == right)
            {
                return Err(LatticeQmcError::InvalidModel(format!(
                    "invalid SSE sites in `{}`",
                    term.label()
                )));
            }
            let dimensions: Vec<_> = term
                .sites()
                .iter()
                .map(|&site| model.space().dimension(site))
                .collect();
            for vertex in term.kinds() {
                let mut reversed = [0; 4];
                for (local, pair) in vertex.legs().as_chunks::<2>().0.iter().enumerate() {
                    if pair
                        .iter()
                        .any(|&state| usize::from(state) >= dimensions[local])
                    {
                        return Err(LatticeQmcError::InvalidModel(format!(
                            "SSE leg outside the local dimension in `{}`",
                            term.label()
                        )));
                    }
                    reversed[2 * local] = pair[1];
                    reversed[2 * local + 1] = pair[0];
                }
                if term
                    .kind_for_legs(&reversed[..vertex.legs().len()])
                    .is_none_or(|id| term.kind(id).weight() != vertex.weight())
                {
                    return Err(LatticeQmcError::InvalidModel(format!(
                        "SSE needs real symmetric matrix elements in `{}`",
                        term.label()
                    )));
                }
            }
            MatrixScattering::new(term, &dimensions)
        })
        .collect()
}

/// Insertion MH ratio with a uniform matrix-term proposal. The inverse
/// deletion has one extra empty slot and uses precisely the same ratio.
/// See Julia SSE `src/sse.jl:137–191`.
fn insertion_ratio(beta: f64, terms: usize, weight: f64, empty_slots: usize) -> f64 {
    let thermal_weight = beta * weight;
    if thermal_weight.is_normal() {
        thermal_weight * (terms as f64 / empty_slots as f64)
    } else {
        // Avoid premature overflow/underflow when combining extreme inputs.
        (beta.ln() + weight.ln() + (terms as f64).ln() - (empty_slots as f64).ln()).exp()
    }
}

struct LinkedLeg {
    slot: usize,
    local: usize,
    partner: usize,
    dimension: usize,
}

struct Links {
    legs: Vec<LinkedLeg>,
    first: Vec<Option<usize>>,
    last: Vec<Option<usize>>,
}

impl Links {
    fn new(sites: usize) -> Self {
        Self {
            legs: Vec::new(),
            first: vec![None; sites],
            last: vec![None; sites],
        }
    }

    fn build(&mut self, configuration: &SseConfiguration, model: &impl PositiveOperatorModel) {
        self.legs.clear();
        self.first.fill(None);
        self.last.fill(None);
        for (slot, operator) in configuration.slots.iter().enumerate() {
            let Some(operator) = operator else { continue };
            for (local, &site) in model.term(operator.term).sites().iter().enumerate() {
                let incoming = self.legs.len();
                let outgoing = incoming + 1;
                let dimension = model.space().dimension(site);
                self.legs.push(LinkedLeg {
                    slot,
                    local: 2 * local,
                    partner: incoming,
                    dimension,
                });
                self.legs.push(LinkedLeg {
                    slot,
                    local: 2 * local + 1,
                    partner: outgoing,
                    dimension,
                });
                if let Some(previous) = self.last[site].replace(outgoing) {
                    self.legs[previous].partner = incoming;
                    self.legs[incoming].partner = previous;
                } else {
                    self.first[site] = Some(incoming);
                }
            }
        }
        for (&first, &last) in self.first.iter().zip(&self.last) {
            if let (Some(first), Some(last)) = (first, last) {
                self.legs[first].partner = last;
                self.legs[last].partner = first;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insertion_and_removal_balance_at_the_cutoff_and_empty_boundaries() {
        let cutoff = 9;
        let terms = 3;
        let beta = 2.0;
        for order in [0, 3, cutoff - 1] {
            for weight in [0.1, 2.0, 10.0] {
                let empty = cutoff - order;
                let accept_add = insertion_ratio(beta, terms, weight, empty).min(1.0);
                let accept_remove = insertion_ratio(beta, terms, weight, empty).recip().min(1.0);
                let exact_weight_ratio = beta * weight / empty as f64;
                let forward_flow = accept_add / terms as f64;
                let reverse_flow = exact_weight_ratio * accept_remove;
                assert!((forward_flow - reverse_flow).abs() < 4.0e-16);
            }
        }
    }
}
