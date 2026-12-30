//! Independent Ising flips on a resident CSR backend.

use super::graph::CsrLattice;
use super::models::IsingModel;
use super::state::System;
use crate::core::cache::EnergyPatch;
use carlo_rs::compute::resident::{ResidentBackend, ResidentSession, Slot};
use carlo_rs::compute::sparse::CsrView;
use carlo_rs::compute::ComputeError::{InvalidInput, NonFinite, ShapeOverflow};
use carlo_rs::compute::{ComputeContext, ComputeError};

impl CsrLattice {
    /// Two-color each component starting with its lowest site in the first group.
    /// Groups are in site order; an edgeless graph has just one nonempty group.
    pub fn bipartite_sublattices(&self) -> Result<Vec<Vec<usize>>, ComputeError> {
        self.validate().map_err(ComputeError::Execution)?;
        let mut colors = vec![None; self.n_sites];
        let mut stack = Vec::new();
        for root in 0..self.n_sites {
            if colors[root].is_some() {
                continue;
            }
            colors[root] = Some(false);
            stack.push((root, false));
            while let Some((site, color)) = stack.pop() {
                for &other in self.neighbors(site) {
                    match colors[other] {
                        Some(c) if c == color => return Err(InvalidInput("non-bipartite lattice")),
                        Some(_) => {}
                        None => {
                            colors[other] = Some(!color);
                            stack.push((other, !color));
                        }
                    }
                }
            }
        }
        let mut groups = vec![Vec::new(), Vec::new()];
        for (site, color) in colors.into_iter().enumerate() {
            groups[usize::from(color == Some(true))].push(site);
        }
        groups.retain(|sites| !sites.is_empty());
        Ok(groups)
    }
}

impl System {
    /// Physical single-flip ΔE in the supplied independent set's order, without sampling.
    /// Rejects empty groups, duplicate sites, self-loops and intra-group edges.
    pub fn ising_flip_deltas_with_backend(
        &self,
        ctx: &ComputeContext,
        backend: ResidentBackend,
        model: &IsingModel,
        sites: &[usize],
    ) -> Result<Vec<EnergyPatch>, ComputeError> {
        let mut batch = IsingBatch::new(ctx, backend, self, model, &[sites], false)?;
        batch.evaluate(&self.spins, sites)
    }
}

/// One session and spin slot for the entire sweep. Only the current color's
/// rows are packed, so each incidence is processed once across a partition.
pub(crate) struct IsingBatch<'a> {
    ctx: &'a ComputeContext,
    lattice: &'a CsrLattice,
    j: f64,
    unit: bool,
    session: ResidentSession,
    input: Slot,
}

impl<'a> IsingBatch<'a> {
    pub(crate) fn new(
        ctx: &'a ComputeContext,
        backend: ResidentBackend,
        system: &'a System,
        model: &IsingModel,
        groups: &[&[usize]],
        full_sweep: bool,
    ) -> Result<Self, ComputeError> {
        if !model.j.is_finite() {
            return Err(NonFinite("Ising coupling"));
        }
        let lattice = &system.lattice;
        let n = lattice.n_sites;
        {
            // CsrLattice::validate counts incidences and both endpoints per edge.
            let _counts = ctx.reserve::<[usize; 3]>(lattice.edges.len())?;
            system.validate(model).map_err(ComputeError::Execution)?;
        }
        if groups.is_empty() {
            return Err(InvalidInput("empty Ising coloring"));
        }
        let unit = lattice
            .edges
            .iter()
            .all(|edge| model.j * edge.weight == 1.0);
        let _colors = ctx.reserve::<usize>(n)?;
        let mut colors = vec![usize::MAX; n];
        let mut capacity = 0;
        for (color, &sites) in groups.iter().enumerate() {
            if sites.is_empty() {
                return Err(InvalidInput("empty Ising sublattice"));
            }
            let mut entries = 0usize;
            for &site in sites {
                if site >= n {
                    return Err(InvalidInput("Ising site out of range"));
                }
                if colors[site] != usize::MAX {
                    return Err(InvalidInput("repeated Ising site"));
                }
                colors[site] = color;
                entries += lattice.degree(site);
            }
            // Spin vector, CSR columns and values, row offsets and result.
            // Even a split row uses at most one output per incidence (one for isolates).
            let weights = if unit { 0 } else { entries };
            let rows = sites.len().checked_add(weights).ok_or(ShapeOverflow)?;
            let words = rows
                .checked_mul(2)
                .and_then(|v| v.checked_add(entries))
                .and_then(|v| v.checked_add(weights))
                .and_then(|v| v.checked_add(n + 1))
                .ok_or(ShapeOverflow)?;
            capacity = capacity.max(words);
        }
        if full_sweep && colors.contains(&usize::MAX) {
            return Err(InvalidInput("incomplete Ising coloring"));
        }
        for edge in &lattice.edges {
            let color = colors[edge.source];
            if edge.source == edge.target {
                return Err(InvalidInput("self-loop in Ising lattice"));
            }
            if color != usize::MAX && color == colors[edge.target] {
                return Err(InvalidInput("adjacent sites in Ising sublattice"));
            }
            if !(model.j * edge.weight).is_finite() {
                return Err(NonFinite("Ising bond coupling"));
            }
        }
        drop(colors);
        drop(_colors);
        let mut session = ctx.resident(backend, capacity)?;
        let input = session.allocate(n)?;
        Ok(Self {
            ctx,
            lattice,
            j: model.j,
            unit,
            session,
            input,
        })
    }

    pub(crate) fn evaluate(
        &mut self,
        spins: &[f64],
        sites: &[usize],
    ) -> Result<Vec<EnergyPatch>, ComputeError> {
        let entries: usize = sites.iter().map(|&s| self.lattice.degree(s)).sum();
        let weights = if self.unit { 0 } else { entries };
        let max_rows = weights + sites.len();
        let _columns = self.ctx.reserve::<usize>(entries)?;
        let _values = self.ctx.reserve::<f64>(weights)?;
        let _offsets = self.ctx.reserve::<usize>(max_rows + 1)?;
        let _ends = self.ctx.reserve::<usize>(sites.len())?;
        let mut columns = Vec::with_capacity(entries);
        let mut values = Vec::with_capacity(weights);
        let mut offsets = Vec::with_capacity(max_rows + 1);
        let mut ends = Vec::with_capacity(sites.len());
        offsets.push(0);
        for &site in sites {
            if self.unit {
                columns.extend_from_slice(self.lattice.neighbors(site));
                offsets.push(columns.len());
                ends.push(offsets.len() - 1);
                continue;
            }
            let start = values.len();
            for (neighbor, edge) in self.lattice.incidences(site) {
                columns.push(neighbor);
                values.push(self.j * self.lattice.edges[edge].weight);
            }
            // SpMV compensates roundoff; Hamiltonian::local_energy does not.
            // Preserve its left fold by returning separate terms for uncertain
            // rows. The first two terms need only a single rounded addition.
            if !exact_row(&values[start..]) {
                offsets.extend(start + 2..values.len());
            }
            offsets.push(values.len());
            ends.push(offsets.len() - 1);
        }
        let rows = offsets.len() - 1;
        let matrix = if self.unit {
            self.session
                .upload_neighbors(&offsets, &columns, spins.len())?
        } else {
            let view = CsrView::new(rows, spins.len(), &offsets, &columns, &values)?;
            self.session.upload_csr(&view)?
        };
        let output = self.session.allocate(rows)?;
        self.session.upload(self.input, spins)?;
        self.session.spmv(output, &matrix, self.input)?;
        let _readback = self.ctx.reserve::<f64>(rows)?;
        let fields = self.session.download(output)?;
        self.session.release(output)?;
        self.session.release_csr(matrix)?;

        let _patches = self.ctx.reserve::<EnergyPatch>(sites.len())?;
        let mut patches = Vec::with_capacity(sites.len());
        let mut start = 0;
        for (&site, end) in sites.iter().zip(ends) {
            let field = fields[start..end].iter().fold(0.0, |sum, term| sum + term);
            start = end;
            let delta_energy = if field == 0.0 {
                0.0
            } else {
                2.0 * spins[site] * field
            };
            if !delta_energy.is_finite() {
                return Err(NonFinite("Ising flip delta energy"));
            }
            patches.push(EnergyPatch { delta_energy });
        }
        Ok(patches)
    }
}

// Sufficient (not necessary): all signed prefix sums on this binary grid
// fit in the 53-bit significand. Covers unit and common fractional bonds.
fn exact_row(values: &[f64]) -> bool {
    if values.len() <= 2 {
        return true;
    }
    let limit = ((1_u64 << 53) / values.len() as u64) as f64;
    values.iter().all(|&value| {
        let ticks = value * (1_u64 << 24) as f64;
        ticks.abs() <= limit && ticks.fract() == 0.0
    })
}
