//! Independent Ising flips on a resident CSR backend.

use super::graph::CsrLattice;
use super::models::IsingModel;
use super::state::System;
use crate::core::cache::EnergyPatch;
use carlo_rs::compute::resident::{
    ResidentBackend, ResidentCsr, ResidentSession, ResidentStats, Slot,
};
use carlo_rs::compute::sparse::CsrView;
use carlo_rs::compute::ComputeError::{InvalidInput, NonFinite, ShapeOverflow};
use carlo_rs::compute::{Buffer, ComputeContext, ComputeError, MemoryReservation};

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
        batch.evaluate(0, &self.spins)?;
        Ok(batch.patches.into_vec())
    }
}

#[derive(Debug)]
pub(crate) struct IsingBatch {
    session: ResidentSession,
    colors: Vec<Color>,
    patches: Buffer<EnergyPatch>,
    _colors: MemoryReservation,
    _readback: MemoryReservation,
}

#[derive(Debug)]
struct Color {
    sites: Buffer<usize>,
    ends: Buffer<usize>,
    sources: Buffer<usize>,
    mirror: Buffer<f64>,
    valid: bool,
    matrix: ResidentCsr,
    input: Slot,
    output: Slot,
}

struct Layout {
    entries: usize,
    weights: usize,
    columns: usize,
    rows: usize,
    ends: Buffer<usize>,
}

impl IsingBatch {
    /// Validate on the host and return the color table for reuse during setup.
    pub(crate) fn validate_inputs(
        ctx: &ComputeContext,
        system: &System,
        model: &IsingModel,
        groups: &[&[usize]],
        full_sweep: bool,
    ) -> Result<Buffer<usize>, ComputeError> {
        if !model.j.is_finite() {
            return Err(NonFinite("Ising coupling"));
        }
        let lattice = &system.lattice;
        let n = lattice.n_sites;
        {
            // CsrLattice::validate counts incidences and both endpoints per edge.
            let _counts = ctx.reserve::<[usize; 3]>(lattice.edges.len())?;
            system
                .validate(model)
                .map_err(|_| InvalidInput("invalid Ising system"))?;
        }
        if groups.is_empty() {
            return Err(InvalidInput("empty Ising coloring"));
        }
        if groups.len() > n {
            return Err(InvalidInput("too many Ising sublattices"));
        }
        let mut indices = ctx.filled_buffer(&[n], usize::MAX)?;
        let colors = indices.as_mut_slice();
        for (color, &sites) in groups.iter().enumerate() {
            if sites.is_empty() {
                return Err(InvalidInput("empty Ising sublattice"));
            }
            for &site in sites {
                if site >= n {
                    return Err(InvalidInput("Ising site out of range"));
                }
                if colors[site] != usize::MAX {
                    return Err(InvalidInput("repeated Ising site"));
                }
                colors[site] = color;
            }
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
        Ok(indices)
    }

    pub(crate) fn new(
        ctx: &ComputeContext,
        backend: ResidentBackend,
        system: &System,
        model: &IsingModel,
        groups: &[&[usize]],
        full_sweep: bool,
    ) -> Result<Self, ComputeError> {
        let mut indices = Self::validate_inputs(ctx, system, model, groups, full_sweep)?;
        let lattice = &system.lattice;
        // Reuse the color table first for distinct-source counts, then as
        // a sparse map from global site to color-local column.
        let map = indices.as_mut_slice();
        map.fill(usize::MAX);
        let _layouts = ctx.reserve::<Layout>(groups.len())?;
        let mut layouts = Vec::with_capacity(groups.len());
        let mut capacity = 0usize;
        let mut max_sites = 0;
        let mut max_rows = 0;
        for (color, &sites) in groups.iter().enumerate() {
            let layout = Layout::new(ctx, lattice, model.j, sites, color, map)?;
            capacity = capacity.checked_add(layout.words()?).ok_or(ShapeOverflow)?;
            max_sites = max_sites.max(sites.len());
            max_rows = max_rows.max(layout.rows);
            layouts.push(layout);
        }
        let mut session = ctx.resident(backend, capacity)?;
        let _colors = ctx.reserve::<Color>(groups.len())?;
        let mut colors = Vec::with_capacity(groups.len());
        map.fill(usize::MAX);
        for (&sites, layout) in groups.iter().zip(layouts) {
            colors.push(layout.upload(ctx, &mut session, lattice, model.j, sites, map)?);
        }
        Ok(Self {
            session,
            colors,
            patches: ctx.filled_buffer(&[max_sites], EnergyPatch::default())?,
            _colors,
            _readback: ctx.reserve::<f64>(max_rows)?,
        })
    }

    pub(crate) fn stats(&self) -> ResidentStats {
        self.session.stats()
    }

    pub(crate) fn color_count(&self) -> usize {
        self.colors.len()
    }

    pub(crate) fn evaluate(
        &mut self,
        color: usize,
        spins: &[f64],
    ) -> Result<(&[usize], &[EnergyPatch]), ComputeError> {
        let color = &mut self.colors[color];
        let mirror = color.mirror.as_mut_slice();
        let mut changed = !color.valid;
        for (value, &site) in mirror.iter_mut().zip(color.sources.as_slice()) {
            changed |= *value != spins[site];
            *value = spins[site];
        }
        if changed {
            // Even after a failed sweep the mirror represents the last actual
            // upload, not the committed chain. Never trust a failed transfer.
            color.valid = false;
            self.session.upload(color.input, mirror)?;
            color.valid = true;
        }
        self.session
            .spmv(color.output, &color.matrix, color.input)?;
        let fields = self.session.download(color.output)?;
        let sites = color.sites.as_slice();
        let patches = &mut self.patches.as_mut_slice()[..sites.len()];
        let mut start = 0;
        let rows = sites.iter().zip(color.ends.as_slice());
        for ((&site, &end), patch) in rows.zip(patches.iter_mut()) {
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
            patch.delta_energy = delta_energy;
        }
        Ok((sites, patches))
    }
}

impl Layout {
    fn new(
        ctx: &ComputeContext,
        lattice: &CsrLattice,
        j: f64,
        sites: &[usize],
        color: usize,
        map: &mut [usize],
    ) -> Result<Self, ComputeError> {
        let mut ends = ctx.filled_buffer(&[sites.len()], 0usize)?;
        let mut entries = 0;
        let mut columns = 0;
        let mut rows = 0;
        let mut unit = true;
        for (&site, end) in sites.iter().zip(ends.as_mut_slice()) {
            entries += lattice.degree(site);
            for (neighbor, edge) in lattice.incidences(site) {
                unit &= j * lattice.edges[edge].weight == 1.0;
                if map[neighbor] != color {
                    map[neighbor] = color;
                    columns += 1;
                }
            }
            rows += if unit { 1 } else { row_count(lattice, site, j) };
            *end = rows;
        }
        Ok(Self {
            entries,
            weights: if unit { 0 } else { entries },
            columns,
            rows,
            ends,
        })
    }

    fn words(&self) -> Result<usize, ComputeError> {
        // CSR offsets, columns, optional weights, input and output.
        self.rows
            .checked_add(1)
            .and_then(|v| v.checked_add(self.entries))
            .and_then(|v| v.checked_add(self.weights))
            .and_then(|v| v.checked_add(self.columns.max(1)))
            .and_then(|v| v.checked_add(self.rows))
            .ok_or(ShapeOverflow)
    }

    fn upload(
        self,
        ctx: &ComputeContext,
        session: &mut ResidentSession,
        lattice: &CsrLattice,
        j: f64,
        sites: &[usize],
        map: &mut [usize],
    ) -> Result<Color, ComputeError> {
        let _columns = ctx.reserve::<usize>(self.entries)?;
        let _values = ctx.reserve::<f64>(self.weights)?;
        let _offsets = ctx.reserve::<usize>(self.rows + 1)?;
        let mut columns = Vec::with_capacity(self.entries);
        let mut values = Vec::with_capacity(self.weights);
        let mut offsets = Vec::with_capacity(self.rows + 1);
        let mut sources = ctx.filled_buffer(&[self.columns], 0usize)?;
        let mut next = 0;
        offsets.push(0);
        for (&site, &end) in sites.iter().zip(self.ends.as_slice()) {
            let start = columns.len();
            for (neighbor, edge) in lattice.incidences(site) {
                if map[neighbor] == usize::MAX {
                    map[neighbor] = next;
                    sources.as_mut_slice()[next] = neighbor;
                    next += 1;
                }
                columns.push(map[neighbor]);
                if self.weights != 0 {
                    values.push(j * lattice.edges[edge].weight);
                }
            }
            if end > offsets.len() {
                offsets.extend(start + 2..columns.len());
            }
            offsets.push(columns.len());
        }
        for &source in sources.as_slice() {
            map[source] = usize::MAX;
        }
        // Carlo requires a nonempty input even for all-isolated rows.
        let width = self.columns.max(1);
        let matrix = if self.weights == 0 {
            session.upload_neighbors(&offsets, &columns, width)?
        } else {
            let view = CsrView::new(self.rows, width, &offsets, &columns, &values)?;
            session.upload_csr(&view)?
        };
        let mut order = ctx.filled_buffer(&[sites.len()], 0usize)?;
        order.as_mut_slice().copy_from_slice(sites);
        Ok(Color {
            sites: order,
            ends: self.ends,
            sources,
            mirror: ctx.filled_buffer(&[width], 0.0)?,
            valid: false,
            matrix,
            input: session.allocate(width)?,
            output: session.allocate(self.rows)?,
        })
    }
}

// SpMV compensates roundoff, but local_energy folds left. Combine only the
// first two terms unless every signed prefix fits on a 53-bit binary grid.
fn row_count(lattice: &CsrLattice, site: usize, j: f64) -> usize {
    let edges = lattice.edge_ids(site);
    if edges.len() <= 2 {
        return 1;
    }
    let limit = ((1_u64 << 53) / edges.len() as u64) as f64;
    let exact = edges.iter().all(|&edge| {
        let ticks = j * lattice.edges[edge].weight * (1_u64 << 24) as f64;
        ticks.abs() <= limit && ticks.fract() == 0.0
    });
    if exact {
        1
    } else {
        edges.len() - 1
    }
}
