use carlo_rs::compute::resident::ResidentBackend;
use carlo_rs::compute::{ComputeContext, ComputeError};

use super::components::{crosses, record_component, validate_domains};
use crate::percolation::{
    AnalysisError, BoundaryQuery, ComponentSummary, EdgeActivity, StaticConfiguration,
    VertexActivity,
};
use crate::UndirectedGraphView;

/// One ordered summary and its boundary outcomes, or a configuration-local error.
pub type ConfigurationAnalysis = Result<(ComponentSummary, Vec<bool>), AnalysisError>;

/// Analyze pre-sampled site, bond or mixed configurations on one undirected graph.
/// Both activity masks are used as supplied: site laws open every physical edge,
/// and bond laws activate every vertex, including isolates. Connectivity runs on
/// `backend`; exact cluster statistics and boundary queries run on the host.
/// Winding requires embedding data; use [`crate::percolation::analyze_winding`].
///
/// Domain errors stay at their input indices. Compute failures abort the batch
/// without changing backends. No sampling or reordering of queries is performed.
pub fn analyze_configurations_with_backend<G: UndirectedGraphView>(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    graph: &G,
    configurations: &[StaticConfiguration],
    queries: &[BoundaryQuery],
) -> Result<Vec<ConfigurationAnalysis>, ComputeError> {
    let vertices = graph.vertex_count();
    let edges = graph.edge_count();
    let _output = ctx.reserve::<ConfigurationAnalysis>(configurations.len())?;
    let mut results = Vec::new();
    results
        .try_reserve_exact(configurations.len())
        .map_err(|error| ComputeError::Execution(error.to_string()))?;
    for config in configurations {
        results.push(
            validate_domains(vertices, edges, config, config, queries)
                .map(|()| (ComponentSummary::EMPTY, Vec::new())),
        );
    }
    let count = results.iter().filter(|result| result.is_ok()).count();
    if count == 0 {
        return Ok(results);
    }
    let _outcomes = ctx.reserve::<bool>(
        count
            .checked_mul(queries.len())
            .ok_or(ComputeError::ShapeOverflow)?,
    )?;
    let mut indices = ctx.filled_buffer(&[count], 0usize)?;
    let valid = results
        .iter()
        .enumerate()
        .filter(|(_, result)| result.is_ok());
    for (slot, (index, _)) in indices.as_mut_slice().iter_mut().zip(valid) {
        *slot = index;
    }
    let indices = indices.as_slice();
    let mut stamps = ctx.filled_buffer(&[if queries.is_empty() { 0 } else { vertices }], 0u64)?;
    analyze_rows(
        ctx,
        backend,
        graph,
        count,
        |row, sites, bonds| {
            let config = &configurations[indices[row]];
            for (site, vertex) in sites.iter_mut().zip(graph.vertex_ids()) {
                *site = config.vertex_active(vertex);
            }
            for (index, bond) in bonds.iter_mut().enumerate() {
                *bond =
                    config.edge_active(graph.edge_id(index).expect("dense physical edge index"));
            }
        },
        |row, summary, labels| {
            let stamps = stamps.as_mut_slice();
            stamps.fill(0);
            let outcomes = queries
                .iter()
                .enumerate()
                .map(|(index, query)| {
                    crosses(query, stamps, index as u64 + 1, |i| {
                        (labels[i] != vertices).then_some(labels[i])
                    })
                })
                .collect();
            results[indices[row]] = Ok((summary, outcomes));
        },
    )?;
    Ok(results)
}

// Packing is deterministic and may be retried with fewer rows under a tight
// budget. Only completed batches are emitted, once, in ascending row order.
pub(in crate::percolation) fn analyze_rows<G: UndirectedGraphView>(
    ctx: &ComputeContext,
    backend: ResidentBackend,
    graph: &G,
    rows: usize,
    pack: impl Fn(usize, &mut [bool], &mut [bool]),
    mut emit: impl FnMut(usize, ComponentSummary, &[usize]),
) -> Result<(), ComputeError> {
    let vertices = graph.vertex_count();
    if vertices == 0 {
        // A flat zero-width site mask cannot encode the number of rows.
        for row in 0..rows {
            emit(row, ComponentSummary::EMPTY, &[]);
        }
        return Ok(());
    }
    let mut edges = ctx.filled_buffer(&[graph.edge_count()], (0usize, 0usize))?;
    for (index, pair) in edges.as_mut_slice().iter_mut().enumerate() {
        let edge = graph.edge_id(index).expect("dense physical edge index");
        let [left, right] = graph.edge_endpoints(edge);
        *pair = (left.index(), right.index());
    }
    let edges = edges.as_slice();
    let mut sizes = ctx.filled_buffer(&[vertices], 0usize)?;
    let sizes = sizes.as_mut_slice();
    // Limit staging by the masks and readback. Backend-specific scratch can
    // lower this bound further, so still retry smaller batches on rejection.
    let available = ctx
        .memory_limit_bytes()
        .saturating_sub(ctx.reserved_bytes());
    let row_bytes = vertices
        .checked_mul(std::mem::size_of::<usize>() + 1)
        .and_then(|bytes| bytes.checked_add(edges.len()))
        .ok_or(ComputeError::ShapeOverflow)?;
    let mut limit = (available / row_bytes).clamp(1, 256);
    let mut start = 0;
    while start < rows {
        let count = limit.min(rows - start);
        let run = || {
            let mut sites = ctx.filled_buffer(&[count, vertices], false)?;
            let mut bonds = ctx.filled_buffer(&[count, edges.len()], false)?;
            for i in 0..count {
                pack(
                    start + i,
                    &mut sites.as_mut_slice()[i * vertices..][..vertices],
                    &mut bonds.as_mut_slice()[i * edges.len()..][..edges.len()],
                );
            }
            let labels = ctx.connected_components(
                backend,
                vertices,
                edges,
                sites.as_slice(),
                bonds.as_slice(),
            )?;
            // Carlo charges the return vector during computation; retain the
            // charge through host reduction after ownership transfers to us.
            let labels = ctx.buffer(labels, &[count, vertices])?;
            Ok((labels, bonds))
        };
        let (labels, bonds) = match run() {
            Err(ComputeError::BudgetExceeded { .. }) if count > 1 => {
                limit = count / 2;
                continue;
            }
            other => other?,
        };
        for (i, row) in labels.as_slice().chunks_exact(vertices).enumerate() {
            let summary = summarize_row(graph, vertices, row, sizes, edges, bonds.as_slice(), i);
            emit(start + i, summary, row);
        }
        start += count;
    }
    Ok(())
}

fn summarize_row<G: UndirectedGraphView>(
    graph: &G,
    vertices: usize,
    row: &[usize],
    sizes: &mut [usize],
    edges: &[(usize, usize)],
    bonds: &[bool],
    i: usize,
) -> ComponentSummary {
    let mut summary = ComponentSummary::EMPTY;
    sizes.fill(0);
    for &label in row {
        if label != vertices {
            sizes[label] += 1;
            summary.active_vertex_count += 1;
        }
    }
    for (identity, &size) in sizes.iter().enumerate() {
        if size != 0 {
            record_component(graph, &mut summary, identity, size);
        }
    }
    let open = &bonds[i * edges.len()..][..edges.len()];
    for (&(left, right), &active) in edges.iter().zip(open) {
        if active && row[left] != vertices && row[right] != vertices {
            summary.active_edge_count += 1;
        }
    }
    summary
}
