//! Static nearest-neighbour clusters at one size and temperature. Each row is
//! one independent thermal run at fixed disorder. Frames within a run can be
//! correlated. They contribute to its mean only, never to the replicate count.

use crate::observables::disorder::{self, ThermalRepeat};
use crate::percolation::{
    self, BoundaryQuery, ComponentWorkspace, StaticConfiguration, WindingWorkspace,
};
use crate::{
    build_hypercubic, build_hypercubic_with_embedding, BondType, CsrLattice, EdgeId,
    LatticeEmbedding, VertexId,
};
use carlo_rs::Accumulator;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Boundary {
    Open,
    Periodic,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// One to three lengths >= 2. Axis zero varies fastest.
    pub dims: Vec<usize>,
    pub boundary: Boundary,
    pub samples: Vec<Sample>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub realization: u64,
    pub repeat: u64,
    /// Globally distinct stream IDs of the paired run, as in ThermalRepeat.
    pub replicas: [u64; 2],
    pub frames: Frames,
}

/// Outer index is measurement time. All runs must use the same variant.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Frames {
    /// Occupied sites, with every nearest-neighbour bond enabled.
    Sites(Vec<Vec<bool>>),
    /// All sites active. Physical bonds in site-major, positive-axis order,
    /// skipping missing open bonds and keeping parallel periodic bonds.
    Bonds(Vec<Vec<bool>>),
    /// Integer spin labels. All sites active, equal neighbours connected.
    Spins(Vec<Vec<i64>>),
}

impl Frames {
    fn layout(&self) -> (&'static str, usize) {
        match self {
            Self::Sites(rows) => ("sites", rows.len()),
            Self::Bonds(rows) => ("bonds", rows.len()),
            Self::Spins(rows) => ("spins", rows.len()),
        }
    }
}

impl Request {
    /// Input field labels. Spatial indices are internal to each field.
    pub fn components(&self) -> Vec<String> {
        self.samples
            .first()
            .map(|s| vec![s.frames.layout().0.to_owned()])
            .unwrap_or_default()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Report {
    pub dims: Vec<usize>,
    pub boundary: Boundary,
    pub sites: usize,
    pub physical_bonds: usize,
    pub input: String,
    pub connectivity: String,
    pub event_definition: String,
    pub weighting: String,
    pub estimates: Vec<Estimate>,
    /// Covariance of the grand mean including thermal noise, in estimates
    /// order on both axes. Absent for a single disorder realization.
    pub covariance: Option<Vec<Vec<f64>>>,
    pub missing: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Estimate {
    pub component: String,
    pub normalization: String,
    pub mean: f64,
    pub total_stderr: Option<f64>,
    pub thermal_stderr: Option<f64>,
    pub disorder_stderr: Option<f64>,
    pub variance_clipped: bool,
    pub realizations: Vec<Realization>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Realization {
    pub id: u64,
    pub repeats: usize,
    pub measurements: usize,
    pub mean: f64,
    pub thermal_stderr: Option<f64>,
}

struct Grid {
    axes: usize,
    graph: CsrLattice,
    embedding: Option<LatticeEmbedding>,
    queries: Vec<BoundaryQuery>,
    mask: StaticConfiguration,
    components: ComponentWorkspace,
    winding: WindingWorkspace,
}

impl Grid {
    fn new(request: &Request, sites: usize) -> Result<Self, String> {
        let dims = &request.dims;
        let kinds = vec![BondType::Generic; dims.len()];
        let mut queries = Vec::new();
        let (graph, embedding) = match request.boundary {
            Boundary::Open => {
                let graph = build_hypercubic(dims, &kinds, false);
                let mut stride = 1;
                for &length in dims {
                    let from: Vec<_> = (0..sites)
                        .step_by(stride * length)
                        .flat_map(|start| start..start + stride)
                        .collect();
                    let to: Vec<_> = from.iter().map(|i| i + (length - 1) * stride).collect();
                    queries
                        .push(BoundaryQuery::new(&graph, &from, &to).map_err(|e| e.to_string())?);
                    stride *= length;
                }
                (graph, None)
            }
            Boundary::Periodic => {
                let (graph, embedding) = build_hypercubic_with_embedding(dims, &kinds, true)
                    .map_err(|e| e.to_string())?;
                (graph, Some(embedding))
            }
        };
        Ok(Self {
            axes: dims.len(),
            mask: StaticConfiguration::new(sites, graph.n_edges()),
            graph,
            embedding,
            queries,
            components: ComponentWorkspace::new(),
            winding: WindingWorkspace::new(),
        })
    }

    fn measure(&mut self, frames: &Frames, time: usize, sums: &mut [f64]) -> Result<(), String> {
        let n = self.graph.n_sites;
        for i in 0..n {
            let active = match frames {
                Frames::Sites(rows) => rows[time][i],
                _ => true,
            };
            self.mask
                .set_vertex_active(VertexId::from_valid_index(i), active);
        }
        for (i, edge) in self.graph.edges.iter().enumerate() {
            let active = match frames {
                Frames::Sites(_) => true,
                Frames::Bonds(rows) => rows[time][i],
                Frames::Spins(rows) => rows[time][edge.source] == rows[time][edge.target],
            };
            self.mask
                .set_edge_active(EdgeId::from_valid_index(i), active);
        }

        let mut events = [false; 3];
        let (occupied, count, largest, second) = if let Some(embedding) = &self.embedding {
            let result = percolation::analyze_winding(
                &self.graph,
                embedding,
                &self.mask,
                &self.mask,
                &mut self.winding,
            )
            .map_err(|e| e.to_string())?;
            let mut second = 0_u128;
            let mut max_rank = 0;
            for (i, cluster) in result.components().iter().enumerate() {
                second += (cluster.size() as u128).pow(2);
                max_rank = max_rank.max(cluster.rank());
                for generator in result.generators(i) {
                    for (event, &projection) in events.iter_mut().zip(generator) {
                        *event |= projection != 0;
                    }
                }
            }
            let summary = result.summary();
            sums[5 + result.dimensions()] += max_rank as f64;
            (
                summary.active_vertex_count,
                summary.component_count,
                summary.largest_component_size,
                second,
            )
        } else {
            let result = percolation::analyze(
                &self.graph,
                &self.mask,
                &self.mask,
                &self.queries,
                &mut self.components,
            )
            .map_err(|e| e.to_string())?;
            events[..self.queries.len()].copy_from_slice(result.query_outcomes());
            let summary = result.summary();
            (
                summary.active_vertex_count,
                summary.component_count,
                summary.largest_component_size,
                summary.raw_second_moment,
            )
        };
        for (sum, value) in
            sums.iter_mut()
                .zip([occupied as f64, count as f64, largest as f64, second as f64])
        {
            *sum += value / n as f64;
        }
        sums[4] += u8::from(events.contains(&true)) as f64;
        for (sum, event) in sums[5..5 + self.axes].iter_mut().zip(events) {
            *sum += u8::from(event) as f64;
        }
        Ok(())
    }
}

fn validate(request: &Request) -> Result<(usize, &'static str, usize), String> {
    if !(1..=3).contains(&request.dims.len()) || request.dims.iter().any(|&l| l < 2) {
        return Err("dims must contain one to three lengths >= 2".into());
    }
    let sites = request
        .dims
        .iter()
        .try_fold(1usize, |n, &l| n.checked_mul(l))
        .ok_or("site count overflow")?;
    let bonds = request
        .dims
        .iter()
        .try_fold(0usize, |m, &l| {
            let count = match request.boundary {
                Boundary::Open => sites - sites / l,
                Boundary::Periodic => sites,
            };
            m.checked_add(count)
        })
        .ok_or("physical bond count overflow")?;
    let first = request.samples.first().ok_or("missing disorder samples")?;
    let layout = first.frames.layout();
    if layout.1 == 0 {
        return Err("missing thermal frames".into());
    }
    for (i, sample) in request.samples.iter().enumerate() {
        if sample.frames.layout() != layout {
            return Err(format!(
                "sample {i}: expected {} {} frames",
                layout.1, layout.0
            ));
        }
        let expected = if matches!(sample.frames, Frames::Bonds(_)) {
            bonds
        } else {
            sites
        };
        let wrong = match &sample.frames {
            Frames::Sites(rows) | Frames::Bonds(rows) => {
                rows.iter().position(|row| row.len() != expected)
            }
            Frames::Spins(rows) => rows.iter().position(|row| row.len() != expected),
        };
        if let Some(t) = wrong {
            return Err(format!(
                "sample {i}, frame {t}: expected {expected} {} entries",
                layout.0
            ));
        }
    }
    Ok((sites, layout.0, layout.1))
}

fn observables(request: &Request) -> Vec<(String, &'static str)> {
    let mut fields = vec![
        ("active_fraction".into(), "active sites / N"),
        (
            "cluster_density".into(),
            "active components including isolates / N",
        ),
        (
            "largest_fraction".into(),
            "largest active size / N, zero if empty",
        ),
        (
            "second_moment".into(),
            "sum of squared active cluster sizes / N, including largest",
        ),
    ];
    let event = match request.boundary {
        Boundary::Open => "span",
        Boundary::Periodic => "wrap",
    };
    fields.push((
        format!("{event}_any"),
        "one indicator per frame, union over axes",
    ));
    for axis in 0..request.dims.len() {
        fields.push((
            format!("{event}_{axis}"),
            "one indicator per frame for this axis",
        ));
    }
    if request.boundary == Boundary::Periodic {
        fields.push((
            "max_winding_rank".into(),
            "maximum single-cluster winding rank per frame, zero if empty",
        ));
    }
    fields
}

fn covariance(estimates: &[Estimate]) -> Result<Option<Vec<Vec<f64>>>, String> {
    // disorder::analyze sorts every column by the same realization IDs.
    let n = estimates[0].realizations.len();
    let mut bins = Accumulator::with_shape(1, &[estimates.len()]);
    for i in 0..n {
        let row: Vec<_> = estimates.iter().map(|e| e.realizations[i].mean).collect();
        bins.try_add_array(&row).map_err(|e| e.to_string())?;
    }
    Ok(bins.covariance().map(|matrix| {
        matrix
            .outer_iter()
            .map(|row| row.iter().map(|v| v / n as f64).collect())
            .collect()
    }))
}

/// Equal weight per realization, then equal weight per independent repeat.
/// Total SE includes thermal noise. The conditional thermal variance is
/// sum_i(s_i^2 / R_i) / D^2 for D realizations and R_i independent repeats.
/// Only the residual disorder variance is clipped at zero after subtraction.
/// Independence and equilibration must be established by the caller.
pub fn run(request: &Request) -> Result<Report, String> {
    let (sites, input, measurements) = validate(request)?;
    let mut grid = Grid::new(request, sites)?;
    let fields = observables(request);
    let mut columns = vec![Vec::new(); fields.len()];
    for (i, sample) in request.samples.iter().enumerate() {
        let mut sums = vec![0.0; fields.len()];
        for time in 0..measurements {
            grid.measure(&sample.frames, time, &mut sums)
                .map_err(|e| format!("sample {i}, frame {time}: {e}"))?;
        }
        for (column, sum) in columns.iter_mut().zip(sums) {
            column.push(ThermalRepeat {
                realization: sample.realization,
                repeat: sample.repeat,
                replicas: sample.replicas,
                measurements,
                mean: sum / measurements as f64,
            });
        }
    }
    let mut estimates = Vec::with_capacity(fields.len());
    for ((component, normalization), rows) in fields.into_iter().zip(columns) {
        let report = disorder::analyze(&rows).map_err(|e| e.to_string())?;
        estimates.push(Estimate {
            component,
            normalization: normalization.into(),
            mean: report.mean,
            total_stderr: report.total_stderr,
            thermal_stderr: report.thermal_stderr,
            disorder_stderr: report.disorder_stderr,
            variance_clipped: report.variance_clipped,
            realizations: report
                .realizations
                .into_iter()
                .map(|r| Realization {
                    id: r.id,
                    repeats: r.repeats,
                    measurements: r.measurements,
                    mean: r.mean,
                    thermal_stderr: r.thermal_stderr,
                })
                .collect(),
        });
    }
    let mut missing = Vec::new();
    if estimates[0].total_stderr.is_none() {
        missing.push(
            "total_stderr, covariance and disorder_stderr require at least two realizations".into(),
        );
    }
    for r in &estimates[0].realizations {
        if r.repeats < 2 {
            missing.push(format!("thermal_stderr and disorder_stderr require another independent repeat for realization {}", r.id));
        }
    }
    Ok(Report {
        dims: request.dims.clone(),
        boundary: request.boundary,
        sites,
        physical_bonds: grid.graph.n_edges(),
        input: input.into(),
        connectivity: match &request.samples[0].frames {
            Frames::Sites(_) => "nearest neighbours among occupied sites",
            Frames::Bonds(_) => "all sites, occupied physical bonds only",
            Frames::Spins(_) => "all sites, equal nearest-neighbour spin labels only",
        }.into(),
        event_definition: match request.boundary {
            Boundary::Open => "span_a: one active component touches both faces at coordinates 0 and L_a-1; winding inapplicable",
            Boundary::Periodic => "wrap_a: some active closed walk has nonzero cell displacement along axis a; diagonal cycles count on each projected axis; open spanning inapplicable",
        }.into(),
        weighting: "N = all lattice sites; average frames within repeat, repeats within realization, then realizations, equally at each level".into(),
        covariance: covariance(&estimates)?,
        estimates,
        missing,
    })
}
