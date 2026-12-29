//! Directed-loop heat bath for arbitrary finite local bases.

use std::collections::HashMap;

use rand::{Rng, RngExt};

use crate::lattice::{BasisState, LatticeQmcError, OperatorTerm};

#[derive(Clone, Copy, Debug)]
pub(super) struct Exit {
    pub(super) kind: usize,
    pub(super) leg: usize,
    /// The absolute state on the exit leg of the new vertex.
    pub(super) state: BasisState,
    cumulative: f64,
}

/// A row is keyed by the intermediate leg pattern after applying the incoming
/// worm. Every vertex in that row differs from the intermediate pattern by
/// exactly one leg, including the original vertex (a bounce). In the reverse
/// walk the incoming change restores the same intermediate pattern, so both
/// directions use the same denominator and obey `w_i P(i→j) = w_j P(j→i)`.
/// This uses the heat-bath choice of ALPS `SSE.Directed.cpp:565–587` with the
/// arbitrary cyclic local-state changes of Julia SSE `src/worms.jl`.
pub(super) struct MatrixScattering {
    rows: HashMap<[BasisState; 4], Vec<Exit>>,
}

impl MatrixScattering {
    pub(super) fn new(term: &OperatorTerm, dimensions: &[usize]) -> Result<Self, LatticeQmcError> {
        let mut rows: HashMap<_, Vec<Exit>> = HashMap::new();
        for (kind, vertex) in term.kinds().iter().enumerate() {
            let mut intermediate = leg_pattern(vertex.legs());
            for leg in 0..vertex.legs().len() {
                let state = vertex.state(leg);
                for other in 0..dimensions[leg / 2] {
                    if other == usize::from(state) {
                        continue;
                    }
                    intermediate[leg] = other as BasisState;
                    rows.entry(intermediate).or_default().push(Exit {
                        kind,
                        leg,
                        state,
                        cumulative: vertex.weight(),
                    });
                }
                intermediate[leg] = state;
            }
        }
        for row in rows.values_mut() {
            let max_weight = row.iter().map(|exit| exit.cumulative).fold(0.0, f64::max);
            // Ascending weights preserve low-weight probabilities when building
            // the cumulative sum. Scaling avoids overflow of the row sum.
            row.sort_by(|left, right| left.cumulative.total_cmp(&right.cumulative));
            let mut sum = 0.0;
            for exit in row.iter_mut() {
                let scaled = exit.cumulative / max_weight;
                if scaled == 0.0 {
                    return Err(LatticeQmcError::InvalidModel(format!(
                        "matrix weights in `{}` exceed the scattering probability range",
                        term.label()
                    )));
                }
                sum += scaled;
                exit.cumulative = sum;
            }
            for exit in row.iter_mut() {
                exit.cumulative /= sum;
            }
        }
        Ok(Self { rows })
    }

    fn row(&self, legs: &[BasisState], entrance: usize, requested: BasisState) -> &[Exit] {
        let mut intermediate = leg_pattern(legs);
        intermediate[entrance] = requested;
        &self.rows[&intermediate]
    }

    pub(super) fn sample<R: Rng + ?Sized>(
        &self,
        legs: &[BasisState],
        entrance: usize,
        requested: BasisState,
        rng: &mut R,
    ) -> Exit {
        let row = self.row(legs, entrance, requested);
        let draw = rng.random::<f64>();
        row[row.partition_point(|exit| exit.cumulative <= draw)]
    }
}

fn leg_pattern(legs: &[BasisState]) -> [BasisState; 4] {
    let mut pattern = [0; 4];
    pattern[..legs.len()].copy_from_slice(legs);
    pattern
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::CsrGraph;
    use crate::lattice::model::{PositiveOperatorModel, TermLocation};
    use crate::lattice::SpinSpace;

    use super::super::{BondMatrix, BondMatrixModel};

    #[test]
    fn heat_bath_rows_have_reversible_flows_including_nonadjacent_states() {
        let graph = CsrGraph::chain(2, false).unwrap();
        let space = SpinSpace::uniform(2, 2).unwrap();
        let matrix = vec![0.3, 0.0, -0.4, 0.0, 0.0, -0.2, -0.4, -0.2, 0.1];
        let model = BondMatrixModel::new(
            "test",
            "three-state",
            graph,
            space,
            vec![BondMatrix::new(TermLocation::Site(0), matrix, 1.0)],
            vec![vec![-1.0, 0.0, 1.0]; 2],
        )
        .unwrap();
        let term = model.term(0);
        let table = MatrixScattering::new(term, &[3]).unwrap();
        for (kind, vertex) in term.kinds().iter().enumerate() {
            for entrance in 0..2 {
                for request in 0..3 {
                    if request == vertex.state(entrance) {
                        continue;
                    }
                    let row = table.row(vertex.legs(), entrance, request);
                    let mut previous = 0.0;
                    for exit in row {
                        let out_probability = exit.cumulative - previous;
                        previous = exit.cumulative;
                        let new_vertex = term.kind(exit.kind);
                        let reverse_request = if exit.leg == entrance {
                            request
                        } else {
                            vertex.state(exit.leg)
                        };
                        let reverse = table.row(new_vertex.legs(), exit.leg, reverse_request);
                        let mut reverse_previous = 0.0;
                        let mut reverse_probability = None;
                        for reverse_exit in reverse {
                            if reverse_exit.kind == kind && reverse_exit.leg == entrance {
                                reverse_probability =
                                    Some(reverse_exit.cumulative - reverse_previous);
                            }
                            reverse_previous = reverse_exit.cumulative;
                        }
                        let forward_flow = vertex.weight() * out_probability;
                        let reverse_flow = new_vertex.weight() * reverse_probability.unwrap();
                        assert!((forward_flow - reverse_flow).abs() < 2.0e-15);
                    }
                    assert_eq!(previous, 1.0);
                }
            }
        }
        let diagonal = term.diagonal_kind(&[0]).unwrap();
        // [2,0] is the intermediate pattern, so an exit must change one
        // more leg. A request of 1 instead reaches [2,0] on the same leg.
        let legs = term.kind(diagonal).legs();
        let row = table.row(legs, 0, 2);
        assert!(row
            .iter()
            .any(|exit| exit.leg == 1 && term.kind(exit.kind).legs() == [2, 2]));
        assert!(!row.iter().any(|exit| term.kind(exit.kind).legs() == [2, 0]));
        assert!(table
            .row(legs, 0, 1)
            .iter()
            .any(|exit| exit.leg == 0 && term.kind(exit.kind).legs() == [2, 0]));
    }
}
