use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Lattice {
    pub shape: Vec<usize>,
    pub vectors: Vec<Vec<f64>>,
    pub basis: Vec<Vec<f64>>,
    pub periodic: Vec<bool>,
    pub bonds: Vec<Bond>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Bond {
    pub from: usize,
    pub to: usize,
    pub offset: Vec<i32>,
    pub kind: String,
    pub directed: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Edge {
    pub from: usize,
    pub to: usize,
    pub kind: String,
    pub directed: bool,
    pub winding: Vec<i64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Topology {
    pub sites: Vec<Vec<f64>>,
    pub edges: Vec<Edge>,
}

impl Lattice {
    fn cells(&self) -> Result<usize, String> {
        let rank = self.shape.len();
        let dim = self.vectors.first().map_or(0, Vec::len);
        if rank == 0 || self.vectors.len() != rank || dim < rank || self.periodic.len() != rank {
            return Err("lattice: inconsistent shape, vectors or periodic axes".into());
        }
        if self.basis.is_empty()
            || self
                .vectors
                .iter()
                .chain(&self.basis)
                .any(|v| v.len() != dim || v.iter().any(|x| !x.is_finite()))
        {
            return Err("lattice: expected finite Cartesian basis and primitive vectors".into());
        }
        for (index, bond) in self.bonds.iter().enumerate() {
            if bond.offset.len() != rank
                || bond.from >= self.basis.len()
                || bond.to >= self.basis.len()
                || bond.kind.trim().is_empty()
            {
                return Err(format!(
                    "lattice.bonds[{index}]: invalid basis index, kind or offset"
                ));
            }
        }
        self.shape.iter().try_fold(1usize, |count, &length| {
            count
                .checked_mul(length)
                .filter(|&n| n > 0 && n <= isize::MAX as usize)
                .ok_or_else(|| "lattice.shape: zero extent or size overflow".to_owned())
        })
    }

    fn cell(&self, mut index: usize) -> Vec<usize> {
        self.shape
            .iter()
            .map(|&length| {
                let coordinate = index % length;
                index /= length;
                coordinate
            })
            .collect()
    }

    fn edge(&self, index: usize, cell: &[usize], bond: &Bond) -> Option<Edge> {
        let mut target = 0;
        let mut winding = vec![0; cell.len()];
        for axis in (0..cell.len()).rev() {
            let shifted = cell[axis] as i128 + i128::from(bond.offset[axis]);
            let length = self.shape[axis] as i128;
            winding[axis] = shifted.div_euclid(length) as i64;
            if winding[axis] != 0 && !self.periodic[axis] {
                return None;
            }
            target = target * self.shape[axis] + shifted.rem_euclid(length) as usize;
        }
        Some(Edge {
            from: index * self.basis.len() + bond.from,
            to: target * self.basis.len() + bond.to,
            winding,
            kind: bond.kind.clone(),
            directed: bond.directed,
        })
    }

    pub fn expand(&self) -> Result<Topology, String> {
        let cells = self.cells()?;
        let mut sites = Vec::new();
        let mut edges = Vec::new();
        sites
            .try_reserve_exact(
                cells
                    .checked_mul(self.basis.len())
                    .ok_or("site count overflow")?,
            )
            .map_err(|e| format!("lattice.sites: {e}"))?;
        for index in 0..cells {
            let cell = self.cell(index);
            for basis in &self.basis {
                let mut position = basis.clone();
                for (&n, vector) in cell.iter().zip(&self.vectors) {
                    for (x, delta) in position.iter_mut().zip(vector) {
                        *x += n as f64 * delta;
                    }
                }
                if position.iter().any(|x| !x.is_finite()) {
                    return Err("lattice: coordinate overflow".into());
                }
                sites.push(position);
            }
            edges
                .try_reserve(self.bonds.len())
                .map_err(|e| format!("lattice.edges: {e}"))?;
            // Keep parallel bonds and winding numbers even when endpoint pairs coincide.
            edges.extend(
                self.bonds
                    .iter()
                    .filter_map(|bond| self.edge(index, &cell, bond)),
            );
        }
        Ok(Topology { sites, edges })
    }
}
