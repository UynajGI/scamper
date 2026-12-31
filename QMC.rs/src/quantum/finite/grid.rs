//! Uniform Dirichlet grids for coordinate-dependent finite models (hbar = 1).
use super::super::Boundary;
use super::*;

/// Both endpoints have zero wavefunction and are excluded from the basis.
/// For an open axis the interval is an explicit finite truncation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AxisGrid {
    pub id: String,
    pub lower: f64,
    pub upper: f64,
    pub interior_points: usize,
}

impl AxisGrid {
    pub fn new(id: impl Into<String>, lower: f64, upper: f64, interior_points: usize) -> Self {
        Self {
            id: id.into(),
            lower,
            upper,
            interior_points,
        }
    }

    fn stencil(&self, axis: &Axis) -> Result<Stencil, String> {
        if !self.lower.is_finite() || !self.upper.is_finite() || self.lower >= self.upper {
            return Err("expected finite increasing grid endpoints".into());
        }
        if let Boundary::HardWall { lower, upper } = axis.boundary {
            if (lower, upper) != (self.lower, self.upper) {
                return Err("grid endpoints must match hard walls".into());
            }
        }
        if self.interior_points == 0 {
            return Err("grid requires at least one interior point".into());
        }
        let intervals = self
            .interior_points
            .checked_add(1)
            .ok_or("grid interval count overflow")?;
        let step = (self.upper - self.lower) / intervals as f64;
        if !step.is_finite() || step <= 0.0 {
            return Err("invalid grid spacing".into());
        }
        // Divide by the spacing before the second division to avoid forming h².
        let hopping = 0.5 / (axis.mass * step) / step;
        if hopping <= 0.0 || !(2.0 * hopping).is_finite() {
            return Err("kinetic coefficient overflow or underflow".into());
        }
        Ok(Stencil {
            grid: self.clone(),
            step,
            hopping,
            stride: 0,
        })
    }
}

struct Stencil {
    grid: AxisGrid,
    step: f64,
    hopping: f64,
    stride: usize,
}

impl Stencil {
    fn coordinate(&self, index: usize) -> f64 {
        self.grid.lower + (index + 1) as f64 * self.step
    }
}

struct GridPlan {
    axes: Vec<Stencil>,
    block: usize,
    dimension: usize,
    diagonal: f64,
}

impl GridPlan {
    fn metadata(&self, model: &Model) -> Result<Value, String> {
        let grids = self.axes.iter().zip(&model.axes).map(|(s, axis)| json!({
            "grid": s.grid, "spacing": s.step, "open_truncation": matches!(axis.boundary, Boundary::Open),
            "hopping_magnitude": s.hopping
        })).collect::<Vec<_>>();
        Ok(json!({
            "schema": "finite-grid-v1", "model": model.metadata()?, "axes": grids,
            "algorithm": "uniform interior Dirichlet second difference, -d2/(2m), hbar=1",
            "basis": "model axes most significant in order, finite basis fastest",
            "finite_dimension": self.block, "dimension": self.dimension
        }))
    }
}

impl Model {
    fn grid_plan(&self, grids: &[AxisGrid], limit: usize) -> Result<GridPlan, Vec<String>> {
        let mut errors = Vec::new();
        let block = self.inspect(limit, &mut errors).size;
        if self.axes.is_empty() {
            errors.push("grid quantization requires at least one continuous axis".into());
        }
        let mut by_id = BTreeMap::new();
        for grid in grids {
            if by_id.insert(grid.id.as_str(), grid).is_some() {
                errors.push(format!("duplicate grid for axis {}", grid.id));
            }
        }
        let mut axes = Vec::with_capacity(self.axes.len());
        let mut diagonal = 0.0;
        for axis in &self.axes {
            let Some(grid) = by_id.remove(axis.id.as_str()) else {
                errors.push(format!("missing grid for axis {}", axis.id));
                continue;
            };
            match grid.stencil(axis) {
                Ok(s) => {
                    diagonal += 2.0 * s.hopping;
                    axes.push(s);
                }
                Err(e) => errors.push(format!("axis {}: {e}", axis.id)),
            }
        }
        for id in by_id.keys() {
            errors.push(format!("grid for unknown axis {id:?}"));
        }
        if !diagonal.is_finite() {
            errors.push("kinetic diagonal overflow".into());
        }
        let mut dimension = block;
        for s in axes.iter_mut().rev() {
            s.stride = dimension;
            let Some(size) = dimension.checked_mul(s.grid.interior_points) else {
                errors.push("joint grid dimension overflow".into());
                return Err(errors);
            };
            dimension = size;
        }
        if dimension > limit {
            errors.push(format!(
                "joint grid dimension {dimension} exceeds limit {limit}"
            ));
        }
        let max_entries = isize::MAX as usize / std::mem::size_of::<C>();
        if dimension
            .checked_mul(dimension)
            .is_none_or(|n| n > max_entries)
        {
            errors.push("joint dense matrix byte size overflow".into());
        }
        if !errors.is_empty() {
            return Err(errors);
        }
        // Check representability only after rejecting oversized requests.
        for s in &axes {
            let mut previous = s.grid.lower;
            for i in 0..s.grid.interior_points {
                let x = s.coordinate(i);
                if !(previous < x && x < s.grid.upper) {
                    errors.push(format!("axis {}: unresolved grid point {i}", s.grid.id));
                    break;
                }
                previous = x;
            }
        }
        if !errors.is_empty() {
            return Err(errors);
        }
        Ok(GridPlan {
            axes,
            block,
            dimension,
            diagonal,
        })
    }

    /// Static diagnostics without callbacks or dense matrix allocation.
    /// The limit applies to the full coordinate times finite dimension.
    pub fn grid_rejections(&self, grids: &[AxisGrid], limit: usize) -> Vec<String> {
        self.grid_plan(grids, limit).err().unwrap_or_default()
    }

    pub fn grid_thermal_rejections(
        &self,
        grids: &[AxisGrid],
        beta: f64,
        limit: usize,
    ) -> Vec<String> {
        let mut errors = self.grid_rejections(grids, limit);
        if !beta.is_finite() || beta <= 0.0 {
            errors.push("beta must be finite and positive".into());
        }
        errors
    }

    /// Canonical provenance in model axis order, independent of input grid order.
    pub fn grid_metadata(&self, grids: &[AxisGrid], limit: usize) -> Result<Value, String> {
        self.grid_plan(grids, limit)
            .map_err(|e| e.join("; "))?
            .metadata(self)
    }

    /// Assemble once and pass the returned model to `ThermalScan` or `Model::thermal`.
    /// Use `matrix(&[], limit)` and `operator_matrix` on it for the joint matrices.
    /// Each original Hamiltonian block must exclude the coordinate kinetic energy.
    pub fn grid_model(&self, grids: &[AxisGrid], limit: usize) -> Result<Model, String> {
        let plan = self.grid_plan(grids, limit).map_err(|e| e.join("; "))?;
        let n = plan.dimension;
        let d = plan.block;
        let mut h = Matrix::zeros(n, n);
        let mut observables: Vec<_> = self
            .observables
            .iter()
            .map(|_| Matrix::zeros(n, n))
            .collect();
        let mut x = vec![0.0; plan.axes.len()];
        for base in (0..n).step_by(d) {
            for (v, s) in x.iter_mut().zip(&plan.axes) {
                let index = base / s.stride % s.grid.interior_points;
                *v = s.coordinate(index);
                // Visit each undirected bond once, without wrapping across an axis.
                if index + 1 < s.grid.interior_points {
                    for i in base..base + d {
                        h[(i, i + s.stride)] = (-s.hopping).into();
                        h[(i + s.stride, i)] = (-s.hopping).into();
                    }
                }
            }
            let mut local = self
                .matrix(&x, limit)
                .map_err(|e| format!("grid {x:?}: {e}"))?;
            for i in 0..d {
                local[(i, i)].re += plan.diagonal;
                if !finite(&local[(i, i)]) {
                    return Err(format!("grid {x:?}: Hamiltonian diagonal overflow"));
                }
            }
            h.view_mut((base, base), (d, d)).copy_from(&local);
            for ((name, op), matrix) in self.observables.iter().zip(&mut observables) {
                let local = self
                    .operator_matrix(op, &x, limit)
                    .map_err(|e| format!("grid {x:?}, observable {name}: {e}"))?;
                matrix.view_mut((base, base), (d, d)).copy_from(&local);
            }
        }
        Ok(Model {
            axes: Vec::new(),
            sites: vec![Site::finite("grid", n)],
            hamiltonian: Operator::new(Expr::Annotated(
                Operator::local(0, h),
                plan.metadata(self)?,
            )),
            observables: self
                .observables
                .iter()
                .zip(observables)
                .map(|((name, _), m)| (name.clone(), Operator::local(0, m)))
                .collect(),
        })
    }

    /// One-shot canonical spectrum and observable expectations on the joint basis.
    pub fn grid_thermal(
        &self,
        grids: &[AxisGrid],
        beta: f64,
        limit: usize,
    ) -> Result<ThermalResult, String> {
        if !beta.is_finite() || beta <= 0.0 {
            return Err(self.grid_thermal_rejections(grids, beta, limit).join("; "));
        }
        self.grid_model(grids, limit)?.thermal(beta, limit)
    }
}
