//! Bounded batches of minimum-image pairs from an accepted particle system.

use super::{DifferentiablePairPotential, PairPotential, ParticleSystem, SimulationCell};
use carlo_rs::compute::dense::DenseShape;
use carlo_rs::compute::resident::{ResidentBackend, ResidentSession, ResidentStats, Slot};
use carlo_rs::compute::{Buffer, ComputeContext, ComputeError, MemoryReservation};

/// Physical pair energy and net force on each particle, in configuration order.
#[derive(Debug, Clone, PartialEq)]
pub struct ParticlePairForces<const D: usize> {
    pub energy: f64,
    pub forces: Vec<[f64; D]>,
    /// Number of distinct pairs strictly inside the cutoff.
    pub pair_count: usize,
}

/// Reuses one backend session and bounded scratch across configurations and potentials.
/// No pair indices or coordinates are assumed valid across evaluations.
#[derive(Debug)]
pub struct ParticlePairWorkspace<const D: usize> {
    ctx: ComputeContext,
    session: ResidentSession,
    pairs: Buffer<(usize, usize)>,
    displacements: Buffer<[f64; D]>,
    vectors: Slot,
    scalars: Slot,
    projected: Slot,
    _readback: MemoryReservation,
}

impl<const D: usize> ParticleSystem<D> {
    /// Sum finite pair energies without reading or changing the cached energy.
    pub fn pair_energy_with_backend<P: PairPotential>(
        &self,
        ctx: &ComputeContext,
        backend: ResidentBackend,
        potential: &P,
    ) -> Result<f64, ComputeError> {
        self.check_parallel_potential(potential)?;
        let mut workspace = ParticlePairWorkspace::for_system(ctx, backend, self)?;
        workspace
            .evaluate(self, potential, None)
            .map(|(energy, _)| energy)
    }

    /// Evaluate physical energy and analytic forces together, without modifying the state.
    pub fn pair_energy_and_forces_with_backend<P: DifferentiablePairPotential>(
        &self,
        ctx: &ComputeContext,
        backend: ResidentBackend,
        potential: &P,
    ) -> Result<ParticlePairForces<D>, ComputeError> {
        self.check_parallel_potential(potential)?;
        let forces = ctx.filled_buffer(&[self.len()], [0.0; D])?;
        let mut workspace = ParticlePairWorkspace::for_system(ctx, backend, self)?;
        workspace.with_forces(self, potential, forces)
    }
}

impl<const D: usize> ParticlePairWorkspace<D> {
    /// Reserve space for exactly `batch_size` candidates. Larger lists are streamed.
    pub fn new(
        ctx: &ComputeContext,
        backend: ResidentBackend,
        batch_size: usize,
    ) -> Result<Self, ComputeError> {
        if D == 0 || batch_size == 0 {
            return Err(ComputeError::InvalidInput(
                "empty particle pair batch or dimension",
            ));
        }
        let components = batch_size
            .checked_mul(D)
            .ok_or(ComputeError::ShapeOverflow)?;
        let capacity = components
            .checked_mul(2)
            .and_then(|n| n.checked_add(batch_size))
            .ok_or(ComputeError::ShapeOverflow)?;
        let mut session = ctx.resident(backend, capacity)?;
        let vectors = session.allocate(components)?;
        let scalars = session.allocate(batch_size)?;
        let projected = session.allocate(components)?;
        Ok(Self {
            ctx: ctx.clone(),
            session,
            pairs: ctx.filled_buffer(&[batch_size], (0, 0))?,
            displacements: ctx.filled_buffer(&[batch_size], [0.0; D])?,
            vectors,
            scalars,
            projected,
            // Scalar and vector downloads have disjoint lifetimes.
            _readback: ctx.reserve::<f64>(components)?,
        })
    }

    fn for_system(
        ctx: &ComputeContext,
        backend: ResidentBackend,
        system: &ParticleSystem<D>,
    ) -> Result<Self, ComputeError> {
        // Count at most one tile. CUDA staging never exceeds the arena size.
        let candidates = system.cell_list.candidate_pairs().take(4096).count();
        let arena = (2 * D + 1) * size_of::<f64>();
        let staging = if backend == ResidentBackend::CudaNative {
            arena
        } else {
            0
        };
        let per_pair = arena + staging + 2 * size_of::<[f64; D]>() + size_of::<(usize, usize)>();
        let available = ctx
            .memory_limit_bytes()
            .saturating_sub(ctx.reserved_bytes());
        Self::new(ctx, backend, candidates.min(available / per_pair).max(1))
    }

    /// Cumulative backend operations and transfers for this workspace.
    pub fn stats(&self) -> ResidentStats {
        self.session.stats()
    }

    /// Rebuild candidate batches from the current cell list and sum their energies.
    pub fn pair_energy<P: PairPotential>(
        &mut self,
        system: &ParticleSystem<D>,
        potential: &P,
    ) -> Result<f64, ComputeError> {
        system.check_parallel_potential(potential)?;
        self.evaluate(system, potential, None)
            .map(|(energy, _)| energy)
    }

    /// Evaluate both quantities from the same minimum-image displacements.
    pub fn pair_energy_and_forces<P: DifferentiablePairPotential>(
        &mut self,
        system: &ParticleSystem<D>,
        potential: &P,
    ) -> Result<ParticlePairForces<D>, ComputeError> {
        system.check_parallel_potential(potential)?;
        let forces = self.ctx.filled_buffer(&[system.len()], [0.0; D])?;
        self.with_forces(system, potential, forces)
    }

    fn with_forces<P: DifferentiablePairPotential>(
        &mut self,
        system: &ParticleSystem<D>,
        potential: &P,
        mut forces: Buffer<[f64; D]>,
    ) -> Result<ParticlePairForces<D>, ComputeError> {
        let (energy, pair_count) =
            self.evaluate(system, potential, Some((potential, forces.as_mut_slice())))?;
        Ok(ParticlePairForces {
            energy,
            forces: forces.into_vec(),
            pair_count,
        })
    }

    fn evaluate<P: PairPotential>(
        &mut self,
        system: &ParticleSystem<D>,
        potential: &P,
        mut force: Option<(&dyn DifferentiablePairPotential, &mut [[f64; D]])>,
    ) -> Result<(f64, usize), ComputeError> {
        let config = system.configuration();
        let cutoff = system.cell_list.cutoff_squared();
        let cutoff_guard = cutoff.max(f64::MIN_POSITIVE) * (4.0 * D as f64 * f64::EPSILON);
        let mut candidates = system.cell_list.candidate_pairs();
        let batch = self.pairs.len();
        let mut energy = 0.0_f64;
        let mut pair_count = 0usize;
        loop {
            let mut count = 0;
            let vectors = self.displacements.as_mut_slice();
            for (slot, (i, j)) in self.pairs.as_mut_slice().iter_mut().zip(&mut candidates) {
                *slot = (i, j);
                vectors[count] = config
                    .cell()
                    .displacement(config.position(i), config.position(j));
                count += 1;
            }
            if count == 0 {
                break;
            }
            // Keep slots fixed even for the tail. Padding never reaches the potential.
            vectors[count..].fill([0.0; D]);
            self.session.upload(self.vectors, vectors.as_flattened())?;
            self.session.gemm_batch(
                self.scalars,
                self.vectors,
                self.vectors,
                DenseShape {
                    rows: 1,
                    inner: D,
                    cols: 1,
                },
                batch,
            )?;
            let mut scales = self.session.download(self.scalars)?;
            let pairs = &self.pairs.as_slice()[..count];
            let before = pair_count;
            for ((&(i, j), delta), scale) in pairs.iter().zip(vectors.iter()).zip(&mut scales) {
                let mut r2 = *scale;
                // A compensated or fused dot can round across the cutoff. Match
                // OrthorhombicCell::distance_squared there, including equality.
                if (r2 - cutoff).abs() <= cutoff_guard {
                    r2 = delta.iter().map(|x| x * x).sum();
                }
                *scale = 0.0;
                if r2 >= cutoff {
                    continue;
                }
                if r2 <= 0.0 {
                    return Err(ComputeError::InvalidInput("coincident particle pair"));
                }
                let a = config.species_of(i);
                let b = config.species_of(j);
                energy += potential.energy(a, b, r2);
                if !energy.is_finite() {
                    return Err(ComputeError::NonFinite("particle pair energy"));
                }
                pair_count = pair_count
                    .checked_add(1)
                    .ok_or(ComputeError::ShapeOverflow)?;
                if let Some((model, _)) = &force {
                    // delta = r_j - r_i, hence F_i = (dU/dr) delta / r.
                    *scale = model.radial_derivative(a, b, r2) / r2.sqrt();
                    if !scale.is_finite() {
                        return Err(ComputeError::NonFinite("particle force scale"));
                    }
                }
            }
            if pair_count == before {
                continue;
            }
            if let Some((_, forces)) = &mut force {
                self.session.upload(self.scalars, &scales)?;
                drop(scales);
                self.session.gemm_batch(
                    self.projected,
                    self.vectors,
                    self.scalars,
                    DenseShape {
                        rows: D,
                        inner: 1,
                        cols: 1,
                    },
                    batch,
                )?;
                let projected = self.session.download(self.projected)?;
                Self::accumulate_forces(pairs, &projected, forces)?;
            }
        }
        Ok((energy, pair_count))
    }

    fn accumulate_forces(
        pairs: &[(usize, usize)],
        projected: &[f64],
        forces: &mut [[f64; D]],
    ) -> Result<(), ComputeError> {
        for (&(i, j), vector) in pairs.iter().zip(projected.as_chunks::<D>().0) {
            for (axis, &component) in vector.iter().enumerate() {
                forces[i][axis] += component;
                forces[j][axis] -= component;
                if !forces[i][axis].is_finite() || !forces[j][axis].is_finite() {
                    return Err(ComputeError::NonFinite("particle net force"));
                }
            }
        }
        Ok(())
    }
}
