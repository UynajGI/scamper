use super::{
    physics::finite, ExtendedModel, Hamiltonian, Outcome, Prepared, State, Step, SCHEMA, VERSION,
};
use carlo_rs::compute::dense::DenseMatrix;
use rand::{RngExt, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;

type Sweep = fn(&Hamiltonian, &mut [usize], &Step<'_>) -> Outcome<()>;
type Measurement = fn(&Hamiltonian, &[usize], &Step<'_>) -> Outcome<f64>;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    identity: Value,
    state: Vec<usize>,
}

struct Chain {
    point: carlo_rs::extension::Point,
    operations: BTreeMap<String, carlo_rs::extension::Implementation>,
    chain: usize,
    snapshot: Snapshot,
    h: Hamiltonian,
    sweep: Sweep,
    measurements: BTreeMap<String, Measurement>,
    gpu: BTreeMap<String, DenseMatrix>,
}

pub(super) fn open(
    model: &ExtendedModel,
    prepared: Prepared,
    step: &Step<'_>,
    checkpoint: Option<&[u8]>,
) -> Outcome<Box<dyn State>> {
    let Prepared { plan, h, gpu } = prepared;
    let p = &plan.point;
    let update = model.update_component(&p.update)?;
    // Observable additions, target extensions and hardware changes do not
    // affect the stochastic process. Only bind parameters used for transitions.
    let mut parameters = p.parameters.clone();
    parameters.retain(|k, _| {
        k == "beta" || h.parameters.contains(k) || update.parameters.contains_key(k)
    });
    let identity = json!({"schema":SCHEMA,"version":VERSION,"point":p.id,"chain":step.chain,"seed":p.seed,
        "definition":p.definition,"update":p.update,"update_version":update.version,"parameters":parameters});
    let snapshot = match checkpoint {
        Some(bytes) => {
            let saved: Snapshot =
                serde_json::from_slice(bytes).map_err(|e| format!("classical checkpoint: {e}"))?;
            if saved.identity != identity {
                return Err("incompatible classical checkpoint or chain".into());
            }
            h.validate(&saved.state)?;
            saved
        }
        None => Snapshot {
            identity,
            state: vec![0; h.topology().sites.len()],
        },
    };
    let sweep = model
        .updates
        .get(&p.update)
        .map_or(builtin_sweep as Sweep, |u| u.sweep);
    let mut measurements = BTreeMap::new();
    for name in &p.observables {
        let measure = match name.as_str() {
            "energy" => energy as Measurement,
            "magnetization" => magnetization as Measurement,
            _ => model.observables[name].measure,
        };
        measurements.insert(name.clone(), measure);
    }
    Ok(Box::new(Chain {
        point: plan.point,
        operations: plan.operations,
        chain: step.chain,
        snapshot,
        h,
        sweep,
        measurements,
        gpu,
    }))
}

fn builtin_sweep(h: &Hamiltonian, state: &mut [usize], step: &Step<'_>) -> Outcome<()> {
    sweep_with(h, state, step, |s, i, x| h.delta(s, i, x), |_| {})
}

// The serial and group paths must consume exactly the same draws, including
// Metropolis' conditional acceptance draw and the heat-bath threshold.
fn sweep_with(
    h: &Hamiltonian,
    state: &mut [usize],
    step: &Step<'_>,
    mut delta: impl FnMut(&[usize], usize, usize) -> Outcome<f64>,
    mut commit: impl FnMut(&mut usize),
) -> Outcome<()> {
    let p = &step.plan.point;
    let beta = p.parameters["beta"].as_f64().ok_or("invalid beta")?;
    let passes = p.parameters["passes"].as_u64().ok_or("invalid passes")?;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(step.seed);
    let q = h.spins().len();
    let mut weights = vec![0.0; q];
    for _ in 0..passes {
        for site in 0..state.len() {
            if p.update == "metropolis" {
                // The symmetric proposal includes the current state so beta=0
                // remains ergodic even on a single two-state site.
                let proposed = rng.random_range(0..q);
                let delta = delta(state, site, proposed)?;
                if delta <= 0.0 || rng.random::<f64>() < (-beta * delta).exp() {
                    state[site] = proposed;
                }
            } else {
                let mut minimum = f64::INFINITY;
                for (i, weight) in weights.iter_mut().enumerate() {
                    *weight = delta(state, site, i)?;
                    minimum = minimum.min(*weight);
                }
                let mut sum = 0.0;
                for weight in &mut weights {
                    *weight = if beta == 0.0 {
                        1.0
                    } else {
                        (-beta * (*weight - minimum)).exp()
                    };
                    sum += *weight;
                }
                let mut threshold = rng.random::<f64>() * sum;
                for (i, &weight) in weights.iter().enumerate() {
                    if weight > 0.0 {
                        state[site] = i;
                        if threshold < weight {
                            break;
                        }
                        threshold -= weight;
                    }
                }
            }
            commit(&mut state[site]);
        }
    }
    Ok(())
}

fn energy(h: &Hamiltonian, state: &[usize], _: &Step<'_>) -> Outcome<f64> {
    h.total_energy(state)
}
fn magnetization(h: &Hamiltonian, state: &[usize], _: &Step<'_>) -> Outcome<f64> {
    finite(state.iter().map(|&i| h.spins()[i]).sum())
}

impl Chain {
    fn check_step(&self, step: &Step<'_>) -> Outcome<()> {
        if step.chain != self.chain
            || step.plan.point != self.point
            || step.plan.operations != self.operations
        {
            return Err("classical chain or operation plan mismatch".into());
        }
        Ok(())
    }
}

impl State for Chain {
    fn supports_group(&self) -> bool {
        super::group_supported(&self.point.update)
    }

    #[cfg(feature = "mpi")]
    fn update_group(
        &mut self,
        step: &Step<'_>,
        comm: &carlo_rs::extension::mpi::topology::SimpleCommunicator,
    ) -> Outcome<()> {
        use carlo_rs::extension::mpi::{collective::SystemOperation, traits::*};

        let leader = comm.process_at_rank(0);
        // Agree on the transition inputs before entering variable-size collectives.
        // Measurement plans can differ between hosts and do not enter this identity.
        let identity = self.snapshot.identity.to_string();
        let header = [step.sweep, step.seed, identity.len() as u64];
        let mut expected = header;
        leader.broadcast_into(&mut expected[..]);
        let invalid = i32::from(
            !self.supports_group() || self.check_step(step).is_err() || header != expected,
        );
        let mut mismatch = 0_i32;
        comm.all_reduce_into(&invalid, &mut mismatch, SystemOperation::max());
        if mismatch != 0 {
            return Err(
                "classical MPI group requires a built-in update and matching chain steps".into(),
            );
        }
        let mut reference = identity.as_bytes().to_vec();
        for chunk in reference.chunks_mut(1 << 20) {
            leader.broadcast_into(chunk);
        }
        let invalid = i32::from(reference != identity.as_bytes());
        comm.all_reduce_into(&invalid, &mut mismatch, SystemOperation::max());
        if mismatch != 0 {
            return Err("classical MPI transition identity mismatch".into());
        }
        let state = &mut self.snapshot.state;
        for chunk in state.chunks_mut(1 << 20) {
            leader.broadcast_into(chunk);
        }
        let rank = comm.rank() as usize;
        let size = comm.size() as usize;
        let h = &self.h;
        let mut owned = Vec::new();
        let mut gathered = Vec::new();
        let mut first = (step.sweep % size as u64) as usize;
        sweep_with(
            h,
            state,
            step,
            |s, site, proposed| {
                owned.clear();
                for (slot, change) in h.changes(s, site, proposed).enumerate() {
                    // Exactly one owner per slot. MAX over unsigned bits and zero
                    // transports even negative values and NaNs without FP reordering.
                    owned.push(if (first + slot) % size == rank {
                        change().to_bits()
                    } else {
                        0
                    });
                }
                first = (first + 1) % size;
                gathered.resize(owned.len(), 0_u64);
                for (src, dst) in owned.chunks(1 << 20).zip(gathered.chunks_mut(1 << 20)) {
                    comm.all_reduce_into(src, dst, SystemOperation::max());
                }
                Hamiltonian::sum_changes(gathered.iter().copied().map(f64::from_bits))
            },
            |selected| leader.broadcast_into(selected),
        )?;
        h.validate(state)
    }

    fn update(&mut self, step: &Step<'_>) -> Outcome<()> {
        self.check_step(step)?;
        (self.sweep)(&self.h, &mut self.snapshot.state, step)?;
        self.h.validate(&self.snapshot.state)
    }
    fn measure(&mut self, step: &Step<'_>, name: &str) -> Outcome<Value> {
        self.check_step(step)?;
        let measure = self
            .measurements
            .get(name)
            .ok_or_else(|| format!("unplanned observable {name}"))?;
        let state = &self.snapshot.state;
        let result = if let Some(matrix) = self.gpu.get_mut(name) {
            let features = match name {
                "energy" => self.h.features(state),
                "magnetization" => state.iter().map(|&i| self.h.spins()[i]).collect(),
                _ => return Err(format!("no GPU kernel for {name}")),
            };
            matrix
                .apply(&features)
                .map_err(|e| format!("{name} GPU: {e}"))?[0]
        } else {
            measure(&self.h, state, step)?
        };
        Ok(json!(finite(result)?))
    }
    fn checkpoint(&self) -> Outcome<Vec<u8>> {
        serde_json::to_vec(&self.snapshot).map_err(|e| e.to_string())
    }
}
