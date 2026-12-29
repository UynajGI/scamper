//! Narrow external chains using public physics APIs. These do not serialize
//! the private state of CdetPolaron or SteadyTwoLevel.
use super::*;
use carlo_rs::CarloError;
use nalgebra::{Complex, DMatrix, DVector};
use qmc_rs::diagrammatic::cdet::{PolaronModel, Vertex};
use qmc_rs::steady::trajectory::{LindbladModel, TrajectorySampler};
use rand::RngExt;

fn invalid() -> CarloError {
    CarloError::CheckpointCorrupted {
        detail: "invalid R0 chain state".into(),
    }
}

// Order-two conditional distribution on the same four-site ring as the
// default-column test. Independent uniform proposals have symmetric density
// after sorting. No inference about the full partition function is intended.
struct PairDiagram {
    model: PolaronModel,
    vertices: [Vertex; 2],
}
impl PairDiagram {
    fn new() -> Self {
        Self {
            model: PolaronModel::new(4, 0.5, 0., 0.3, 0.2, 0.4, 2.).unwrap(),
            vertices: [Vertex::new(0, 0.), Vertex::new(0, 1.)],
        }
    }
}
impl MonteCarlo for PairDiagram {
    type Rng = Rng;
    fn sweep(&mut self, ctx: &mut Context<Rng>) {
        let mut proposal = std::array::from_fn(|_| {
            Vertex::new(ctx.rng.random_range(0..4), ctx.rng.random_range(0.0..2.0))
        });
        proposal.sort_by(|a, b| a.tau.total_cmp(&b.tau));
        if ctx.rng.random::<f64>() * self.model.closed_weight(&self.vertices).abs()
            < self.model.closed_weight(&proposal).abs()
        {
            self.vertices = proposal;
        }
    }
    fn measure(&mut self, ctx: &mut Context<Rng>) {
        let sign = self.model.closed_weight(&self.vertices).signum();
        ctx.measure("PairSign", sign);
        ctx.measure(
            "SignedSeparation",
            sign * (self.vertices[1].tau - self.vertices[0].tau),
        );
    }
    fn checkpoint_schema() -> Option<&'static str> {
        Some("r0/polaron-ring4-order2/v1")
    }
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        serde_json::to_vec(&self.vertices.each_ref().map(|v| (v.site, v.tau.to_bits())))
            .map_err(|_| invalid())
    }
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        let saved: [(usize, u64); 2] = serde_json::from_slice(bytes).map_err(|_| invalid())?;
        let pair = saved.map(|(site, t)| Vertex::new(site, f64::from_bits(t)));
        if pair
            .iter()
            .any(|v| v.site >= 4 || !(0.0..2.0).contains(&v.tau))
            || pair[0].tau > pair[1].tau
        {
            return Err(invalid());
        }
        let weight = self.model.closed_weight(&pair);
        if !weight.is_finite() || weight == 0. {
            return Err(invalid());
        }
        self.vertices = pair;
        Ok(())
    }
}

// H=0, one jump operator X, dt=1/4, initial |0>. The trajectory is
// exactly a basis vector. The sampler resets counters on set_initial_state,
// so the adapter carries forward both offsets when loading a snapshot.
struct Flip {
    sampler: TrajectorySampler,
    steps: u64,
    jumps: u64,
}
impl Flip {
    fn new() -> Self {
        let x = DMatrix::from_row_slice(2, 2, &[0., 1., 1., 0.]).map(|x| Complex::new(x, 0.));
        let model = LindbladModel::new(DMatrix::zeros(2, 2), vec![x], 0.25).unwrap();
        Self {
            sampler: TrajectorySampler::new(model).unwrap(),
            steps: 0,
            jumps: 0,
        }
    }
    fn state(&self) -> (usize, u64, u64) {
        (
            usize::from(self.sampler.state()[1].norm_sqr() > 0.5),
            self.steps + self.sampler.steps(),
            self.jumps + self.sampler.jumps(),
        )
    }
}
impl MonteCarlo for Flip {
    type Rng = Rng;
    fn sweep(&mut self, ctx: &mut Context<Rng>) {
        self.sampler.step(&mut ctx.rng);
    }
    fn measure(&mut self, ctx: &mut Context<Rng>) {
        let (bit, steps, jumps) = self.state();
        ctx.measure("Level", bit as f64);
        ctx.measure("JumpRate", jumps as f64 / (0.25 * steps as f64));
    }
    fn checkpoint_schema() -> Option<&'static str> {
        Some("r0/lindblad-X-dt-quarter/v1")
    }
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        serde_json::to_vec(&self.state()).map_err(|_| invalid())
    }
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        let (bit, steps, jumps): (usize, u64, u64) =
            serde_json::from_slice(bytes).map_err(|_| invalid())?;
        if jumps > steps || bit != (jumps % 2) as usize {
            return Err(invalid());
        }
        let mut state = DVector::zeros(2);
        state[bit] = Complex::new(1., 0.);
        self.sampler
            .set_initial_state(&state)
            .map_err(|_| invalid())?;
        self.steps = steps;
        self.jumps = jumps;
        Ok(())
    }
}

fn check<M: MonteCarlo<Rng = Rng>>(build: fn() -> M, label: &str) {
    let cfg = RunConfig {
        measurement_sweeps: 96,
        ..config()
    };
    let path = std::env::temp_dir().join(format!("r0-{label}-{}.h5", std::process::id()));
    let mut a = Run::from_parts(
        Context::new_with_binsize(Rng::seed_from_u64(SEED), 0, 3),
        build(),
        TaskId(3),
        RunId(7),
        cfg.clone(),
    );
    let initial = a.mc().checkpoint_bytes().unwrap();
    a.run(17);
    assert_ne!(initial, a.mc().checkpoint_bytes().unwrap());
    a.write_checkpoint(&path).unwrap();
    let mut b = Run::resume_from_parts(&path, build(), &cfg)
        .unwrap()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    loop {
        assert_eq!(
            a.mc().checkpoint_bytes().unwrap(),
            b.mc().checkpoint_bytes().unwrap()
        );
        if a.is_complete() {
            break;
        }
        a.step();
        b.step();
    }
    let result = a.finalize(SEED);
    assert!(result
        .estimates()
        .iter()
        .any(|(k, v)| !k.starts_with("_ll_") && v.stderr > 0.));
    assert_eq!(columns(result), columns(b.finalize(SEED)));
}
#[test]
fn diagram_vertices_resume() {
    check(PairDiagram::new, "diagram");
}
#[test]
fn jump_trajectory_resume() {
    check(Flip::new, "jump");
}
