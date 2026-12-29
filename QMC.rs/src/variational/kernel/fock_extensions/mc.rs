//! Carlo adapter. One sweep is an entire independent trajectory, so bins
//! never mix different beta points or count adjacent time steps as replicates.
use carlo_rs::{Context, MonteCarlo};
use rand::RngExt;
use rand_xoshiro::Xoshiro256PlusPlus;

use super::super::fciqmc::{FciqmcOptions, ProjectedEnergy};
use super::{
    ccmc::CoupledCluster,
    dmqmc::DensityMatrix,
    initiator::{Replica, Rule},
    Error, FockState, Sector,
};

pub const NUMERATOR: &str = "FockEnergyNumerator";
pub const DENOMINATOR: &str = "FockEnergyDenominator";

/// Per-trajectory settings. Use separate runs for different methods and β.
#[derive(Clone, Copy, Debug)]
pub enum Method {
    /// Sum overlap moments after the per-pair warmup.
    Overlap {
        reference: FockState,
        initial: i64,
        options: FciqmcOptions,
        rule: Rule,
        warmup: usize,
    },
    /// One identity start propagated to beta = steps * dbeta.
    Thermal {
        population: usize,
        dbeta: f64,
        shift: f64,
    },
    /// Use the previous projected estimate as shift after the first step.
    Cluster {
        reference: FockState,
        initial: i64,
        rank: usize,
        dt: f64,
        samples: usize,
        warmup: usize,
    },
}

/// Carlo owns the master RNG and all inter-trajectory statistics. Check
/// `status` before consuming results. Checkpoints are between trajectories.
pub struct Trials<'a> {
    sector: &'a Sector,
    method: Method,
    steps: usize,
    result: Result<Option<ProjectedEnergy>, Error>,
}
impl<'a> Trials<'a> {
    pub fn new(sector: &'a Sector, method: Method, steps: usize) -> Result<Self, Error> {
        let warmup = match method {
            Method::Overlap {
                reference,
                initial,
                options,
                rule,
                warmup,
            } => {
                Replica::new(sector, reference, initial, options, rule, 0)?;
                warmup
            }
            Method::Thermal {
                population,
                dbeta,
                shift,
            } => {
                super::time_step(dbeta)?;
                if population == 0 || population > i64::MAX as usize || !shift.is_finite() {
                    return Err(Error::InvalidOptions("invalid thermal trajectory"));
                }
                0
            }
            Method::Cluster {
                reference,
                initial,
                rank,
                dt,
                samples,
                warmup,
            } => {
                super::time_step(dt)?;
                CoupledCluster::new(sector, reference, rank, initial)?;
                if samples == 0 {
                    return Err(Error::InvalidOptions("zero cluster samples"));
                }
                warmup
            }
        };
        if steps <= warmup {
            return Err(Error::InvalidOptions("no production steps"));
        }
        Ok(Self {
            sector,
            method,
            steps,
            result: Ok(None),
        })
    }
    /// Raw moments for the most recent trajectory, before Carlo binning.
    /// Empty at construction and immediately after restoring a checkpoint.
    pub fn last(&self) -> Result<Option<&ProjectedEnergy>, &Error> {
        self.result.as_ref().map(Option::as_ref)
    }
    pub fn status(&self) -> Result<(), &Error> {
        self.result.as_ref().map(|_| ())
    }
    fn trajectory(&self, rng: &mut Xoshiro256PlusPlus) -> Result<ProjectedEnergy, Error> {
        let mut total = ProjectedEnergy {
            numerator: 0.,
            denominator: 0.,
        };
        let mut add = |e: ProjectedEnergy| {
            total.numerator += e.numerator;
            total.denominator += e.denominator;
        };
        match self.method {
            Method::Overlap {
                reference,
                initial,
                options,
                rule,
                warmup,
            } => {
                let make =
                    |seed| Replica::new(self.sector, reference, initial, options, rule, seed);
                let mut a = make(rng.random())?;
                let mut b = make(rng.random())?;
                for i in 0..self.steps {
                    a.step()?;
                    b.step()?;
                    if i >= warmup {
                        add(a.overlap_energy(&b)?);
                    }
                }
            }
            Method::Thermal {
                population,
                dbeta,
                shift,
            } => {
                let mut dm = DensityMatrix::identity(self.sector, population, rng)?;
                for _ in 0..self.steps {
                    dm.step(dbeta, shift, rng)?;
                }
                add(dm.energy());
            }
            Method::Cluster {
                reference,
                initial,
                rank,
                dt,
                samples,
                warmup,
            } => {
                let mut cc = CoupledCluster::new(self.sector, reference, rank, initial)?;
                let mut shift = 0.;
                for i in 0..self.steps {
                    let e = cc.step(dt, shift, samples, rng)?;
                    shift = e.numerator / e.denominator;
                    if i >= warmup {
                        add(e);
                    }
                }
            }
        }
        if !total.numerator.is_finite() || !total.denominator.is_finite() {
            return Err(Error::NonFinite("trajectory moments"));
        }
        Ok(total)
    }
}
impl MonteCarlo for Trials<'_> {
    type Rng = Xoshiro256PlusPlus;

    fn check_runtime(&self) -> Result<(), carlo_rs::CarloError> {
        self.status()
            .map_err(|error| carlo_rs::CarloError::InvalidConfig {
                field: "Trials.runtime".into(),
                reason: error.to_string(),
            })
    }

    fn name(&self) -> &'static str {
        "FockTrials"
    }
    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        if self.status().is_ok() {
            self.result = self.trajectory(&mut ctx.rng).map(Some);
        }
    }
    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        if let Ok(Some(e)) = &self.result {
            ctx.measure(NUMERATOR, e.numerator);
            ctx.measure(DENOMINATOR, e.denominator);
        }
    }
    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some("qmc-rs-fock-trials-v1")
    }
    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, carlo_rs::CarloError> {
        self.status()
            .map_err(|e| carlo_rs::CarloError::CheckpointCorrupted {
                detail: e.to_string(),
            })?;
        // There are no persistent walkers between trials. Bind the Carlo
        // checkpoint to the ordered basis, every column and run parameters.
        let basis: Vec<_> = self.sector.states.iter().map(|s| (s.up, s.down)).collect();
        use super::super::fciqmc::ShiftControl;
        use serde_json::json;
        let method = match self.method {
            Method::Overlap {
                reference,
                initial,
                options,
                rule,
                warmup,
            } => {
                let control = match options.shift_control {
                    ShiftControl::Fixed => json!(["fixed"]),
                    ShiftControl::DoubleLog {
                        target_walkers,
                        damping,
                        restoring,
                    } => json!(["double_log", target_walkers, damping, restoring]),
                };
                let filter = match rule {
                    Rule::Simple(t) => ("simple", t),
                    Rule::Occupied(t) => ("occupied", t),
                };
                json!([
                    "overlap",
                    reference.up,
                    reference.down,
                    initial,
                    options.time_step,
                    options.initial_shift,
                    control,
                    filter,
                    warmup
                ])
            }
            Method::Thermal {
                population,
                dbeta,
                shift,
            } => json!(["thermal", population, dbeta, shift]),
            Method::Cluster {
                reference,
                initial,
                rank,
                dt,
                samples,
                warmup,
            } => json!([
                "cluster",
                reference.up,
                reference.down,
                initial,
                rank,
                dt,
                samples,
                warmup
            ]),
        };
        serde_json::to_vec(&(
            basis,
            &self.sector.diagonal,
            &self.sector.edges,
            self.steps,
            method,
        ))
        .map_err(|e| carlo_rs::CarloError::CheckpointCorrupted {
            detail: e.to_string(),
        })
    }
    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), carlo_rs::CarloError> {
        if bytes != self.checkpoint_bytes()? {
            return Err(carlo_rs::CarloError::CheckpointCorrupted {
                detail: "Fock trajectory or Hamiltonian changed".into(),
            });
        }
        self.result = Ok(None);
        Ok(())
    }
}
