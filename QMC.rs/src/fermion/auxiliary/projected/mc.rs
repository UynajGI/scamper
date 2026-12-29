use super::{FieldError, ProjectedChain, Xoshiro256PlusPlus};
use carlo_rs::{Context, MonteCarlo};

#[test]
fn failed_projected_measurement_stops_run() {
    use crate::{
        fermion::{auxiliary::ProjectedModel, HubbardModel},
        graph::CsrGraph,
    };
    use rand::SeedableRng;
    let base = HubbardModel::new(CsrGraph::from_edges(1, []).unwrap(), 1., 0., 0., 1., 2).unwrap();
    let model = ProjectedModel::kondo(base, 1.).unwrap();
    let chain = ProjectedChain::new(model, vec![1; 2])
        .unwrap()
        .with_binsize(2)
        .unwrap();
    let ctx = Context::new_with_binsize(Xoshiro256PlusPlus::seed_from_u64(42), 0, 2);
    let mut run = carlo_rs::Run::from_parts(
        ctx,
        chain,
        carlo_rs::TaskId(0),
        carlo_rs::RunId(0),
        carlo_rs::RunConfig {
            thermalization_sweeps: 0,
            binsize: 2,
            ..Default::default()
        },
    );
    assert_eq!(run.try_step().unwrap(), 1);
    run.mc_mut().bins.sum[0] = f64::INFINITY;
    let result = run.try_step();
    assert!(run.mc().status().is_err());
    assert_eq!((run.sweep_count(), run.sweeps_done()), (1, 1));
    assert!(result.is_err());
    assert_eq!(run.step(), 0);
    #[cfg(feature = "hdf5")]
    assert!(run.mc().checkpoint_bytes().is_err());
    assert!(run.try_finalize(42).is_err());
}

#[derive(Default)]
pub(super) struct Bins {
    size: usize,
    count: usize,
    sum: [f64; 3],
    complete: Vec<[f64; 3]>,
}

impl ProjectedChain {
    /// Select independent atomic draws for Carlo sweeps before sampling.
    /// Requires zero hopping and mu=0 Kondo atoms. Direct `step` stays local.
    /// Also records ProjectedMeanField. If equilibrium D or any path's
    /// exp(-a |S|) can fall below the normal f64 range, the entire run omits
    /// ProjectedDoubleSigned and joint bins. Even above that threshold,
    /// rare paths can make sample errors unreliable.
    pub fn with_atomic_heat_bath(mut self) -> Result<Self, FieldError> {
        self.check_bath_selection()?;
        self.heat_bath = Some(super::heat_bath::AtomicHeatBath::new(&self.model)?);
        Ok(self)
    }

    /// Zero hopping and mu=0. Carlo records the two correlated weights for `bridge_log_double`.
    pub fn with_atomic_bridge(mut self) -> Result<Self, FieldError> {
        self.check_bath_selection()?;
        if self.bins.size != 0 {
            return Err(FieldError::Invalid);
        }
        let mut bath = super::heat_bath::AtomicHeatBath::new(&self.model)?;
        bath.bridge = true;
        self.heat_bath = Some(bath);
        Ok(self)
    }

    /// Select independent Carlo draws for a two-site Z₂ model with one link,
    /// charges [1, 1] and h > 0. Direct `step` stays local. Also records
    /// ProjectedMeanField. Build the transfer tables once before sampling.
    pub fn with_link_heat_bath(mut self) -> Result<Self, FieldError> {
        self.check_bath_selection()?;
        self.link_bath = Some(super::link_bath::LinkBath::new(&self.model)?);
        Ok(self)
    }

    /// Opt into Z₂ Metropolis mixing for both step and Carlo sweeps.
    /// Select a single flip, periodic link segment or full-time site gauge
    /// transformation with probabilities 2/8, 5/8 and 1/8 respectively.
    /// Exclusive with heat baths and bridging. Select before collecting bins.
    pub fn with_gauge_mixing(mut self) -> Result<Self, FieldError> {
        self.check_bath_selection()?;
        if !matches!(self.model.sector, super::Sector::Gauge { .. })
            || self
                .fields
                .len()
                .checked_mul(self.model.base.slices())
                .is_none()
        {
            return Err(FieldError::Invalid);
        }
        self.gauge_mixing = true;
        Ok(self)
    }

    pub(super) fn check_bath_selection(&self) -> Result<(), FieldError> {
        self.status()?;
        if self.heat_bath.is_some()
            || self.link_bath.is_some()
            || self.gauge_mixing
            || self.kondo_segments
            || self.bins.count != 0
            || !self.bins.complete.is_empty()
        {
            return Err(FieldError::Invalid);
        }
        Ok(())
    }

    fn omit_double(&self) -> bool {
        self.heat_bath.is_some_and(|bath| bath.omit_double)
    }

    /// Enable paired analysis before sampling. Use the Carlo run bin size.
    pub fn with_binsize(mut self, size: usize) -> Result<Self, FieldError> {
        if size == 0 || self.bins.size != 0 || self.is_bridge() {
            return Err(FieldError::Invalid);
        }
        self.bins.size = size;
        Ok(self)
    }

    /// Complete bins of signed double occupancy, signed electric field and sign.
    /// For paired_ratio, map each row to [row[i], 0., row[2], 0.].
    pub fn joint_bins(&self) -> &[[f64; 3]] {
        &self.bins.complete
    }

    #[cfg(feature = "hdf5")]
    fn identity(&self) -> String {
        use super::Sector;
        let b = &self.model.base;
        let edges: Vec<_> = b
            .graph()
            .edges()
            .iter()
            .map(|e| (e.source, e.target))
            .collect();
        let mut sector = match &self.model.sector {
            Sector::Kondo { u, .. } if self.is_bridge() => {
                format!("kondo {} atomic-bridge-v1", u.to_bits())
            }
            Sector::Kondo { u, .. } if self.heat_bath.is_some() => {
                format!("kondo {} atomic-heat-bath-v1", u.to_bits())
            }
            Sector::Kondo { u, .. } => format!("kondo {}", u.to_bits()),
            Sector::Gauge {
                h,
                k,
                loops,
                charges,
            } => format!("z2 {} {} {loops:?} {charges:?}", h.to_bits(), k.to_bits()),
        };
        if self.link_bath.is_some() {
            sector.push_str(" link-heat-bath-v1");
        }
        if self.kondo_segments {
            sector.push_str(" kondo-segments-v1");
        }
        if self.gauge_mixing {
            sector.push_str(" gauge-mixing-v1");
        }
        format!(
            "v1 {} {edges:?} {} {} {} {} {sector} {}",
            b.site_count(),
            b.hopping().to_bits(),
            b.chemical_potential().to_bits(),
            b.beta().to_bits(),
            b.slices(),
            self.bins.size
        )
    }
}

#[cfg(feature = "hdf5")]
type Saved = (String, Vec<i8>, usize, [u64; 3], Vec<[u64; 3]>);

#[cfg(feature = "hdf5")]
fn corrupt(e: impl std::fmt::Display) -> carlo_rs::CarloError {
    carlo_rs::CarloError::CheckpointCorrupted {
        detail: e.to_string(),
    }
}

impl MonteCarlo for ProjectedChain {
    type Rng = Xoshiro256PlusPlus;

    fn check_runtime(&self) -> Result<(), carlo_rs::CarloError> {
        self.status()
            .map_err(|error| carlo_rs::CarloError::InvalidConfig {
                field: "ProjectedChain.runtime".into(),
                reason: error.to_string(),
            })
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some("qmc.fermion.projected.v1")
    }
    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, carlo_rs::CarloError> {
        self.status().map_err(corrupt)?;
        serde_json::to_vec(&(
            self.identity(),
            &self.fields,
            self.bins.count,
            self.bins.sum.map(f64::to_bits),
            self.bins
                .complete
                .iter()
                .map(|b| b.map(f64::to_bits))
                .collect::<Vec<_>>(),
        ))
        .map_err(corrupt)
    }
    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), carlo_rs::CarloError> {
        let (identity, fields, count, partial, rows): Saved =
            serde_json::from_slice(bytes).map_err(corrupt)?;
        let size = self.bins.size;
        let sum = partial.map(f64::from_bits);
        let complete: Vec<_> = rows.into_iter().map(|b| b.map(f64::from_bits)).collect();
        if identity != self.identity()
            || (self.omit_double() && (count != 0 || !complete.is_empty()))
            || count >= size.max(1)
            || (size == 0 && !complete.is_empty())
            || (count == 0 && sum != [0.; 3])
            || sum[2].abs() > count as f64
            || !sum.iter().all(|v| v.is_finite())
            || complete
                .iter()
                .any(|b| b[2].abs() > 1. || !b.iter().all(|v| v.is_finite()))
        {
            return Err(corrupt(FieldError::Checkpoint));
        }
        let mut restored = Self::new(self.model.clone(), fields).map_err(corrupt)?;
        restored.gauge_mixing = self.gauge_mixing;
        restored.kondo_segments = self.kondo_segments;
        restored.heat_bath = self.heat_bath;
        restored.link_bath = self.link_bath.take();
        restored.bins = Bins {
            size,
            count,
            sum,
            complete,
        };
        *self = restored;
        Ok(())
    }
    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        if self.error.is_none() {
            let result = if self.heat_bath.is_some() {
                self.draw_atomic(&mut ctx.rng)
            } else if let Some(bath) = &self.link_bath {
                let fields = bath.draw(&mut ctx.rng);
                self.model.scaled_trace(&fields).map(|(trace, scale)| {
                    self.fields = fields;
                    self.trace = trace;
                    self.scale = scale;
                    true
                })
            } else {
                self.step(&mut ctx.rng)
            };
            match result {
                Ok(accepted) => {
                    ctx.record_attempts(1);
                    ctx.record_accepted_moves(accepted as u64);
                }
                Err(e) => self.error = Some(e),
            }
        }
    }
    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        if self.error.is_some() {
            return;
        }
        if self.is_bridge() {
            match self.bridge_weights() {
                Ok([num, den]) => {
                    ctx.measure("AtomicBridgeNumerator", num);
                    ctx.measure("AtomicBridgeDenominator", den);
                }
                Err(e) => self.error = Some(e),
            }
            return;
        }
        if self.heat_bath.is_some() || self.link_bath.is_some() {
            let sum: i64 = self.fields.iter().map(|&s| i64::from(s)).sum();
            ctx.measure("ProjectedMeanField", sum as f64 / self.fields.len() as f64);
            if self.omit_double() {
                ctx.measure("ProjectedSign", self.trace.weight.signum());
                ctx.measure("ProjectedElectricSigned", 0.);
                return;
            }
        }
        let t = self.trace;
        let row = [
            t.double / t.weight.abs(),
            t.electric / t.weight.abs(),
            t.weight.signum(),
        ];
        let b = &mut self.bins;
        if !row.iter().zip(b.sum).all(|(v, s)| (v + s).is_finite()) {
            self.error = Some(FieldError::Numerical);
            return;
        }
        for (name, v) in [
            "ProjectedDoubleSigned",
            "ProjectedElectricSigned",
            "ProjectedSign",
        ]
        .into_iter()
        .zip(row)
        {
            ctx.measure(name, v);
        }
        if b.size > 0 {
            for (s, v) in b.sum.iter_mut().zip(row) {
                *s += v;
            }
            b.count += 1;
            if b.count == b.size {
                b.complete.push(b.sum.map(|s| s / b.size as f64));
                b.sum = [0.; 3];
                b.count = 0;
            }
        }
    }
}
