//! One Carlo sweep is four proposals, including rejected moves.
use super::{BathLevel, KanamoriInteraction, MatrixCthyb};
use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use rand_xoshiro::Xoshiro256PlusPlus;

fn invalid(field: &str, reason: impl ToString) -> CarloError {
    CarloError::InvalidConfig {
        field: field.into(),
        reason: reason.to_string(),
    }
}

impl MatrixCthyb {
    fn configured(p: &Params) -> Result<Self, CarloError> {
        p.assert_known(&["beta", "epsilon", "u", "j", "bath", "bins"])?;
        let number = |key| {
            p.get::<f64>(key)
                .ok_or_else(|| invalid(key, "expected a number"))
        };
        let list = |key| {
            p.get::<String>(key)
                .ok_or_else(|| invalid(key, "expected JSON array"))
        };
        let epsilon: Vec<f64> =
            serde_json::from_str(&list("epsilon")?).map_err(|e| invalid("epsilon", e))?;
        let levels: Vec<Vec<[f64; 2]>> =
            serde_json::from_str(&list("bath")?).map_err(|e| invalid("bath", e))?;
        let bath = levels
            .into_iter()
            .map(|orbital| {
                orbital
                    .into_iter()
                    .map(|[e, v]| BathLevel::new(e, v))
                    .collect()
            })
            .collect::<Result<Vec<Vec<_>>, _>>()
            .map_err(|e| invalid("bath", e))?;
        let (u, j) = (number("u")?, number("j")?);
        let interaction =
            KanamoriInteraction::new(u, u - 2. * j, j, j).map_err(|e| invalid("interaction", e))?;
        let bins = p
            .get("bins")
            .ok_or_else(|| invalid("bins", "expected integer"))?;
        Self::kanamori(number("beta")?, &epsilon, interaction, bath, bins)
            .map_err(|e| invalid("matrix_cthyb", e))
    }
}

impl FromParams for MatrixCthyb {
    fn validate_params(p: &Params) -> Result<(), CarloError> {
        Self::configured(p).map(drop)
    }
    fn from_params(p: &Params, _: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::configured(p)
    }
}

impl MonteCarlo for MatrixCthyb {
    type Rng = Xoshiro256PlusPlus;

    fn name(&self) -> &'static str {
        "MatrixCthyb"
    }

    fn check_runtime(&self) -> Result<(), CarloError> {
        self.check_state()
            .map_err(|error| invalid("MatrixCthyb.runtime", error))
    }

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        if self.runtime_error().is_some() {
            return;
        }
        for attempted in 1..=4 {
            if self.step(&mut ctx.rng).is_err() {
                ctx.record_attempts(attempted);
                return;
            }
        }
        ctx.record_attempts(4);
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let Ok(m) = MatrixCthyb::measure(self) else {
            return;
        };
        ctx.measure("MatrixSign", m.sign);
        ctx.measure("MatrixDenominator", m.denominator);
        ctx.measure("MatrixOrder", m.order as f64 * m.denominator);
        ctx.try_measure_array("MatrixOccupations", &m.occupations)
            .expect("fixed occupation shape");
        ctx.try_measure_array("MatrixGreen", &m.green)
            .expect("fixed Green shape");
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some("qmc/matrix-cthyb/v1")
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        use super::Create;
        if let Some(reason) = self.runtime_error() {
            return Err(invalid("matrix_cthyb", reason));
        }
        let events: Vec<_> = self
            .events
            .iter()
            .map(|e| (e.flavour, e.kind == Create, e.tau.to_bits()))
            .collect();
        let external = self.external.map(|(f, t)| (f, t.to_bits()));
        Ok(serde_json::to_vec(&(
            1u8,
            self.identity(),
            events,
            external,
            self.weight.sign.to_bits(),
            self.weight.log_abs.to_bits(),
        ))?)
    }

    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        use super::{Annihilate, Create, LocalOperator};
        type Snapshot = (
            u8,
            Vec<u64>,
            Vec<(usize, bool, u64)>,
            Option<(usize, u64)>,
            u64,
            u64,
        );
        let bad = |s: &str| CarloError::CheckpointCorrupted {
            detail: format!("matrix CT-HYB: {s}"),
        };
        let (version, model, raw, head, sign, log_abs): Snapshot =
            serde_json::from_slice(bytes).map_err(|_| bad("invalid payload"))?;
        if version != 1 || model != self.identity() {
            return Err(bad("schema or model mismatch"));
        }
        let n = self.local.flavours();
        let external = head.map(|(f, t)| (f, f64::from_bits(t)));
        if external.is_some_and(|(f, t)| f >= n || !(0.0..self.local.beta()).contains(&t)) {
            return Err(bad("external pair"));
        }
        let mut events = Vec::with_capacity(raw.len());
        let mut balance = vec![0isize; n];
        let mut last = 0.;
        for (flavour, create, bits) in raw {
            let tau = f64::from_bits(bits);
            if flavour >= n
                || !(last < tau && tau < self.local.beta())
                || external.is_some_and(|(_, t)| t == tau)
            {
                return Err(bad("bath event"));
            }
            last = tau;
            balance[flavour] += if create { 1 } else { -1 };
            events.push(LocalOperator {
                flavour,
                tau,
                kind: if create { Create } else { Annihilate },
            });
        }
        if balance.iter().any(|&x| x != 0) {
            return Err(bad("unbalanced bath string"));
        }
        let (trace, weight) = self.evaluate(&events, external).map_err(bad)?;
        if weight.sign.abs() != 1.
            || !weight.log_abs.is_finite()
            || weight.sign.to_bits() != sign
            || weight.log_abs.to_bits() != log_abs
        {
            return Err(bad("inconsistent weight"));
        }
        self.events = events;
        self.external = external;
        self.trace = trace;
        self.weight = weight;
        self.occupations.take();
        self.failure.take();
        Ok(())
    }
}

#[cfg(feature = "hdf5")]
impl MatrixCthyb {
    // Compare exact bits even for custom Hamiltonians built via Run::from_parts.
    fn identity(&self) -> Vec<u64> {
        let mut id = vec![
            self.local.beta().to_bits(),
            self.bins as u64,
            self.local.flavours() as u64,
            u64::from(self.spin_swaps),
        ];
        id.extend(self.local.hamiltonian().iter().map(|x| x.to_bits()));
        for orbital in &self.bath {
            id.push(orbital.len() as u64);
            for level in orbital {
                id.extend([level.energy.to_bits(), level.coupling.to_bits()]);
            }
        }
        id
    }
}
