//! Carlo lifecycle for the four-operator sector, independent of MatrixCthyb archives.
use super::{BathLevel, LocalMatrixTrace, MatrixG4};
use carlo_rs::{CarloError, Context, FromParams, MonteCarlo, Params};
use nalgebra::{DMatrix, DVector};
use rand_xoshiro::Xoshiro256PlusPlus;

fn invalid(field: &str, reason: impl ToString) -> CarloError {
    CarloError::InvalidConfig {
        field: field.into(),
        reason: reason.to_string(),
    }
}

impl MatrixG4 {
    fn configured(p: &Params) -> Result<Self, CarloError> {
        p.assert_known(&[
            "beta", "epsilon", "u", "bath", "a", "b", "n", "m", "transfer",
        ])?;
        fn read<T: std::str::FromStr>(p: &Params, key: &str) -> Result<T, CarloError> {
            p.get(key)
                .ok_or_else(|| invalid(key, "missing or invalid value"))
        }
        let epsilon: f64 = read(p, "epsilon")?;
        let u: f64 = read(p, "u")?;
        let energies = DVector::from_vec(vec![0., epsilon, epsilon, 2. * epsilon + u]);
        let local = LocalMatrixTrace::new(read(p, "beta")?, 2, DMatrix::from_diagonal(&energies))
            .map_err(|e| invalid("local", e))?;
        let levels: Vec<[f64; 2]> =
            serde_json::from_str(&read::<String>(p, "bath")?).map_err(|e| invalid("bath", e))?;
        let bath = levels
            .into_iter()
            .map(|[energy, coupling]| BathLevel { energy, coupling })
            .collect();
        Self::new(
            local,
            bath,
            (read(p, "a")?, read(p, "n")?),
            (read(p, "b")?, read(p, "m")?),
            read(p, "transfer")?,
        )
        .map_err(|e| invalid("MatrixG4", e))
    }

    #[cfg(feature = "hdf5")]
    fn identity(&self) -> Vec<u64> {
        // The three phase coefficients identify n, n+transfer and m+transfer.
        let mut id = vec![
            self.core.local.beta().to_bits(),
            self.spins[0] as u64,
            self.spins[1] as u64,
        ];
        id.extend(self.phase.map(f64::to_bits));
        id.extend(self.core.local.hamiltonian().iter().map(|x| x.to_bits()));
        for level in &self.core.bath[0] {
            id.extend([level.energy.to_bits(), level.coupling.to_bits()]);
        }
        id
    }
}

impl FromParams for MatrixG4 {
    fn validate_params(p: &Params) -> Result<(), CarloError> {
        Self::configured(p).map(drop)
    }

    fn from_params(p: &Params, _: &mut Self::Rng) -> Result<Self, CarloError> {
        Self::configured(p)
    }
}

impl MonteCarlo for MatrixG4 {
    type Rng = Xoshiro256PlusPlus;

    fn name(&self) -> &'static str {
        "MatrixG4"
    }

    fn check_runtime(&self) -> Result<(), CarloError> {
        self.core
            .check_state()
            .map_err(|e| invalid("MatrixG4.runtime", e))
    }

    fn sweep(&mut self, ctx: &mut Context<Self::Rng>) {
        if self.core.runtime_error().is_some() {
            return;
        }
        for _ in 0..4 {
            ctx.record_attempts(1);
            match self.step(&mut ctx.rng) {
                Ok(true) => ctx.record_accepted_moves(1),
                Ok(false) => (),
                Err(_) => return,
            }
        }
    }

    fn measure(&mut self, ctx: &mut Context<Self::Rng>) {
        let Ok(row) = MatrixG4::measure(self) else {
            return;
        };
        let [re, im] = row.numerator;
        if let Err(e) = ctx.try_measure_array("MatrixG4", &[re, im, row.denominator, 0.]) {
            self.core.fail(&e.to_string());
        }
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_schema() -> Option<&'static str> {
        Some("qmc/matrix-g4/v1")
    }

    #[cfg(feature = "hdf5")]
    fn checkpoint_bytes(&self) -> Result<Vec<u8>, CarloError> {
        self.check_runtime()?;
        let events: Vec<_> = self
            .core
            .events
            .iter()
            .map(|e| (e.flavour, e.kind == super::Create, e.tau.to_bits()))
            .collect();
        Ok(serde_json::to_vec(&(
            1u8,
            self.identity(),
            events,
            self.times.map(|t| t.map(f64::to_bits)),
            self.core.weight.sign.to_bits(),
            self.core.weight.log_abs.to_bits(),
        ))?)
    }

    #[cfg(feature = "hdf5")]
    fn restore_checkpoint_bytes(&mut self, bytes: &[u8]) -> Result<(), CarloError> {
        use super::{Annihilate, Create, LocalOperator};
        type Snapshot = (
            u8,
            Vec<u64>,
            Vec<(usize, bool, u64)>,
            Option<[u64; 3]>,
            u64,
            u64,
        );
        let bad = |reason: &str| CarloError::CheckpointCorrupted {
            detail: format!("MatrixG4: {reason}"),
        };
        let (version, id, raw, times, sign, log_abs): Snapshot =
            serde_json::from_slice(bytes).map_err(|_| bad("invalid payload"))?;
        if version != 1 || id != self.identity() {
            return Err(bad("schema, model or frequency mismatch"));
        }
        let beta = self.core.local.beta();
        let times = times.map(|t| t.map(f64::from_bits));
        if times.is_some_and(|t| {
            t.iter()
                .enumerate()
                .any(|(i, &x)| !(0. < x && x < beta) || t[..i].contains(&x))
        }) {
            return Err(bad("invalid worm times"));
        }
        let mut events = Vec::with_capacity(raw.len());
        let mut balance = [0isize; 2];
        let mut last = 0.;
        for (flavour, create, bits) in raw {
            let tau = f64::from_bits(bits);
            if flavour >= 2
                || !(last < tau && tau < beta)
                || times.is_some_and(|t| t.contains(&tau))
            {
                return Err(bad("invalid bath event"));
            }
            last = tau;
            balance[flavour] += if create { 1 } else { -1 };
            events.push(LocalOperator {
                flavour,
                tau,
                kind: if create { Create } else { Annihilate },
            });
        }
        if balance != [0; 2] {
            return Err(bad("unbalanced bath string"));
        }
        let external = self.external(times);
        let (trace, weight) = self
            .core
            .evaluate_string(&events, external.as_slice().as_flattened())
            .map_err(bad)?;
        if weight.sign.abs() != 1.
            || !weight.log_abs.is_finite()
            || weight.sign.to_bits() != sign
            || weight.log_abs.to_bits() != log_abs
        {
            return Err(bad("inconsistent weight"));
        }
        self.core.events = events;
        self.core.trace = trace;
        self.core.weight = weight;
        self.times = times;
        self.core.failure.take();
        Ok(())
    }
}
