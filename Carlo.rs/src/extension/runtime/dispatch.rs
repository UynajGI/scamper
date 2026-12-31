//! Only the calling thread touches MPI. Every rank participates even when it
//! owns no chains or encounters a local model error before a collective.
use super::{Chain, Outcome, Plan};
#[cfg(feature = "mpi")]
use mpi::{environment::Universe, topology::SimpleCommunicator, traits::*};
use serde::{de::DeserializeOwned, Serialize};

pub(super) struct Group {
    pub mode: &'static str,
    pub rank: usize,
    pub size: usize,
    #[cfg(feature = "mpi")]
    world: Option<SimpleCommunicator>,
    #[cfg(feature = "mpi")]
    _universe: Option<Universe>,
}

impl Group {
    pub fn new() -> Outcome<Self> {
        let mode = match std::env::var("SCAMPER_CHAIN_MODE") {
            Ok(value) => value,
            Err(std::env::VarError::NotPresent) => "rayon".into(),
            Err(e) => return Err(e.to_string()),
        };
        let mode = match mode.as_str() {
            "mpi" => return Self::distributed(),
            "serial" => "serial",
            "rayon" => "rayon",
            _ => return Err("SCAMPER_CHAIN_MODE must be serial, rayon or mpi".into()),
        };
        for key in [
            "OMPI_COMM_WORLD_SIZE",
            "PMI_SIZE",
            "MV2_COMM_WORLD_SIZE",
            "MSMPI_SIZE",
        ] {
            if std::env::var(key)
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .is_some_and(|n| n > 1)
            {
                return Err(format!(
                    "{key} indicates a multi-process launch; set SCAMPER_CHAIN_MODE=mpi"
                ));
            }
        }
        Ok(Self {
            mode,
            rank: 0,
            size: 1,
            #[cfg(feature = "mpi")]
            world: None,
            #[cfg(feature = "mpi")]
            _universe: None,
        })
    }

    #[cfg(not(feature = "mpi"))]
    fn distributed() -> Outcome<Self> {
        Err("SCAMPER_CHAIN_MODE=mpi requires Carlo feature mpi".into())
    }

    #[cfg(feature = "mpi")]
    fn distributed() -> Outcome<Self> {
        // MPI cannot be initialized again after dropping an owned Universe.
        // An embedding application can initialize once and keep it alive instead.
        use std::sync::atomic::{AtomicBool, Ordering};
        static OWNED: AtomicBool = AtomicBool::new(false);
        if OWNED.load(Ordering::Acquire) {
            return Err("MPI already initialized by execute; hold an application Universe for repeated calls".into());
        }
        let universe = mpi::initialize_with_threading(mpi::environment::Threading::Funneled)
            .map(|(universe, _)| universe);
        if universe.is_some() {
            OWNED.store(true, Ordering::Release);
        }
        let world = SimpleCommunicator::world();
        if world.size() < 2 {
            return Err("mpi mode requires at least two ranks".into());
        }
        Ok(Self {
            mode: "mpi",
            rank: world.rank() as usize,
            size: world.size() as usize,
            world: Some(world),
            _universe: universe,
        })
    }

    pub fn owns(&self, offset: usize) -> bool {
        offset % self.size == self.rank
    }
    pub fn parallel(&self) -> bool {
        self.mode == "rayon"
    }

    pub fn primary<T: Serialize + DeserializeOwned>(
        &self,
        f: impl FnOnce() -> Outcome<T>,
    ) -> Outcome<T> {
        if self.size == 1 {
            return f();
        }
        self.broadcast(0, (self.rank == 0).then(f))
    }

    pub fn agree<T>(&self, local: Outcome<T>) -> Outcome<T> {
        if self.size > 1 {
            for source in 0..self.size {
                let status =
                    (source == self.rank).then(|| local.as_ref().map(|_| ()).map_err(Clone::clone));
                self.broadcast(source, status)
                    .map_err(|e| format!("rank {source}: {e}"))?;
            }
        }
        local
    }

    pub fn same_request(&self, command: &str, plans: &[Plan]) -> Outcome<()> {
        if self.size == 1 {
            return Ok(());
        }
        let (action, reference) = self.primary(|| Ok((command.to_owned(), plans.to_vec())))?;
        self.agree(if action == command && reference == plans {
            Ok(())
        } else {
            Err("command or effective plans differ across ranks".into())
        })
    }

    pub fn collect(&self, local: Outcome<Vec<Chain>>) -> Outcome<Vec<Chain>> {
        if self.size == 1 {
            return local;
        }
        let mut local = Some(local);
        let mut chains = Vec::new();
        for source in 0..self.size {
            let data = if source == self.rank {
                local.take()
            } else {
                None
            };
            chains.extend(
                self.broadcast(source, data)
                    .map_err(|e| format!("rank {source}: {e}"))?,
            );
        }
        Ok(chains)
    }

    #[cfg(feature = "mpi")]
    fn broadcast<T: Serialize + DeserializeOwned>(
        &self,
        source: usize,
        data: Option<Outcome<T>>,
    ) -> Outcome<T> {
        let world = self.world.as_ref().ok_or("missing MPI communicator")?;
        let sender = world.process_at_rank(source as i32);
        let mut bytes = match data {
            Some(result) => serde_json::to_vec(&result).unwrap_or_default(),
            None => Vec::new(),
        };
        let mut len = bytes.len() as u64;
        sender.broadcast_into(&mut len);
        if len == 0 {
            return Err("MPI payload serialization failed".into());
        }
        bytes.resize(len as usize, 0);
        for chunk in bytes.chunks_mut(1 << 24) {
            sender.broadcast_into(chunk);
        }
        serde_json::from_slice::<Outcome<T>>(&bytes).map_err(|e| e.to_string())?
    }

    #[cfg(not(feature = "mpi"))]
    fn broadcast<T>(&self, _: usize, _: Option<Outcome<T>>) -> Outcome<T> {
        Err("MPI unavailable".into())
    }
}
