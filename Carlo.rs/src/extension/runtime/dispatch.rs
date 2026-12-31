//! Only the calling thread touches MPI. Every rank participates even when it
//! owns no chains or encounters a local model error before a collective.
use super::{Chain, Outcome};
#[cfg(feature = "mpi")]
use mpi::{environment::Universe, topology::SimpleCommunicator, traits::*};
use serde::{de::DeserializeOwned, Serialize};

fn width() -> Outcome<usize> {
    match std::env::var("SCAMPER_RANKS_PER_CHAIN") {
        Err(std::env::VarError::NotPresent) => Ok(1),
        value => value
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| "SCAMPER_RANKS_PER_CHAIN must be a positive integer".into()),
    }
}

#[cfg(feature = "mpi")]
static FINALIZED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(feature = "mpi")]
struct Session {
    _owner: Universe,
}

#[cfg(feature = "mpi")]
impl Drop for Session {
    fn drop(&mut self) {
        FINALIZED.store(true, std::sync::atomic::Ordering::Release);
    }
}

pub(super) struct Group {
    pub width: usize,
    #[cfg(feature = "mpi")]
    pub team: Option<SimpleCommunicator>,
    pub mode: &'static str,
    pub rank: usize,
    pub size: usize,
    #[cfg(feature = "mpi")]
    world: Option<SimpleCommunicator>,
    #[cfg(feature = "mpi")]
    _session: Option<Session>,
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
        if width()? != 1 {
            return Err("SCAMPER_RANKS_PER_CHAIN > 1 requires SCAMPER_CHAIN_MODE=mpi".into());
        }
        Ok(Self {
            width: 1,
            #[cfg(feature = "mpi")]
            team: None,
            mode,
            rank: 0,
            size: 1,
            #[cfg(feature = "mpi")]
            world: None,
            #[cfg(feature = "mpi")]
            _session: None,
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
        if FINALIZED.load(std::sync::atomic::Ordering::Acquire) {
            return Err(
                "MPI already finalized; hold an application Universe for repeated calls".into(),
            );
        }
        // rsmpi returns None when the CLI or an embedding application owns MPI.
        let session = mpi::initialize_with_threading(mpi::environment::Threading::Funneled)
            .map(|(owner, _)| Session { _owner: owner });
        let world = SimpleCommunicator::world();
        if world.size() < 2 {
            return Err("mpi mode requires at least two ranks".into());
        }
        let mut group = Self {
            width: 1,
            team: None,
            mode: "mpi",
            rank: world.rank() as usize,
            size: world.size() as usize,
            world: Some(world),
            _session: session,
        };
        let requested = group.primary(width)?;
        group.agree(width().and_then(|local| {
            if local != requested || !group.size.is_multiple_of(local) {
                Err("SCAMPER_RANKS_PER_CHAIN must agree across ranks and divide world size".into())
            } else {
                Ok(())
            }
        }))?;
        group.width = requested;
        Ok(group)
    }

    pub fn owns(&self, offset: usize) -> bool {
        offset % (self.size / self.width) == self.rank / self.width
    }

    pub fn leader(&self) -> bool {
        self.rank.is_multiple_of(self.width)
    }

    pub fn split(&mut self) -> Outcome<()> {
        #[cfg(feature = "mpi")]
        if self.width > 1 {
            let world = self.world.as_ref().ok_or("missing MPI world")?;
            let color = mpi::topology::Color::with_value((self.rank / self.width) as i32);
            let team = world.split_by_color_with_key(color, world.rank());
            self.team = Some(
                self.agree(
                    team.filter(|c| {
                        c.size() as usize == self.width
                            && c.rank() as usize == self.rank % self.width
                    })
                    .ok_or_else(|| "invalid MPI chain communicator".to_owned()),
                )?,
            );
        }
        Ok(())
    }

    pub fn check_state(&self, state: &dyn super::State) -> Outcome<()> {
        if self.width > 1 && !state.supports_group() {
            return Err("state does not support cooperative MPI update_group".into());
        }
        Ok(())
    }

    pub fn sync<T>(&self, local: Outcome<T>) -> Outcome<T> {
        #[cfg(feature = "mpi")]
        if let Some(team) = &self.team {
            return self.agree_on(team, local);
        }
        local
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
        #[cfg(feature = "mpi")]
        if let Some(world) = &self.world {
            return self.agree_on(world, local);
        }
        local
    }

    // Select one failing rank before anyone leaves the collective sequence.
    // Even when a worker fails, the leader receives the original diagnostic.
    #[cfg(feature = "mpi")]
    fn agree_on<T>(&self, comm: &SimpleCommunicator, local: Outcome<T>) -> Outcome<T> {
        let candidate = if local.is_err() {
            comm.rank()
        } else {
            comm.size()
        };
        let mut failed = comm.size();
        comm.all_reduce_into(
            &candidate,
            &mut failed,
            mpi::collective::SystemOperation::min(),
        );
        if failed != comm.size() {
            let source = self.rank - comm.rank() as usize + failed as usize;
            let error =
                (comm.rank() == failed).then(|| local.as_ref().map(|_| ()).map_err(Clone::clone));
            Self::broadcast_on(comm, failed as usize, error)
                .map_err(|e| format!("rank {source}: {e}"))?;
        }
        local
    }

    pub fn same_request<T: Clone + Serialize + DeserializeOwned + PartialEq>(
        &self,
        command: &str,
        plans: &[T],
    ) -> Outcome<()> {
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

    pub fn rank_plans(&self, plan: &super::Plan) -> Outcome<Vec<serde_json::Value>> {
        if self.size == 1 {
            return Ok(Vec::new());
        }
        let mut rows = Vec::with_capacity(self.size);
        for rank in 0..self.size {
            let row = (rank == self.rank).then(|| {
                Ok(serde_json::json!({
                    "rank": rank, "group": rank / self.width, "leader": self.leader(),
                    "operations": plan.operations, "reasons": plan.reasons,
                }))
            });
            rows.push(self.broadcast(rank, row)?);
        }
        for team in rows.chunks(self.width) {
            let update = &team[0]["operations"]["update"];
            if team.iter().any(|row| {
                let other = &row["operations"]["update"];
                other["device"] != update["device"] || other["precision"] != update["precision"]
            }) {
                return Err(format!(
                    "incompatible cooperative update in group {}",
                    team[0]["group"]
                ));
            }
        }
        Ok(rows)
    }

    pub fn collect(&self, local: Outcome<Vec<Chain>>) -> Outcome<Vec<Chain>> {
        if self.size == 1 {
            return local;
        }
        let mut local = Some(Ok(self.agree(local)?));
        let mut chains = Vec::new();
        for source in (0..self.size).step_by(self.width) {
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
        Self::broadcast_on(world, source, data)
    }

    #[cfg(feature = "mpi")]
    fn broadcast_on<T: Serialize + DeserializeOwned>(
        comm: &SimpleCommunicator,
        source: usize,
        data: Option<Outcome<T>>,
    ) -> Outcome<T> {
        let sender = comm.process_at_rank(source as i32);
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
