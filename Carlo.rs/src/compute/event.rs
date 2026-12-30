use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{self, Receiver, TryRecvError};

use super::{ComputeContext, ComputeError};

type Outcome<T> = Result<T, ComputeError>;

#[must_use = "wait for completion to observe execution errors"]
pub struct Event<T> {
    receiver: Receiver<Outcome<T>>,
    completed: Option<Outcome<T>>,
}

impl<T> Event<T> {
    fn disconnected() -> ComputeError {
        ComputeError::Execution("compute worker disconnected".into())
    }

    pub fn is_ready(&mut self) -> bool {
        if self.completed.is_none() {
            self.completed = match self.receiver.try_recv() {
                Ok(result) => Some(result),
                Err(TryRecvError::Empty) => None,
                Err(TryRecvError::Disconnected) => Some(Err(Self::disconnected())),
            };
        }
        self.completed.is_some()
    }

    pub fn wait(mut self) -> Outcome<T> {
        // A pool worker may itself be waiting on a queued child operation.
        while !self.is_ready() {
            if rayon::yield_now().is_none() {
                return self.receiver.recv().map_err(|_| Self::disconnected())?;
            }
            std::thread::yield_now();
        }
        self.completed.ok_or_else(Self::disconnected)?
    }
}

impl ComputeContext {
    pub fn submit<T: Send + 'static>(
        &self,
        operation: impl FnOnce(&Self) -> Outcome<T> + Send + 'static,
    ) -> Event<T> {
        let context = self.clone();
        let (sender, receiver) = mpsc::sync_channel(1);
        let job = move || {
            let result = catch_unwind(AssertUnwindSafe(|| operation(&context)))
                .unwrap_or_else(|_| Err(ComputeError::Execution("CPU operation panicked".into())));
            let _ = sender.send(result);
        };
        match &self.pool {
            Some(pool) => pool.spawn_fifo(job),
            None => job(),
        }
        Event {
            receiver,
            completed: None,
        }
    }
}
