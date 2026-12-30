use std::collections::BTreeMap;
use std::sync::Arc;

use super::{Arena, Binary, ComputeContext, ComputeError, InvalidInput, ResidentSession, Slot};
use crate::compute::Event;

pub const MAX_STREAMS: usize = 8;
pub const MAX_COMMANDS: usize = 4096;

#[derive(Debug, Clone, Copy)]
enum Op {
    Multiply,
    Axpy(f64),
    Dot,
    Copy,
}

impl Op {
    fn binary(self) -> Option<Binary> {
        match self {
            Self::Multiply => Some(Binary::Multiply),
            Self::Axpy(alpha) => Some(Binary::Axpy(alpha)),
            Self::Dot => Some(Binary::Dot),
            Self::Copy => None,
        }
    }
}

#[derive(Debug)]
struct Node {
    op: Op,
    stream: usize,
    dst: Slot,
    a: Slot,
    b: Slot,
    // One-based predecessor per source stream. FIFO makes the latest sufficient.
    waits: [usize; MAX_STREAMS],
}

impl Node {
    fn cpu(&self, context: &ComputeContext, data: &mut [f64]) {
        let Some(op) = self.op.binary() else {
            data.copy_within(self.a.range(), self.dst.offset);
            return;
        };
        // Inputs may coincide, but a validated destination is disjoint from both.
        let (before, tail) = data.split_at_mut(self.dst.offset);
        let (out, after) = tail.split_at_mut(self.dst.len);
        let read = |slot: Slot| -> &[f64] {
            if slot.offset < self.dst.offset {
                return &before[slot.range()];
            }
            let start = slot.offset - self.dst.range().end;
            &after[start..start + slot.len]
        };
        op.cpu(context, out, read(self.a), read(self.b));
    }

    fn wait_for(&mut self, stream: usize, predecessor: usize) {
        if stream != self.stream {
            self.waits[stream] = self.waits[stream].max(predecessor);
        }
    }
}

struct Access {
    slot: Slot,
    read_on_entry: bool,
    writer: Option<(usize, usize)>,
    readers: [usize; MAX_STREAMS],
}

// Commands and streams are zero-based. Insertion order is a topological order.
#[derive(Debug)]
pub struct StreamGraph {
    streams: usize,
    nodes: Vec<Node>,
}

impl StreamGraph {
    pub fn new(streams: usize) -> Result<Self, ComputeError> {
        if !(1..=MAX_STREAMS).contains(&streams) {
            return Err(InvalidInput("invalid resident stream count"));
        }
        Ok(Self {
            streams,
            nodes: Vec::new(),
        })
    }

    pub fn multiply(
        &mut self,
        stream: usize,
        dst: Slot,
        a: Slot,
        b: Slot,
    ) -> Result<usize, ComputeError> {
        self.push(stream, Op::Multiply, dst, a, b)
    }

    pub fn axpy(
        &mut self,
        stream: usize,
        dst: Slot,
        a: Slot,
        b: Slot,
        alpha: f64,
    ) -> Result<usize, ComputeError> {
        if !alpha.is_finite() {
            return Err(ComputeError::NonFinite("resident scale"));
        }
        self.push(stream, Op::Axpy(alpha), dst, a, b)
    }

    pub fn dot(
        &mut self,
        stream: usize,
        dst: Slot,
        a: Slot,
        b: Slot,
    ) -> Result<usize, ComputeError> {
        self.push(stream, Op::Dot, dst, a, b)
    }

    pub fn copy(&mut self, stream: usize, dst: Slot, src: Slot) -> Result<usize, ComputeError> {
        self.push(stream, Op::Copy, dst, src, src)
    }

    fn push(
        &mut self,
        stream: usize,
        op: Op,
        dst: Slot,
        a: Slot,
        b: Slot,
    ) -> Result<usize, ComputeError> {
        let id = self.nodes.len();
        if stream >= self.streams || id >= MAX_COMMANDS {
            return Err(InvalidInput("resident stream or command limit exceeded"));
        }
        if let Some(binary) = op.binary() {
            binary.check(dst, a, b)?;
        } else if dst == a || dst.len != a.len {
            return Err(InvalidInput("invalid resident copy slots"));
        }
        self.nodes.push(Node {
            op,
            stream,
            dst,
            a,
            b,
            waits: [0; MAX_STREAMS],
        });
        Ok(id)
    }

    // Optional control edge, in addition to automatic data dependencies.
    pub fn depends_on(&mut self, node: usize, earlier: usize) -> Result<(), ComputeError> {
        if node >= self.nodes.len() || earlier >= node {
            return Err(InvalidInput("expected an earlier resident stream node"));
        }
        let source = self.nodes[earlier].stream;
        self.nodes[node].wait_for(source, earlier + 1);
        Ok(())
    }

    pub fn finish(mut self) -> Result<StreamPlan, ComputeError> {
        if self.nodes.is_empty() {
            return Err(InvalidInput("empty resident stream graph"));
        }
        let mut access = BTreeMap::new();
        for (index, node) in self.nodes.iter_mut().enumerate() {
            // Only first-use inputs must already be initialized on entry.
            for (slot, read) in [(node.a, true), (node.b, true), (node.dst, false)] {
                let state = access.entry(slot.offset).or_insert(Access {
                    slot,
                    read_on_entry: read,
                    writer: None,
                    readers: [0; MAX_STREAMS],
                });
                if state.slot != slot {
                    return Err(InvalidInput("conflicting resident slot generations"));
                }
                if let Some((stream, writer)) = state.writer {
                    node.wait_for(stream, writer); // RAW or WAW
                }
                if read {
                    state.readers[node.stream] = index + 1;
                } else {
                    for (stream, reader) in state.readers.iter().copied().enumerate() {
                        node.wait_for(stream, reader); // WAR since the last write
                    }
                    state.readers.fill(0);
                    state.writer = Some((node.stream, index + 1));
                }
            }
        }
        #[cfg(feature = "cuda")]
        let mut payload = Vec::with_capacity(self.nodes.len() * (7 + self.streams));
        #[cfg(feature = "cuda")]
        for node in &self.nodes {
            let (code, alpha) = match node.op {
                Op::Multiply => (0.0, 0.0),
                Op::Axpy(alpha) => (1.0, alpha),
                Op::Dot => (2.0, 0.0),
                Op::Copy => (3.0, 0.0),
            };
            payload.extend([
                code,
                node.stream as f64,
                node.dst.offset as f64,
                node.a.offset as f64,
                node.b.offset as f64,
                node.a.len as f64,
                alpha,
            ]);
            payload.extend(node.waits[..self.streams].iter().map(|&id| id as f64));
        }
        Ok(StreamPlan {
            slots: access
                .into_values()
                .map(|state| (state.slot, state.read_on_entry))
                .collect(),
            nodes: self.nodes.into(),
            #[cfg(feature = "cuda")]
            streams: self.streams,
            #[cfg(feature = "cuda")]
            payload: payload.into(),
        })
    }
}

#[derive(Debug, Clone)]
pub struct StreamPlan {
    slots: Arc<[(Slot, bool)]>,
    nodes: Arc<[Node]>,
    #[cfg(feature = "cuda")]
    streams: usize,
    #[cfg(feature = "cuda")]
    payload: Arc<[f64]>,
}

#[derive(Debug)]
#[must_use = "check result for graph errors and recover the resident session"]
pub struct StreamCompletion {
    pub session: ResidentSession,
    pub result: Result<(), ComputeError>,
}

impl StreamPlan {
    pub fn execute(&self, session: &mut ResidentSession) -> Result<(), ComputeError> {
        for &(slot, read) in self.slots.iter() {
            session.check(slot, read)?;
        }
        let count = self.nodes.len() as u64;
        match &mut session.arena {
            Arena::Cpu(data) => {
                for node in self.nodes.iter() {
                    node.cpu(&session.context, data);
                }
            }
            #[cfg(feature = "cuda")]
            Arena::Cuda(device) => {
                let args = [self.streams as u64, 0, 0, count, 0, 0, 0, 0];
                device.command(b"STRM", args, &self.payload)?;
            }
        }
        // First-use reads were already initialized; all other slots were written.
        for &(slot, read) in self.slots.iter() {
            if !read {
                session.mark_written(slot);
            }
        }
        session.stats.operations = session.stats.operations.saturating_add(count);
        Ok(())
    }

    // The event returns ownership even on a validation or execution error.
    pub fn submit(&self, mut session: ResidentSession) -> Event<StreamCompletion> {
        let context = session.context.clone();
        let plan = self.clone();
        context.submit(move |_| {
            let result = plan.execute(&mut session);
            Ok(StreamCompletion { session, result })
        })
    }
}
