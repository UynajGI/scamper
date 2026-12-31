//! Fused scalar programs for resident f64 slots. Registration validates and encodes
//! the program; preparation copies it into a session once, without a compiler.
//! Each execution makes one CPU pass or launches one CUDA kernel. Math domain
//! errors and overflow follow floating-point semantics; as for other resident
//! operations, downloading a non-finite result fails. Transcendental functions
//! need not be bit-identical across backends.

use std::collections::BTreeMap;

use super::{Arena, ComputeError, InvalidInput, ResidentSession, Slot};

/// Maximum number of instructions in one program.
pub const MAX_OPS: usize = 128;
/// Maximum number of simultaneously live scalar values per element.
pub const MAX_STACK: usize = 16;

/// Postfix instructions. Binary operations consume `lhs rhs` in that order;
/// for example, `X, Y, Sub` computes `x - y`. `Ln` is the natural logarithm.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KernelOp {
    X,
    Y,
    Const(f64),
    Neg,
    Abs,
    Square,
    Sqrt,
    Exp,
    Ln,
    Sin,
    Cos,
    Tanh,
    ExpM1,
    Ln1p,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Min,
    Max,
}

// CR01 KERN: one pair of finite doubles per instruction (opcode, immediate).
// Keep the opcode ranges and limits in sync with cuda_kernel.cuh.
const FIRST_UNARY: u8 = 3;
const FIRST_BINARY: u8 = 14;

impl KernelOp {
    fn encode(self) -> (u8, f64) {
        match self {
            Self::X => (0, 0.0),
            Self::Y => (1, 0.0),
            Self::Const(value) => (2, value),
            op => (op.operator_code(), 0.0),
        }
    }

    fn operator_code(self) -> u8 {
        match self {
            Self::X | Self::Y | Self::Const(_) => unreachable!("operand encoded separately"),
            Self::Neg => 3,
            Self::Abs => 4,
            Self::Square => 5,
            Self::Sqrt => 6,
            Self::Exp => 7,
            Self::Ln => 8,
            Self::Sin => 9,
            Self::Cos => 10,
            Self::Tanh => 11,
            Self::ExpM1 => 12,
            Self::Ln1p => 13,
            Self::Add => 14,
            Self::Sub => 15,
            Self::Mul => 16,
            Self::Div => 17,
            Self::Pow => 18,
            Self::Min => 19,
            Self::Max => 20,
        }
    }
}

/// Immutable host program, independent of session, backend and vector length.
#[derive(Debug)]
pub struct KernelProgram {
    words: Box<[f64]>,
}

impl KernelProgram {
    pub fn new(ops: &[KernelOp]) -> Result<Self, ComputeError> {
        if ops.is_empty() || ops.len() > MAX_OPS {
            return Err(InvalidInput("invalid resident kernel instruction count"));
        }
        let mut words = Vec::with_capacity(2 * ops.len());
        let mut depth = 0;
        for &op in ops {
            let (opcode, value) = op.encode();
            if !value.is_finite() {
                return Err(ComputeError::NonFinite("resident kernel constant"));
            }
            let inputs = usize::from(opcode >= FIRST_UNARY) + usize::from(opcode >= FIRST_BINARY);
            if depth < inputs {
                return Err(InvalidInput("resident kernel stack underflow"));
            }
            depth = depth - inputs + 1;
            if depth > MAX_STACK {
                return Err(InvalidInput("resident kernel stack overflow"));
            }
            words.extend([f64::from(opcode), value]);
        }
        if depth != 1 {
            return Err(InvalidInput("resident kernel must produce one value"));
        }
        Ok(Self {
            words: words.into_boxed_slice(),
        })
    }

    /// Exact arena capacity in f64 elements needed by `upload_kernel`.
    pub fn storage_len(&self) -> usize {
        self.words.len()
    }
}

/// Named host programs. Names are case sensitive and cannot be overwritten.
#[derive(Debug, Default)]
pub struct KernelRegistry {
    programs: BTreeMap<String, KernelProgram>,
}

impl KernelRegistry {
    pub fn register(&mut self, name: &str, ops: &[KernelOp]) -> Result<(), ComputeError> {
        if name.is_empty() || name.trim() != name {
            return Err(InvalidInput("invalid resident kernel name"));
        }
        if self.programs.contains_key(name) {
            return Err(InvalidInput("resident kernel already registered"));
        }
        let program = KernelProgram::new(ops)?;
        self.programs.insert(name.to_owned(), program);
        Ok(())
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.programs.keys().map(String::as_str)
    }

    pub fn get(&self, name: &str) -> Result<&KernelProgram, ComputeError> {
        self.programs
            .get(name)
            .ok_or(ComputeError::Unsupported("unregistered resident kernel"))
    }

    /// Upload once per prepared handle. Reuse the returned handle, not this call,
    /// inside an iteration loop. The registry need not outlive the handle.
    pub fn prepare(
        &self,
        name: &str,
        session: &mut ResidentSession,
    ) -> Result<ResidentKernel, ComputeError> {
        session.upload_kernel(self.get(name)?)
    }
}

/// Opaque, session-local program. `release_kernel` invalidates all copies, even
/// if another allocation subsequently occupies exactly the same range.
#[must_use = "release the kernel or drop its session to reclaim arena space"]
#[derive(Debug, Clone, Copy)]
pub struct ResidentKernel {
    storage: Slot,
}

// Only validated programs can populate the private storage slot. No instruction
// depends on element data for its arity, stack position or control flow.
fn evaluate(words: &[f64], x: f64, y: f64) -> f64 {
    let mut stack = [0.0; MAX_STACK];
    let mut depth = 0;
    for pair in words.as_chunks::<2>().0 {
        let op = pair[0] as u8;
        if op < FIRST_UNARY {
            stack[depth] = match op {
                0 => x,
                1 => y,
                _ => pair[1],
            };
            depth += 1;
            continue;
        }
        let rhs = stack[depth - 1];
        if op >= FIRST_BINARY {
            depth -= 1;
            let lhs = stack[depth - 1];
            stack[depth - 1] = evaluate_binary(op, lhs, rhs);
        } else {
            stack[depth - 1] = evaluate_unary(op, rhs);
        }
    }
    stack[0]
}

fn evaluate_unary(op: u8, rhs: f64) -> f64 {
    match op {
        3 => -rhs,
        4 => rhs.abs(),
        5 => rhs * rhs,
        6 => rhs.sqrt(),
        7 => rhs.exp(),
        8 => rhs.ln(),
        9 => rhs.sin(),
        10 => rhs.cos(),
        11 => rhs.tanh(),
        12 => rhs.exp_m1(),
        13 => rhs.ln_1p(),
        _ => unreachable!("validated resident kernel opcode"),
    }
}

fn evaluate_binary(op: u8, lhs: f64, rhs: f64) -> f64 {
    match op {
        14 => lhs + rhs,
        15 => lhs - rhs,
        16 => lhs * rhs,
        17 => lhs / rhs,
        18 => lhs.powf(rhs),
        19 => lhs.min(rhs),
        20 => lhs.max(rhs),
        _ => unreachable!("validated resident kernel opcode"),
    }
}

impl ResidentSession {
    /// Store the encoded program in the same budgeted arena as the operands.
    pub fn upload_kernel(
        &mut self,
        program: &KernelProgram,
    ) -> Result<ResidentKernel, ComputeError> {
        let storage = self.allocate(program.storage_len())?;
        if let Err(error) = self.upload(storage, &program.words) {
            self.release(storage)?;
            return Err(error);
        }
        Ok(ResidentKernel { storage })
    }

    pub fn release_kernel(&mut self, kernel: ResidentKernel) -> Result<(), ComputeError> {
        self.release(kernel.storage)
    }

    /// Evaluate every element into a distinct destination. Both inputs must be
    /// initialized and all three slots equally long. Pass the same slot twice
    /// for unary programs. Execution transfers no program or operand payloads.
    pub fn run_kernel(
        &mut self,
        kernel: &ResidentKernel,
        dst: Slot,
        x: Slot,
        y: Slot,
    ) -> Result<(), ComputeError> {
        let storage = kernel.storage;
        self.check(storage, true)?;
        self.check(dst, false)?;
        self.check(x, true)?;
        self.check(y, true)?;
        if dst == x || dst == y || dst.len != x.len || dst.len != y.len {
            return Err(InvalidInput("invalid resident kernel operands"));
        }
        match &mut self.arena {
            Arena::Cpu(data) => {
                let (before, tail) = data.split_at_mut(dst.offset);
                let (out, after) = tail.split_at_mut(dst.len);
                let read = |slot: Slot| -> &[f64] {
                    if slot.offset < dst.offset {
                        return &before[slot.range()];
                    }
                    let start = slot.offset - dst.range().end;
                    &after[start..start + slot.len]
                };
                let (words, a, b) = (read(storage), read(x), read(y));
                self.context.for_each_mut(out, |i, value| {
                    *value = evaluate(words, a[i], b[i]);
                });
            }
            #[cfg(feature = "cuda")]
            Arena::Cuda(device) => {
                let args = [
                    dst.offset as u64,
                    x.offset as u64,
                    y.offset as u64,
                    dst.len as u64,
                    storage.offset as u64,
                    (storage.len / 2) as u64,
                    0,
                    0,
                ];
                device.command(b"KERN", args, &[])?;
            }
        }
        self.mark_written(dst);
        self.stats.operations = self.stats.operations.saturating_add(1);
        Ok(())
    }
}
