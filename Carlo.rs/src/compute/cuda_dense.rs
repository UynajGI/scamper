use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{self, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use super::device::{CudaCapabilities, CudaIdentity, CudaMemory, DeviceInfo};
use super::{Complex64, ComputeError, Device};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Debug)]
pub(super) struct CudaDense {
    input: ChildStdin,
    output: ChildStdout,
    watchdog: Option<(SyncSender<()>, JoinHandle<()>)>,
    name: String,
    output_len: usize,
    native: bool,
    workspace: usize,
}

struct Worker(Child);

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl CudaDense {
    fn spawn(mut command: Command, native: bool, output_len: usize) -> Result<Self, ComputeError> {
        let label = if native {
            "native CUDA"
        } else {
            "CuPy python3"
        };
        let mut worker = Worker(
            command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .map_err(|e| ComputeError::Execution(format!("start {label}: {e}")))?,
        );
        let input = worker.0.stdin.take().expect("piped stdin");
        let output = worker.0.stdout.take().expect("piped stdout");
        // Bound both reads and writes, without imposing a lifetime limit on an idle device.
        let (signal, requests) = mpsc::sync_channel(0);
        let handle = thread::Builder::new()
            .name("carlo-cuda-watchdog".into())
            .spawn(move || {
                while requests.recv().is_ok() {
                    if requests.recv_timeout(REQUEST_TIMEOUT).is_err() {
                        break;
                    }
                }
                drop(worker);
            })
            .map_err(|e| ComputeError::Execution(format!("start CUDA watchdog: {e}")))?;
        Ok(Self {
            input,
            output,
            watchdog: Some((signal, handle)),
            name: String::new(),
            output_len,
            native,
            workspace: 0,
        })
    }

    pub(super) fn new(m: usize, k: usize, n: usize, left: &[f64]) -> Result<Self, ComputeError> {
        let mut command = Command::new("python3");
        command.args(["-I", "-u", "-c", include_str!("cuda_dense.py")]);
        let mut device = Self::spawn(command, false, m * n)?;
        device.name = device.exchange(|input, output| {
            for dim in [m, k, n] {
                input.write_all(&(dim as u32).to_le_bytes())?;
            }
            expect_tag(output, b"LOAD")?;
            write_values(input, left)?;
            Ok(format!("CuPy CUDA process (visible 0): {}", ready(output)?))
        })?;
        Ok(device)
    }

    fn native_worker(output_len: usize) -> Result<Self, ComputeError> {
        let path = std::env::var_os("CARLO_CUDA_WORKER")
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
            .ok_or(ComputeError::Unsupported(
                "set CARLO_CUDA_WORKER to an absolute executable path",
            ))?;
        Self::spawn(Command::new(path), true, output_len)
    }

    pub(super) fn devices() -> Result<Vec<DeviceInfo>, ComputeError> {
        Self::native_worker(0)?.exchange(|input, output| {
            input.write_all(b"CI01")?;
            expect_tag(output, b"LIST").map_err(|e| {
                io::Error::other(format!(
                    "CUDA device enumeration (CI01 worker required): {e}"
                ))
            })?;
            let count = read_u32(output)?;
            if count > i32::MAX as u32 {
                return Err(io::Error::other("invalid CUDA device count"));
            }
            let features = read_u32(output)?;
            let mut devices = Vec::new();
            for ordinal in 0..count {
                expect_tag(output, b"PROP")?;
                let name = read_text::<256>(output)?;
                let total = read_u64(output)?;
                let compute_capability = [read_u32(output)?, read_u32(output)?];
                let multiprocessors = read_u32(output)?;
                let max_threads_per_block = read_u32(output)?;
                let warp_size = read_u32(output)?;
                if name.is_empty()
                    || total == 0
                    || compute_capability[0] == 0
                    || multiprocessors == 0
                    || max_threads_per_block == 0
                    || warp_size == 0
                {
                    return Err(io::Error::other("invalid CUDA device properties"));
                }
                let f64 = compute_capability >= [1, 3];
                devices.push(DeviceInfo {
                    device: Device::Gpu,
                    ordinal: Some(ordinal as usize),
                    name,
                    f64,
                    complex64: f64,
                    max_threads: None,
                    available_parallelism: None,
                    total_memory_bytes: Some(total),
                    cuda: Some(CudaCapabilities {
                        compute_capability,
                        multiprocessors,
                        max_threads_per_block,
                        warp_size,
                        resident: features & 1 != 0,
                        solver: features & 2 != 0,
                    }),
                });
            }
            Ok(devices)
        })
    }

    pub(super) fn identity(ordinal: usize) -> Result<CudaIdentity, ComputeError> {
        Self::native_worker(0)?.exchange(|input, output| {
            request_device(input, output, b"CE01", b"ENV!", ordinal).map_err(|e| {
                io::Error::other(format!("CUDA calibration requires a CE01 worker: {e}"))
            })?;
            let mut uuid = [0; 16];
            output.read_exact(&mut uuid)?;
            let identity = CudaIdentity {
                ordinal,
                uuid,
                name: read_text::<256>(output)?,
                driver_version: read_u32(output)?,
                runtime_version: read_u32(output)?,
                worker_version: read_u32(output)?,
                toolkit_version: read_u32(output)?,
                worker_features: read_u32(output)?,
            };
            if identity.uuid == [0; 16]
                || identity.name.trim().is_empty()
                || identity.driver_version == 0
                || identity.runtime_version == 0
                || identity.worker_version == 0
                || identity.toolkit_version == 0
            {
                return Err(io::Error::other("invalid CE01 CUDA device identity"));
            }
            Ok(identity)
        })
    }

    pub(super) fn memory(ordinal: usize) -> Result<CudaMemory, ComputeError> {
        Self::native_worker(0)?.exchange(|input, output| {
            request_device(input, output, b"CM01", b"MEM!", ordinal)?;
            let free_memory_bytes = read_u64(output)?;
            let total_memory_bytes = read_u64(output)?;
            if free_memory_bytes > total_memory_bytes || total_memory_bytes == 0 {
                return Err(io::Error::other("invalid CUDA memory snapshot"));
            }
            Ok(CudaMemory {
                ordinal,
                free_memory_bytes,
                total_memory_bytes,
            })
        })
    }

    fn session(output_len: usize, ordinal: Option<usize>) -> Result<Self, ComputeError> {
        let mut worker = Self::native_worker(output_len)?;
        if let Some(ordinal) = ordinal {
            worker.exchange(|input, output| {
                request_device(input, output, b"CB01", b"BND!", ordinal)
            })?;
        }
        Ok(worker)
    }

    pub(super) fn solver(
        n: usize,
        nrhs: usize,
        limit: usize,
        ordinal: Option<usize>,
    ) -> Result<Self, ComputeError> {
        Self::open_solver(b"CS01", &[n, nrhs], limit, ordinal)
    }

    pub(super) fn solver_v2(
        complex: bool,
        rows: usize,
        cols: usize,
        nrhs: usize,
        limit: usize,
        ordinal: Option<usize>,
    ) -> Result<Self, ComputeError> {
        Self::open_solver(
            b"CS02",
            &[usize::from(complex), rows, cols, nrhs],
            limit,
            ordinal,
        )
    }

    fn open_solver(
        protocol: &[u8; 4],
        dimensions: &[usize],
        limit: usize,
        ordinal: Option<usize>,
    ) -> Result<Self, ComputeError> {
        let mut device = Self::session(0, ordinal)?;
        let (name, bytes) = device.exchange(|input, output| {
            input.write_all(protocol)?;
            for &dim in dimensions {
                let value = i32::try_from(dim).map_err(io::Error::other)?;
                input.write_all(&value.to_le_bytes())?;
            }
            input.write_all(&(limit as u64).to_le_bytes())?;
            let name = native_name(output, ordinal)?;
            let bytes = usize::try_from(read_u64(output)?).map_err(io::Error::other)?;
            if bytes > limit || bytes == 0 {
                return Err(io::Error::other("invalid CUDA solver workspace size"));
            }
            Ok((name, bytes))
        })?;
        device.name = name;
        device.workspace = bytes;
        Ok(device)
    }

    pub(super) fn factor(
        &mut self,
        tag: &[u8; 4],
        a: &[f64],
        b: &[f64],
        output_len: usize,
    ) -> Result<Vec<f64>, ComputeError> {
        self.factor_frame(tag, a, b, output_len)
    }

    pub(super) fn factor_complex(
        &mut self,
        tag: &[u8; 4],
        a: &[Complex64],
        b: &[Complex64],
        output_len: usize,
    ) -> Result<Vec<Complex64>, ComputeError> {
        self.factor_frame(tag, a, b, output_len)
    }

    fn factor_frame<T: Wire>(
        &mut self,
        tag: &[u8; 4],
        a: &[T],
        b: &[T],
        output_len: usize,
    ) -> Result<Vec<T>, ComputeError> {
        self.exchange(|input, output| {
            input.write_all(tag)?;
            write_values(input, a)?;
            write_values(input, b)?;
            let mut reply = [0; 4];
            output.read_exact(&mut reply)?;
            if &reply == b"INFO" {
                // A numerical failure ends one complete frame, not the worker session.
                let mut info = [0; 4];
                output.read_exact(&mut info)?;
                let index = u32::from_le_bytes(info);
                let reason = match tag {
                    b"CHOL" => "non-positive leading minor",
                    b"LU!!" | b"SOLV" => "singular pivot",
                    _ => "factorization failure",
                };
                return Ok(Err(ComputeError::Execution(format!(
                    "cuSOLVER {reason} at index {index} (one-based)"
                ))));
            }
            check_tag(output, reply, b"DATA")?;
            read_payload(output, output_len).map(Ok)
        })?
    }

    pub(super) fn resident_fft(&mut self, args: [u64; 8]) -> Result<(), ComputeError> {
        self.exchange(|input, output| {
            write_command(input, b"ZFFT", args)?;
            let mut reply = [0; 4];
            output.read_exact(&mut reply)?;
            if &reply == b"BUDG" {
                let mut bytes = [0; 8];
                output.read_exact(&mut bytes)?;
                let requested =
                    usize::try_from(u64::from_le_bytes(bytes)).map_err(io::Error::other)?;
                return Ok(Err(ComputeError::BudgetExceeded {
                    requested,
                    available: args[7] as usize,
                }));
            }
            check_tag(output, reply, b"OKAY")?;
            Ok(Ok(()))
        })?
    }

    pub(super) fn put_complex(
        &mut self,
        offset: usize,
        values: &[Complex64],
    ) -> Result<(), ComputeError> {
        self.exchange(|input, output| {
            write_command(
                input,
                b"PUT!",
                [offset as u64, 0, 0, 2 * values.len() as u64, 0, 0, 0, 0],
            )?;
            write_values(input, values)?;
            expect_tag(output, b"OKAY")
        })
    }

    pub(super) fn get_complex(
        &mut self,
        offset: usize,
        len: usize,
    ) -> Result<Vec<Complex64>, ComputeError> {
        self.exchange(|input, output| {
            write_command(
                input,
                b"GET!",
                [offset as u64, 0, 0, 2 * len as u64, 0, 0, 0, 0],
            )?;
            read_values(output, len)
        })
    }

    pub(super) fn resident(capacity: usize, ordinal: Option<usize>) -> Result<Self, ComputeError> {
        let mut device = Self::session(0, ordinal)?;
        device.name = device.exchange(|input, output| {
            input.write_all(b"CR01")?;
            input.write_all(&(capacity as u64).to_le_bytes())?;
            native_name(output, ordinal)
        })?;
        Ok(device)
    }

    pub(super) fn command(
        &mut self,
        tag: &[u8; 4],
        args: [u64; 8],
        values: &[f64],
    ) -> Result<(), ComputeError> {
        self.exchange(|input, output| {
            write_command(input, tag, args)?;
            write_values(input, values)?;
            expect_tag(output, b"OKAY")
        })
    }

    pub(super) fn download(&mut self, offset: usize, len: usize) -> Result<Vec<f64>, ComputeError> {
        self.exchange(|input, output| {
            write_command(
                input,
                b"GET!",
                [offset as u64, 0, 0, len as u64, 0, 0, 0, 0],
            )?;
            read_values(output, len)
        })
    }

    fn native<T: Wire>(
        kind: &[u8; 4],
        dims: [usize; 4],
        limit: usize,
        left: &[T],
        output_len: usize,
        ordinal: Option<usize>,
    ) -> Result<Self, ComputeError> {
        let mut device = Self::session(output_len, ordinal)?;
        let (name, workspace) = device.exchange(|input, output| {
            input.write_all(b"CD01")?;
            input.write_all(kind)?;
            for dim in dims {
                let d = i32::try_from(dim).map_err(io::Error::other)?;
                input.write_all(&d.to_le_bytes())?;
            }
            input.write_all(&(limit as u64).to_le_bytes())?;
            expect_tag(output, b"LOAD")?;
            write_values(input, left)?;
            let name = native_name(output, Some(ordinal.unwrap_or(0)))?;
            let size = usize::try_from(read_u64(output)?).map_err(io::Error::other)?;
            if size > limit {
                return Err(io::Error::other("worker exceeded CUDA workspace limit"));
            }
            Ok((name, size))
        })?;
        device.name = name;
        device.workspace = workspace;
        Ok(device)
    }

    pub(super) fn real(
        m: usize,
        k: usize,
        n: usize,
        left: &[f64],
        ordinal: Option<usize>,
    ) -> Result<Self, ComputeError> {
        Self::native(b"DGEM", [m, k, n, 0], 0, left, m * n, ordinal)
    }

    pub(super) fn complex(
        m: usize,
        k: usize,
        n: usize,
        left: &[Complex64],
        ordinal: Option<usize>,
    ) -> Result<Self, ComputeError> {
        Self::native(b"ZGEM", [m, k, n, 0], 0, left, m * n, ordinal)
    }

    pub(super) fn fft(
        shape: &[usize],
        batch: usize,
        workspace_limit: usize,
        ordinal: Option<usize>,
    ) -> Result<Self, ComputeError> {
        let mut dims = [batch, 0, 0, 0];
        dims[1..=shape.len()].copy_from_slice(shape);
        Self::native::<Complex64>(
            b"ZFFT",
            dims,
            workspace_limit,
            &[],
            batch * shape.iter().product::<usize>(),
            ordinal,
        )
    }

    pub(super) fn name(&self) -> &str {
        &self.name
    }
    pub(super) fn workspace_bytes(&self) -> usize {
        self.workspace
    }

    pub(super) fn apply(&mut self, right: &[f64]) -> Result<Vec<f64>, ComputeError> {
        self.request(b"EXEC", right)
    }

    pub(super) fn apply_complex(
        &mut self,
        right: &[Complex64],
    ) -> Result<Vec<Complex64>, ComputeError> {
        self.request(b"EXEC", right)
    }

    pub(super) fn transform(
        &mut self,
        values: &[Complex64],
        inverse: bool,
    ) -> Result<Vec<Complex64>, ComputeError> {
        self.request(if inverse { b"INV!" } else { b"FWD!" }, values)
    }

    fn request<T: Wire>(&mut self, tag: &[u8; 4], values: &[T]) -> Result<Vec<T>, ComputeError> {
        let len = self.output_len;
        let native = self.native;
        self.exchange(|input, output| {
            if native {
                input.write_all(tag)?;
            }
            write_values(input, values)?;
            read_values(output, len)
        })
    }

    fn exchange<T>(
        &mut self,
        transfer: impl FnOnce(&mut ChildStdin, &mut ChildStdout) -> io::Result<T>,
    ) -> Result<T, ComputeError> {
        let Some((signal, _)) = &self.watchdog else {
            return Err(ComputeError::Execution("CUDA worker closed".into()));
        };
        let result = if signal.send(()).is_err() {
            Err(io::Error::other("watchdog stopped"))
        } else {
            let response = transfer(&mut self.input, &mut self.output);
            if signal.send(()).is_err() {
                Err(io::Error::new(io::ErrorKind::TimedOut, "request timed out"))
            } else {
                response
            }
        };
        result.map_err(|e| {
            // A failed exchange may have consumed only part of a frame.
            self.close();
            let label = if self.native { "native" } else { "CuPy" };
            ComputeError::Execution(format!("{label} CUDA worker: {e}"))
        })
    }

    fn close(&mut self) {
        if let Some((signal, handle)) = self.watchdog.take() {
            drop(signal);
            let _ = handle.join();
        }
    }
}

impl Drop for CudaDense {
    fn drop(&mut self) {
        self.close();
    }
}

fn write_command(input: &mut ChildStdin, tag: &[u8; 4], args: [u64; 8]) -> io::Result<()> {
    let mut frame = [0; 68];
    frame[..4].copy_from_slice(tag);
    for (dst, value) in frame[4..].as_chunks_mut::<8>().0.iter_mut().zip(args) {
        *dst = value.to_le_bytes();
    }
    input.write_all(&frame)
}

fn read_values<T: Wire>(output: &mut ChildStdout, len: usize) -> io::Result<Vec<T>> {
    expect_tag(output, b"DATA")?;
    read_payload(output, len)
}

fn read_payload<T: Wire>(output: &mut ChildStdout, len: usize) -> io::Result<Vec<T>> {
    let mut result = Vec::new();
    result.try_reserve_exact(len).map_err(io::Error::other)?;
    let mut bytes = [0; 8192];
    while result.len() < len {
        let count = (len - result.len()).min(bytes.len() / T::WIDTH);
        let chunk = &mut bytes[..count * T::WIDTH];
        output.read_exact(chunk)?;
        result.extend(chunk.chunks_exact(T::WIDTH).map(T::decode));
    }
    Ok(result)
}

fn read_u32(output: &mut ChildStdout) -> io::Result<u32> {
    let mut bytes = [0; 4];
    output.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(output: &mut ChildStdout) -> io::Result<u64> {
    let mut bytes = [0; 8];
    output.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn request_device(
    input: &mut ChildStdin,
    output: &mut ChildStdout,
    tag: &[u8; 4],
    reply: &[u8; 4],
    ordinal: usize,
) -> io::Result<()> {
    let index = i32::try_from(ordinal)
        .map_err(|_| io::Error::other(format!("CUDA ordinal {ordinal} exceeds INT_MAX")))?;
    let mut frame = [0; 8];
    frame[..4].copy_from_slice(tag);
    frame[4..].copy_from_slice(&index.to_le_bytes());
    input.write_all(&frame)?;
    expect_tag(output, reply)
        .map_err(|e| io::Error::other(format!("CUDA visible ordinal {ordinal}: {e}")))?;
    if read_u32(output)? as usize != ordinal {
        return Err(io::Error::other("CUDA worker confirmed the wrong ordinal"));
    }
    Ok(())
}

fn native_name(output: &mut ChildStdout, ordinal: Option<usize>) -> io::Result<String> {
    let name = ready(output)?;
    Ok(match ordinal {
        Some(index) => format!("Native CUDA process (visible {index}): {name}"),
        None => name,
    })
}

fn ready(output: &mut ChildStdout) -> io::Result<String> {
    expect_tag(output, b"RDY!")?;
    let name = read_text::<256>(output)?;
    if name.is_empty() {
        return Err(io::Error::other("missing CUDA device name"));
    }
    Ok(name)
}

fn expect_tag(output: &mut ChildStdout, expected: &[u8; 4]) -> io::Result<()> {
    let mut tag = [0; 4];
    output.read_exact(&mut tag)?;
    check_tag(output, tag, expected)
}

fn check_tag(output: &mut ChildStdout, tag: [u8; 4], expected: &[u8; 4]) -> io::Result<()> {
    if &tag == b"FAIL" {
        return Err(io::Error::other(read_text::<1024>(output)?));
    }
    if &tag != expected {
        return Err(io::Error::other(format!("unexpected reply tag {tag:?}")));
    }
    Ok(())
}

fn read_text<const N: usize>(output: &mut ChildStdout) -> io::Result<String> {
    let mut bytes = [0; N];
    output.read_exact(&mut bytes)?;
    Ok(String::from_utf8_lossy(&bytes)
        .trim_end_matches('\0')
        .into())
}

trait Wire: Copy {
    const WIDTH: usize;
    fn encode(self, dst: &mut [u8]);
    fn decode(src: &[u8]) -> Self;
}

impl Wire for f64 {
    const WIDTH: usize = 8;
    fn encode(self, dst: &mut [u8]) {
        dst.copy_from_slice(&self.to_le_bytes());
    }
    fn decode(src: &[u8]) -> Self {
        Self::from_le_bytes(src.try_into().expect("fixed eight-byte chunk"))
    }
}

impl Wire for Complex64 {
    const WIDTH: usize = 16;
    fn encode(self, dst: &mut [u8]) {
        self.re.encode(&mut dst[..8]);
        self.im.encode(&mut dst[8..]);
    }
    fn decode(src: &[u8]) -> Self {
        Self::new(f64::decode(&src[..8]), f64::decode(&src[8..]))
    }
}

fn write_values<T: Wire>(input: &mut ChildStdin, matrix: &[T]) -> io::Result<()> {
    let mut bytes = [0; 8192];
    for values in matrix.chunks(bytes.len() / T::WIDTH) {
        let chunk = &mut bytes[..values.len() * T::WIDTH];
        for (dst, value) in chunk.chunks_exact_mut(T::WIDTH).zip(values) {
            value.encode(dst);
        }
        input.write_all(chunk)?;
    }
    Ok(())
}
