//! Explicit CuPy subprocess adapter. This is not an in-process CUDA backend.

use std::io::{self, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{self, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use super::ComputeError;

const REQUEST_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Debug)]
pub(super) struct CudaDense {
    input: ChildStdin,
    output: ChildStdout,
    watchdog: Option<(SyncSender<()>, JoinHandle<()>)>,
    name: String,
    output_len: usize,
}

// Own the process from spawn onwards, including failed setup and thread creation.
struct Worker(Child);

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl CudaDense {
    pub(super) fn new(m: usize, k: usize, n: usize, left: &[f64]) -> Result<Self, ComputeError> {
        // Inherit CUDA_VISIBLE_DEVICES unchanged. Never leave a stderr pipe
        // waiting for the caller to drain it while we block on the protocol.
        let mut worker = Worker(
            Command::new("python3")
                .args(["-I", "-u", "-c", include_str!("cuda_dense.py")])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .map_err(|e| ComputeError::Execution(format!("start CuPy python3: {e}")))?,
        );
        let input = worker.0.stdin.take().expect("piped stdin");
        let output = worker.0.stdout.take().expect("piped stdout");

        // A rendezvous before and after each exchange bounds both reads and
        // writes, without imposing a lifetime limit on an idle device.
        let (signal, requests) = mpsc::sync_channel(0);
        let handle = thread::Builder::new()
            .name("carlo-cupy-watchdog".into())
            .spawn(move || {
                while requests.recv().is_ok() {
                    if requests.recv_timeout(REQUEST_TIMEOUT).is_err() {
                        break;
                    }
                }
                drop(worker);
            })
            .map_err(|e| ComputeError::Execution(format!("start CuPy watchdog: {e}")))?;
        let mut device = Self {
            input,
            output,
            watchdog: Some((signal, handle)),
            name: String::new(),
            output_len: m * n,
        };
        device.name = device.exchange(|input, output| {
            // Dimensions are validated by the caller. All subsequent matrices
            // are fixed-size row-major little-endian f64, with no length prefix.
            for dim in [m, k, n] {
                input.write_all(&(dim as u32).to_le_bytes())?;
            }
            expect_tag(output, b"LOAD")?;
            write_matrix(input, left)?;
            expect_tag(output, b"RDY!")?;
            let name = read_text::<256>(output)?;
            if name.is_empty() {
                return Err(io::Error::other("missing CUDA device name"));
            }
            Ok(format!("CuPy CUDA process (visible 0): {name}"))
        })?;
        Ok(device)
    }

    pub(super) fn name(&self) -> &str {
        &self.name
    }

    pub(super) fn apply(&mut self, right: &[f64]) -> Result<Vec<f64>, ComputeError> {
        let len = self.output_len;
        self.exchange(|input, output| {
            write_matrix(input, right)?;
            expect_tag(output, b"DATA")?;
            let mut result = Vec::with_capacity(len);
            let mut bytes = [0; 8192];
            while result.len() < len {
                let count = (len - result.len()).min(bytes.len() / 8);
                let chunk = &mut bytes[..count * 8];
                output.read_exact(chunk)?;
                let (words, _) = chunk.as_chunks::<8>();
                result.extend(words.iter().copied().map(f64::from_le_bytes));
            }
            Ok(result)
        })
    }

    fn exchange<T>(
        &mut self,
        transfer: impl FnOnce(&mut ChildStdin, &mut ChildStdout) -> io::Result<T>,
    ) -> Result<T, ComputeError> {
        let Some((signal, _)) = &self.watchdog else {
            return Err(ComputeError::Execution("CuPy CUDA worker closed".into()));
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
            ComputeError::Execution(format!("CuPy CUDA worker: {e}"))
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

fn expect_tag(output: &mut ChildStdout, expected: &[u8; 4]) -> io::Result<()> {
    let mut tag = [0; 4];
    output.read_exact(&mut tag)?;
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

fn write_matrix(input: &mut ChildStdin, matrix: &[f64]) -> io::Result<()> {
    let mut bytes = [0; 8192];
    for values in matrix.chunks(bytes.len() / 8) {
        let chunk = &mut bytes[..values.len() * 8];
        for (dst, value) in chunk.as_chunks_mut::<8>().0.iter_mut().zip(values) {
            *dst = value.to_le_bytes();
        }
        input.write_all(chunk)?;
    }
    Ok(())
}
