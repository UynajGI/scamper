//! A variable-length log sealed by the same CURRENT as the statistics. Deltas
//! splice the serialized bytes, not serde_json::Value, so reconstruction preserves
//! the exact representation (including large integers and top-level nulls).

use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Mutex;

use serde::{de::DeserializeOwned, Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::storage::{io_error, Storage};
use super::{corrupt, invalid, Result, StatisticsArchive};

const LOG: &str = "trajectory.bin";
type Hash = [u8; 32];
// Four little-endian words (index, retained prefix, retained suffix, inserted
// bytes), payload digest, then chain digest. Verify the header before trusting
// any variable size, even if the file contains a large uncommitted tail.
const HEADER: usize = 4 * 8 + 2 * 32;

/// Trajectory retention is independent of observation blocks and batch boundaries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrajectoryMode {
    /// Do not serialize frames or create a trajectory file.
    #[default]
    Off,
    /// Store the initial state in full, then replace the changed byte range.
    Delta,
    /// Store every state in full.
    Full,
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Cursor {
    mode: TrajectoryMode,
    pub(super) len: u64,
    end: u64,
    chain: Hash,
}

#[derive(Default)]
pub(super) struct Log {
    previous: Vec<u8>,
    writer: Option<File>,
    // Readers can only cache published frames. Never use the writer's possibly
    // uncommitted delta base for replay (or a reader's cache for recovery).
    reader: Mutex<Replay>,
}

#[derive(Default)]
struct Replay {
    count: u64,
    offset: u64,
    digest: Hash,
    previous: Vec<u8>,
}

impl StatisticsArchive {
    /// Select retention before the first frame or commit. On restart this is
    /// a configuration check, never a request to reinterpret existing data.
    pub fn set_trajectory_mode(&mut self, mode: TrajectoryMode) -> Result<()> {
        self.writable()?;
        let archived = self.trajectory_mode();
        if archived == mode {
            return Ok(());
        }
        if self.reopened || self.generation() != 0 || self.trajectory_len() != 0 {
            return Err(super::CarloError::InvalidConfig {
                field: "archive.trajectory_mode".into(),
                reason: format!(
                    "trajectory mode mismatch: archived={archived:?}, current={mode:?}"
                ),
            });
        }
        if self.storage.is_none() {
            return Err(invalid("trajectory recording requires archive storage"));
        }
        self.checkpoint.trajectory.mode = mode;
        Ok(())
    }

    pub fn trajectory_mode(&self) -> TrajectoryMode {
        self.checkpoint.trajectory.mode
    }

    pub(super) fn trajectory_len(&self) -> u64 {
        self.checkpoint.trajectory.len
    }

    /// Number of frames published by the last successful commit.
    pub fn committed_frames(&self) -> u64 {
        self.committed_frames
    }

    /// Stage a serde_json-compatible state. Push the initial state first (frame
    /// zero). Off is a no-op. Only `commit` publishes staged frames.
    pub fn push_frame<S: Serialize>(&mut self, frame: &S) -> Result<()> {
        self.writable()?;
        if self.trajectory_mode() == TrajectoryMode::Off {
            return Ok(());
        }
        let bytes = serde_json::to_vec(frame)?;
        let storage = self
            .storage
            .as_mut()
            .ok_or_else(|| invalid("missing storage"))?;
        self.failed = true;
        storage.append_trajectory(&mut self.checkpoint.trajectory, bytes)?;
        self.failed = false;
        Ok(())
    }

    /// Read a zero-based, committed frame without disturbing the writer's delta
    /// base. Forward reads resume from the last read; backward reads replay
    /// from frame zero. No in-memory index grows with the length of the run.
    pub fn read_frame<S: DeserializeOwned>(&self, index: u64) -> Result<S> {
        if index >= self.committed_frames {
            return Err(invalid(format!(
                "trajectory frame {index} outside committed range 0..{}",
                self.committed_frames
            )));
        }
        let storage = self
            .storage
            .as_ref()
            .ok_or_else(|| invalid("missing storage"))?;
        let path = storage.root.join(LOG);
        let file = File::open(&path).map_err(io_error(&path))?;
        // Take the cache out so neither file I/O nor caller deserialization
        // runs under a lock. A failed read simply discards the cached prefix.
        let cache = || {
            storage
                .trajectory
                .reader
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        };
        let mut start = std::mem::take(&mut *cache());
        if start.count > index {
            start = Replay::default();
        }
        let mut state = replay(&file, &path, &self.checkpoint.trajectory, index + 1, start)?;
        let value = serde_json::from_slice(&state.previous)?;
        if self.trajectory_mode() == TrajectoryMode::Full {
            state.previous = Vec::new();
        }
        *cache() = state;
        Ok(value)
    }
}

fn common_ends(previous: &[u8], next: &[u8]) -> (usize, usize) {
    let prefix = previous
        .iter()
        .zip(next)
        .take_while(|(a, b)| a == b)
        .count();
    let suffix = previous[prefix..]
        .iter()
        .rev()
        .zip(next[prefix..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    (prefix, suffix)
}

fn chain(previous: Hash, header: &[u8]) -> Hash {
    Sha256::new()
        .chain_update(previous)
        .chain_update(header)
        .finalize()
        .into()
}

impl Storage {
    fn append_trajectory(&mut self, cursor: &mut Cursor, bytes: Vec<u8>) -> Result<()> {
        let (prefix, suffix) = if cursor.mode == TrajectoryMode::Delta {
            common_ends(&self.trajectory.previous, &bytes)
        } else {
            (0, 0)
        };
        let payload = &bytes[prefix..bytes.len() - suffix];
        let end = cursor
            .end
            .checked_add(HEADER as u64)
            .and_then(|n| n.checked_add(payload.len() as u64))
            .ok_or_else(|| invalid("trajectory offset overflow"))?;
        let mut header = [0; HEADER];
        let words = [
            cursor.len,
            prefix as u64,
            suffix as u64,
            payload.len() as u64,
        ];
        let (chunks, _) = header[..32].as_chunks_mut::<8>();
        for (chunk, word) in chunks.iter_mut().zip(words) {
            *chunk = word.to_le_bytes();
        }
        header[32..64].copy_from_slice(&Sha256::digest(payload));
        let digest = chain(cursor.chain, &header[..64]);
        header[64..].copy_from_slice(&digest);

        let path = self.root.join(LOG);
        let file = match &mut self.trajectory.writer {
            Some(file) => file,
            slot @ None => slot.insert(
                OpenOptions::new()
                    .write(true)
                    .create(cursor.end == 0)
                    .truncate(false)
                    .open(&path)
                    .map_err(io_error(&path))?,
            ),
        };
        if file.seek(SeekFrom::End(0)).map_err(io_error(&path))? != cursor.end {
            return Err(corrupt("trajectory length changed before append"));
        }
        file.write_all(&header)
            .and_then(|_| file.write_all(payload))
            .map_err(io_error(&path))?;
        if cursor.mode == TrajectoryMode::Delta {
            self.trajectory.previous = bytes;
        }
        cursor.len += 1; // Each frame consumes at least HEADER bytes in the checked offset.
        cursor.end = end;
        cursor.chain = digest;
        Ok(())
    }

    pub(super) fn sync_trajectory(&self, cursor: &Cursor) -> Result<()> {
        let path = self.root.join(LOG);
        if let Some(file) = &self.trajectory.writer {
            file.sync_all().map_err(io_error(&path))?;
        }
        if cursor.end != 0 && path.metadata().map_err(io_error(&path))?.len() != cursor.end {
            return Err(corrupt("trajectory length changed before commit"));
        }
        Ok(())
    }

    pub(super) fn recover_trajectory(&mut self, cursor: &Cursor) -> Result<()> {
        if (cursor.mode == TrajectoryMode::Off && cursor.len != 0)
            || (cursor.len == 0 && (cursor.end != 0 || cursor.chain != [0; 32]))
            || cursor.len > cursor.end / HEADER as u64
        {
            return Err(corrupt("invalid trajectory checkpoint"));
        }
        let path = self.root.join(LOG);
        let file = match OpenOptions::new().read(true).write(true).open(&path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if cursor.len == 0 {
                    return Ok(());
                }
                return Err(corrupt("missing committed trajectory at frame 0"));
            }
            result => result.map_err(io_error(&path))?,
        };
        let len = file.metadata().map_err(io_error(&path))?.len();
        let last = replay(&file, &path, cursor, cursor.len, Replay::default())?;
        if cursor.mode == TrajectoryMode::Delta {
            self.trajectory.previous = last.previous;
        }
        self.isolate_tail(LOG, file, len, cursor.end)
    }
}

struct FrameLayout {
    prefix: usize,
    suffix: usize,
    inserted: usize,
    size: usize,
    end: u64,
}

impl Replay {
    fn invalid_frame(&self) -> super::CarloError {
        corrupt(format!(
            "invalid trajectory frame {} at byte {}",
            self.count, self.offset
        ))
    }

    fn frame_layout(&self, header: &[u8; HEADER], cursor: &Cursor) -> Result<FrameLayout> {
        let bad = || self.invalid_frame();
        let (words, _) = header[..32].as_chunks::<8>();
        let word = |i: usize| usize::try_from(u64::from_le_bytes(words[i])).map_err(|_| bad());
        let (prefix, suffix, inserted) = (word(1)?, word(2)?, word(3)?);
        let kept = prefix.checked_add(suffix).ok_or_else(bad)?;
        let size = kept.checked_add(inserted).ok_or_else(bad)?;
        let end = self
            .offset
            .checked_add(HEADER as u64)
            .and_then(|n| n.checked_add(inserted as u64))
            .ok_or_else(bad)?;
        if end > cursor.end
            || kept > self.previous.len()
            || size == 0
            || (cursor.mode != TrajectoryMode::Delta && kept != 0)
        {
            return Err(bad());
        }
        Ok(FrameLayout {
            prefix,
            suffix,
            inserted,
            size,
            end,
        })
    }

    fn read_frame(&mut self, reader: &mut impl Read, path: &Path, cursor: &Cursor) -> Result<()> {
        let index = self.count;
        let offset = self.offset;
        let read_error = |e: io::Error| {
            if e.kind() == io::ErrorKind::UnexpectedEof {
                corrupt(format!(
                    "truncated committed trajectory frame {index} at byte {offset}"
                ))
            } else {
                io_error(path)(e)
            }
        };
        let mut header = [0; HEADER];
        reader.read_exact(&mut header).map_err(read_error)?;
        let digest = chain(self.digest, &header[..64]);
        if digest != header[64..] || header[..8] != index.to_le_bytes() {
            return Err(self.invalid_frame());
        }
        let FrameLayout {
            prefix,
            suffix,
            inserted,
            size,
            end,
        } = self.frame_layout(&header, cursor)?;
        let mut next = Vec::new();
        next.try_reserve_exact(size)
            .map_err(|_| self.invalid_frame())?;
        next.extend_from_slice(&self.previous[..prefix]);
        next.resize(prefix + inserted, 0);
        reader.read_exact(&mut next[prefix..]).map_err(read_error)?;
        if Sha256::digest(&next[prefix..])[..] != header[32..64] {
            return Err(corrupt(format!(
                "checksum mismatch in trajectory frame {index} at byte {offset}"
            )));
        }
        next.extend_from_slice(&self.previous[self.previous.len() - suffix..]);
        self.previous = next;
        self.offset = end;
        self.digest = digest;
        self.count += 1;
        Ok(())
    }
}

fn replay(
    mut file: &File,
    path: &Path,
    cursor: &Cursor,
    count: u64,
    mut state: Replay,
) -> Result<Replay> {
    file.seek(SeekFrom::Start(state.offset))
        .map_err(io_error(path))?;
    let mut reader = BufReader::new(file.take(cursor.end - state.offset));
    while state.count < count {
        state.read_frame(&mut reader, path, cursor)?;
    }
    if count == cursor.len && (state.offset != cursor.end || state.digest != cursor.chain) {
        return Err(corrupt(format!(
            "committed trajectory chain or length mismatch for frames 0..{count}"
        )));
    }
    Ok(state)
}
