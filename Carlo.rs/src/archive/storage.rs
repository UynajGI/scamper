//! One append-only file of fixed-width, individually checksummed frames. The
//! checkpoint seals their ordered digest chain. CURRENT is the only commit
//! point; PREVIOUS and staging files never participate in recovery.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use super::{corrupt, invalid, CarloError, Checkpoint, Result};

const LOG: &str = "blocks.bin";
const HEAD: &str = "CURRENT";
const PREVIOUS: &str = "PREVIOUS";
const DIGEST: usize = 32;
const HEADER: usize = 3 * 8; // index, generation, completed batches (little endian)
pub(super) const OVERHEAD: usize = HEADER + DIGEST;

type Hash = [u8; DIGEST];

fn chain(previous: Hash, digest: Hash) -> Hash {
    Sha256::new()
        .chain_update(previous)
        .chain_update(digest)
        .finalize()
        .into()
}

fn io_error(path: &Path) -> impl FnOnce(io::Error) -> CarloError + '_ {
    |source| CarloError::IoError {
        path: path.to_owned(),
        source,
    }
}

fn sync_dir(root: &Path) -> Result<()> {
    // std does not support opening directories for sync on Windows.
    #[cfg(unix)]
    File::open(root)
        .and_then(|dir| dir.sync_all())
        .map_err(io_error(root))?;
    #[cfg(not(unix))]
    let _ = root;
    Ok(())
}

fn offset(blocks: u64, size: usize) -> Result<u64> {
    blocks
        .checked_mul((size * 8 + OVERHEAD) as u64)
        .ok_or_else(|| corrupt("block offset overflow"))
}

fn encode(cp: &Checkpoint) -> Result<Vec<u8>> {
    let mut bytes = serde_json::to_vec(cp)?;
    let digest = Sha256::digest(&bytes);
    bytes.extend_from_slice(&digest);
    Ok(bytes)
}

fn decode(bytes: &[u8]) -> Result<Checkpoint> {
    let len = bytes
        .len()
        .checked_sub(DIGEST)
        .ok_or_else(|| corrupt("truncated CURRENT"))?;
    let (body, digest) = bytes.split_at(len);
    if &Sha256::digest(body)[..] != digest {
        return Err(corrupt("CURRENT checksum mismatch"));
    }
    serde_json::from_slice(body).map_err(corrupt)
}

/// Never unlink a live checkpoint before replacing it. Both renames are local
/// to the archive directory. A failed or interrupted stage is never a head.
fn replace(root: &Path, name: &str, bytes: &[u8]) -> Result<()> {
    let tmp = root.join(format!("{name}.tmp"));
    let dest = root.join(name);
    let mut file = File::create_new(&tmp).map_err(io_error(&tmp))?;
    file.write_all(bytes)
        .and_then(|_| file.sync_all())
        .map_err(io_error(&tmp))?;
    drop(file);
    fs::rename(&tmp, &dest).map_err(io_error(&dest))?;
    sync_dir(root)
}

pub(super) struct Frame {
    pub generation: u64,
    pub batches: u64,
    pub values: Vec<f64>,
    digest: Hash,
}

pub(super) struct Storage {
    root: PathBuf,
    _lock: File,
    head: Hash,
    end: u64,
}

impl Storage {
    fn lock(root: &Path, create: bool) -> Result<Self> {
        let root = root.canonicalize().map_err(io_error(root))?;
        let path = root.join("archive.lock");
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(create)
            .open(&path)
            .map_err(io_error(&path))?;
        lock.try_lock().map_err(|err| io_error(&path)(err.into()))?;
        Ok(Self {
            root,
            _lock: lock,
            head: [0; DIGEST],
            end: 0,
        })
    }

    pub fn create(root: &Path, cp: &Checkpoint) -> Result<Self> {
        fs::create_dir_all(root).map_err(io_error(root))?;
        if fs::read_dir(root).map_err(io_error(root))?.next().is_some() {
            return Err(invalid("archive directory must be empty"));
        }
        let mut store = Self::lock(root, true)?;
        if cp.retain_blocks {
            let path = store.root.join(LOG);
            File::create_new(&path)
                .and_then(|log| log.sync_all())
                .map_err(io_error(&path))?;
        }
        let bytes = encode(cp)?;
        replace(&store.root, HEAD, &bytes)?;
        if let Some(parent) = store.root.parent() {
            sync_dir(parent)?;
        }
        store.head = Sha256::digest(&bytes).into();
        Ok(store)
    }

    pub fn open(root: &Path) -> Result<(Self, Checkpoint)> {
        let mut store = Self::lock(root, false)?;
        let path = store.root.join(HEAD);
        let bytes = fs::read(&path).map_err(io_error(&path))?;
        let cp = decode(&bytes)?;
        store.head = Sha256::digest(&bytes).into();
        Ok((store, cp))
    }

    pub fn recover(&mut self, cp: &Checkpoint, size: usize) -> Result<()> {
        if cp.retain_blocks {
            self.recover_log(cp, size)?;
        } else if cp.chain != [0; DIGEST] {
            return Err(corrupt("unexpected online block chain"));
        }
        for name in [HEAD, PREVIOUS] {
            let tmp = self.root.join(format!("{name}.tmp"));
            if tmp.try_exists().map_err(io_error(&tmp))? {
                let mut orphan = self.orphan_file(name)?;
                let mut file = File::open(&tmp).map_err(io_error(&tmp))?;
                io::copy(&mut file, &mut orphan)
                    .and_then(|_| orphan.sync_all())
                    .map_err(io_error(&tmp))?;
                drop(file);
                fs::remove_file(&tmp).map_err(io_error(&tmp))?;
            }
        }
        Ok(())
    }

    fn recover_log(&mut self, cp: &Checkpoint, size: usize) -> Result<()> {
        let path = self.root.join(LOG);
        let mut log = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .map_err(io_error(&path))?;
        let len = log.metadata().map_err(io_error(&path))?.len();
        self.end = offset(cp.blocks, size)?;
        if len < self.end {
            return Err(corrupt("truncated committed block file"));
        }
        let mut hash = [0; DIGEST];
        let mut generation = 1;
        let mut batches = 0;
        for index in 0..cp.blocks {
            let frame = Self::read_frame(&mut log, &path, index, size)?;
            if !(generation..=cp.generation).contains(&frame.generation)
                || !(batches..=cp.batches).contains(&frame.batches)
            {
                return Err(corrupt(format!("invalid block sequence at {index}")));
            }
            generation = frame.generation;
            batches = frame.batches;
            hash = chain(hash, frame.digest);
        }
        if hash != cp.chain {
            return Err(corrupt("committed block chain mismatch"));
        }

        // Never inspect or adopt orphan data, even if it contains valid frames.
        // Keep the source untouched until its quarantine copy is durable.
        if len > self.end {
            log.seek(SeekFrom::Start(self.end))
                .map_err(io_error(&path))?;
            let mut orphan = self.orphan_file(LOG)?;
            let copied = io::copy(&mut log, &mut orphan).map_err(io_error(&path))?;
            if copied != len - self.end {
                return Err(corrupt("block file changed during recovery"));
            }
            orphan.sync_all().map_err(io_error(&self.root))?;
            sync_dir(&self.root)?;
            log.set_len(self.end)
                .and_then(|_| log.sync_all())
                .map_err(io_error(&path))?;
        }
        Ok(())
    }

    fn orphan_file(&self, name: &str) -> Result<File> {
        for suffix in 0..=u64::MAX {
            let path = self.root.join(format!("orphan-{name}-{suffix}"));
            match File::create_new(&path) {
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                result => return result.map_err(io_error(&path)),
            }
        }
        Err(invalid("orphan suffix overflow"))
    }

    pub fn append(&mut self, cp: &Checkpoint) -> Result<Hash> {
        let generation = cp
            .generation
            .checked_add(1)
            .ok_or_else(|| invalid("generation overflow"))?;
        let mut bytes = Vec::with_capacity(cp.partial.len() * 8 + OVERHEAD);
        for word in [cp.blocks, generation, cp.batches] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        for x in &cp.partial {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        let digest: Hash = Sha256::digest(&bytes).into();
        bytes.extend_from_slice(&digest);
        let path = self.root.join(LOG);
        let end = offset(cp.blocks + 1, cp.partial.len())?;
        let mut log = OpenOptions::new()
            .write(true)
            .open(&path)
            .map_err(io_error(&path))?;
        if log.seek(SeekFrom::End(0)).map_err(io_error(&path))? != self.end {
            return Err(corrupt("block file length changed before append"));
        }
        log.write_all(&bytes)
            .and_then(|_| log.sync_all())
            .map_err(io_error(&path))?;
        self.end = end;
        Ok(chain(cp.chain, digest))
    }

    pub fn read(&self, index: u64, size: usize) -> Result<Frame> {
        let path = self.root.join(LOG);
        let mut log = File::open(&path).map_err(io_error(&path))?;
        log.seek(SeekFrom::Start(offset(index, size)?))
            .map_err(io_error(&path))?;
        Self::read_frame(&mut log, &path, index, size)
    }

    fn read_frame(log: &mut File, path: &Path, index: u64, size: usize) -> Result<Frame> {
        let mut bytes = vec![0; HEADER + size * 8];
        let mut digest = [0; DIGEST];
        log.read_exact(&mut bytes)
            .and_then(|_| log.read_exact(&mut digest))
            .map_err(io_error(path))?;
        let word = |chunk: &[u8]| {
            let mut buf = [0; 8];
            buf.copy_from_slice(chunk);
            u64::from_le_bytes(buf)
        };
        if Sha256::digest(&bytes)[..] != digest || word(&bytes[..8]) != index {
            return Err(corrupt(format!(
                "checksum or index mismatch in block {index}"
            )));
        }
        let values: Vec<_> = bytes[HEADER..]
            .chunks_exact(8)
            .map(|v| f64::from_bits(word(v)))
            .collect();
        if !values.iter().all(|x| x.is_finite()) {
            return Err(corrupt(format!("nonfinite data in block {index}")));
        }
        Ok(Frame {
            generation: word(&bytes[8..16]),
            batches: word(&bytes[16..HEADER]),
            values,
            digest,
        })
    }

    pub fn publish(&mut self, cp: &Checkpoint) -> Result<()> {
        let path = self.root.join(HEAD);
        let previous = fs::read(&path).map_err(io_error(&path))?;
        let log = self.root.join(LOG);
        if Sha256::digest(&previous)[..] != self.head
            || (cp.retain_blocks && fs::metadata(&log).map_err(io_error(&log))?.len() != self.end)
        {
            return Err(corrupt("archive changed since opening"));
        }
        let bytes = encode(cp)?;
        replace(&self.root, PREVIOUS, &previous)?;
        replace(&self.root, HEAD, &bytes)?;
        self.head = Sha256::digest(&bytes).into();
        Ok(())
    }
}
