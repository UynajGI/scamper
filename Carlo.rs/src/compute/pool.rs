//! Bounded reuse of CPU buffers, including their original context reservations.

use std::mem::{self, needs_drop, size_of, size_of_val};
use std::ops::Deref;
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use super::{buffer::element_count, Buffer, BufferViewMut, ComputeContext, ComputeError};

const MAX_CACHED_BUFFERS: usize = 64;

/// Pool-local occupancy and cumulative successful checkouts, shared by clones.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PoolStats {
    pub cached_buffers: usize,
    pub cached_bytes: usize,
    pub in_use_buffers: usize,
    pub in_use_bytes: usize,
    pub hits: usize,
    pub misses: usize,
}

struct Cache<T> {
    idle: Vec<Buffer<T>>,
    max_bytes: usize,
    stats: PoolStats,
}

impl<T> Cache<T> {
    fn remove(&mut self, index: usize) -> Buffer<T> {
        let buffer = self.idle.swap_remove(index);
        self.stats.cached_buffers -= 1;
        self.stats.cached_bytes -= size_of_val(buffer.as_slice());
        buffer
    }
}

fn lock<T>(cache: &Mutex<Cache<T>>) -> MutexGuard<'_, Cache<T>> {
    cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Clones share one cache and the originating context's memory budget.
/// At most 64 nonzero allocations are cached. Values needing drop are always
/// released on return: retaining them could keep resources or the pool itself alive.
#[derive(Clone)]
pub struct BufferPool<T> {
    context: ComputeContext,
    cache: Arc<Mutex<Cache<T>>>,
}

impl<T> BufferPool<T> {
    pub fn new(ctx: &ComputeContext, max_cached_bytes: usize) -> Self {
        Self {
            context: ctx.clone(),
            cache: Arc::new(Mutex::new(Cache {
                idle: Vec::new(),
                max_bytes: max_cached_bytes,
                stats: PoolStats::default(),
            })),
        }
    }

    pub fn stats(&self) -> PoolStats {
        lock(&self.cache).stats
    }

    /// Release all idle reservations and return the number of bytes reclaimed.
    pub fn trim(&self) -> usize {
        let mut cache = lock(&self.cache);
        let idle = mem::take(&mut cache.idle);
        cache.stats.cached_buffers = 0;
        let bytes = mem::take(&mut cache.stats.cached_bytes);
        drop(cache);
        drop(idle);
        bytes
    }

    /// Reuse only an exact shape match. Initialization runs outside the lock.
    pub fn acquire(&self, shape: &[usize], value: T) -> Result<BufferLease<T>, ComputeError>
    where
        T: Clone,
    {
        let bytes = element_count(shape)?
            .checked_mul(size_of::<T>())
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(ComputeError::ShapeOverflow)?;
        let cached = self.take_or_reclaim(shape, bytes);
        let hit = cached.is_some();
        let buffer = if let Some(mut buffer) = cached {
            // Match Vec::resize without invoking clone_from on the old contents.
            if let Some((last, rest)) = buffer.as_mut_slice().split_last_mut() {
                rest.fill_with(|| value.clone());
                *last = value;
            }
            buffer
        } else {
            self.context.filled_buffer(shape, value)?
        };

        let mut cache = lock(&self.cache);
        let stats = &mut cache.stats;
        if hit {
            stats.hits = stats.hits.saturating_add(1);
        } else {
            stats.misses = stats.misses.saturating_add(1);
        }
        stats.in_use_buffers += 1;
        stats.in_use_bytes += bytes;
        Ok(BufferLease {
            buffer: Some(buffer),
            cache: Arc::downgrade(&self.cache),
        })
    }

    fn take_or_reclaim(&self, shape: &[usize], bytes: usize) -> Option<Buffer<T>> {
        let mut retired = Vec::new();
        let mut cache = lock(&self.cache);
        if let Some(i) = cache.idle.iter().rposition(|b| b.shape() == shape) {
            return Some(cache.remove(i));
        }

        // This snapshot only guides eviction. The context enforces the actual
        // limit atomically even if another thread allocates in the meantime.
        let available = self.context.memory_limit_bytes() - self.context.reserved_bytes();
        let mut needed = bytes.saturating_sub(available);
        if needed <= cache.stats.cached_bytes {
            while needed != 0 {
                let buffer = cache.remove(0);
                needed = needed.saturating_sub(size_of_val(buffer.as_slice()));
                retired.push(buffer);
            }
        }
        drop(cache);
        drop(retired);
        None
    }
}

/// An exclusive, owned checkout that can move into a compute event. A weak
/// return path lets the last pool handle release idle storage immediately.
#[must_use = "dropping the lease returns the buffer"]
#[derive(Debug)]
pub struct BufferLease<T> {
    buffer: Option<Buffer<T>>,
    cache: Weak<Mutex<Cache<T>>>,
}

// Do not expose &mut Buffer<T>: swapping in a foreign buffer would also swap
// its reservation, breaking both the context budget and pool accounting.
impl<T> Deref for BufferLease<T> {
    type Target = Buffer<T>;

    fn deref(&self) -> &Self::Target {
        self.buffer.as_ref().expect("buffer held until drop")
    }
}

impl<T> BufferLease<T> {
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.buffer
            .as_mut()
            .expect("buffer held until drop")
            .as_mut_slice()
    }

    pub fn view_mut(&mut self) -> BufferViewMut<'_, T> {
        self.buffer
            .as_mut()
            .expect("buffer held until drop")
            .view_mut()
    }
}

impl<T> Drop for BufferLease<T> {
    fn drop(&mut self) {
        let Some(cache) = self.cache.upgrade() else {
            return;
        };
        let bytes = size_of_val(self.as_slice());
        let mut cache = lock(&cache);
        cache.stats.in_use_buffers -= 1;
        cache.stats.in_use_bytes -= bytes;
        if bytes != 0
            && !needs_drop::<T>()
            && cache.idle.len() < MAX_CACHED_BUFFERS
            && bytes <= cache.max_bytes - cache.stats.cached_bytes
        {
            cache
                .idle
                .push(self.buffer.take().expect("buffer held until drop"));
            cache.stats.cached_buffers += 1;
            cache.stats.cached_bytes += bytes;
        }
        // Uncached buffers drop with the lease, after the guard is released.
    }
}
