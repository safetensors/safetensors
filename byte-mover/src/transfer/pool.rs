//! Slabs: buffers a worker stages a chunk in, leased from a [`SlabPool`] cut
//! from one [`Backing`] allocation.

use std::{
    collections::VecDeque,
    mem::ManuallyDrop,
    ops::{Deref, DerefMut},
    sync::{Arc, Condvar, Mutex, PoisonError},
};

use super::{CHUNK_SIZE, Error, Fence};
use crate::DIRECT_ALIGN;

/// A chunk's superset aligned to [`DIRECT_ALIGN`] fits in a slab
pub const SLAB_SIZE: usize = CHUNK_SIZE.get() + 2 * DIRECT_ALIGN;
const _: () = assert!(SLAB_SIZE.is_multiple_of(DIRECT_ALIGN));

/// The memory a [`SlabPool`] cuts its slabs from.
///
/// # Safety
///
/// [`Self::ptr`] points to [`Self::size`] bytes, valid for reads and writes
/// for as long as the backing lives, and used by nothing else.
pub unsafe trait Backing: Send + Sync {
    fn ptr(&self) -> *mut u8;
    fn size(&self) -> usize;
}

/// Zeroed host memory, aligned to [`DIRECT_ALIGN`]
struct HostMemory {
    _bytes: Vec<u8>,
    /// of the aligned start in `_bytes`, taken with `as_mut_ptr`
    addr: usize,
    size: usize,
}

impl HostMemory {
    fn new(size: usize) -> Self {
        let padded = size.checked_add(DIRECT_ALIGN).expect("pool size overflows");
        let mut bytes = vec![0; padded];
        // `align_offset` may decline to align, the address cannot
        let addr = (bytes.as_mut_ptr() as usize).next_multiple_of(DIRECT_ALIGN);
        Self {
            _bytes: bytes,
            addr,
            size,
        }
    }
}

// SAFETY: `size` bytes at `addr` in `_bytes`, which is neither resized nor
// accessed otherwise until dropped
unsafe impl Backing for HostMemory {
    fn ptr(&self) -> *mut u8 {
        self.addr as *mut u8
    }

    fn size(&self) -> usize {
        self.size
    }
}

struct Slot {
    offset: usize,
    /// what may still read the slab
    pending: Option<Arc<dyn Fence>>,
}

/// A slab leased from a [`SlabPool`]; returns to it on drop.
pub struct Slab {
    pool: Arc<SlabPool>,
    offset: usize,
    pending: Option<Arc<dyn Fence>>,
}

impl Slab {
    /// Returns the slab to its pool, to be leased again once `fence` completed.
    /// Keep the pool alive until the copy completes. Dropping the pool does
    /// not wait for outstanding fences.
    pub fn release_after(mut self, fence: Arc<dyn Fence>) {
        self.pending = Some(fence);
    }

    /// Permanently removes this slab when no fence can establish that it is
    /// safe to reuse. Keep its backing alive even if the pool's caller exits.
    /// A transient wait failure should still use [`Self::release_after`].
    pub fn retire(self, reason: String) {
        let slab = ManuallyDrop::new(self);
        let mut free = slab
            .pool
            .free
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        free.usable -= 1;
        if free.usable == 0 {
            free.exhausted = Some(reason);
            slab.pool.available.notify_all();
        }
    }
}

impl Deref for Slab {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: the lease holds `slab_size` bytes at `offset` of the backing
        unsafe {
            std::slice::from_raw_parts(
                self.pool.backing.ptr().add(self.offset),
                self.pool.slab_size,
            )
        }
    }
}

impl DerefMut for Slab {
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: the lease holds `slab_size` bytes at `offset` of the backing
        unsafe {
            std::slice::from_raw_parts_mut(
                self.pool.backing.ptr().add(self.offset),
                self.pool.slab_size,
            )
        }
    }
}

impl Drop for Slab {
    fn drop(&mut self) {
        let slot = Slot {
            offset: self.offset,
            pending: self.pending.take(),
        };
        self.pool
            .free
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .slots
            .push_back(slot);
        self.pool.available.notify_one();
    }
}

struct Free {
    slots: VecDeque<Slot>,
    /// Includes slabs out on loan. Only retirement reduces this count.
    usable: usize,
    exhausted: Option<String>,
}

/// A shared pool of reusable staging buffers.
pub struct SlabPool {
    backing: Box<dyn Backing>,
    slab_size: usize,
    /// whether every slab is aligned to [`DIRECT_ALIGN`]
    aligned: bool,
    // Wait on fences outside this lock, keeping each pending fence with its slot.
    free: Mutex<Free>,
    available: Condvar,
}

impl SlabPool {
    /// A pool of `slabs` slabs of `slab_size` bytes in host memory
    ///
    /// # Panics
    ///
    /// Panics if either argument is zero or the allocation size overflows.
    pub fn host(slabs: usize, slab_size: usize) -> Arc<Self> {
        let size = slabs.checked_mul(slab_size).expect("pool size overflows");
        Self::new(Box::new(HostMemory::new(size)), slab_size)
    }

    /// A pool of the slabs of `slab_size` bytes that fit in `backing`
    ///
    /// # Panics
    ///
    /// Panics if `slab_size` is zero or no slab fits in `backing`.
    pub fn new(backing: Box<dyn Backing>, slab_size: usize) -> Arc<Self> {
        let size = backing.size();
        assert!(
            slab_size > 0 && slab_size <= size,
            "pool must hold at least one nonempty slab"
        );
        let free = (0..size / slab_size)
            .map(|i| Slot {
                offset: i * slab_size,
                pending: None,
            })
            .collect();
        Arc::new(Self {
            aligned: backing.ptr().addr().is_multiple_of(DIRECT_ALIGN)
                && slab_size.is_multiple_of(DIRECT_ALIGN),
            backing,
            slab_size,
            free: Mutex::new(Free {
                slots: free,
                usable: size / slab_size,
                exhausted: None,
            }),
            available: Condvar::new(),
        })
    }

    /// Whether every slab is aligned to [`DIRECT_ALIGN`]
    pub fn aligned(&self) -> bool {
        self.aligned
    }

    /// Leases a slab, waiting for one to be free and for what still reads it.
    /// Returns an error if all slabs have been permanently retired.
    pub fn acquire(self: &Arc<Self>) -> Result<Slab, Error> {
        let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        let slot = loop {
            if let Some(s) = free.slots.pop_front() {
                break s;
            }
            if let Some(reason) = &free.exhausted {
                return Err(Error::Other(
                    format!("all staging slabs retired: {reason}").into(),
                ));
            }
            free = self
                .available
                .wait(free)
                .unwrap_or_else(PoisonError::into_inner);
        };
        drop(free);
        let mut slab = Slab {
            pool: self.clone(),
            offset: slot.offset,
            pending: slot.pending,
        };
        if let Some(pending) = &slab.pending {
            pending.wait()?;
        }
        slab.pending = None;
        Ok(slab)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    use super::{Error, Fence, SlabPool};

    struct Flag(AtomicBool);

    impl Fence for Flag {
        fn wait(&self) -> Result<(), Error> {
            self.0.store(true, Ordering::Relaxed);
            Ok(())
        }
    }

    #[test]
    #[should_panic(expected = "pool must hold at least one nonempty slab")]
    fn rejects_a_pool_that_can_never_lease_a_slab() {
        SlabPool::host(0, 64);
    }

    #[test]
    fn test_slab_is_leased_again_once_its_fence_completed() {
        let pool = SlabPool::host(1, 64);
        let fence = Arc::new(Flag(AtomicBool::new(false)));
        let mut slab = pool.acquire().unwrap();
        slab[..3].copy_from_slice(b"abc");
        slab.release_after(fence.clone());
        assert!(!fence.0.load(Ordering::Relaxed));
        let slab = pool.acquire().unwrap();
        assert!(fence.0.load(Ordering::Relaxed));
        assert_eq!(&slab[..3], b"abc");
    }

    #[test]
    fn a_poisoned_pool_keeps_a_failed_fence_until_it_completes() {
        struct Ready(AtomicBool);

        impl Fence for Ready {
            fn wait(&self) -> Result<(), Error> {
                if self.0.load(Ordering::Relaxed) {
                    Ok(())
                } else {
                    Err(Error::Stopped)
                }
            }
        }

        let pool = SlabPool::host(1, 64);
        let mut slab = pool.acquire().unwrap();
        slab[..3].copy_from_slice(b"abc");
        let free = &pool.free;
        let panic = std::panic::catch_unwind(|| {
            let _guard = free.lock().unwrap();
            panic!("poison the pool while its only slab is in use");
        });
        assert!(panic.is_err());
        assert!(free.is_poisoned());

        let ready = Arc::new(Ready(AtomicBool::new(false)));
        slab.release_after(ready.clone());
        // Neither the original failure nor a retry may expose writable bytes.
        for _ in 0..2 {
            assert!(matches!(pool.acquire(), Err(Error::Stopped)));
        }
        ready.0.store(true, Ordering::Relaxed);
        let slab = pool.acquire().unwrap();
        assert_eq!(&slab[..3], b"abc");
    }

    #[test]
    fn retiring_the_last_slab_wakes_all_waiters() {
        use std::{sync::mpsc, thread, time::Duration};

        let pool = SlabPool::host(2, 64);
        let first = pool.acquire().unwrap();
        let last = pool.acquire().unwrap();
        first.retire("first failure".into());
        let (started, starting) = mpsc::channel();
        let (done, results) = mpsc::channel();
        let waiters: Vec<_> = (0..4)
            .map(|_| {
                let pool = pool.clone();
                let started = started.clone();
                let done = done.clone();
                thread::spawn(move || {
                    started.send(()).unwrap();
                    done.send(pool.acquire().err().unwrap().to_string())
                        .unwrap();
                })
            })
            .collect();
        let timeout = Duration::from_secs(5);
        for _ in &waiters {
            starting.recv_timeout(timeout).unwrap();
        }
        // The last usable slab is still on loan.
        assert!(results.try_recv().is_err());
        last.retire("last failure".into());
        for _ in &waiters {
            assert!(
                results
                    .recv_timeout(timeout)
                    .unwrap()
                    .contains("last failure")
            );
        }
        for waiter in waiters {
            waiter.join().unwrap();
        }
        assert!(pool.acquire().is_err());
    }
}
