//! Workers move chunks of a [`Plan`] from a [`Source`] to a [`Sink`].
//! A sink can pull a chunk directly from the source or let the worker
//! stage it in a buffer from a [`SlabPool`].

mod file;
pub mod loader;
pub mod memory;
pub mod pool;
mod read;
pub mod reader;
#[cfg(target_os = "linux")]
mod write;

pub use file::FileSource;
#[cfg(target_os = "linux")]
pub use file::write_file;
pub use read::read;
#[cfg(target_os = "linux")]
pub use write::{DeviceCopy, Region, write, write_with_devices};

use std::{
    fmt::Display,
    mem::MaybeUninit,
    num::NonZeroUsize,
    ops::Range,
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
};

use pool::{Slab, SlabPool};

/// The most bytes a worker moves at once
pub const CHUNK_SIZE: NonZeroUsize = NonZeroUsize::new(16 * 1024 * 1024).unwrap();

/// Why a transfer failed
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    /// A source or sink failed
    Other(Box<dyn std::error::Error + Send + Sync>),
    /// The transfer stopped before completion. A worker failure takes precedence.
    Stopped,
}

impl Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "io error: {e}"),
            Self::Other(e) => write!(f, "{e}"),
            Self::Stopped => f.write_str("transfer stopped"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

/// Work in flight, such as asynchronous copies
pub trait Fence: Send + Sync {
    /// Reports a failure already known at submission, without waiting. A
    /// partially submitted copy can still own both buffers after this fails.
    fn check_submission(&self) -> Result<(), Error> {
        Ok(())
    }

    /// Returns once the work completed. The same fence may be waited on
    /// repeatedly or concurrently by the pool, consumers and shutdown.
    fn wait(&self) -> Result<(), Error>;
}

/// A chunk's bytes in a slab: the bytes of `file` start `head` bytes into it.
pub struct Staged {
    slab: Slab,
    head: usize,
    file: Range<u64>,
}

impl Staged {
    pub fn new(slab: Slab, head: usize, file: Range<u64>) -> Self {
        assert!(head + (file.end - file.start) as usize <= slab.len());
        Self { slab, head, file }
    }

    /// The range of the file these bytes come from
    pub fn file(&self) -> &Range<u64> {
        &self.file
    }

    pub fn bytes(&self) -> &[u8] {
        let len = (self.file.end - self.file.start) as usize;
        &self.slab[self.head..self.head + len]
    }

    /// The bytes followed by zeros, `len` in all, if the slab holds them
    #[cfg(target_os = "linux")]
    fn padded(&mut self, len: usize) -> Option<&[u8]> {
        let bytes = (self.file.end - self.file.start) as usize;
        let padded = self.slab.get_mut(self.head..self.head + len)?;
        padded[bytes.min(len)..].fill(0);
        Some(padded)
    }

    /// The slab, to keep until the bytes are no longer read
    pub fn into_slab(self) -> Slab {
        self.slab
    }
}

/// Where a transfer reads chunks from
pub trait Source: Send + Sync {
    /// Supplies every byte of `file`. The slab may still contain bytes from
    /// a previous chunk.
    fn fill(&self, file: Range<u64>, slab: Slab) -> Result<Staged, Error>;

    /// A way to read bytes straight to where they go, when staging them in a
    /// slab first would only add a copy.
    fn unstaged(&self) -> Option<&dyn ReadAt> {
        None
    }
}

/// Reads bytes at an offset into memory the caller picks.
///
/// # Safety
///
/// [`Self::read_at_uninit`] must initialize the entire destination on success.
/// Even on error or panic, it must never leave previously initialized
/// bytes uninitialized. The default implementation guarantees both.
pub unsafe trait ReadAt: Sync {
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> std::io::Result<()>;

    /// Fills the entire destination on success. Implementations that only
    /// write to `dst` can skip the initialization needed by `read_at`.
    fn read_at_uninit(&self, offset: u64, dst: &mut [MaybeUninit<u8>]) -> std::io::Result<()> {
        dst.fill(MaybeUninit::new(0));
        // SAFETY: all bytes were initialized above.
        let dst = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len()) };
        self.read_at(offset, dst)
    }
}

/// Where a transfer writes chunks to
pub trait Sink: Send + Sync {
    /// Waits until the bytes of `file` can be drained. A worker calls it before
    /// taking a slab for them.
    fn wait_ready(&self, _file: &Range<u64>) -> Result<(), Error> {
        Ok(())
    }

    /// Writes a staged chunk, keeping its slab as long as it reads from it.
    fn drain(&self, staged: Staged) -> Result<(), Error>;

    /// Reads the chunk at `file` from `from` straight to where it goes, if this
    /// sink can: `false` when the chunk has to be staged.
    fn pull(&self, _file: &Range<u64>, _from: &dyn ReadAt) -> Result<bool, Error> {
        Ok(false)
    }

    /// The transfer stopped: a worker in [`Self::wait_ready`] returns
    /// [`Error::Stopped`].
    fn stop(&self) {}
}

/// The chunks of one transfer, claimed in order by its workers, and its
/// first error.
pub struct Plan {
    chunks: Box<[Range<u64>]>,
    next: AtomicUsize,
    stopped: AtomicBool,
    /// guards `next` advancing and `stopped` turning on, so neither is missed by
    /// a waiter on `progress`
    progress_lock: Mutex<()>,
    progress: Condvar,
    error: OnceLock<Error>,
}

impl Plan {
    pub fn new(chunks: Box<[Range<u64>]>) -> Self {
        Self {
            chunks,
            next: AtomicUsize::new(0),
            stopped: AtomicBool::new(false),
            progress_lock: Mutex::new(()),
            progress: Condvar::new(),
            error: OnceLock::new(),
        }
    }

    /// How many chunks the workers claimed: at least the ones being read or
    /// waiting to be
    pub fn claimed(&self) -> usize {
        self.next.load(Ordering::Relaxed)
    }

    /// Workers return before their next chunk.
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        self.notify();
    }

    fn notify(&self) {
        drop(self.progress_lock.lock().unwrap());
        self.progress.notify_all();
    }

    /// Waits until `done` holds or the plan stopped; `done` is checked again
    /// each time a chunk is claimed.
    pub fn wait_until(&self, done: impl Fn() -> bool) {
        let mut g = self.progress_lock.lock().unwrap();
        while !done() && !self.stopped() {
            g = self.progress.wait(g).unwrap();
        }
    }

    pub fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    /// Stops the plan and records the first failure. Cancellation alone
    /// leaves [`Self::error`] empty.
    pub fn fail(&self, error: Error) {
        if !matches!(error, Error::Stopped) {
            let _ = self.error.set(error);
        }
        self.stop();
    }

    pub fn error(&self) -> Option<&Error> {
        self.error.get()
    }
}

/// The worker loop: moves the next chunk of `plan` from `from` to `to`, until
/// none is left or the plan stops. A failure fails the plan and stops `to`.
pub fn work(plan: &Plan, from: &impl Source, to: &impl Sink, pool: &Arc<SlabPool>) {
    loop {
        if plan.stopped() {
            return;
        }
        let c = plan.next.fetch_add(1, Ordering::Relaxed);
        plan.notify();
        let Some(file) = plan.chunks.get(c) else {
            return;
        };
        let moved = to.wait_ready(file).and_then(|()| {
            if let Some(reader) = from.unstaged()
                && to.pull(file, reader)?
            {
                return Ok(());
            }
            to.drain(from.fill(file.clone(), pool.acquire()?)?)
        });
        if let Err(e) = moved {
            plan.fail(e);
            to.stop();
            return;
        }
    }
}

/// Moves every chunk of `plan` from `from` to `to` on up to `threads` workers,
/// and returns once they are done, with the first failure or [`Error::Stopped`]
/// if the transfer was cancelled.
/// A sink that queues asynchronous copies must still wait for them before
/// releasing the memory they use.
pub fn transfer(
    plan: Plan,
    from: &impl Source,
    to: &impl Sink,
    pool: &Arc<SlabPool>,
    threads: usize,
) -> Result<(), Error> {
    let threads = threads.clamp(1, plan.chunks.len().max(1));
    std::thread::scope(|s| {
        for _ in 0..threads {
            let spawned =
                std::thread::Builder::new().spawn_scoped(s, || work(&plan, from, to, pool));
            if let Err(e) = spawned {
                plan.fail(e.into());
                to.stop();
                break;
            }
        }
    });
    if plan.stopped() {
        return Err(plan.error.into_inner().unwrap_or(Error::Stopped));
    }
    Ok(())
}
