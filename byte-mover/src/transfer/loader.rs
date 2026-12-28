//! Prefetch byte spans from a file into destinations provided in batches.
//! A [`Feed`] supplies addresses, their owners and an optional fence before
//! writes. A [`Loader`] hands each owner back once its copies have completed.

use std::{
    collections::VecDeque,
    fmt::Display,
    fs::File,
    mem::ManuallyDrop,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Mutex, MutexGuard, Once, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle, ThreadId},
};

use super::{
    Error, Fence, FileSource, Plan, Sink,
    memory::{LoadPlan, Memory, Scatter},
    pool::SlabPool,
    work,
};

/// Why a destination could not be provided or taken.
#[derive(Debug)]
pub enum LoaderError {
    /// The span was already taken directly or through iteration.
    AlreadyDelivered,
    /// The loader stopped before the span was ready.
    Closed,
    /// An index or batch extends past the last planned span.
    OutOfRange,
    /// The first failure reported by a worker or the producer.
    WorkerFailed(String),
    /// Waiting for a copy failed.
    Transfer(Error),
}

impl Display for LoaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AlreadyDelivered => f.write_str("span already delivered"),
            Self::Closed => f.write_str("prefetch loader closed"),
            Self::OutOfRange => f.write_str("span outside the load plan"),
            Self::WorkerFailed(msg) => f.write_str(msg),
            Self::Transfer(e) => Display::fmt(e, f),
        }
    }
}

impl std::error::Error for LoaderError {}

impl LoaderError {
    /// Whether a worker or the producer failed the transfer.
    pub fn is_failure(&self) -> bool {
        matches!(self, Self::WorkerFailed(_))
    }
}

/// The staging pool and the owners still needed by copies in flight.
struct Destinations<D> {
    /// Released by the last worker if all copies were synchronous.
    pool: Option<Arc<SlabPool>>,
    owners: Box<[Option<D>]>,
}

// Serializes batches, hand-out and closure. Keep worker IDs accessible
// separately from the handles: another thread may be joining the caller.
struct State<D> {
    destinations: Option<Destinations<D>>,
    worker_ids: Vec<ThreadId>,
    remaining: usize,
    close_on_exit: bool,
    closer: Option<ThreadId>,
}

impl<D> State<D> {
    fn open(&mut self) -> Option<&mut Destinations<D>> {
        self.destinations.as_mut().filter(|_| !self.close_on_exit)
    }
}

struct LoaderInner<D> {
    source: FileSource,
    memory: Memory<Box<dyn Scatter>>,
    transfer: Plan,
    state: Mutex<State<D>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    closed: Once,
    /// A worker unwound before it could publish a completion fence.
    unconfirmed: AtomicBool,
}

impl<D> LoaderInner<D> {
    fn stop(&self) {
        self.transfer.stop();
        self.memory.stop();
    }

    fn state(&self) -> MutexGuard<'_, State<D>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn stop_and_join(&self, close: bool) -> bool {
        self.stop();
        {
            let me = thread::current().id();
            let mut state = self.state();
            if state.closer == Some(me) {
                return false;
            }
            if state.worker_ids.contains(&me) {
                // A worker may even drop the loader. The last worker then
                // owns cleanup, after all scatter calls published their fences.
                state.close_on_exit |= close;
                // A thread-local destructor can run after worker_finished.
                return close && state.remaining == 0;
            }
        }
        let mut workers = self.workers.lock().unwrap_or_else(PoisonError::into_inner);
        for worker in workers.drain(..) {
            if worker.join().is_err() {
                self.unconfirmed.store(true, Ordering::Relaxed);
            }
        }
        true
    }

    fn worker_finished(&self) {
        let mut state = self.state();
        state.remaining -= 1;
        if state.remaining != 0 {
            return;
        }
        let close = state.close_on_exit;
        drop(state);
        if close {
            self.finish();
        } else if !self.unconfirmed.load(Ordering::Relaxed)
            && self.memory.copy_fences().next().is_none()
        {
            // No worker can submit another copy. Drop the pool outside the
            // lock while keeping untaken owners available to the caller.
            let pool = self.state().open().and_then(|d| d.pool.take());
            drop(pool);
        }
    }

    fn close(&self) -> Vec<D> {
        if self.stop_and_join(true) {
            self.finish()
        } else {
            Vec::new()
        }
    }

    fn finish(&self) -> Vec<D> {
        let mut owners = Vec::new();
        // Concurrent callers wait for the same completion. A fence calling
        // close recursively on this thread is detected before joining.
        self.closed.call_once(|| {
            let mut state = self.state();
            state.closer = Some(thread::current().id());
            let pending = state.destinations.take().expect("first close");
            drop(state);
            owners = self.release(pending);
        });
        owners
    }

    fn release(&self, pending: Destinations<D>) -> Vec<D> {
        // Even a failed or panicking wait can leave a copy using both buffers.
        let pending = ManuallyDrop::new(pending);
        if (pending.pool.is_some() && self.memory.wait_copies().is_err())
            || self.unconfirmed.load(Ordering::Relaxed)
        {
            return Vec::new();
        }
        ManuallyDrop::into_inner(pending)
            .owners
            .into_vec()
            .into_iter()
            .flatten()
            .collect()
    }

    fn stopped_error(&self) -> LoaderError {
        match self.transfer.error() {
            Some(e) => LoaderError::WorkerFailed(e.to_string()),
            None => LoaderError::Closed,
        }
    }

    fn take(&self, idx: usize) -> Result<D, LoaderError> {
        if idx >= self.memory.spans() {
            return Err(LoaderError::OutOfRange);
        }
        self.memory.wait_landed(idx).map_err(|e| match e {
            Error::Stopped => self.stopped_error(),
            other => LoaderError::Transfer(other),
        })?;
        let mut state = self.state();
        let Some(pending) = state.open() else {
            drop(state);
            return Err(self.stopped_error());
        };
        pending.owners[idx]
            .take()
            .ok_or(LoaderError::AlreadyDelivered)
    }
}

/// A file transfer whose destinations can be provided as it runs.
/// Dropping the loader closes it, even when a feed or iterator still exists.
pub struct Loader<D> {
    inner: Arc<LoaderInner<D>>,
}

/// Supplies destinations for a [`Loader`] in plan order.
pub struct Feed<D> {
    inner: Arc<LoaderInner<D>>,
}

impl<D> Feed<D> {
    /// Gives the next spans their addresses and owners. Workers wait for
    /// `ready` before writing any of those destinations. Until close, even a
    /// stopped load accepts a batch that the producer was already allocating.
    /// After close or for an out-of-range batch the owners are returned intact.
    /// # Safety
    ///
    /// After `ready`, each address must be exclusively writable for its span
    /// or all the rows specified by its plan. The writes must be disjoint and
    /// separate from the staging pool. Each owner must keep its allocation
    /// alive at a stable address across moves until handed back or dropped.
    #[allow(clippy::type_complexity)]
    pub unsafe fn provide(
        &self,
        dsts: Vec<(u64, D)>,
        ready: Option<Arc<dyn Fence>>,
    ) -> Result<(), (LoaderError, Vec<(u64, D)>)> {
        let inner = &self.inner;
        let mut state = inner.state();
        let Some(pending) = state.open() else {
            return Err((LoaderError::Closed, dsts));
        };
        if dsts.is_empty() {
            return Ok(());
        }
        let first = self.provided();
        if dsts.len() > inner.memory.spans() - first {
            return Err((LoaderError::OutOfRange, dsts));
        }
        let mut addrs = Vec::with_capacity(dsts.len());
        for (slot, (addr, owner)) in pending.owners[first..].iter_mut().zip(dsts) {
            *slot = Some(owner);
            addrs.push(addr);
        }
        // SAFETY: the caller guarantees the layout. Owners are in place before
        // publication and can only leave after a successful wait.
        unsafe { inner.memory.provide(addrs.into_iter(), ready) };
        Ok(())
    }

    /// How many spans have a destination
    pub fn provided(&self) -> usize {
        self.inner.memory.provided()
    }

    /// How many spans the read schedule has reached: at least the ones a
    /// worker is reading or waiting to read
    pub fn scheduled(&self) -> usize {
        self.inner.memory.scheduled(self.inner.transfer.claimed())
    }

    /// Whether the load stopped: closed, failed or halted
    pub fn stopped(&self) -> bool {
        self.inner.transfer.stopped()
    }

    /// Stops the load as a worker error would: `take` of a span not loaded yet
    /// fails with `reason`. No-op once the load stopped.
    pub fn fail(&self, reason: String) {
        if self.inner.transfer.stopped() {
            return;
        }
        self.inner.transfer.fail(Error::Other(reason.into()));
        self.inner.memory.stop();
    }

    /// Waits until [`Self::scheduled`] differs from the last observed value
    /// or the load stops.
    pub fn wait_scheduled(&self, scheduled: usize) {
        self.inner
            .transfer
            .wait_until(|| self.scheduled() != scheduled);
    }

    /// Stops the load without joining the workers
    pub fn stop(&self) {
        self.inner.stop();
    }

    /// Stops the load and joins the workers. The owners stay until `close`.
    /// From one of this loader's workers this only requests a stop.
    pub fn halt(&self) {
        self.inner.stop_and_join(false);
    }

    /// Closes the loader, as in [`Loader::close`].
    pub fn close(&self) -> Vec<D> {
        self.inner.close()
    }
}

impl<D: Send + 'static> Loader<D> {
    /// Starts up to `threads` workers, at least one and at most the number
    /// of chunks for a nonempty plan. Each runs `init` before transferring.
    /// See [`FileSource::new`] for the direct I/O policy. The slabs in `pool`
    /// must be large enough for the plan's chunks.
    pub fn start(
        file: Arc<File>,
        direct: Option<bool>,
        threads: usize,
        plan: LoadPlan,
        space: impl Scatter + 'static,
        pool: Arc<SlabPool>,
        init: impl FnOnce() -> Result<(), Error> + Clone + Send + 'static,
    ) -> Result<Self, Error> {
        let memory = Memory::new(plan, Box::new(space) as Box<dyn Scatter>);
        let chunks = memory.chunks();
        let threads = threads.clamp(1, chunks.len().max(1));
        let destinations = Destinations {
            pool: Some(pool.clone()),
            owners: (0..memory.spans()).map(|_| None).collect(),
        };
        let inner = Arc::new(LoaderInner {
            source: FileSource::new(file, direct, pool.aligned()),
            transfer: Plan::new(chunks),
            memory,
            workers: Mutex::new(Vec::with_capacity(threads)),
            state: Mutex::new(State {
                destinations: Some(destinations),
                worker_ids: Vec::with_capacity(threads),
                remaining: threads,
                close_on_exit: false,
                closer: None,
            }),
            closed: Once::new(),
            unconfirmed: AtomicBool::new(false),
        });
        let loader = Self { inner };
        for _ in 0..threads {
            let inner = loader.inner.clone();
            let pool = pool.clone();
            let init = init.clone();
            // On spawn failure the loader joins workers already started.
            let worker = std::thread::Builder::new().spawn(move || {
                // A worker that exits without notifying waiters can strand a
                // consumer or a producer waiting on the read schedule.
                let mut started = false;
                let result = catch_unwind(AssertUnwindSafe(|| {
                    init()?;
                    started = true;
                    work(&inner.transfer, &inner.source, &inner.memory, &pool);
                    Ok(())
                }));
                if let Err(e) = result.unwrap_or_else(|_| {
                    if started {
                        // A scatter may have issued a copy without returning its fence.
                        inner.unconfirmed.store(true, Ordering::Relaxed);
                    }
                    Err(Error::Other("prefetch worker panicked".into()))
                }) {
                    inner.transfer.fail(e);
                    inner.memory.stop();
                }
                inner.worker_finished();
            })?;
            // All IDs are recorded before the caller can obtain a feed.
            loader.inner.state().worker_ids.push(worker.thread().id());
            loader.inner.workers.lock().unwrap().push(worker);
        }
        Ok(loader)
    }
}

impl<D> Loader<D> {
    /// Waits for span `idx` in plan order and takes its owner exactly once.
    pub fn take(&self, idx: usize) -> Result<D, LoaderError> {
        self.inner.take(idx)
    }

    /// A handle to provide destinations as the load advances.
    pub fn feed(&self) -> Feed<D> {
        Feed {
            inner: self.inner.clone(),
        }
    }

    /// Stops and joins the workers, waits for the copies in flight and returns
    /// the owners still held. If completion cannot be established the owners
    /// and the staging pool are kept alive indefinitely. Concurrent callers
    /// wait for the same cleanup. At most one receives the remaining owners.
    /// From an active worker, returns an empty vector and defers cleanup to
    /// the last worker. Reentering `close` from its own completion wait also
    /// returns an empty vector.
    pub fn close(&self) -> Vec<D> {
        self.inner.close()
    }

    /// Takes the remaining owners as they become available.
    pub fn iter(&self) -> Iter<D> {
        Iter {
            inner: self.inner.clone(),
            pending: (0..self.inner.memory.spans()).collect(),
        }
    }
}

impl<D> Drop for Loader<D> {
    fn drop(&mut self) {
        self.close();
    }
}

/// Yields each remaining span index and owner once. A failure or closure
/// ends the iterator after one error.
pub struct Iter<D> {
    inner: Arc<LoaderInner<D>>,
    pending: VecDeque<usize>,
}

impl<D> Iterator for Iter<D> {
    type Item = Result<(usize, D), LoaderError>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.pending.is_empty() {
                return None;
            }
            let pos = self
                .pending
                .iter()
                .take(64)
                .position(|&idx| self.inner.memory.landed(idx))
                .unwrap_or(0);
            let idx = self.pending[pos];
            match self.inner.take(idx) {
                Ok(owner) => {
                    self.pending.remove(pos);
                    return Some(Ok((idx, owner)));
                }
                Err(LoaderError::AlreadyDelivered) => self.pending.remove(pos),
                Err(e) => {
                    self.pending.clear();
                    return Some(Err(e));
                }
            };
        }
    }
}
