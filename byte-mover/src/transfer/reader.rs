//! Repeated reads into caller-owned slots. Each batch has one result.
//! The workers own the batch until every read and device copy has ended.
//! Only the result survives in a caller's request.

use std::{
    collections::BTreeMap,
    fs::File,
    io,
    marker::PhantomData,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Condvar, Mutex, OnceLock, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, ThreadId},
};

use super::{
    CHUNK_SIZE, Error, Fence, FileSource, Source,
    memory::{Host, Scatter, StridedCopy},
    pool::{SLAB_SIZE, SlabPool},
};
use crate::Mover;

/// A device address space and the earlier work that must finish before writing.
#[derive(Clone)]
pub struct Device {
    pub id: u32,
    pub space: Arc<dyn Scatter>,
    pub pool: Arc<SlabPool>,
    pub ready: Arc<dyn Fence>,
}

/// A range in one of the reader's files and the allocation that receives it.
/// Host addresses have no device.
pub struct Read<T> {
    pub file: usize,
    pub offset: u64,
    pub len: usize,
    pub addr: usize,
    pub device: Option<Device>,
    pub owner: T,
}

type Address = (Option<u32>, usize);
type Occupied = Arc<Mutex<BTreeMap<Address, usize>>>;

struct Slot<T> {
    read: Read<T>,
    copy_may_be_in_flight: AtomicBool,
}

impl<T> Read<T> {
    fn address(&self) -> Address {
        (self.device.as_ref().map(|d| d.id), self.addr)
    }
}

/// A submitted batch. Completion and its first error are replayable after close.
#[derive(Clone)]
pub struct Request(Arc<OnceLock<Result<(), String>>>);

impl Request {
    /// True once wait can return the result without waiting for work.
    pub fn done(&self) -> bool {
        self.0.get().is_some()
    }

    /// Waits for all started copies, even after a read or submission error.
    pub fn wait(&self) -> Result<(), Error> {
        self.0.wait().clone().map_err(|e| Error::Other(e.into()))
    }
}

struct Pending<T> {
    slots: Vec<Slot<T>>,
    occupied: Occupied,
    error: OnceLock<String>,
    request: Request,
}

impl<T> Drop for Pending<T> {
    fn drop(&mut self) {
        let mut release = Vec::with_capacity(self.slots.len());
        for slot in self.slots.drain(..) {
            if slot.copy_may_be_in_flight.into_inner() {
                std::mem::forget(slot.read);
            } else {
                if slot.read.len != 0 {
                    release.push(slot.read.address());
                }
                if catch_unwind(AssertUnwindSafe(|| drop(slot.read))).is_err() {
                    let _ = self.error.set("output destructor panicked".into());
                }
            }
        }
        let mut occupied = self.occupied.lock().unwrap_or_else(PoisonError::into_inner);
        for key in release {
            occupied.remove(&key);
        }
        let _ = self.request.0.set(self.error.take().map_or(Ok(()), Err));
    }
}

struct Workers {
    submitting: Vec<ThreadId>,
    files: Vec<(Arc<FileSource>, u64)>,
    host: Mover,
    staging: Option<Arc<SlabPool>>,
    devices: Option<Mover>,
    threads: usize,
}

impl Workers {
    fn thread_ids(&self) -> impl Iterator<Item = ThreadId> {
        self.host.pool.thread_ids().chain(
            self.devices
                .iter()
                .flat_map(|mover| mover.pool.thread_ids()),
        )
    }
}

enum State {
    Open(Workers),
    Draining(Workers),
    Joining(Vec<ThreadId>),
    Closed,
}

impl State {
    fn workers(&mut self) -> &mut Workers {
        match self {
            Self::Open(workers) | Self::Draining(workers) => workers,
            _ => unreachable!("a reservation keeps the workers alive"),
        }
    }
}

/// A fixed set of files and persistent worker threads.
pub struct Reader {
    state: Mutex<State>,
    changed: Condvar,
    occupied: Occupied,
}

/// A reservation belongs to the submitting thread. Submit or drop it before closing.
///
/// ```compile_fail,E0277
/// use byte_mover::transfer::reader::Batch;
/// fn send<T: Send>() {}
/// send::<Batch<'static, ()>>();
/// ```
pub struct Batch<'a, T> {
    pending: Arc<Pending<T>>,
    admission: Admission<'a>,
}

struct Admission<'a> {
    reader: &'a Reader,
    _thread_bound: PhantomData<*mut ()>,
}

impl Drop for Admission<'_> {
    fn drop(&mut self) {
        let mut state = self.reader.state.lock().unwrap();
        let active = &mut state.workers().submitting;
        let current = thread::current().id();
        let i = active.iter().rposition(|id| *id == current).unwrap();
        active.swap_remove(i);
        if active.is_empty() && matches!(*state, State::Draining(_)) {
            self.reader.changed.notify_all();
        }
    }
}

fn closed() -> Error {
    Error::Other("the reader is closed".into())
}

impl Reader {
    /// Open files in index order. Each direct descriptor lives with its file.
    pub fn new(files: Vec<File>, threads: usize, direct: bool) -> io::Result<Self> {
        let files = files
            .into_iter()
            .map(|file| {
                let size = file.metadata()?.len();
                let source = FileSource::new(Arc::new(file), Some(direct), true);
                Ok((Arc::new(source), size))
            })
            .collect::<io::Result<Vec<_>>>()?;
        let host = Mover::threads(threads)?;
        let staging = files
            .iter()
            .any(|(f, _)| f.unstaged().is_none())
            .then(|| SlabPool::host(threads.max(1), SLAB_SIZE));
        Ok(Self {
            state: Mutex::new(State::Open(Workers {
                submitting: Vec::new(),
                files,
                host,
                staging,
                devices: None,
                threads,
            })),
            changed: Condvar::new(),
            occupied: Occupied::default(),
        })
    }

    /// Validate and reserve all ranges before the caller announces any writes.
    /// A successful reservation keeps shutdown waiting through notification
    /// and dispatch. Dropping the batch cancels it without writing anything.
    pub fn reserve<T>(&self, reads: Vec<Read<T>>) -> Result<Batch<'_, T>, Error> {
        let mut pending = Pending {
            slots: Vec::with_capacity(reads.len()),
            occupied: self.occupied.clone(),
            error: OnceLock::new(),
            request: Request(Arc::default()),
        };
        let mut remaining = reads.into_iter().peekable();
        {
            let mut state = self.state.lock().unwrap();
            let State::Open(workers) = &mut *state else {
                return Err(closed());
            };
            let mut occupied = self.occupied.lock().unwrap();
            while let Some(read) = remaining.peek() {
                let (_, size) = workers
                    .files
                    .get(read.file)
                    .ok_or_else(|| Error::Other("unknown file".into()))?;
                if read.len > isize::MAX as usize
                    || read
                        .offset
                        .checked_add(read.len as u64)
                        .is_none_or(|end| end > *size)
                {
                    return Err(Error::Other("read outside file".into()));
                }
                if read.len != 0 {
                    let (space, addr) = read.address();
                    let end = addr
                        .checked_add(read.len)
                        .filter(|_| addr != 0)
                        .ok_or_else(|| Error::Other("invalid output range".into()))?;
                    if let Some((&(other, _), &limit)) = occupied.range(..(space, end)).next_back()
                        && space == other
                        && limit > addr
                    {
                        return Err(Error::Other("overlapping outputs".into()));
                    }
                    occupied.insert((space, addr), end);
                }
                pending.slots.push(Slot {
                    read: remaining.next().unwrap(),
                    copy_may_be_in_flight: AtomicBool::new(false),
                });
            }
            drop(occupied);
            if workers.devices.is_none() && pending.slots.iter().any(|s| s.read.device.is_some()) {
                workers.devices = Some(Mover::threads(workers.threads)?);
            }
            workers.submitting.push(thread::current().id());
        }
        Ok(Batch {
            pending: Arc::new(pending),
            admission: Admission {
                reader: self,
                _thread_bound: PhantomData,
            },
        })
    }

    /// Reject new batches, finish all submitted work and release threads and files.
    /// Concurrent callers wait for the same shutdown. A worker or a thread
    /// with an outstanding reservation cannot wait for itself.
    pub fn close(&self) -> Result<(), Error> {
        let mut state = self.state.lock().unwrap();
        let current = thread::current().id();
        let reentrant = match &*state {
            State::Open(w) | State::Draining(w) => {
                w.submitting.contains(&current) || w.thread_ids().any(|id| id == current)
            }
            State::Joining(ids) => ids.contains(&current),
            State::Closed => return Ok(()),
        };
        if reentrant {
            return Err(Error::Other(
                "cannot close from a submission or worker".into(),
            ));
        }
        while matches!(*state, State::Draining(_) | State::Joining(_)) {
            state = self.changed.wait(state).unwrap();
        }
        if matches!(*state, State::Closed) {
            return Ok(());
        }
        let State::Open(workers) = std::mem::replace(&mut *state, State::Closed) else {
            unreachable!()
        };
        *state = State::Draining(workers);
        while !state.workers().submitting.is_empty() {
            state = self.changed.wait(state).unwrap();
        }
        let ids = state.workers().thread_ids().collect();
        let workers = std::mem::replace(&mut *state, State::Joining(ids));
        drop(state);
        drop(workers);
        *self.state.lock().unwrap() = State::Closed;
        self.changed.notify_all();
        Ok(())
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

impl<T: Send + Sync + 'static> Batch<'_, T> {
    /// Submit this reservation as a single request.
    ///
    /// # Safety
    ///
    /// Each owner keeps its address valid for writes of the given length.
    /// Nothing else may access those bytes until completion, except for work
    /// covered by the device's ready fence. If completion cannot be confirmed,
    /// the owner is never dropped and the caller must abandon those bytes.
    pub unsafe fn submit(self) -> Request {
        let mut state = self.admission.reader.state.lock().unwrap();
        let workers = state.workers();
        let pending = self.pending;
        let request = pending.request.clone();
        pending.guard(|| {
            for (i, slot) in pending.slots.iter().enumerate() {
                if slot.read.len == 0 {
                    continue;
                }
                let file = workers.files[slot.read.file].0.clone();
                let mover = match slot.read.device {
                    None => &workers.host,
                    Some(_) => workers.devices.as_ref().unwrap(),
                };
                let staging = workers.staging.clone();
                let batch = pending.clone();
                mover.pool.submit_job(move || {
                    // SAFETY: submit's caller grants access to the reserved slot.
                    // This is its only worker and it holds the batch throughout.
                    batch.guard(|| {
                        unsafe { batch.slots[i].run(&batch, &file, staging) }
                            .map_err(|e| Error::Other(format!("read {i}: {e}").into()))
                    });
                });
            }
            Ok(())
        });
        drop(state);
        request
    }
}

impl<T> Pending<T> {
    fn guard(&self, work: impl FnOnce() -> Result<(), Error>) -> bool {
        let reason = match catch_unwind(AssertUnwindSafe(|| work().map_err(|e| e.to_string()))) {
            Ok(Ok(())) => return true,
            Ok(Err(e)) => e,
            Err(_) => "reader worker panicked".into(),
        };
        let _ = self.error.set(reason);
        false
    }
}

impl<T> Slot<T> {
    /// # Safety
    ///
    /// The caller must uphold Batch::submit's output contract for this slot.
    unsafe fn run(
        &self,
        batch: &Pending<T>,
        file: &FileSource,
        staging: Option<Arc<SlabPool>>,
    ) -> Result<(), Error> {
        let read = &self.read;
        let (space, pool): (&dyn Scatter, _) = match &read.device {
            Some(device) => {
                let submitted = batch.guard(|| device.ready.check_submission());
                if !batch.guard(|| device.ready.wait()) {
                    self.copy_may_be_in_flight.store(true, Ordering::Relaxed);
                    return Ok(());
                }
                if !submitted {
                    return Ok(());
                }
                (&*device.space, Some(&device.pool))
            }
            None => (&Host, staging.as_ref()),
        };
        for offset in (0..read.len).step_by(CHUNK_SIZE.get()) {
            let width = (read.len - offset).min(CHUNK_SIZE.get());
            let start = read.offset + offset as u64;
            let copies = [StridedCopy {
                src: 0,
                dst: read.addr + offset,
                width,
                height: 1,
                src_pitch: width,
                dst_pitch: width,
            }];
            // SAFETY: submit guarantees exclusive access to this slot, and
            // reserve checked both ends. Only Host uses an unstaged read.
            if read.device.is_none()
                && let Some(from) = file.unstaged()
                && unsafe { Host.pull(from, start, &copies)? }
            {
                continue;
            }
            let slab = pool.expect("staged read").acquire()?;
            let bytes = file.fill(start..start + width as u64, slab)?;
            self.copy_may_be_in_flight.store(true, Ordering::Relaxed);
            // SAFETY: the single source row is exactly the staged range.
            // The owner stays in Pending through the fence or is retained
            // permanently on panic or an unconfirmed copy.
            let copy = unsafe { space.scatter(bytes, &copies) };
            match copy {
                Ok(Some(fence)) => {
                    let submitted = batch.guard(|| fence.check_submission());
                    if !batch.guard(|| fence.wait()) {
                        std::mem::forget(fence);
                        return Ok(());
                    }
                    self.copy_may_be_in_flight.store(false, Ordering::Relaxed);
                    if !submitted {
                        return Ok(());
                    }
                }
                result => {
                    self.copy_may_be_in_flight.store(false, Ordering::Relaxed);
                    result?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
