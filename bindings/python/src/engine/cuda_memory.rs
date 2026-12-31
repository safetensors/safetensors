//! CUDA for the transfer engine: a device's memory to [`Scatter`] into, pinned host
//! memory as a pool [`Backing`], events as [`Fence`]s.

use std::sync::{
    Arc, Mutex, OnceLock, PoisonError,
    atomic::{AtomicU64, Ordering},
};

#[cfg(target_os = "linux")]
use super::pool::Slab;
use super::{
    cuda::{CudaApi, CudaError, DeviceGuard, Event, Stream, api},
    memory::{Scatter, StridedCopy},
    pool::{Backing, SLAB_SIZE, SlabPool},
    transfer::{Error, Fence, Staged},
};

/// Whether a CUDA runtime is loaded in this process
pub fn available() -> bool {
    api().is_some()
}

/// This is a generous limit on the maximum number of devices that could be connected to a single host
pub const MAX_DEVICES: usize = 64;
static STREAMS: [AtomicU64; MAX_DEVICES] = [const { AtomicU64::new(0) }; MAX_DEVICES];

fn get_stream(stream_slots: &[AtomicU64], api: &CudaApi, device: i32) -> Result<Stream, CudaError> {
    let slot = stream_slots
        .get(device as usize)
        .unwrap_or_else(|| panic!("device index {device} exceeds MAX_DEVICES ({MAX_DEVICES})"));
    let stream = slot.load(Ordering::Acquire);
    if stream != 0 {
        return Ok(stream as Stream);
    }

    let new = api.with_device(device, |d| d.stream_create())?;
    match slot.compare_exchange(0, new as u64, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => Ok(new),
        Err(existing) => {
            let _ = api.stream_destroy(new);
            Ok(existing as Stream)
        }
    }
}

fn device_stream(api: &CudaApi, device: i32) -> Result<Stream, CudaError> {
    get_stream(&STREAMS, api, device)
}

/// An event recorded on a stream: the work queued on it before
pub struct CudaEvent {
    api: &'static CudaApi,
    event: Event,
}

// SAFETY: an event handle is used from any thread through the runtime API
unsafe impl Send for CudaEvent {}
// SAFETY: as for `Send`: the runtime API is thread safe
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    /// Records an event on `stream` of `device`.
    pub fn record(api: &'static CudaApi, device: i32, stream: Stream) -> Result<Self, CudaError> {
        api.with_device(device, |d| Self::record_on(api, d, stream))
    }

    fn record_on(
        api: &'static CudaApi,
        d: &DeviceGuard<'_>,
        stream: Stream,
    ) -> Result<Self, CudaError> {
        let event = d.event_create()?;
        if let Err(err) = api.event_record(event, stream) {
            let _ = api.event_destroy(event);
            return Err(err);
        }
        Ok(Self { api, event })
    }
}

impl Fence for CudaEvent {
    fn wait(&self) -> Result<(), Error> {
        Ok(self.api.event_sync(self.event)?)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        let _ = self.api.event_destroy(self.event);
    }
}

pub(crate) fn reader_device(
    device: i32,
    stream: u64,
) -> Result<super::transfer::reader::Device, Error> {
    let api = api().ok_or_else(|| Error::Other("no CUDA runtime is loaded".into()))?;
    if !(0..MAX_DEVICES as i32).contains(&device) {
        return Err(Error::Other(format!("invalid CUDA device {device}").into()));
    }
    Ok(super::transfer::reader::Device {
        id: device as u32,
        ready: Arc::new(CudaEvent::record(api, device, stream as _)?),
        space: Arc::new(CudaDevice::new(api, device)?),
        pool: api.with_device(device, |_| pinned_pool(api))?,
    })
}

/// A CUDA device's memory, copied to on the device's stream
pub struct CudaDevice {
    api: &'static CudaApi,
    device: i32,
    stream: Stream,
}

// SAFETY: the stream handle is used from any thread through the runtime API
unsafe impl Send for CudaDevice {}
// SAFETY: as for `Send`: the runtime API is thread safe
unsafe impl Sync for CudaDevice {}

impl CudaDevice {
    pub fn new(api: &'static CudaApi, device: i32) -> Result<Self, CudaError> {
        Ok(Self {
            api,
            device,
            stream: device_stream(api, device)?,
        })
    }
}

// A failed enqueue or event recording can leave earlier copies in flight.
// If synchronization also fails, neither endpoint can safely be reused.
struct UnconfirmedCopy(String);

impl Fence for UnconfirmedCopy {
    fn check_submission(&self) -> Result<(), Error> {
        Err(Error::Other(self.0.clone().into()))
    }

    fn wait(&self) -> Result<(), Error> {
        self.check_submission()
    }
}

fn finish_scatter(
    staged: Staged,
    recorded: Result<CudaEvent, CudaError>,
    synchronize: impl FnOnce() -> Result<(), CudaError>,
) -> Result<Arc<dyn Fence>, CudaError> {
    let fence: Arc<dyn Fence> = match recorded {
        Ok(event) => Arc::new(event),
        Err(copy) => match synchronize() {
            Ok(()) => return Err(copy),
            Err(sync) => {
                let reason = format!("{copy} (stream synchronization also failed with {sync})");
                // An event that can never be waited on would fail every
                // subsequent transfer that acquired this slot.
                staged.into_slab().retire(reason.clone());
                return Ok(Arc::new(UnconfirmedCopy(reason)));
            }
        },
    };
    staged.into_slab().release_after(fence.clone());
    Ok(fence)
}

impl Scatter for CudaDevice {
    unsafe fn scatter(
        &self,
        staged: Staged,
        copies: &[StridedCopy],
    ) -> Result<Option<Arc<dyn Fence>>, Error> {
        let src = staged.bytes().as_ptr();
        let api = self.api;
        let fence = api.with_device(self.device, |d| {
            let issued = copies.iter().try_for_each(|c| {
                let src = src.wrapping_add(c.src);
                match c.height {
                    1 => api.memcpy_h2d_async(c.dst as u64, src, c.width, self.stream),
                    _ => api.memcpy2d_h2d_async(
                        c.dst as u64,
                        c.dst_pitch,
                        src,
                        c.src_pitch,
                        c.width,
                        c.height,
                        self.stream,
                    ),
                }
            });
            let recorded = issued.and_then(|()| CudaEvent::record_on(api, d, self.stream));
            finish_scatter(staged, recorded, || api.stream_sync(self.stream))
        })?;
        Ok(Some(fence))
    }

    fn allocation_end(&self, addr: u64) -> Option<u64> {
        self.api.allocation_end(addr)
    }
}

#[cfg(target_os = "linux")]
pub(super) struct CudaCopy<'a, T> {
    pub src: u64,
    pub owner: &'a Arc<T>,
    pub dst: std::ops::Range<usize>,
}

#[cfg(target_os = "linux")]
impl CudaDevice {
    /// # Safety
    ///
    /// The destination ranges must be disjoint and within the slab. Each
    /// source must be readable on this device as long as its owner lives.
    pub(super) unsafe fn gather<T>(
        &self,
        slab: Slab,
        copies: &[CudaCopy<'_, T>],
    ) -> Result<Slab, Error> {
        let api = self.api;
        api.with_device(self.device, |d| {
            gather_on_stream(
                slab,
                copies,
                |dst, src, len| api.memcpy_d2h_async(dst, src, len, self.stream),
                || CudaEvent::record_on(api, d, self.stream),
                || api.stream_sync(self.stream),
            )
        })
    }
}

#[cfg(target_os = "linux")]
fn gather_on_stream<T, E: Fence>(
    mut slab: Slab,
    copies: &[CudaCopy<'_, T>],
    mut submit: impl FnMut(*mut u8, u64, usize) -> Result<(), CudaError>,
    record: impl FnOnce() -> Result<E, CudaError>,
    synchronize: impl FnOnce() -> Result<(), CudaError>,
) -> Result<Slab, Error> {
    let dst = slab.as_mut_ptr();
    let mut attempted = 0;
    let issued = copies.iter().try_for_each(|copy| {
        attempted += 1;
        submit(dst.wrapping_add(copy.dst.start), copy.src, copy.dst.len())
    });
    let done = issued
        .and_then(|()| record())
        .map_err(Error::from)
        .and_then(|event| event.wait());
    if let Err(err) = done {
        if let Err(sync) = synchronize() {
            let reason = format!("{err} (stream synchronization also failed with {sync})");
            return Err(retire_pending_gather(slab, &copies[..attempted], reason));
        }
        return Err(err);
    }
    Ok(slab)
}

#[cfg(target_os = "linux")]
fn retire_pending_gather<T>(slab: Slab, pending: &[CudaCopy<'_, T>], reason: String) -> Error {
    for copy in pending {
        std::mem::forget(Arc::clone(copy.owner));
    }
    slab.retire(reason.clone());
    Error::Other(reason.into())
}

/// Page-locked host memory, which devices copy from and to asynchronously
struct Pinned {
    api: &'static CudaApi,
    ptr: *mut u8,
    size: usize,
}

// SAFETY: `ptr` is an allocation owned by `Pinned`, whose methods only read it
unsafe impl Send for Pinned {}
// SAFETY: as for `Send`
unsafe impl Sync for Pinned {}

// SAFETY: `cudaHostAlloc` returned `size` bytes at `ptr`, freed on drop only
unsafe impl Backing for Pinned {
    fn ptr(&self) -> *mut u8 {
        self.ptr
    }

    fn size(&self) -> usize {
        self.size
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        let _ = self.api.free_host(self.ptr);
    }
}

/// The pool of pinned slabs every CUDA transfer in the process shares
pub fn pinned_pool(api: &'static CudaApi) -> Result<Arc<SlabPool>, CudaError> {
    static POOL: OnceLock<Arc<SlabPool>> = OnceLock::new();
    static INIT: Mutex<()> = Mutex::new(());
    get_pool(&POOL, &INIT, || {
        let size = 32 * SLAB_SIZE;
        let ptr = api.host_alloc(size)?;
        Ok(SlabPool::new(
            Box::new(Pinned { api, ptr, size }),
            SLAB_SIZE,
        ))
    })
}

fn get_pool(
    pool: &OnceLock<Arc<SlabPool>>,
    init: &Mutex<()>,
    allocate: impl FnOnce() -> Result<Arc<SlabPool>, CudaError>,
) -> Result<Arc<SlabPool>, CudaError> {
    if pool.get().is_none() {
        let _guard = init.lock().unwrap_or_else(PoisonError::into_inner);
        if pool.get().is_none() {
            let _ = pool.set(allocate()?);
        }
    }
    Ok(pool.get().unwrap().clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Barrier, atomic::AtomicUsize};

    fn failure(msg: &str) -> CudaError {
        CudaError {
            code: 1,
            msg: msg.into(),
        }
    }

    #[cfg(target_os = "linux")]
    struct EventResult(bool);

    #[cfg(target_os = "linux")]
    impl Fence for EventResult {
        fn wait(&self) -> Result<(), Error> {
            if self.0 {
                Ok(())
            } else {
                Err(failure("wait").into())
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn gather_releases_both_endpoints_only_after_completion() {
        for stage in ["success", "submit", "record", "wait"] {
            for synced in [false, true] {
                let pool = SlabPool::host(1, 4);
                let owners = [Arc::new(()), Arc::new(()), Arc::new(())];
                let copies: Vec<_> = owners
                    .iter()
                    .enumerate()
                    .map(|(i, owner)| CudaCopy {
                        src: i as u64,
                        owner,
                        dst: i..i + 1,
                    })
                    .collect();
                let result = gather_on_stream(
                    pool.acquire().unwrap(),
                    &copies,
                    |_, src, _| match (stage, src) {
                        ("submit", 1) => Err(failure("submit")),
                        _ => Ok(()),
                    },
                    || match stage {
                        "record" => Err(failure("record")),
                        _ => Ok(EventResult(stage != "wait")),
                    },
                    || if synced { Ok(()) } else { Err(failure("sync")) },
                );
                let unknown = stage != "success" && !synced;
                if stage == "success" {
                    drop(result.unwrap());
                } else {
                    let error = result.err().unwrap().to_string();
                    assert!(error.contains(stage));
                    assert_eq!(error.contains("sync"), unknown);
                }
                assert_eq!(pool.acquire().is_err(), unknown);
                for (i, owner) in owners.into_iter().enumerate() {
                    let retained = Arc::downgrade(&owner);
                    drop(owner);
                    let attempted = stage != "submit" || i < 2;
                    assert_eq!(retained.upgrade().is_some(), unknown && attempted);
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn concurrent_gather_and_worker_failures_keep_the_old_file_and_pending_input() {
        use byte_mover::transfer::{CHUNK_SIZE, Region, write_with_devices};
        use std::{fs, io::Write, sync::mpsc, time::Duration};

        let path = std::env::temp_dir().join(format!("st_gather_{}", std::process::id()));
        fs::File::create_new(&path)
            .unwrap()
            .write_all(b"keep")
            .unwrap();
        let probe_offset = 2 * CHUNK_SIZE.get();
        let owner = Arc::new(());
        let retained = Arc::downgrade(&owner);
        let input = Region::Device {
            input: owner,
            len: probe_offset + 1,
        };
        let (started, waiting) = mpsc::channel();
        let waiting = Mutex::new(waiting);
        let result = write_with_devices(&path, [input], Some(false), None, |mut slab, copies| {
            let copy = &copies[0];
            if copy.offset == probe_offset {
                slab[0] = 1;
                return Ok(slab);
            }
            if copy.offset == 0 {
                waiting
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(5))
                    .expect("second worker did not reach the device copy");
                return Err(Error::Other("ordinary failure".into()));
            }
            started.send(()).unwrap();
            let pending = CudaCopy {
                src: 0,
                owner: copy.input,
                dst: copy.dst.clone(),
            };
            gather_on_stream(
                slab,
                &[pending],
                |_, _, _| Ok(()),
                || Ok(EventResult(false)),
                || Err(failure("sync")),
            )
        });
        let bytes = fs::read(&path).unwrap();
        fs::remove_file(&path).unwrap();
        assert!(result.is_err());
        assert_eq!(bytes, b"keep");
        assert!(retained.upgrade().is_some());
    }

    #[test]
    fn scatter_reports_the_original_failure_after_successful_sync() {
        let pool = SlabPool::host(1, 64);
        let staged = Staged::new(pool.acquire().unwrap(), 0, 0..4);
        let result = finish_scatter(staged, Err(failure("enqueue")), || Ok(()));
        assert!(matches!(result, Err(err) if err.msg == "enqueue"));
        assert!(pool.acquire().is_ok());
    }

    #[test]
    fn failed_scatter_and_sync_keep_both_endpoints_fenced() {
        let pool = SlabPool::host(1, 64);
        let staged = Staged::new(pool.acquire().unwrap(), 0, 0..4);
        let fence =
            finish_scatter(staged, Err(failure("record")), || Err(failure("timeout"))).unwrap();
        for _ in 0..2 {
            let err = fence.wait().unwrap_err().to_string();
            assert!(err.contains("record"));
            assert!(err.contains("timeout"));
            let exhausted = pool.acquire().err().unwrap().to_string();
            assert!(exhausted.contains("record") && exhausted.contains("timeout"));
        }
    }

    #[test]
    fn unconfirmed_scatter_stops_its_loader_but_not_the_next_one() {
        use byte_mover::transfer::{
            loader::Loader,
            memory::{Host, LoadPlan, Span},
        };
        use std::{fs::File, num::NonZeroUsize};

        struct Device {
            fail: bool,
        }
        impl Scatter for Device {
            unsafe fn scatter(
                &self,
                staged: Staged,
                copies: &[StridedCopy],
            ) -> Result<Option<Arc<dyn Fence>>, Error> {
                if self.fail && staged.file().start == 0 {
                    return finish_scatter(staged, Err(failure("record")), || {
                        Err(failure("deadline"))
                    })
                    .map(Some)
                    .map_err(Error::from);
                }
                // SAFETY: all destinations in this test are private host buffers.
                unsafe { Host.scatter(staged, copies) }
            }
        }

        let pool = SlabPool::host(2, 4);
        let file = Arc::new(File::open("Cargo.toml").unwrap());
        let start = |fail| {
            let plan = LoadPlan::new(
                vec![Span { start: 0, end: 4 }, Span { start: 4, end: 8 }],
                vec![None; 2],
                0,
                NonZeroUsize::new(4).unwrap(),
            );
            let loader = Loader::start(
                file.clone(),
                Some(false),
                1,
                plan,
                Device { fail },
                pool.clone(),
                || Ok(()),
            )
            .unwrap();
            let owner = Arc::new(());
            let buffers = (0..2)
                .map(|_| {
                    let mut bytes = vec![0u8; 4];
                    (bytes.as_mut_ptr() as u64, (bytes, owner.clone()))
                })
                .collect();
            // SAFETY: each owner holds the four bytes of its own span.
            unsafe { loader.feed().provide(buffers, None) }.unwrap();
            (loader, Arc::downgrade(&owner))
        };

        let (failed, owner) = start(true);
        // The worker must stop before claiming the second chunk, even when
        // nobody takes the first one. Keep both diagnostics.
        let err = failed.take(1).unwrap_err().to_string();
        assert!(err.contains("record") && err.contains("deadline"));
        assert!(failed.feed().stopped());
        assert!(failed.take(0).is_err());
        assert!(failed.close().is_empty());
        drop(failed);
        assert!(owner.upgrade().is_some());

        let expected = include_bytes!("../../Cargo.toml");
        for _ in 0..3 {
            let (next, owner) = start(false);
            assert_eq!(next.take(0).unwrap().0, &expected[..4]);
            assert_eq!(next.take(1).unwrap().0, &expected[4..8]);
            drop(next);
            assert!(owner.upgrade().is_none());
        }
    }

    #[test]
    fn pinned_pool_retries_once_across_concurrent_callers() {
        let pool = OnceLock::new();
        let init = Mutex::new(());
        let attempts = AtomicUsize::new(0);
        let allocate = || {
            if attempts.fetch_add(1, Ordering::Relaxed) == 0 {
                Err(failure("allocation"))
            } else {
                Ok(SlabPool::host(1, 64))
            }
        };
        assert!(get_pool(&pool, &init, allocate).is_err());
        let start = Barrier::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    start.wait();
                    let shared = get_pool(&pool, &init, allocate).unwrap();
                    assert!(Arc::ptr_eq(&shared, pool.get().unwrap()));
                });
            }
        });
        assert_eq!(attempts.load(Ordering::Relaxed), 2);
    }
}
