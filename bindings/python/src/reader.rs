//! [`Reader`]: copies byte ranges of files into memory the caller owns, from
//! worker threads, without the GIL. It is the byte mover behind expert
//! offloading, where the caller knows where each row lives in the checkpoint
//! and where it must land.
//!
//! A job is `(path, offset, nbytes, dest)`. A job larger than [`CHUNK`] is cut
//! into chunks, which the workers and the calling thread read in parallel.
//! Reads bypass the page cache where the platform allows it:
//!
//! - Linux: a second descriptor, opened `O_DIRECT`
//! - Windows: a second handle, opened `FILE_FLAG_NO_BUFFERING`
//! - macOS: `F_NOCACHE` on the one descriptor
//!
//! Linux and Windows direct reads need offsets, lengths and buffers aligned to
//! [`ALIGN`]. A chunk that is not aligned is read as its aligned superset into a
//! per-thread bounce buffer, then copied to its destination. A direct read the
//! filesystem refuses as invalid turns direct reads of that file off, and the
//! chunk is read again through the page cache.

use std::{
    alloc::Layout,
    cell::RefCell,
    collections::{HashMap, VecDeque},
    fs::File,
    io,
    path::{Path, PathBuf},
    ptr::NonNull,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
    },
    thread::JoinHandle,
};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// The alignment of a direct read's offset, length and buffer. 4096 is a
/// multiple of every logical sector size in use (512 and 4096 bytes).
const ALIGN: usize = 4096;
/// The most bytes one task reads
const CHUNK: usize = 8 << 20;
/// A chunk's aligned superset fits in a bounce buffer
const BOUNCE: usize = CHUNK + 2 * ALIGN;
const MAX_THREADS: usize = 64;

/// One positional read; the file's cursor, if any, is not used.
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_at(buf, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        file.seek_read(buf, offset)
    }
}

/// Reads into `buf` from `offset` until it holds at least `want` bytes; the end
/// of the file may leave the rest of `buf` unread.
fn read_full(file: &File, buf: &mut [u8], offset: u64, want: usize) -> io::Result<()> {
    let mut got = 0;
    while got < want {
        match read_at(file, &mut buf[got..], offset + got as u64) {
            Ok(0) => return Err(io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Whether the filesystem refused a direct read as invalid, as opposed to
/// failing it
fn refused(e: &io::Error) -> bool {
    #[cfg(target_os = "linux")]
    return e.raw_os_error() == Some(libc::EINVAL);
    // ERROR_INVALID_PARAMETER
    #[cfg(windows)]
    return e.raw_os_error() == Some(87);
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = e;
        false
    }
}

/// `path` opened again to read around the page cache, where the platform and
/// the filesystem allow it
fn open_direct(path: &Path) -> Option<File> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
            .ok()
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_NO_BUFFERING)
            .open(path)
            .ok()
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = path;
        None
    }
}

/// A file a [`Reader`] reads, opened once
struct Handle {
    path: PathBuf,
    /// read through the page cache, except on macOS with direct reads on
    file: File,
    direct: Option<File>,
    /// cleared when the filesystem refuses a direct read
    direct_ok: AtomicBool,
}

impl Handle {
    fn open(path: &Path, direct: bool) -> io::Result<Self> {
        let file = File::open(path)?;
        if direct {
            crate::disable_page_cache_macos(&file);
        }
        Ok(Self {
            path: path.to_path_buf(),
            file,
            direct: direct.then(|| open_direct(path)).flatten(),
            direct_ok: AtomicBool::new(true),
        })
    }

    fn direct(&self) -> Option<&File> {
        self.direct
            .as_ref()
            .filter(|_| self.direct_ok.load(Ordering::Relaxed))
    }

    /// Fills `dest` from `offset`.
    fn read(&self, dest: &mut [u8], offset: u64, bounce: &mut Option<Bounce>) -> io::Result<()> {
        if let Some(direct) = self.direct() {
            match read_direct(direct, dest, offset, bounce) {
                Err(e) if refused(&e) => self.direct_ok.store(false, Ordering::Relaxed),
                res => return res,
            }
        }
        read_full(&self.file, dest, offset, dest.len())
    }
}

/// Fills `dest`, at most [`CHUNK`] bytes, from `offset` of a file opened for
/// direct reads: in place if aligned, through `bounce` otherwise.
fn read_direct(
    file: &File,
    dest: &mut [u8],
    offset: u64,
    bounce: &mut Option<Bounce>,
) -> io::Result<()> {
    let len = dest.len();
    if offset.is_multiple_of(ALIGN as u64)
        && len.is_multiple_of(ALIGN)
        && dest.as_ptr().addr().is_multiple_of(ALIGN)
    {
        return read_full(file, dest, offset, len);
    }
    let head = (offset % ALIGN as u64) as usize;
    let span = (head + len).next_multiple_of(ALIGN);
    let buf = bounce.get_or_insert_with(Bounce::new).bytes();
    read_full(file, &mut buf[..span], offset - head as u64, head + len)?;
    dest.copy_from_slice(&buf[head..head + len]);
    Ok(())
}

/// [`BOUNCE`] zeroed bytes aligned to [`ALIGN`]
struct Bounce(NonNull<u8>);

impl Bounce {
    const LAYOUT: Layout = match Layout::from_size_align(BOUNCE, ALIGN) {
        Ok(layout) => layout,
        Err(_) => panic!("invalid bounce layout"),
    };

    fn new() -> Self {
        // SAFETY: the layout's size is not zero
        let ptr = unsafe { std::alloc::alloc_zeroed(Self::LAYOUT) };
        Self(NonNull::new(ptr).unwrap_or_else(|| std::alloc::handle_alloc_error(Self::LAYOUT)))
    }

    fn bytes(&mut self) -> &mut [u8] {
        // SAFETY: `BOUNCE` initialized bytes, owned by `self`
        unsafe { std::slice::from_raw_parts_mut(self.0.as_ptr(), BOUNCE) }
    }
}

impl Drop for Bounce {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with this layout
        unsafe { std::alloc::dealloc(self.0.as_ptr(), Self::LAYOUT) }
    }
}

thread_local! {
    /// Allocated on a thread's first unaligned direct read, freed when it exits
    static BOUNCE_BUFFER: RefCell<Option<Bounce>> = const { RefCell::new(None) };
}

/// One chunk of a job
struct Task {
    handle: Arc<Handle>,
    offset: u64,
    len: usize,
    dest: usize,
}

/// The tasks of one `read_into` call, claimed in order by whichever thread is
/// free, the caller's included
struct Batch {
    tasks: Vec<Task>,
    next: AtomicUsize,
    /// set on the first error: the tasks not started are skipped
    failed: AtomicBool,
    progress: Mutex<Progress>,
    finished: Condvar,
}

struct Progress {
    done: usize,
    error: Option<(PathBuf, io::Error)>,
}

impl Batch {
    fn new(tasks: Vec<Task>) -> Self {
        Self {
            tasks,
            next: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            progress: Mutex::new(Progress {
                done: 0,
                error: None,
            }),
            finished: Condvar::new(),
        }
    }

    fn exhausted(&self) -> bool {
        self.next.load(Ordering::Relaxed) >= self.tasks.len()
    }

    /// Runs the next task; `false` if none was left.
    fn work(&self) -> bool {
        let i = self.next.fetch_add(1, Ordering::Relaxed);
        let Some(task) = self.tasks.get(i) else {
            return false;
        };
        let res = match self.failed.load(Ordering::Relaxed) {
            true => Ok(()),
            false => BOUNCE_BUFFER.with_borrow_mut(|bounce| {
                // SAFETY: the caller of `Reader::read_into` vouched for `len`
                // writable bytes at `dest`, which no other task covers
                let dest =
                    unsafe { std::slice::from_raw_parts_mut(task.dest as *mut u8, task.len) };
                task.handle.read(dest, task.offset, bounce)
            }),
        };
        let mut progress = self.progress.lock().unwrap();
        if let Err(e) = res {
            self.failed.store(true, Ordering::Relaxed);
            progress
                .error
                .get_or_insert_with(|| (task.handle.path.clone(), e));
        }
        progress.done += 1;
        if progress.done == self.tasks.len() {
            self.finished.notify_all();
        }
        true
    }

    /// Returns once every task ran, with the first error.
    fn wait(&self) -> Result<(), (PathBuf, io::Error)> {
        let mut progress = self.progress.lock().unwrap();
        while progress.done < self.tasks.len() {
            progress = self.finished.wait(progress).unwrap();
        }
        progress.error.take().map_or(Ok(()), Err)
    }
}

/// The batches the workers help with, oldest first
struct Queue {
    batches: VecDeque<Arc<Batch>>,
    closed: bool,
}

struct Pool {
    queue: Mutex<Queue>,
    ready: Condvar,
}

impl Pool {
    /// A worker: helps with the oldest batch that has tasks left until the
    /// pool is closed and the queue empty.
    fn work(&self) {
        loop {
            let batch = {
                let mut queue = self.queue.lock().unwrap();
                loop {
                    while queue.batches.front().is_some_and(|b| b.exhausted()) {
                        queue.batches.pop_front();
                    }
                    if let Some(batch) = queue.batches.front() {
                        break batch.clone();
                    }
                    if queue.closed {
                        return;
                    }
                    queue = self.ready.wait(queue).unwrap();
                }
            };
            while batch.work() {}
        }
    }
}

/// Reads byte ranges of files into memory the caller owns, in parallel and
/// without the GIL.
///
/// Each job is a `(path, offset, nbytes, dest)` tuple, or a `NamedTuple` with
/// those fields: `nbytes` bytes at byte `offset` of the file at `path` are
/// copied to the address `dest`, such as a tensor's `data_ptr()` or a buffer's
/// address. Files are opened on first use and kept open.
///
/// Reads bypass the OS page cache where the platform allows it (`O_DIRECT` on
/// Linux, `FILE_FLAG_NO_BUFFERING` on Windows, `F_NOCACHE` on macOS), falling
/// back to cached reads where the filesystem refuses them.
///
/// Args:
///     threads (`int`, *optional*, defaults to `8`):
///         Worker threads, besides the calling thread which reads too.
///     direct (`bool`, *optional*, defaults to `True`):
///         Whether to bypass the page cache.
///
/// Example:
/// ```python
/// import torch
/// from safetensors import Reader
///
/// reader = Reader()
/// out = torch.empty(1024, dtype=torch.uint8)
/// reader.read_into([("model.safetensors", 4096, 1024, out.data_ptr())])
/// ```
#[pyclass(frozen)]
pub struct Reader {
    pool: Arc<Pool>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    files: Mutex<HashMap<PathBuf, Arc<Handle>>>,
    threads: usize,
    direct: bool,
    read_bytes: AtomicU64,
    read_calls: AtomicU64,
}

impl Reader {
    fn handle(&self, path: &Path) -> io::Result<Arc<Handle>> {
        let mut files = self.files.lock().unwrap();
        if let Some(handle) = files.get(path) {
            return Ok(handle.clone());
        }
        let handle = Arc::new(Handle::open(path, self.direct)?);
        files.insert(path.to_path_buf(), handle.clone());
        Ok(handle)
    }

    /// Reads `jobs`, validated; returns the bytes read.
    fn read(&self, jobs: Vec<(PathBuf, u64, usize, usize)>) -> Result<u64, (PathBuf, io::Error)> {
        let mut tasks = Vec::new();
        let mut total = 0u64;
        for (path, offset, len, dest) in jobs {
            if len == 0 {
                continue;
            }
            let handle = self.handle(&path).map_err(|e| (path, e))?;
            for start in (0..len).step_by(CHUNK) {
                tasks.push(Task {
                    handle: handle.clone(),
                    offset: offset + start as u64,
                    len: (len - start).min(CHUNK),
                    dest: dest + start,
                });
            }
            total += len as u64;
        }
        if tasks.is_empty() {
            return Ok(0);
        }
        let batch = Arc::new(Batch::new(tasks));
        if batch.tasks.len() > 1 && self.threads > 0 {
            self.pool
                .queue
                .lock()
                .unwrap()
                .batches
                .push_back(batch.clone());
            self.pool.ready.notify_all();
        }
        while batch.work() {}
        batch.wait()?;
        Ok(total)
    }
}

#[pymethods]
impl Reader {
    #[new]
    #[pyo3(signature = (threads=8, direct=true))]
    fn new(threads: usize, direct: bool) -> PyResult<Self> {
        if threads > MAX_THREADS {
            return Err(PyValueError::new_err(format!(
                "threads must be at most {MAX_THREADS}, got {threads}"
            )));
        }
        let pool = Arc::new(Pool {
            queue: Mutex::new(Queue {
                batches: VecDeque::new(),
                closed: false,
            }),
            ready: Condvar::new(),
        });
        let workers = (0..threads)
            .map(|i| {
                let pool = pool.clone();
                std::thread::Builder::new()
                    .name(format!("safetensors-reader-{i}"))
                    .spawn(move || pool.work())
            })
            .collect::<io::Result<Vec<_>>>()?;
        Ok(Self {
            pool,
            workers: Mutex::new(workers),
            files: Mutex::new(HashMap::new()),
            threads,
            direct,
            read_bytes: AtomicU64::new(0),
            read_calls: AtomicU64::new(0),
        })
    }

    /// Copies each job's bytes to its destination and returns once all landed.
    ///
    /// The GIL is released while reading, and several threads may call this at
    /// once.
    ///
    /// Args:
    ///     jobs (`List[Tuple[str, int, int, int]]`):
    ///         `(path, offset, nbytes, dest)` per range: `nbytes` bytes at byte
    ///         `offset` of `path` go to address `dest`. Each destination must be
    ///         writable, must not overlap another, and must stay alive until the
    ///         call returns.
    ///
    /// Raises:
    ///     `OSError`: a file could not be opened or read, or ends before a range
    ///     does. Destinations of the call may then hold partial data.
    #[pyo3(text_signature = "(self, jobs)")]
    fn read_into(&self, py: Python<'_>, jobs: Vec<(PathBuf, u64, usize, usize)>) -> PyResult<()> {
        for (path, offset, len, dest) in &jobs {
            if *len == 0 {
                continue;
            }
            if *dest == 0 {
                return Err(PyValueError::new_err(format!(
                    "null destination for {len} bytes of {}",
                    path.display()
                )));
            }
            if offset.checked_add(*len as u64).is_none() || dest.checked_add(*len).is_none() {
                return Err(PyValueError::new_err(format!(
                    "range of {len} bytes at offset {offset} of {} overflows",
                    path.display()
                )));
            }
        }
        let total = py
            .detach(|| self.read(jobs))
            .map_err(|(path, e)| crate::os_error(&e, &path))?;
        self.read_bytes.fetch_add(total, Ordering::Relaxed);
        self.read_calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Bytes read by the calls that succeeded
    #[getter]
    fn read_bytes(&self) -> u64 {
        self.read_bytes.load(Ordering::Relaxed)
    }

    /// Calls of `read_into` that succeeded
    #[getter]
    fn read_calls(&self) -> u64 {
        self.read_calls.load(Ordering::Relaxed)
    }

    /// Worker threads, besides the calling thread
    #[getter]
    fn threads(&self) -> usize {
        self.threads
    }

    /// Whether reads bypass the page cache where the filesystem allows it
    #[getter]
    fn direct(&self) -> bool {
        self.direct
    }

    fn __repr__(&self) -> String {
        format!(
            "Reader(threads={}, direct={})",
            self.threads,
            if self.direct { "True" } else { "False" }
        )
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.pool.queue.lock().unwrap().closed = true;
        self.pool.ready.notify_all();
        for worker in self.workers.get_mut().unwrap().drain(..) {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn file_with(bytes: &[u8]) -> (PathBuf, File) {
        let path = std::env::temp_dir().join(format!(
            "safetensors-reader-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut file = File::create(&path).unwrap();
        file.write_all(bytes).unwrap();
        file.sync_all().unwrap();
        (path, file)
    }

    fn pattern(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 31 % 251) as u8).collect()
    }

    fn reader(threads: usize, direct: bool) -> Reader {
        Reader::new(threads, direct).unwrap()
    }

    #[test]
    fn reads_unaligned_and_chunked_ranges() {
        let bytes = pattern(3 * CHUNK + 12345);
        let (path, _f) = file_with(&bytes);
        for direct in [false, true] {
            for threads in [0, 4] {
                let r = reader(threads, direct);
                let ranges = [
                    (0, 4096),
                    (1, 7),
                    (4095, 2 * CHUNK + 3),
                    (12, bytes.len() - 12),
                ];
                let mut outs: Vec<Vec<u8>> = ranges.iter().map(|&(_, n)| vec![0; n]).collect();
                let jobs = ranges
                    .iter()
                    .zip(outs.iter_mut())
                    .map(|(&(off, n), out)| {
                        (path.clone(), off as u64, n, out.as_mut_ptr() as usize)
                    })
                    .collect();
                assert_eq!(
                    r.read(jobs).unwrap(),
                    ranges.iter().map(|&(_, n)| n as u64).sum::<u64>()
                );
                for (&(off, n), out) in ranges.iter().zip(&outs) {
                    assert_eq!(
                        &out[..],
                        &bytes[off..off + n],
                        "direct={direct} threads={threads}"
                    );
                }
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn reads_aligned_ranges_in_place() {
        let bytes = pattern(4 * ALIGN);
        let (path, _f) = file_with(&bytes);
        let r = reader(2, true);
        let mut out = Bounce::new();
        let dest = out.bytes();
        r.read(vec![(
            path.clone(),
            ALIGN as u64,
            2 * ALIGN,
            dest.as_mut_ptr() as usize,
        )])
        .unwrap();
        assert_eq!(&dest[..2 * ALIGN], &bytes[ALIGN..3 * ALIGN]);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn range_past_the_end_fails() {
        let bytes = pattern(10_000);
        let (path, _f) = file_with(&bytes);
        for direct in [false, true] {
            let r = reader(2, direct);
            let mut out = vec![0u8; 200];
            let err = r
                .read(vec![(path.clone(), 9_900, 200, out.as_mut_ptr() as usize)])
                .unwrap_err();
            assert_eq!(
                err.1.kind(),
                io::ErrorKind::UnexpectedEof,
                "direct={direct}"
            );
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn missing_file_fails() {
        let r = reader(1, true);
        let mut out = [0u8; 4];
        let missing = std::env::temp_dir().join("safetensors-reader-missing");
        let err = r
            .read(vec![(missing.clone(), 0, 4, out.as_mut_ptr() as usize)])
            .unwrap_err();
        assert_eq!(err.0, missing);
        assert_eq!(err.1.kind(), io::ErrorKind::NotFound);
    }
}
