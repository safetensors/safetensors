//! Positioned reads and writes, with direct I/O where supported.

use std::{
    fs::File,
    mem::MaybeUninit,
    ops::Range,
    os::{fd::AsRawFd, unix::fs::FileExt},
    sync::Arc,
};
#[cfg(target_os = "linux")]
use std::{
    io::{self, IoSlice, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

#[cfg(target_os = "linux")]
use super::{CHUNK_SIZE, Plan, Sink, pool::SlabPool, transfer};
use super::{Error, ReadAt, Source, Staged, pool::Slab};
#[cfg(any(target_os = "linux", target_os = "macos"))]
use crate::DIRECT_ALIGN;

/// A file to read from, optionally with `O_DIRECT` on Linux or `F_NOCACHE`
/// on macOS. On Linux, use `write_file` to save a complete file.
///
/// ```compile_fail,E0277
/// use byte_mover::transfer::{FileSource, Sink};
/// fn require_sink<T: Sink>() {}
/// require_sink::<FileSource>();
/// ```
pub struct FileSource {
    file: Arc<File>,
    #[cfg(target_os = "linux")]
    direct: Option<DirectFd>,
    #[cfg(target_os = "macos")]
    uncached: Option<File>,
}

impl FileSource {
    /// `Some(false)` uses the page cache. `Some(true)` requests `O_DIRECT` on
    /// Linux or `F_NOCACHE` on macOS. With `None`, Linux probes the cache first
    /// and uses direct I/O for chunks that are not fully cached.
    /// Direct reads require filesystem support and an aligned slab large
    /// enough for the rounded range. Otherwise reads use the page cache.
    pub fn new(file: Arc<File>, direct: Option<bool>, aligned_slabs: bool) -> Self {
        #[cfg(target_os = "linux")]
        {
            let direct = match direct {
                Some(true) | None if aligned_slabs => DirectFd::open(
                    &file,
                    DirectMode::Read {
                        cached_first: direct.is_none(),
                    },
                ),
                _ => None,
            };
            if direct.is_none() {
                // Chunks are read out of order by several threads and a plan may
                // skip regions: kernel readahead would pull in bytes nobody asked
                // for. Best effort, the hint failing only costs throughput.
                // SAFETY: `file` holds an open descriptor for the call's duration.
                let _ =
                    unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
            }
            Self { file, direct }
        }
        #[cfg(target_os = "macos")]
        {
            let uncached = match direct {
                Some(true) if aligned_slabs => uncached(&file),
                _ => None,
            };
            Self { file, uncached }
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            let _ = (direct, aligned_slabs);
            Self { file }
        }
    }

    /// Reads `len` bytes at `offset` into `slab` and returns where they start.
    fn read(&self, slab: &mut [u8], offset: u64, len: usize) -> std::io::Result<usize> {
        if len == 0 {
            return Ok(0);
        }
        #[cfg(target_os = "linux")]
        if let Some(direct) = self.direct.as_ref().and_then(DirectFd::active) {
            if direct.cached_first && read_cached(&self.file, &mut slab[..len], offset) == len {
                return Ok(0);
            }
            match direct.read(slab, offset, len) {
                Ok(Some(head)) => return Ok(head),
                Ok(None) => {}
                Err(e) if e.raw_os_error() == Some(libc::EINVAL) => {
                    direct.ok.store(false, Ordering::Relaxed);
                }
                Err(e) => return Err(e),
            }
        }
        #[cfg(target_os = "macos")]
        if let Some(file) = &self.uncached {
            // only a read from an aligned offset skips the page cache
            let head = (offset % DIRECT_ALIGN as u64) as usize;
            if let Some(buf) = slab.get_mut(..head + len) {
                file.read_exact_at(buf, offset - head as u64)?;
                return Ok(head);
            }
        }
        self.file.read_exact_at(&mut slab[..len], offset)?;
        Ok(0)
    }
}

#[cfg(target_os = "linux")]
struct FileSink {
    file: Arc<File>,
    direct: Option<DirectFd>,
    /// A direct write may pad the chunk ending at this offset.
    size: u64,
}

#[cfg(target_os = "linux")]
impl FileSink {
    /// `file`, empty, to write `size` bytes to, through the page cache unless
    /// `direct`; the bytes are allocated now.
    fn create(file: Arc<File>, size: u64, direct: bool) -> std::io::Result<Self> {
        // SAFETY: `file` holds an open descriptor for the call's duration
        let allocated = libc::off_t::try_from(size)
            .is_ok_and(|len| unsafe { libc::fallocate(file.as_raw_fd(), 0, 0, len) } == 0);
        if !allocated {
            file.set_len(size)?;
        }
        Ok(Self {
            direct: direct
                .then(|| DirectFd::open(&file, DirectMode::Write))
                .flatten(),
            file,
            size,
        })
    }

    fn write(&self, mut staged: Staged) -> std::io::Result<()> {
        let offset = staged.file().start;
        if let Some(direct) = self.direct.as_ref().and_then(DirectFd::active) {
            match direct.write(&mut staged, self.size) {
                Some(Err(e)) if e.raw_os_error() == Some(libc::EINVAL) => {
                    direct.ok.store(false, Ordering::Relaxed);
                }
                Some(written) => return written,
                None => {}
            }
        }
        self.file.write_all_at(staged.bytes(), offset)
    }
}

#[cfg(target_os = "linux")]
impl Sink for FileSink {
    fn drain(&self, staged: Staged) -> Result<(), Error> {
        Ok(self.write(staged)?)
    }
}

/// A new file beside a path, renamed over it by [`Self::persist`] and
/// removed if dropped before
#[cfg(target_os = "linux")]
struct TempFile {
    path: Option<PathBuf>,
}

#[cfg(target_os = "linux")]
impl TempFile {
    /// `.tmp` and 6 random letters or digits, in the directory of `path`, with
    /// the permissions of a new file. Some filesystems can't remove an open
    /// file: drop the file first.
    fn beside(path: &Path) -> std::io::Result<(Self, Arc<File>)> {
        use std::{hash::BuildHasher, os::unix::fs::OpenOptionsExt};
        const CHARS: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
        let dir = match path.parent() {
            Some(dir) if !dir.as_os_str().is_empty() => dir,
            _ => Path::new("."),
        };
        let mut attempts = 0u32;
        loop {
            let mut n = std::collections::hash_map::RandomState::new().hash_one(attempts);
            let name: String = (0..6)
                .map(|_| {
                    let c = CHARS[(n % CHARS.len() as u64) as usize];
                    n /= CHARS.len() as u64;
                    c as char
                })
                .collect();
            let temp = dir.join(format!(".tmp{name}"));
            let opened = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .mode(0o666)
                .open(&temp);
            match opened {
                Ok(file) => return Ok((Self { path: Some(temp) }, Arc::new(file))),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && attempts < 1 << 16 => {
                    attempts += 1;
                }
                Err(e) => return Err(e),
            }
        }
    }

    fn persist(mut self, path: &Path) -> std::io::Result<()> {
        std::fs::rename(self.path.as_ref().unwrap(), path)?;
        self.path = None;
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl Drop for TempFile {
    fn drop(&mut self) {
        if let Some(path) = &self.path {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Writes `size` bytes and replaces an existing `path` only once complete.
/// A mapping of the previous file keeps its bytes. `Some(true)` requests
/// `O_DIRECT`, `Some(false)` uses the page cache, and `None` requests direct
/// I/O for files larger than one chunk.
///
/// The source must cover the entire file and allow repeated reads. If the
/// filesystem refuses the initial write at the end of the file, the transfer
/// restarts in order. A source error or cancellation aborts the save.
#[cfg(target_os = "linux")]
pub fn write_file(
    path: &Path,
    size: u64,
    from: &impl Source,
    pool: &Arc<SlabPool>,
    threads: usize,
    direct: Option<bool>,
) -> Result<(), Error> {
    let chunk = CHUNK_SIZE.get() as u64;
    let chunks = || -> Box<[Range<u64>]> {
        (0..size.div_ceil(chunk))
            .map(|c| c * chunk..((c + 1) * chunk).min(size))
            .collect()
    };
    let write = |to: &FileSink| {
        struct RetryableProbe<'a>(&'a FileSink);
        impl Sink for RetryableProbe<'_> {
            fn drain(&self, staged: Staged) -> Result<(), Error> {
                self.0.write(staged).map_err(output_error)
            }
        }
        let mut chunks = chunks().into_vec();
        if let Some(last) = chunks.pop() {
            transfer(
                Plan::new(Box::new([last])),
                from,
                &RetryableProbe(to),
                pool,
                1,
            )?;
        }
        if !chunks.is_empty() {
            transfer(Plan::new(chunks.into()), from, to, pool, threads)?;
        }
        Ok(())
    };
    let front_to_back = |file: Arc<File>| {
        let to = FileSink {
            file,
            direct: None,
            size,
        };
        transfer(Plan::new(chunks()), from, &to, pool, 1)
    };
    replace(path, size, direct_write(size, direct), write, front_to_back)
}

#[cfg(target_os = "linux")]
pub(super) fn direct_write(size: u64, direct: Option<bool>) -> bool {
    direct.unwrap_or(size > CHUNK_SIZE.get() as u64)
}

#[cfg(target_os = "linux")]
pub(super) fn write_buffered<'a>(
    path: &Path,
    size: u64,
    buffers: impl Iterator<Item = &'a [u8]> + Clone,
) -> Result<(), Error> {
    let write = |to: &FileSink| {
        let mut slices: Vec<_> = buffers.clone().map(IoSlice::new).collect();
        write_all_vectored(&*to.file, &mut slices)
    };
    let front_to_back = |file: Arc<File>| {
        for bytes in buffers.clone() {
            (&*file).write_all(bytes)?;
        }
        Ok(())
    };
    replace(path, size, false, write, front_to_back)
}

#[cfg(target_os = "linux")]
fn write_all_vectored(mut file: impl Write, mut slices: &mut [IoSlice<'_>]) -> Result<(), Error> {
    let mut first = true;
    while !slices.is_empty() {
        let count = slices.len().min(libc::UIO_MAXIOV as usize);
        match file.write_vectored(&slices[..count]) {
            Ok(0) => return Err(io::Error::from(io::ErrorKind::WriteZero).into()),
            Ok(n) => {
                first = false;
                IoSlice::advance_slices(&mut slices, n);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) if first => return Err(output_error(e)),
            Err(e) => return Err(e.into()),
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn replace(
    path: &Path,
    size: u64,
    direct: bool,
    write: impl FnOnce(&FileSink) -> Result<(), Error>,
    front_to_back: impl FnOnce(Arc<File>) -> Result<(), Error>,
) -> Result<(), Error> {
    let temp = || -> std::io::Result<(TempFile, Arc<File>)> {
        let (temp, file) = TempFile::beside(path)?;
        // The file keeps the permissions of the one it replaces, where the
        // filesystem has any.
        if let Ok(replaced) = std::fs::metadata(path) {
            let _ = file.set_permissions(replaced.permissions());
        }
        Ok((temp, file))
    };
    let replaced = (|| {
        let (temp, file) = temp().map_err(output_error)?;
        let to = FileSink::create(file.clone(), size, direct).map_err(output_error)?;
        write(&to)?;
        // drops the padding of a direct write
        file.set_len(size).map_err(output_error)?;
        temp.persist(path).map_err(output_error)?;
        Ok(())
    })();
    match replaced {
        // Object store mounts only take a file written front to back, with no
        // truncation or write at an offset; some have no rename either, and
        // then only take a new file.
        Err(Error::Other(e)) if e.is::<RetrySequential>() => {
            if path.exists() {
                let (temp, file) = temp()?;
                front_to_back(file)?;
                Ok(temp.persist(path)?)
            } else {
                let file = File::options().write(true).create_new(true).open(path)?;
                front_to_back(Arc::new(file)).inspect_err(|_| {
                    let _ = std::fs::remove_file(path);
                })
            }
        }
        replaced => replaced,
    }
}

/// Only the destination can request a retry. A source, fence or thread
/// creation failure may carry exactly the same errno.
#[cfg(target_os = "linux")]
#[derive(Debug)]
struct RetrySequential;

#[cfg(target_os = "linux")]
impl std::fmt::Display for RetrySequential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("destination requires sequential writes")
    }
}

#[cfg(target_os = "linux")]
impl std::error::Error for RetrySequential {}

#[cfg(target_os = "linux")]
fn output_error(e: std::io::Error) -> Error {
    if matches!(
        e.raw_os_error(),
        Some(libc::ENOSYS | libc::EOPNOTSUPP | libc::EPERM | libc::EINVAL)
    ) {
        Error::Other(Box::new(RetrySequential))
    } else {
        Error::Io(e)
    }
}

impl Source for FileSource {
    fn fill(&self, file: Range<u64>, mut slab: Slab) -> Result<Staged, Error> {
        let len = file
            .end
            .checked_sub(file.start)
            .filter(|&len| len <= slab.len() as u64)
            .ok_or(std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
        let head = self.read(&mut slab, file.start, len as usize)?;
        Ok(Staged::new(slab, head, file))
    }

    fn unstaged(&self) -> Option<&dyn ReadAt> {
        // a direct read needs the alignment of a slab
        #[cfg(target_os = "linux")]
        if self.direct.is_some() {
            return None;
        }
        #[cfg(target_os = "macos")]
        if self.uncached.is_some() {
            return None;
        }
        Some(self)
    }
}

// SAFETY: pread_all only writes bytes read from the file and returns
// success only after filling the destination.
unsafe impl ReadAt for FileSource {
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> std::io::Result<()> {
        self.file.read_exact_at(dst, offset)
    }

    fn read_at_uninit(&self, offset: u64, dst: &mut [MaybeUninit<u8>]) -> std::io::Result<()> {
        // SAFETY: the file stays open and `dst` is exclusively writable for the call.
        unsafe {
            crate::pread_all(
                self.file.as_raw_fd(),
                offset,
                dst.as_mut_ptr().cast(),
                dst.len(),
            )
        }
    }
}

/// `file` reopened with `F_NOCACHE`: its reads take what the page cache holds
/// from it and add nothing to it. `None` when its path now names another file.
#[cfg(target_os = "macos")]
fn uncached(file: &File) -> Option<File> {
    use std::os::unix::{ffi::OsStrExt, fs::MetadataExt};
    let mut path = [0u8; libc::PATH_MAX as usize];
    // SAFETY: `F_GETPATH` writes at most `PATH_MAX` bytes; `file` holds an open
    // descriptor for the call's duration
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETPATH, path.as_mut_ptr()) } != 0 {
        return None;
    }
    let path = std::ffi::CStr::from_bytes_until_nul(&path).ok()?;
    let reopened = File::open(std::ffi::OsStr::from_bytes(path.to_bytes())).ok()?;
    let (a, b) = (file.metadata().ok()?, reopened.metadata().ok()?);
    if (a.dev(), a.ino()) != (b.dev(), b.ino()) {
        return None;
    }
    // SAFETY: `reopened` holds an open descriptor for the call's duration
    (unsafe { libc::fcntl(reopened.as_raw_fd(), libc::F_NOCACHE, 1) } == 0).then_some(reopened)
}

/// What a [`DirectFd`] is opened for
#[cfg(target_os = "linux")]
enum DirectMode {
    /// `cached_first`: whether a chunk the page cache holds is read from it
    Read {
        cached_first: bool,
    },
    Write,
}

/// The file reopened `O_DIRECT`
#[cfg(target_os = "linux")]
struct DirectFd {
    file: File,
    /// of offsets, lengths and buffers; divides [`DIRECT_ALIGN`]
    align: usize,
    /// whether a chunk the page cache holds is read from it
    cached_first: bool,
    /// cleared when a direct read or write fails with `EINVAL`
    ok: AtomicBool,
}

#[cfg(target_os = "linux")]
impl DirectFd {
    fn active(&self) -> Option<&Self> {
        self.ok.load(Ordering::Relaxed).then_some(self)
    }

    fn open(file: &File, mode: DirectMode) -> Option<Self> {
        use std::os::unix::fs::OpenOptionsExt;
        let write = matches!(mode, DirectMode::Write);
        let align = direct_align(file)?;
        let file = std::fs::OpenOptions::new()
            .read(!write)
            .write(write)
            .custom_flags(libc::O_DIRECT)
            .open(format!("/proc/self/fd/{}", file.as_raw_fd()))
            .ok()?;
        Some(Self {
            file,
            align,
            cached_first: matches!(mode, DirectMode::Read { cached_first: true }),
            ok: AtomicBool::new(true),
        })
    }

    /// Reads the [`Self::align`]ed superset of `len` bytes at `offset` into
    /// `slab` and returns where they start in it; the end of the file may cut the
    /// superset short. Returns `None` if the aligned range won't fit.
    fn read(&self, slab: &mut [u8], offset: u64, len: usize) -> std::io::Result<Option<usize>> {
        let head = (offset % self.align as u64) as usize;
        let from = offset - head as u64;
        let Some(buf) = slab.get_mut(..(head + len).next_multiple_of(self.align)) else {
            return Ok(None);
        };
        let mut got = 0;
        while got < head + len {
            match self.file.read_at(&mut buf[got..], from + got as u64) {
                Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                Ok(n) => got += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        Ok(Some(head))
    }

    /// Writes `staged` at its offset in a file of `size` bytes, the chunk that
    /// ends the file padded with zeros up to the alignment; `None` when the
    /// offset, length or bytes are not aligned.
    fn write(&self, staged: &mut Staged, size: u64) -> Option<std::io::Result<()>> {
        let (offset, len) = (staged.file().start, staged.bytes().len());
        let len = match staged.file().end == size {
            true => len.next_multiple_of(self.align),
            false => len,
        };
        let buf = staged.padded(len)?;
        let aligned = offset % self.align as u64 == 0
            && len.is_multiple_of(self.align)
            && buf.as_ptr().addr().is_multiple_of(self.align);
        aligned.then(|| self.file.write_all_at(buf, offset))
    }
}

/// The alignment direct reads of `file` need, as `statx` reports it, or
/// [`DIRECT_ALIGN`] where it does not; `None` if it does not divide
/// [`DIRECT_ALIGN`] or the file takes no direct reads.
#[cfg(target_os = "linux")]
#[cfg_attr(not(target_env = "gnu"), allow(unused_variables))]
fn direct_align(file: &File) -> Option<usize> {
    #[cfg(target_env = "gnu")]
    {
        // SAFETY: `statx` is plain integers, valid zeroed; `file` holds an open
        // descriptor, and `AT_EMPTY_PATH` with an empty path describes it
        let (r, stx) = unsafe {
            let mut stx: libc::statx = std::mem::zeroed();
            let r = libc::statx(
                file.as_raw_fd(),
                c"".as_ptr(),
                libc::AT_EMPTY_PATH,
                libc::STATX_DIOALIGN,
                &mut stx,
            );
            (r, stx)
        };
        if r == 0 && stx.stx_mask & libc::STATX_DIOALIGN != 0 {
            let align = stx.stx_dio_mem_align.max(stx.stx_dio_offset_align) as usize;
            return (align != 0 && DIRECT_ALIGN.is_multiple_of(align)).then_some(align);
        }
    }
    Some(DIRECT_ALIGN)
}

/// Reads what the page cache holds of `buf.len()` bytes at `offset`, up to the
/// first byte it does not, without waiting for the disk.
#[cfg(target_os = "linux")]
fn read_cached(file: &File, buf: &mut [u8], offset: u64) -> usize {
    let Ok(offset) = libc::off_t::try_from(offset) else {
        return 0;
    };
    let iov = libc::iovec {
        iov_base: buf.as_mut_ptr().cast(),
        iov_len: buf.len(),
    };
    // SAFETY: `iov` describes `buf`, writable for the call's duration
    let n = unsafe { libc::preadv2(file.as_raw_fd(), &iov, 1, offset, libc::RWF_NOWAIT) };
    n.max(0) as usize
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod tests {
    use super::{DIRECT_ALIGN, FileSource};
    use crate::transfer::pool::SLAB_SIZE;
    use std::{fs::File, ops::Range, sync::Arc};

    #[cfg(target_os = "linux")]
    #[test]
    fn buffered_writes_retry_a_refusal_only_before_any_progress() {
        use super::{Error, IoSlice, RetrySequential, Write, io, write_all_vectored};

        struct RefuseAfter(usize);
        impl Write for RefuseAfter {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if self.0 == 0 {
                    return Err(io::Error::from_raw_os_error(libc::EPERM));
                }
                let n = bytes.len().min(self.0);
                self.0 -= n;
                Ok(n)
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let save = |limit| {
            let mut slices = vec![IoSlice::new(b"ab"); libc::UIO_MAXIOV as usize + 1];
            write_all_vectored(RefuseAfter(limit), &mut slices)
        };
        assert!(matches!(save(0), Err(Error::Other(e)) if e.is::<RetrySequential>()));
        assert!(matches!(save(1), Err(Error::Io(e)) if e.raw_os_error() == Some(libc::EPERM)));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn vectored_writes_resume_after_short_writes_and_interrupts() {
        use super::{Error, IoSlice, Write, io, write_all_vectored};

        #[derive(Default)]
        struct Short {
            bytes: Vec<u8>,
            interrupted: bool,
        }

        impl Write for Short {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if !self.bytes.is_empty() && !self.interrupted {
                    self.interrupted = true;
                    return Err(io::ErrorKind::Interrupted.into());
                }
                self.bytes.write(&bytes[..bytes.len().min(2)])
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let slices = [IoSlice::new(b"abc"), IoSlice::new(b"defg")];
        let mut output = Short::default();
        write_all_vectored(&mut output, &mut slices.clone()).unwrap();
        assert_eq!(output.bytes, b"abcdefg");

        let result = write_all_vectored(&mut [0; 4][..], &mut slices.clone());
        assert!(matches!(result, Err(Error::Io(e)) if e.kind() == io::ErrorKind::WriteZero));
    }

    struct Rng(u64);
    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) % n as u64) as usize
        }
    }

    /// `len` pseudo-random bytes in a new file, and the bytes
    fn random_file(name: &str, len: usize) -> (std::path::PathBuf, Arc<File>, Vec<u8>) {
        let mut rng = Rng(len as u64);
        let data: Vec<u8> = (0..len).map(|_| rng.below(256) as u8).collect();
        let path = std::env::temp_dir().join(format!("st_{name}_{}", std::process::id()));
        std::fs::write(&path, &data).unwrap();
        (path.clone(), Arc::new(File::open(path).unwrap()), data)
    }

    /// Drops `file` from the page cache, on Linux
    fn evict(file: &File) {
        file.sync_all().unwrap();
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            // SAFETY: `file` holds an open descriptor for the call's duration
            unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
        }
    }

    /// A zeroed buffer of `len` bytes, `misalign` bytes past a [`DIRECT_ALIGN`] boundary
    fn slab_buf(len: usize, misalign: usize) -> (Vec<u8>, Range<usize>) {
        let buf = vec![0u8; len + DIRECT_ALIGN + misalign];
        let at = buf.as_ptr().align_offset(DIRECT_ALIGN) + misalign;
        (buf, at..at + len)
    }

    #[test]
    fn test_source_reads_cold_and_cached() {
        // odd offsets, and a tail whose aligned superset reaches past the end of a
        // file of 125 blocks and 123 bytes
        let (path, file, data) = random_file("source", 125 * DIRECT_ALIGN + 123);
        let cases = [
            (0, 1),
            (1, 4095),
            (4095, 2),
            (4096, 8192),
            (4099, data.len() - 4099),
            (data.len() - 7, 7),
        ];
        let (mut buf, at) = slab_buf(SLAB_SIZE, 0);
        for direct in [None, Some(true), Some(false)] {
            let source = FileSource::new(file.clone(), direct, true);
            for cold in [true, false] {
                for (offset, len) in cases {
                    if cold {
                        evict(&file);
                    }
                    let head = source
                        .read(&mut buf[at.clone()], offset as u64, len)
                        .unwrap();
                    assert_eq!(
                        &buf[at.start + head..][..len],
                        &data[offset..offset + len],
                        "{direct:?}, cold {cold}, {offset}+{len}"
                    );
                }
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_source_falls_back_when_direct_is_refused() {
        // a direct read into a misaligned buffer fails with EINVAL
        let (path, file, data) = random_file("einval", 3 * DIRECT_ALIGN);
        let (mut buf, at) = slab_buf(SLAB_SIZE, 1);
        let source = FileSource::new(file.clone(), Some(true), true);
        if let Some(direct) = &source.direct {
            evict(&file);
            let head = source.read(&mut buf[at.clone()], 5, 5000).unwrap();
            assert_eq!(&buf[at.start + head..][..5000], &data[5..5005]);
            assert!(!direct.ok.load(std::sync::atomic::Ordering::Relaxed));
        } else {
            eprintln!("skipped: no direct reads in {:?}", std::env::temp_dir());
        }
        std::fs::remove_file(path).unwrap();
    }
}
