//! Memory that ranges of a file map to, as a [`Sink`] that scatters chunks into
//! it. Two units, computed once from the extents, sorted by start and disjoint:
//!
//! ```text
//! tensors  |t0 |  t1  |     t2     |  t3  |       t4        | t5 | t6  |
//! spans    |S0#|..|S1#|S2#|...............|#######S3########|#S4#|#S5##|
//! chunks   |c0 |  |  c1   |               |   c2   |   c3   |   c4   |c|
//! ```
//!
//! - A [`Span`] is copied to one destination, optionally packed by
//!   [`StridedCopy`] operations.
//! - A [`LoadPlan`] splits adjacent spans into chunks, normally up to
//!   [`CHUNK_SIZE`](super::CHUNK_SIZE) bytes each, without crossing gaps.
//!   A staged chunk uses one slab and can batch copies to adjacent addresses
//!   in a single allocation.
//!
//! The memory's [`Scatter`] makes the copies: host memory, or a device's.

use std::{
    num::NonZeroUsize,
    ops::Range,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use super::{Error, Fence, ReadAt, Sink, Staged};

/// A rectangular copy in bytes. In a load plan, `src` and `dst` are
/// offsets within one span and its destination. When issuing the copy,
/// one becomes a memory address and the other an offset in a chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StridedCopy {
    pub src: usize,
    pub dst: usize,
    pub width: usize,
    pub height: usize,
    /// Bytes between consecutive source row starts.
    pub src_pitch: usize,
    /// Bytes between consecutive destination row starts.
    pub dst_pitch: usize,
}

impl StridedCopy {
    fn fits(&self, span_len: usize) -> bool {
        let fits = |offset: usize, pitch: usize, limit: usize| {
            (self.height == 1 || pitch >= self.width)
                && (self.height - 1)
                    .checked_mul(pitch)
                    .and_then(|n| offset.checked_add(n))
                    .and_then(|n| n.checked_add(self.width))
                    .is_some_and(|end| end <= limit)
        };
        self.width > 0
            && self.height > 0
            && fits(self.src, self.src_pitch, span_len)
            && fits(self.dst, self.dst_pitch, usize::MAX)
    }
}

/// A byte interval `start..end` of the file's data section
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

/// Geometry of one load. Every interval here is a byte range within the file's
/// data section; device addresses never appear in the plan.
pub struct LoadPlan {
    spans: Box<[Span]>,
    /// per span, the copies that pack its bytes into its destination; `None` for
    /// one plain copy
    strided_copies: Box<[Option<Vec<StridedCopy>>]>,
    /// per span, the `chunks` that carry its bytes; empty for a zero-size span
    span_chunks: Box<[Range<usize>]>,
    /// data section byte interval of each chunk: at most [`CHUNK_SIZE`](super::CHUNK_SIZE) of
    /// adjacent spans, never across a gap
    chunks: Box<[Range<usize>]>,
    /// per chunk, the spans it carries bytes of
    chunk_spans: Box<[Range<usize>]>,
    in_file_offset: usize,
}

/// The part of `copy` whose source bytes lie in `window`, sources relative to
/// `window.start`: the rows inside it as one copy, and the rows its edges cut (at
/// most two) as single-row copies of their part inside it.
fn clip(copy: &StridedCopy, window: &Range<usize>) -> [Option<StridedCopy>; 3] {
    let row = |k: usize| copy.src + k * copy.src_pitch;
    let part = |k: usize| {
        let (start, end) = (
            row(k).max(window.start),
            (row(k) + copy.width).min(window.end),
        );
        (start < end).then(|| StridedCopy {
            src: start - window.start,
            dst: copy.dst + k * copy.dst_pitch + (start - row(k)),
            width: end - start,
            height: 1,
            src_pitch: 0,
            dst_pitch: 0,
        })
    };
    if copy.height == 1 {
        return [part(0), None, None];
    }
    if window.end <= copy.src {
        return [None; 3];
    }
    // rows are disjoint and in order (src_pitch >= width): the ones meeting the
    // window are consecutive
    let first = window
        .start
        .checked_sub(copy.src + copy.width)
        .map_or(0, |past| past / copy.src_pitch + 1);
    let last = ((window.end - copy.src - 1) / copy.src_pitch).min(copy.height - 1);
    if first > last {
        return [None; 3];
    }
    let whole = |k: usize| row(k) >= window.start && row(k) + copy.width <= window.end;
    let (mut lo, mut hi) = (first, last);
    let head = if whole(lo) {
        None
    } else {
        lo += 1;
        part(lo - 1)
    };
    let tail = if lo <= hi && !whole(hi) {
        hi -= 1;
        part(hi + 1)
    } else {
        None
    };
    let rows = (lo <= hi).then(|| StridedCopy {
        src: row(lo) - window.start,
        dst: copy.dst + lo * copy.dst_pitch,
        height: hi - lo + 1,
        ..*copy
    });
    [head, rows, tail]
}

impl LoadPlan {
    /// Groups ordered byte spans into chunks. Each span has either one
    /// contiguous destination (`None`) or an explicit list of row copies.
    ///
    /// # Panics
    ///
    /// Spans must be sorted and disjoint. Rows must be nonempty, ordered
    /// within each copy and contained in the source span. Offsets must fit
    /// in `usize`.
    pub fn new(
        spans: Vec<Span>,
        strided_copies: Vec<Option<Vec<StridedCopy>>>,
        in_file_offset: usize,
        chunk_size: NonZeroUsize,
    ) -> Self {
        let chunk_size = chunk_size.get();
        assert!(
            spans.iter().all(|s| s.start <= s.end)
                && spans.windows(2).all(|w| w[0].end <= w[1].start),
            "spans must be sorted by start and disjoint, each with start <= end"
        );
        assert_eq!(strided_copies.len(), spans.len(), "one entry per span");

        if let Some(last) = spans.last() {
            in_file_offset
                .checked_add(last.end)
                .expect("file offset overflows");
        }

        let mut chunks: Vec<Range<usize>> = Vec::new();
        let mut chunk_spans: Vec<Range<usize>> = Vec::new();
        let mut span_chunks = vec![0..0; spans.len()];
        for (i, span) in spans.iter().enumerate() {
            if let Some(copies) = &strided_copies[i] {
                assert!(
                    copies.iter().all(|copy| copy.fits(span.end - span.start)),
                    "invalid strided copy for span {i}"
                );
            }
            let mut start = span.start;
            let mut first = chunks.len();
            while start < span.end {
                let n = chunks.len();
                match chunks.last_mut() {
                    // the previous span's last chunk ends here and has room left
                    Some(chunk) if chunk.end == start && chunk.len() < chunk_size => {
                        chunk.end = chunk.start.saturating_add(chunk_size).min(span.end);
                        chunk_spans.last_mut().unwrap().end = i + 1;
                        first = first.min(n - 1);
                        start = chunk.end;
                    }
                    _ => {
                        let end = start.saturating_add(chunk_size).min(span.end);
                        chunks.push(start..end);
                        chunk_spans.push(i..i + 1);
                        start = end;
                    }
                }
            }
            span_chunks[i] = first..chunks.len();
        }

        Self {
            spans: spans.into_boxed_slice(),
            strided_copies: strided_copies.into_boxed_slice(),
            span_chunks: span_chunks.into_boxed_slice(),
            chunks: chunks.into_boxed_slice(),
            chunk_spans: chunk_spans.into_boxed_slice(),
            in_file_offset,
        }
    }

    /// Number of chunks that will be transferred.
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// `new` checked that even the last span's end fits.
    fn file_offset(&self, at: usize) -> u64 {
        (self.in_file_offset + at) as u64
    }

    /// The chunks' byte ranges in the file
    fn file_chunks(&self) -> Box<[Range<u64>]> {
        self.chunks
            .iter()
            .map(|c| self.file_offset(c.start)..self.file_offset(c.end))
            .collect()
    }

    /// The index of the chunk at `file` in the file, see [`Self::file_chunks`]
    fn chunk_at(&self, file: &Range<u64>) -> usize {
        let start = file.start as usize - self.in_file_offset;
        let c = self.chunks.partition_point(|c| c.start < start);
        assert_eq!(self.chunks[c].start, start);
        assert_eq!(self.chunks[c].len() as u64, file.end - file.start);
        c
    }

    /// The indices of the spans with bytes in `file`, a byte range of the file.
    /// Spans are sorted and disjoint, so these are one contiguous run.
    fn spans_in(&self, file: &Range<u64>) -> Range<usize> {
        let first = self
            .spans
            .partition_point(|s| self.file_offset(s.end) <= file.start);
        let count = self.spans[first..].partition_point(|s| self.file_offset(s.start) < file.end);
        first..first + count
    }

    /// The copy that brings the part of span `s` inside `file` into a buffer
    /// holding `file`, given `addr`, the address of the span's first byte.
    /// `None` when the span has no byte in `file`.
    fn copy_from(&self, s: usize, file: &Range<u64>, addr: u64) -> Option<StridedCopy> {
        assert!(
            self.strided_copies[s].is_none(),
            "strided copies go to memory only"
        );
        let span = self.spans[s];
        let at = self.file_offset(span.start);
        let start = at.max(file.start);
        let end = self.file_offset(span.end).min(file.end);
        (start < end).then(|| StridedCopy {
            src: addr as usize + (start - at) as usize,
            dst: (start - file.start) as usize,
            width: (end - start) as usize,
            height: 1,
            src_pitch: 0,
            dst_pitch: 0,
        })
    }

    /// Issues the copies of chunk `c` from its slab, sources as offsets in the slab
    /// and destinations as addresses: `dst(s)` is span `s`'s destination and
    /// `allocation_end(d)` the end of the allocation holding `d`, if known.
    fn chunk_copies<E>(
        &self,
        c: usize,
        dst: impl Fn(usize) -> u64,
        mut allocation_end: impl FnMut(u64) -> Option<u64>,
        mut copy: impl FnMut(StridedCopy) -> Result<(), E>,
    ) -> Result<(), E> {
        let chunk = self.chunks[c].clone();
        let plain = |(dst, at, len, _): (u64, usize, usize, u64)| StridedCopy {
            src: at - chunk.start,
            dst: dst as usize,
            width: len,
            height: 1,
            src_pitch: 0,
            dst_pitch: 0,
        };
        // one copy per run of pieces adjacent in the file and on the device,
        // within one allocation: (device address, data section offset, length,
        // end of the allocation, looked up once the run grows)
        let mut run: Option<(u64, usize, usize, u64)> = None;
        for s in self.chunk_spans[c].clone() {
            let span = self.spans[s];
            let (start, end) = (span.start.max(chunk.start), span.end.min(chunk.end));
            if start >= end {
                continue;
            }
            if let Some(strided) = &self.strided_copies[s] {
                if let Some(run) = run.take() {
                    copy(plain(run))?;
                }
                let window = start - span.start..end - span.start;
                for piece in strided.iter().flat_map(|g| clip(g, &window)).flatten() {
                    copy(StridedCopy {
                        src: start - chunk.start + piece.src,
                        dst: dst(s) as usize + piece.dst,
                        ..piece
                    })?;
                }
                continue;
            }
            let dst = dst(s) + (start - span.start) as u64;
            if let Some((d0, at, len, limit)) = run.as_mut()
                && *at + *len == start
                && *d0 + *len as u64 == dst
            {
                if *limit == 0 {
                    *limit = allocation_end(*d0).unwrap_or(dst);
                }
                if dst + (end - start) as u64 <= *limit {
                    *len += end - start;
                    continue;
                }
            }
            if let Some(run) = run.replace((dst, start, end - start, 0)) {
                copy(plain(run))?;
            }
        }
        if let Some(run) = run {
            copy(plain(run))?;
        }
        Ok(())
    }
}

/// Copies chunks into the memory a [`Memory`]'s destinations are in: host
/// memory, or a device's
pub trait Scatter: Send + Sync {
    /// Copies the staged bytes to their destinations as `copies` say: sources
    /// are offsets in [`Staged::bytes`], destinations addresses in this space.
    /// Keeps `staged` until the copies read it, and returns a fence when they
    /// complete after the call. On an error, no copy is left in flight.
    /// If submission failed with copies still in flight, return a fence
    /// reporting the failure through [`Fence::check_submission`].
    /// If unwinding, keep the slab from returning to use while a copy reads it.
    ///
    /// # Safety
    ///
    /// Each source row must be within the staged bytes. The destination
    /// rows must be disjoint, separate from the slab and exclusively writable
    /// until the copy finishes, including work covered by the returned fence.
    unsafe fn scatter(
        &self,
        staged: Staged,
        copies: &[StridedCopy],
    ) -> Result<Option<Arc<dyn Fence>>, Error>;

    /// The end of the allocation holding `addr`, when known: adjacent
    /// destinations are copied at once only within one allocation.
    fn allocation_end(&self, _addr: u64) -> Option<u64> {
        None
    }

    /// Reads a chunk straight to its destinations as `copies` say, sources being
    /// offsets from `start` in `from`, if this memory takes reads: `false` when
    /// the chunk has to be staged.
    ///
    /// # Safety
    ///
    /// The destinations must be disjoint and exclusively writable for the
    /// bytes each copy covers until the call returns.
    unsafe fn pull(
        &self,
        _from: &dyn ReadAt,
        _start: u64,
        _copies: &[StridedCopy],
    ) -> Result<bool, Error> {
        Ok(false)
    }
}

impl<S: Scatter + ?Sized> Scatter for Box<S> {
    unsafe fn scatter(
        &self,
        staged: Staged,
        copies: &[StridedCopy],
    ) -> Result<Option<Arc<dyn Fence>>, Error> {
        // SAFETY: the caller's contract, passed on
        unsafe { (**self).scatter(staged, copies) }
    }

    fn allocation_end(&self, addr: u64) -> Option<u64> {
        (**self).allocation_end(addr)
    }

    unsafe fn pull(
        &self,
        from: &dyn ReadAt,
        start: u64,
        copies: &[StridedCopy],
    ) -> Result<bool, Error> {
        // SAFETY: the caller's contract, passed on
        unsafe { (**self).pull(from, start, copies) }
    }
}

/// Copies spans from host or device memory into a buffer. The reverse of [`Scatter`].
pub trait Gather: Send + Sync {
    /// Runs `copies` into `dst`: each source is an address in this memory,
    /// each destination an offset in `dst`. All copies are done on return.
    ///
    /// # Safety
    ///
    /// Each source is valid for reads of the bytes its copy covers, in this
    /// memory, until the call returns.
    unsafe fn gather(&self, dst: &mut [u8], copies: &[StridedCopy]) -> Result<(), Error>;
}

/// Host memory, copied by the worker
pub struct Host;

#[cfg(target_os = "linux")]
impl Gather for Host {
    unsafe fn gather(&self, dst: &mut [u8], copies: &[StridedCopy]) -> Result<(), Error> {
        for c in copies {
            debug_assert_eq!(c.height, 1);
            // SAFETY: the caller keeps `c.src` readable for `c.width` bytes
            let src = unsafe { std::slice::from_raw_parts(c.src as *const u8, c.width) };
            dst[c.dst..c.dst + c.width].copy_from_slice(src);
        }
        Ok(())
    }
}

impl Scatter for Host {
    unsafe fn scatter(
        &self,
        staged: Staged,
        copies: &[StridedCopy],
    ) -> Result<Option<Arc<dyn Fence>>, Error> {
        let src = staged.bytes();
        for c in copies {
            for row in 0..c.height {
                let from = &src[c.src + row * c.src_pitch..][..c.width];
                let to = (c.dst + row * c.dst_pitch) as *mut u8;
                // SAFETY: the caller keeps the row's destination writable
                unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), to, c.width) };
            }
        }
        Ok(None)
    }

    unsafe fn pull(
        &self,
        from: &dyn ReadAt,
        start: u64,
        copies: &[StridedCopy],
    ) -> Result<bool, Error> {
        // a read per row of a gather, or per small tensor, costs more than a copy
        if copies.len() > MAX_READS || copies.iter().any(|c| c.height != 1) {
            return Ok(false);
        }
        for c in copies {
            // SAFETY: the caller keeps `c.dst` writable for `c.width` bytes
            let dst = unsafe {
                std::slice::from_raw_parts_mut(c.dst as *mut std::mem::MaybeUninit<u8>, c.width)
            };
            from.read_at_uninit(start + c.src as u64, dst)?;
        }
        Ok(true)
    }
}

/// The most reads [`Host`] makes for a chunk in place of staging it
const MAX_READS: usize = 16;

/// A partial submission never makes a span ready, even if the work that was
/// submitted eventually completes. Keep its fence for shutdown.
enum Issued {
    Complete,
    Pending(Arc<dyn Fence>),
    Partial(Arc<dyn Fence>),
}

// A panic cannot confirm completion. In particular, do not unwind out of
// Loader::drop or skip the remaining copies when a backend panics.
fn wait_copy(fence: &dyn Fence) -> Result<(), Error> {
    catch_unwind(AssertUnwindSafe(|| fence.wait()))
        .unwrap_or_else(|_| Err(Error::Other("copy completion fence panicked".into())))
}

/// Where a span's bytes go, once `ready` completed
struct Destination {
    addr: u64,
    ready: Option<Arc<dyn Fence>>,
}

/// The destinations of a [`LoadPlan`]'s spans in some memory. They arrive in
/// plan order as the transfer advances, see [`Self::provide`]: draining a
/// chunk waits for those of its spans.
pub struct Memory<S> {
    plan: LoadPlan,
    space: S,
    /// per span, set by `provide`
    dests: Box<[OnceLock<Destination>]>,
    /// the spans with a destination: a prefix of the plan
    provided: AtomicUsize,
    /// guards `provided` advancing and `stopped` turning on, so neither is
    /// missed by a waiter on `provision`
    provision_lock: Mutex<()>,
    provision: Condvar,
    stopped: AtomicBool,
    /// per chunk, set once its copies are issued
    landed: Box<[OnceLock<Issued>]>,
}

impl<S> Memory<S> {
    pub fn new(plan: LoadPlan, space: S) -> Self {
        Self {
            dests: (0..plan.spans.len()).map(|_| OnceLock::new()).collect(),
            provided: AtomicUsize::new(0),
            provision_lock: Mutex::new(()),
            provision: Condvar::new(),
            stopped: AtomicBool::new(false),
            landed: (0..plan.chunks.len()).map(|_| OnceLock::new()).collect(),
            plan,
            space,
        }
    }

    pub fn space(&self) -> &S {
        &self.space
    }

    /// How many spans the plan has
    pub fn spans(&self) -> usize {
        self.plan.spans.len()
    }

    /// The plan's chunks, as byte ranges of the file
    pub fn chunks(&self) -> Box<[Range<u64>]> {
        self.plan.file_chunks()
    }

    /// How many spans have a destination
    pub fn provided(&self) -> usize {
        self.provided.load(Ordering::Acquire)
    }

    /// Gives the next spans, in plan order, their destination addresses. The
    /// copies to them wait for `ready`. One caller at a time.
    ///
    /// # Safety
    ///
    /// For a [`Sink`], each destination must be exclusively writable for its
    /// span or the rows its copies describe, with no overlap between writes.
    /// Use each chunk exactly once, after [`Sink::wait_ready`]. Keep the memory
    /// alive until [`Self::wait_landed`] succeeds for its span, or until the
    /// workers exit and [`Self::wait_copies`] succeeds. A failed wait does
    /// not establish completion. Never reuse a chunk after releasing its spans.
    /// When gathering, keep each span readable through the last gather.
    pub unsafe fn provide(
        &self,
        addrs: impl ExactSizeIterator<Item = u64>,
        ready: Option<Arc<dyn Fence>>,
    ) {
        let _g = self.provision_lock.lock().unwrap();
        let first = self.provided.load(Ordering::Acquire);
        assert!(
            first + addrs.len() <= self.dests.len(),
            "more destinations than spans"
        );
        let n = addrs.len();
        for (dest, addr) in self.dests[first..].iter().zip(addrs) {
            let ready = ready.clone();
            assert!(dest.set(Destination { addr, ready }).is_ok());
        }
        self.provided.store(first + n, Ordering::Release);
        self.provision.notify_all();
    }

    /// Waits until the first `n` spans have a destination.
    fn wait_provided(&self, n: usize) -> Result<(), Error> {
        if self.provided.load(Ordering::Acquire) >= n {
            return Ok(());
        }
        let mut g = self.provision_lock.lock().unwrap();
        loop {
            if self.provided.load(Ordering::Acquire) >= n {
                return Ok(());
            }
            if self.stopped.load(Ordering::Acquire) {
                return Err(Error::Stopped);
            }
            g = self.provision.wait(g).unwrap();
        }
    }

    fn dest(&self, span: usize) -> &Destination {
        self.dests[span].get().expect("span provided")
    }

    /// Waits until span `span`'s bytes landed.
    pub fn wait_landed(&self, span: usize) -> Result<(), Error> {
        // a zero-size span has no chunk: it is ready once provided
        self.wait_provided(span + 1)?;
        for chunk in self.plan.span_chunks[span].clone() {
            let mut i = 0;
            loop {
                match self.landed[chunk].get() {
                    Some(Issued::Complete) => break,
                    Some(Issued::Pending(fence)) => {
                        wait_copy(fence.as_ref())?;
                        break;
                    }
                    // The worker publishes the failure before stopping us.
                    _ if self.stopped.load(Ordering::Acquire) => return Err(Error::Stopped),
                    _ if i < 64 => {
                        std::thread::yield_now();
                        i += 1;
                    }
                    _ => std::thread::sleep(Duration::from_micros(200)),
                }
            }
        }
        Ok(())
    }

    /// Whether span `span`'s copies are all issued
    pub fn landed(&self, span: usize) -> bool {
        self.provided.load(Ordering::Acquire) > span
            && self.plan.span_chunks[span].clone().all(|c| {
                matches!(
                    self.landed[c].get(),
                    Some(Issued::Complete | Issued::Pending(_))
                )
            })
    }

    /// How many spans the first `claimed` chunks reach
    pub fn scheduled(&self, claimed: usize) -> usize {
        match claimed.min(self.plan.chunks.len()) {
            n if n == self.plan.chunks.len() => self.plan.spans.len(),
            0 => 0,
            n => self.plan.chunk_spans[n - 1].end,
        }
    }

    /// Fences that may still need both buffers, including partial submissions.
    pub(super) fn copy_fences(&self) -> impl Iterator<Item = &dyn Fence> {
        self.landed.iter().filter_map(|chunk| match chunk.get()? {
            Issued::Complete => None,
            Issued::Pending(fence) | Issued::Partial(fence) => Some(fence.as_ref()),
        })
    }

    /// Waits for every copy issued. Call once no worker is left.
    pub fn wait_copies(&self) -> Result<(), Error> {
        // Even if one wait fails, other copies may still use the destinations.
        let mut result = Ok(());
        for fence in self.copy_fences() {
            result = result.and(wait_copy(fence));
        }
        result
    }
}

impl<S: Scatter> Memory<S> {
    /// The copies that land chunk `chunk`, whose spans have their destinations
    fn copies(&self, chunk: usize) -> Result<Vec<StridedCopy>, Error> {
        let mut copies = Vec::new();
        self.plan.chunk_copies(
            chunk,
            |s| self.dest(s).addr,
            |addr| self.space.allocation_end(addr),
            |copy| {
                copies.push(copy);
                Ok::<_, Error>(())
            },
        )?;
        Ok(copies)
    }
}

impl<S: Gather> Memory<S> {
    /// Copies the spans overlapping `file` into `dst`, leaving gaps untouched
    /// for other memories to fill. The buffer must fit the whole range,
    /// including gaps. Only the caller combining all spans can provide a
    /// complete [`Source`](super::Source).
    ///
    /// ```compile_fail,E0277
    /// use byte_mover::transfer::{Source, memory::{Host, Memory}};
    /// fn require_source<T: Source>() {}
    /// require_source::<Memory<Host>>();
    /// ```
    pub fn gather_into(&self, file: &Range<u64>, dst: &mut [u8]) -> Result<(), Error> {
        if file.start > file.end || file.end - file.start > dst.len() as u64 {
            return Err(Error::Io(std::io::ErrorKind::InvalidInput.into()));
        }
        let spans = self.plan.spans_in(file);
        if spans.is_empty() || file.is_empty() {
            return Ok(());
        }
        self.wait_provided(spans.end)?;
        let copies: Vec<StridedCopy> = spans
            .filter_map(|s| self.plan.copy_from(s, file, self.dest(s).addr))
            .collect();
        // SAFETY: [`Memory::provide`] requires each address readable for its
        // span's bytes until the transfer returns, which each copy is within
        unsafe { self.space.gather(dst, &copies) }
    }
}

impl<S: Scatter> Sink for Memory<S> {
    fn wait_ready(&self, file: &Range<u64>) -> Result<(), Error> {
        let spans = self.plan.chunk_spans[self.plan.chunk_at(file)].clone();
        self.wait_provided(spans.end)?;
        // host-side: a pending copy would hold its slab and stall other loaders
        let mut last: Option<&Arc<dyn Fence>> = None;
        for s in spans {
            if let Some(ready) = &self.dest(s).ready
                && !last.is_some_and(|l| Arc::ptr_eq(l, ready))
            {
                ready.wait()?;
                last = Some(ready);
            }
        }
        Ok(())
    }

    fn drain(&self, staged: Staged) -> Result<(), Error> {
        let chunk = self.plan.chunk_at(staged.file());
        let copies = self.copies(chunk)?;
        // SAFETY: [`Memory::provide`] requires each address writable for its
        // span's bytes until its copies completed, which each copy is within
        let fence = unsafe { self.space.scatter(staged, &copies)? };
        let issued = match fence {
            None => Issued::Complete,
            Some(fence) => {
                let submitted = catch_unwind(AssertUnwindSafe(|| fence.check_submission()))
                    .unwrap_or_else(|_| Err(Error::Other("submission fence panicked".into())));
                if let Err(error) = submitted {
                    let _ = self.landed[chunk].set(Issued::Partial(fence));
                    return Err(error);
                }
                Issued::Pending(fence)
            }
        };
        let _ = self.landed[chunk].set(issued);
        Ok(())
    }

    fn pull(&self, file: &Range<u64>, from: &dyn ReadAt) -> Result<bool, Error> {
        let chunk = self.plan.chunk_at(file);
        let copies = self.copies(chunk)?;
        // SAFETY: as in [`Self::drain`]
        let pulled = unsafe { self.space.pull(from, file.start, &copies)? };
        if pulled {
            let _ = self.landed[chunk].set(Issued::Complete);
        }
        Ok(pulled)
    }

    fn stop(&self) {
        let _g = self.provision_lock.lock().unwrap();
        self.stopped.store(true, Ordering::Release);
        self.provision.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use std::{
        num::NonZeroUsize,
        ops::Range,
        sync::{Arc, Mutex},
    };

    use super::{Host, LoadPlan, MAX_READS, Memory, Scatter, Span, StridedCopy};
    use crate::transfer::{
        CHUNK_SIZE, Error, Fence, Plan, ReadAt, Sink, Source, Staged,
        pool::{Slab, SlabPool},
        work,
    };

    fn sp(start: usize, end: usize) -> Span {
        Span { start, end }
    }

    fn plan(spans: Vec<Span>, chunk_size: usize) -> LoadPlan {
        let strided_copies = vec![None; spans.len()];
        let plan = LoadPlan::new(
            spans,
            strided_copies,
            0,
            NonZeroUsize::new(chunk_size).unwrap(),
        );
        check_plan(&plan, chunk_size);
        plan
    }

    /// Apply the copies to a single allocation, leaving gaps untouched.
    fn land(plan: &LoadPlan, file: &[u8], dsts: &[usize], len: usize) -> Vec<u8> {
        let mut device = vec![0xAA; len];
        for (c, chunk) in plan.chunks.iter().enumerate() {
            let slab = &file[chunk.clone()];
            let copy = |cp: StridedCopy| -> Result<(), ()> {
                for r in 0..cp.height {
                    let (src, dst) = (cp.src + r * cp.src_pitch, cp.dst + r * cp.dst_pitch);
                    device[dst..dst + cp.width].copy_from_slice(&slab[src..src + cp.width]);
                }
                Ok(())
            };
            plan.chunk_copies(c, |s| dsts[s] as u64, |_| Some(len as u64), copy)
                .unwrap();
        }
        device
    }

    #[test]
    fn test_strided_rows_cut_by_chunk_edges() {
        // columns 2..5 of a 4 x 10 tensor between two plain spans, adjacent in the
        // file and on the device: 7-byte chunks cut its rows, and the plain spans
        // don't join it
        let g = vec![StridedCopy {
            src: 0,
            dst: 0,
            width: 3,
            height: 4,
            src_pitch: 10,
            dst_pitch: 3,
        }];
        let spans = vec![sp(0, 7), sp(7, 40), sp(40, 45)];
        let plan = LoadPlan::new(
            spans,
            vec![None, Some(g), None],
            0,
            NonZeroUsize::new(7).unwrap(),
        );
        let file: Vec<u8> = (0..45).collect();
        let rows = (0..4).flat_map(|r| 7 + r * 10..10 + r * 10);
        let expected: Vec<u8> = (0..7).chain(rows).chain(40..45).collect();
        assert_eq!(land(&plan, &file, &[0, 7, 19], 24), expected);
    }

    fn check_plan(plan: &LoadPlan, chunk_size: usize) {
        let covered = |at: usize| plan.spans.iter().any(|s| s.start <= at && at < s.end);
        // chunks: sorted, disjoint, <= chunk_size, cut only at gaps and full chunks
        for w in plan.chunks.windows(2) {
            assert!(
                w[0].end <= w[1].start,
                "chunks overlap or are unsorted: {w:?}"
            );
            if w[0].end == w[1].start {
                assert_eq!(
                    w[0].len(),
                    chunk_size,
                    "undersized cut without a gap: {w:?}"
                );
            }
        }
        for c in plan.chunks.iter() {
            assert!(!c.is_empty() && c.len() <= chunk_size, "bad chunk {c:?}");
            assert!(c.clone().all(covered), "chunk {c:?} reads a gap");
        }
        // every span byte is in a chunk
        for s in plan.spans.iter() {
            assert!(
                (s.start..s.end).all(|at| plan.chunks.iter().any(|c| c.contains(&at))),
                "span {s:?} not covered"
            );
        }
        // span_chunks and chunk_spans == the chunks and spans that intersect
        let meet = |s: &Span, c: &std::ops::Range<usize>| {
            s.start < s.end && s.start < c.end && c.start < s.end
        };
        for (i, s) in plan.spans.iter().enumerate() {
            for (j, c) in plan.chunks.iter().enumerate() {
                assert_eq!(
                    plan.span_chunks[i].contains(&j),
                    meet(s, c),
                    "span {s:?} vs chunk {c:?}"
                );
                if meet(s, c) {
                    assert!(
                        plan.chunk_spans[j].contains(&i),
                        "chunk {c:?} misses span {s:?}"
                    );
                }
            }
        }
        for (j, spans) in plan.chunk_spans.iter().enumerate() {
            for i in spans.clone() {
                let s = &plan.spans[i];
                assert!(
                    s.start == s.end || meet(s, &plan.chunks[j]),
                    "chunk {j} lists span {s:?}"
                );
            }
        }
    }

    #[test]
    fn test_chunks_cross_adjacent_spans() {
        let p = plan(vec![sp(0, 5), sp(5, 12), sp(12, 18)], 5);
        assert_eq!(
            p.chunks,
            vec![0..5, 5..10, 10..15, 15..18].into_boxed_slice()
        );
        assert_eq!(p.chunk_spans[2], 1..3);
    }

    #[test]
    fn test_chunk_len_exact_multiple_of_chunk_size() {
        let p = plan(vec![sp(0, 10)], 5);
        assert_eq!(p.chunks.len(), 2);
    }

    #[test]
    fn test_multi_chunk_span() {
        let p = plan(vec![sp(0, 42)], 5);
        assert_eq!(p.span_chunks[0], 0..9);
    }

    #[test]
    fn test_many_spans_in_single_chunk() {
        let p = plan(
            vec![
                sp(0, 1),
                sp(1, 2),
                sp(2, 3),
                sp(3, 4),
                sp(4, 5),
                sp(5, 6),
                sp(6, 7),
                sp(7, 8),
                sp(8, 11),
                sp(11, 17),
                sp(17, 20),
            ],
            20,
        );
        assert_eq!((p.chunks.len(), p.chunk_spans[0].clone()), (1, 0..11));
    }

    #[test]
    fn test_chunk_size_larger_than_data() {
        let p = plan(vec![sp(0, 5), sp(5, 8)], 4242);
        assert_eq!(p.chunks.len(), 1);
    }

    #[test]
    fn test_empty_spans() {
        let p = plan(vec![sp(0, 0), sp(0, 5), sp(5, 5), sp(5, 8), sp(8, 8)], 8);
        assert_eq!(p.chunks.len(), 1);
        for i in [0, 2, 4] {
            assert!(p.span_chunks[i].is_empty());
        }
    }

    #[test]
    fn test_chunks_near_max_offset() {
        let end = usize::MAX;
        let p = plan(vec![sp(end - 6, end - 2), sp(end - 2, end)], 8);
        assert_eq!(p.chunks[0], end - 6..end);
    }

    #[test]
    #[should_panic(expected = "file offset overflows")]
    fn test_rejects_file_offset_overflow() {
        LoadPlan::new(vec![sp(0, 2)], vec![None], usize::MAX, CHUNK_SIZE);
    }

    #[test]
    fn test_copy_bounds() {
        let rows = StridedCopy {
            src: 2,
            dst: 0,
            width: 4,
            height: 2,
            src_pitch: 8,
            dst_pitch: 4,
        };
        assert!(rows.fits(14));
        assert!(!rows.fits(13));
        for bad in [
            StridedCopy { height: 0, ..rows },
            StridedCopy { width: 0, ..rows },
            StridedCopy {
                src_pitch: 3,
                ..rows
            },
            StridedCopy {
                dst_pitch: 3,
                ..rows
            },
            StridedCopy {
                dst: usize::MAX - 4,
                ..rows
            },
            StridedCopy {
                height: usize::MAX,
                ..rows
            },
        ] {
            assert!(!bad.fits(14), "{bad:?}");
        }
    }

    #[test]
    fn test_adjacent_copies_stay_within_one_allocation() {
        let p = plan(vec![sp(0, 3), sp(3, 5), sp(5, 8)], 8);
        let mut runs = Vec::new();
        p.chunk_copies(
            0,
            |s| [10, 13, 15][s],
            |_| Some(15),
            |c| {
                runs.push((c.src, c.dst, c.width));
                Ok::<_, ()>(())
            },
        )
        .unwrap();
        assert_eq!(runs, [(0, 10, 5), (5, 15, 3)]);
    }

    #[test]
    fn test_host_stages_before_issuing_too_many_reads() {
        struct Fill;
        // SAFETY: uses the default read_at_uninit.
        unsafe impl ReadAt for Fill {
            fn read_at(&self, offset: u64, dst: &mut [u8]) -> std::io::Result<()> {
                dst.fill(offset as u8);
                Ok(())
            }
        }
        let mut output = [0u8; MAX_READS + 1];
        let base = output.as_mut_ptr() as usize;
        let copies: Vec<_> = (0..output.len())
            .map(|i| StridedCopy {
                src: i,
                dst: base + i,
                width: 1,
                height: 1,
                src_pitch: 0,
                dst_pitch: 0,
            })
            .collect();
        // SAFETY: each row writes one distinct byte in output.
        assert!(!unsafe { Host.pull(&Fill, 1, &copies) }.unwrap());
        assert_eq!(output, [0; MAX_READS + 1]);
        // SAFETY: as above, with the last row omitted.
        assert!(unsafe { Host.pull(&Fill, 1, &copies[..MAX_READS]) }.unwrap());
        assert_eq!(
            &output[..MAX_READS],
            &(1..=MAX_READS as u8).collect::<Vec<_>>()
        );
        assert_eq!(output[MAX_READS], 0);
    }

    #[test]
    fn test_spans_with_a_gap() {
        // no chunk covers the gap
        let p = plan(vec![sp(0, 5), sp(12, 18)], 5);
        assert_eq!(p.chunks, vec![0..5, 12..17, 17..18].into_boxed_slice());
        assert_eq!(p.span_chunks[0], 0..1);
        assert_eq!(p.span_chunks[1], 1..3);
    }

    #[test]
    fn test_single_sub_span() {
        let p = plan(vec![sp(14, 17)], 5);
        assert_eq!((p.chunks.len(), p.chunks[0].clone()), (1, 14..17));
    }

    #[test]
    #[should_panic(expected = "sorted by start and disjoint")]
    fn test_unsorted_spans_are_rejected() {
        plan(vec![sp(12, 18), sp(0, 5)], 5);
    }

    #[test]
    #[should_panic(expected = "sorted by start and disjoint")]
    fn test_overlapping_spans_are_rejected() {
        plan(vec![sp(0, 5), sp(3, 8)], 5);
    }

    /// A file's bytes in memory
    struct Bytes(Vec<u8>);

    impl Source for Bytes {
        fn fill(&self, file: Range<u64>, mut slab: Slab) -> Result<Staged, Error> {
            let (start, end) = (file.start as usize, file.end as usize);
            slab[..end - start].copy_from_slice(&self.0[start..end]);
            Ok(Staged::new(slab, 0, file))
        }
    }

    /// A space whose addresses are offsets in a buffer; every copy fails with `fail`
    struct Buffer {
        bytes: Mutex<Vec<u8>>,
        fail: bool,
    }

    impl Scatter for Buffer {
        unsafe fn scatter(
            &self,
            staged: Staged,
            copies: &[StridedCopy],
        ) -> Result<Option<Arc<dyn Fence>>, Error> {
            if self.fail {
                return Err(Error::Other("copy failed".into()));
            }
            let (src, mut dst) = (staged.bytes(), self.bytes.lock().unwrap());
            for c in copies {
                for r in 0..c.height {
                    let (from, to) = (c.src + r * c.src_pitch, c.dst + r * c.dst_pitch);
                    dst[to..to + c.width].copy_from_slice(&src[from..from + c.width]);
                }
            }
            Ok(None)
        }
    }

    #[test]
    fn test_memory_takes_destinations_as_they_arrive() {
        // a span, a gap, columns of a 4 x 10 tensor, then a span: 7-byte chunks
        // wait for the second batch of destinations
        let strided = vec![StridedCopy {
            src: 0,
            dst: 0,
            width: 3,
            height: 4,
            src_pitch: 10,
            dst_pitch: 3,
        }];
        let plan = LoadPlan::new(
            vec![sp(0, 7), sp(12, 45), sp(50, 60)],
            vec![None, Some(strided), None],
            0,
            NonZeroUsize::new(7).unwrap(),
        );
        let bytes = Mutex::new(vec![0xAA; 29]);
        let memory = Memory::new(plan, Buffer { bytes, fail: false });
        let (transfer, pool) = (Plan::new(memory.chunks()), SlabPool::host(2, 7));
        let file = Bytes((0..60).collect());
        std::thread::scope(|s| {
            let worker = s.spawn(|| work(&transfer, &file, &memory, &pool));
            // SAFETY: offsets in the buffer, which `memory` holds
            unsafe { memory.provide([0].into_iter(), None) };
            transfer.wait_until(|| transfer.claimed() >= 2);
            // SAFETY: as above
            unsafe { memory.provide([7, 19].into_iter(), None) };
            worker.join().unwrap();
        });
        assert!(transfer.error().is_none());
        (0..3).for_each(|span| memory.wait_landed(span).unwrap());
        let rows = (0..4).flat_map(|r| 12 + r * 10..15 + r * 10);
        let expected: Vec<u8> = (0..7).chain(rows).chain(50..60).collect();
        assert_eq!(*memory.space.bytes.lock().unwrap(), expected);
    }

    #[test]
    fn test_stop_while_waiting_for_a_destination() {
        let memory = Memory::new(plan(vec![sp(0, 4)], 4), Host);
        let transfer = Plan::new(memory.chunks());
        let pool = SlabPool::host(1, 4);
        let file = Bytes(vec![1; 4]);
        std::thread::scope(|s| {
            s.spawn(|| work(&transfer, &file, &memory, &pool));
            transfer.wait_until(|| transfer.claimed() == 1);
            transfer.stop();
            memory.stop();
        });
        assert!(transfer.error().is_none());
        assert!(matches!(memory.wait_landed(0), Err(Error::Stopped)));
    }

    #[test]
    fn test_failed_copy_stops_the_transfer() {
        let plan = LoadPlan::new(
            vec![sp(0, 40)],
            vec![None],
            0,
            NonZeroUsize::new(8).unwrap(),
        );
        let bytes = Mutex::new(vec![0; 40]);
        let memory = Memory::new(plan, Buffer { bytes, fail: true });
        let (transfer, pool) = (Plan::new(memory.chunks()), SlabPool::host(2, 8));
        let file = Bytes(vec![1; 40]);
        // SAFETY: an offset in the buffer, which `memory` holds
        unsafe { memory.provide([0].into_iter(), None) };
        std::thread::scope(|s| {
            for _ in 0..2 {
                s.spawn(|| work(&transfer, &file, &memory, &pool));
            }
        });
        assert_eq!(transfer.error().unwrap().to_string(), "copy failed");
        assert!(matches!(memory.wait_landed(0), Err(Error::Stopped)));
    }

    #[test]
    fn test_wait_copies_waits_for_all_fences_after_error() {
        struct Failed(usize, Arc<Mutex<Vec<usize>>>);
        impl Fence for Failed {
            fn wait(&self) -> Result<(), Error> {
                self.1.lock().unwrap().push(self.0);
                Err(Error::Other(format!("copy {}", self.0).into()))
            }
        }
        let memory = Memory::new(plan(vec![sp(0, 6)], 2), Host);
        let waited = Arc::new(Mutex::new(Vec::new()));
        for (i, slot) in memory.landed.iter().enumerate() {
            let fence = Arc::new(Failed(i, waited.clone()));
            assert!(slot.set(super::Issued::Pending(fence)).is_ok());
        }
        assert_eq!(memory.wait_copies().unwrap_err().to_string(), "copy 0");
        assert_eq!(*waited.lock().unwrap(), [0, 1, 2]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_memory_gathers_any_window() {
        // three tensors back to back, the middle one empty, read in windows that
        // cut them
        let tensors: [Vec<u8>; 3] = [(0..5).collect(), vec![], (5..12).collect()];
        let plan = LoadPlan::new(
            vec![sp(0, 5), sp(5, 5), sp(5, 12)],
            vec![None; 3],
            0,
            NonZeroUsize::new(4).unwrap(),
        );
        let memory = Memory::new(plan, Host);
        // SAFETY: each tensor outlives `memory`
        unsafe { memory.provide(tensors.iter().map(|t| t.as_ptr() as u64), None) };
        for window in [0..12, 0..3, 3..9, 5..6, 11..12] {
            let expected: Vec<u8> = (window.start as u8..window.end as u8).collect();
            let mut dst = vec![0xAA; expected.len()];
            memory.gather_into(&window, &mut dst).unwrap();
            assert_eq!(dst, expected, "{window:?}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_gather_leaves_gaps_for_other_memories() {
        let outer = Memory::new(plan(vec![sp(0, 1), sp(2, 3)], 3), Host);
        let middle = Memory::new(
            LoadPlan::new(vec![sp(0, 1)], vec![None], 1, CHUNK_SIZE),
            Host,
        );
        // SAFETY: the byte strings are readable for the whole test.
        unsafe {
            outer.provide(
                [b"A".as_ptr() as u64, b"C".as_ptr() as u64].into_iter(),
                None,
            );
            middle.provide(std::iter::once(b"B".as_ptr() as u64), None);
        }
        let mut dst = *b"???";
        outer.gather_into(&(0..3), &mut dst).unwrap();
        assert_eq!(&dst, b"A?C");
        middle.gather_into(&(0..3), &mut dst).unwrap();
        assert_eq!(&dst, b"ABC");
        let too_short = middle.gather_into(&(0..3), &mut dst[..1]);
        assert!(
            matches!(too_short, Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::InvalidInput)
        );
    }
}
