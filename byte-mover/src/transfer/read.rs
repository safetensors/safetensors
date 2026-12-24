//! Parallel reads into caller-owned host memory.

use std::{fs::File, ops::Range, sync::Arc};

use super::{
    CHUNK_SIZE, Error, FileSource, Plan,
    memory::{Host, LoadPlan, Memory, Span},
    pool::{SLAB_SIZE, SlabPool},
    transfer,
};

/// Reads byte ranges relative to `offset` in `file` into host memory.
/// Adjacent ranges share reads. The workers finish before this returns,
/// including on error, when the destinations may be partially written.
///
/// # Panics
///
/// The ranges must be sorted, disjoint and fit in `usize` after adding `offset`.
///
/// # Safety
///
/// Each nonempty range must have an exclusive, writable destination of
/// its length for the entire call. The destinations may be uninitialized
/// and must not overlap.
pub unsafe fn read(
    file: Arc<File>,
    offset: usize,
    ranges: &[(Range<usize>, u64)],
    threads: usize,
) -> Result<(), Error> {
    let (spans, addrs): (Vec<Span>, Vec<u64>) = ranges
        .iter()
        .map(|(r, addr)| {
            let span = Span {
                start: r.start,
                end: r.end,
            };
            (span, *addr)
        })
        .unzip();
    let plan = LoadPlan::new(spans, vec![None; addrs.len()], offset, CHUNK_SIZE);
    if plan.chunk_count() == 0 {
        return Ok(());
    }
    let memory = Memory::new(plan, Host);
    // SAFETY: the caller vouches for the addresses
    unsafe { memory.provide(addrs.into_iter(), None) };
    let chunks = memory.chunks();
    let slabs = threads.min(chunks.len()).max(1);
    let pool = SlabPool::host(slabs, SLAB_SIZE);
    let source = FileSource::new(file, None, pool.aligned());
    transfer(Plan::new(chunks), &source, &memory, &pool, threads)
}
