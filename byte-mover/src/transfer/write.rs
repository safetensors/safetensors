use std::{io, ops::Range, path::Path, sync::Arc};

use super::{
    CHUNK_SIZE, Error, Source, Staged, file,
    pool::{Slab, SlabPool},
    write_file,
};
use crate::DIRECT_ALIGN;

const THREADS: usize = 16;

/// One contiguous part of the file. The caller defines the device input type.
pub enum Region<'a, D> {
    /// Bytes the writer can read directly.
    Host(&'a [u8]),
    /// The device callback copies these bytes into a slab.
    Device { input: D, len: usize },
}

/// The part of a device input needed in one slab.
pub struct DeviceCopy<'a, D> {
    /// The original device input.
    pub input: &'a D,
    /// First byte to read in the input.
    pub offset: usize,
    /// The range to fill within this slab.
    pub dst: Range<usize>,
}

struct Regions<'a, D, F> {
    parts: Vec<(Range<usize>, Region<'a, D>)>,
    gather: F,
}

impl<D, F> Source for Regions<'_, D, F>
where
    D: Send + Sync,
    F: Fn(Slab, &[DeviceCopy<'_, D>]) -> Result<Slab, Error> + Send + Sync,
{
    fn fill(&self, file: Range<u64>, mut slab: Slab) -> Result<Staged, Error> {
        let chunk = file.start as usize..file.end as usize;
        if chunk.len() > slab.len() {
            return Err(Error::Io(io::ErrorKind::InvalidInput.into()));
        }
        let first = self.parts.partition_point(|(r, _)| r.end <= chunk.start);
        let mut copies = Vec::new();
        for (range, part) in &self.parts[first..] {
            if range.start >= chunk.end {
                break;
            }
            let start = range.start.max(chunk.start);
            let end = range.end.min(chunk.end);
            let offset = start - range.start;
            let dst = start - chunk.start..end - chunk.start;
            match part {
                Region::Host(bytes) => slab[dst].copy_from_slice(&bytes[offset..end - range.start]),
                Region::Device { input, .. } => copies.push(DeviceCopy { input, offset, dst }),
            }
        }
        if !copies.is_empty() {
            slab = (self.gather)(slab, &copies)?;
        }
        Ok(Staged::new(slab, 0, file))
    }
}

/// Writes host buffers in file order with the replacement and retry policy
/// of [`write_file`]. The buffers stay borrowed through all attempts.
/// A refused `writev` can trigger a retry only before the first byte
/// is written. Direct I/O probes the entire last chunk instead.
pub fn write<'a>(
    path: &Path,
    buffers: impl IntoIterator<Item = &'a [u8]>,
    direct: Option<bool>,
) -> Result<(), Error> {
    write_with_devices(
        path,
        buffers.into_iter().map(Region::<()>::Host),
        direct,
        None,
        |_, _| unreachable!("host buffers only"),
    )
}

/// Writes host and device inputs in file order. Supply a device-compatible
/// pool when needed. Buffered writes of host inputs need no slabs.
///
/// For each chunk, `gather` receives all device copies and owns the slab
/// until it can confirm completion. If completion is unknown, retire the slab
/// and retain any inputs that may still be in use.
pub fn write_with_devices<'a, D, F>(
    path: &Path,
    regions: impl IntoIterator<Item = Region<'a, D>>,
    direct: Option<bool>,
    pool: Option<Arc<SlabPool>>,
    gather: F,
) -> Result<(), Error>
where
    D: Send + Sync + 'a,
    F: Fn(Slab, &[DeviceCopy<'_, D>]) -> Result<Slab, Error> + Send + Sync,
{
    let mut parts = Vec::new();
    let mut size = 0usize;
    for region in regions {
        let len = match &region {
            Region::Host(bytes) => bytes.len(),
            Region::Device { len, .. } => *len,
        };
        if len == 0 {
            continue;
        }
        let end = size
            .checked_add(len)
            .filter(|&end| end as u64 <= i64::MAX as u64)
            .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))?;
        parts.push((size..end, region));
        size = end;
    }
    if !file::direct_write(size as u64, direct) {
        let host = parts.iter().filter_map(|(_, part)| match part {
            Region::Host(bytes) => Some(*bytes),
            Region::Device { .. } => None,
        });
        if host.clone().count() == parts.len() {
            return file::write_buffered(path, size as u64, host);
        }
    }
    let pool = pool.unwrap_or_else(|| {
        let chunks = size.div_ceil(CHUNK_SIZE.get());
        let workers = chunks.saturating_sub(1).clamp(1, THREADS);
        let slab_size = size
            .clamp(DIRECT_ALIGN, CHUNK_SIZE.get())
            .next_multiple_of(DIRECT_ALIGN);
        SlabPool::host(workers, slab_size)
    });
    write_file(
        path,
        size as u64,
        &Regions { parts, gather },
        &pool,
        THREADS,
        direct,
    )
}
