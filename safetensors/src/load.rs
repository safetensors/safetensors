use std::{fs::File, io, ops::Range, os::unix::fs::FileExt, path::Path, sync::Arc};

use byte_mover::transfer;

use crate::{
    SafeTensorError,
    slice::{InvalidSlice, slice_byte_ranges},
    tensor::Metadata,
};

// Match the CPU bulk reader in bindings/python/src/lib.rs.
const PARALLEL_READ_MIN: usize = 2 << 20;
const MAX_READ_THREADS: usize = 16;

fn use_parallel_read(
    data_len: usize,
    tensors_only: bool,
    ranges: &[(Range<usize>, &mut [u8])],
) -> bool {
    // As in Python's get_tensors, only a full read uses the threshold.
    // The validated ranges are disjoint, so equal lengths imply full coverage.
    tensors_only
        && data_len > PARALLEL_READ_MIN
        && ranges.iter().map(|(range, _)| range.len()).sum::<usize>() == data_len
}

/// A selection and an exact-size destination for [`SafeTensorFile::load_into`].
pub enum LoadRequest<'a> {
    /// A whole tensor, including a scalar or an empty tensor.
    Tensor(&'a str, &'a mut [u8]),
    /// A half-open range on the first axis, including all trailing dimensions.
    Rows(&'a str, Range<usize>, &'a mut [u8]),
}

impl<'a> LoadRequest<'a> {
    fn resolve(self, metadata: &Metadata) -> Result<(Range<usize>, &'a mut [u8]), SafeTensorError> {
        let (name, rows, dst) = match self {
            Self::Tensor(name, dst) => (name, None, dst),
            Self::Rows(name, rows, dst) => (name, Some(rows), dst),
        };
        let info = metadata
            .info(name)
            .ok_or_else(|| SafeTensorError::TensorNotFound(name.to_owned()))?;
        let (start, end) = info.data_offsets;
        let range = if let Some(rows) = rows {
            if rows.start > rows.end {
                return Err(invalid_input(format!(
                    "reversed rows {rows:?} for tensor `{name}`"
                )));
            }
            let (spans, _) = slice_byte_ranges(info.dtype, &info.shape, &[rows.into()]).map_err(
                |err| match err {
                    InvalidSlice::MisalignedSlice => SafeTensorError::MisalignedSlice,
                    err => invalid_input(format!("cannot select rows of tensor `{name}`: {err}")),
                },
            )?;
            // Slicing only the first axis gives at most one contiguous span.
            match spans.as_slice() {
                [] => start..start,
                &[(lo, hi)] if lo <= hi && hi <= end - start => start + lo..start + hi,
                _ => return Err(SafeTensorError::TensorInvalidInfo),
            }
        } else {
            start..end
        };
        if dst.len() != range.len() {
            return Err(invalid_input(format!(
                "selection of tensor `{name}` requires {} bytes, got {}",
                range.len(),
                dst.len(),
            )));
        }
        Ok((range, dst))
    }
}

/// A file with validated metadata, available on Unix with the `byte-mover` feature.
///
/// Keep the file contents unchanged while reading.
pub struct SafeTensorFile {
    file: Arc<File>,
    metadata: Metadata,
    data_offset: usize,
}

impl SafeTensorFile {
    /// Opens a file and reads only its header. Subsequent reads use the same file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SafeTensorError> {
        let mut file = File::open(path)?;
        let (metadata, data_offset) = Metadata::read_from_file(&mut file)?;
        Ok(Self {
            file: Arc::new(file),
            metadata,
            data_offset,
        })
    }

    /// The metadata read when the file was opened.
    pub fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// Reads raw tensor bytes into caller-owned buffers.
    /// Values retain their on-disk dtype and little-endian representation.
    /// The threaded transfer path is used only when whole tensors cover the
    /// entire data section and it exceeds 2 MiB. Subsets and batches with
    /// row selections are read sequentially in file order.
    ///
    /// Requests may be in any order. They must select disjoint, byte-aligned
    /// ranges and provide exactly the selected number of bytes. All requests
    /// are validated before any destination is written. An I/O failure can
    /// leave partial results. All writes finish before this method returns.
    ///
    /// ```no_run
    /// use safetensors::{LoadRequest, SafeTensorFile, SafeTensorError};
    ///
    /// # fn main() -> Result<(), SafeTensorError> {
    /// let file = SafeTensorFile::open("model.safetensors")?;
    /// // A four-element F32 bias and two rows of a [4, 8] F32 matrix.
    /// let mut bias = [0; 16];
    /// let mut rows = [0; 64];
    /// file.load_into([
    ///     LoadRequest::Tensor("bias", &mut bias),
    ///     LoadRequest::Rows("weight", 1..3, &mut rows),
    /// ])?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn load_into<'a>(
        &self,
        requests: impl IntoIterator<Item = LoadRequest<'a>>,
    ) -> Result<(), SafeTensorError> {
        let mut ranges = Vec::new();
        let mut tensors_only = true;
        for request in requests {
            tensors_only &= matches!(request, LoadRequest::Tensor(..));
            let (range, dst) = request.resolve(&self.metadata)?;
            if !range.is_empty() {
                ranges.push((range, dst));
            }
        }
        ranges.sort_unstable_by_key(|(range, _)| range.start);
        for ((left, _), (right, _)) in ranges.iter().zip(ranges.iter().skip(1)) {
            if left.end > right.start {
                return Err(invalid_input(format!(
                    "overlapping selections {left:?} and {right:?}"
                )));
            }
        }

        if !use_parallel_read(self.metadata.data_len(), tensors_only, &ranges) {
            for (range, dst) in ranges {
                self.file
                    .read_exact_at(dst, (self.data_offset + range.start) as u64)?;
            }
            return Ok(());
        }

        let ranges: Vec<_> = ranges
            .into_iter()
            .map(|(range, dst)| (range, dst.as_mut_ptr() as u64))
            .collect();
        // SAFETY: The exclusive borrows last through the synchronous transfer.
        // Each range matches its destination length, is within the validated
        // data section, and is disjoint from the other sorted ranges.
        let result = unsafe {
            transfer::read(
                self.file.clone(),
                self.data_offset,
                &ranges,
                MAX_READ_THREADS,
            )
        };
        result.map_err(|err| match err {
            transfer::Error::Io(err) => err.into(),
            err => io::Error::other(err.to_string()).into(),
        })
    }
}

fn invalid_input(message: String) -> SafeTensorError {
    io::Error::new(io::ErrorKind::InvalidInput, message).into()
}

#[cfg(test)]
mod tests {
    use super::use_parallel_read;

    #[test]
    fn only_full_tensor_reads_use_the_parallel_threshold() {
        const LIMIT: usize = 2 * 1024 * 1024;
        let mut data = vec![0; LIMIT + 1];
        let (first, last) = data.split_at_mut(LIMIT);
        let ranges = [(0..LIMIT, first), (LIMIT..LIMIT + 1, last)];

        assert!(!use_parallel_read(LIMIT, true, &ranges[..1]));
        assert!(use_parallel_read(LIMIT + 1, true, &ranges));
        assert!(!use_parallel_read(LIMIT + 2, true, &ranges));
        assert!(!use_parallel_read(LIMIT + 1, false, &ranges));
        assert!(!use_parallel_read(LIMIT + 1, true, &ranges[1..]));
    }
}
