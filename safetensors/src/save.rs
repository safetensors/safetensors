use std::{collections::HashMap, fmt::Display, io, path::Path};

use byte_mover::transfer;

use crate::{
    SafeTensorError, View,
    tensor::{FileLayout, prepare},
};

/// Saves all tensors in one file on Linux with the `byte-mover` feature.
///
/// The returned layout has the same header and data-relative offsets as
/// [`crate::serialize`]. Each [`View::data`] is read once. Owned buffers stay
/// in memory until the write finishes, including any sequential retry.
/// The writer uses the page cache at every file size so it can stream the
/// input buffers without copying them into aligned staging buffers.
///
/// Tensor names must be unique. The name `__metadata__` is reserved.
/// Invalid inputs fail before any file is created. An existing destination
/// is replaced only after the new file is complete.
///
/// ```no_run
/// use std::path::Path;
/// use safetensors::{Dtype, SafeTensorError, save_file, tensor::TensorView};
///
/// # fn main() -> Result<(), SafeTensorError> {
/// let weights = TensorView::new(Dtype::U8, vec![2], &[1, 2])?;
/// let layout = save_file([("weights", weights)], None, Path::new("weights.safetensors"))?;
/// assert_eq!(layout.tensors[0].1, 0..2);
/// # Ok(())
/// # }
/// ```
pub fn save_file<S, V, I>(
    data: I,
    data_info: Option<HashMap<String, String>>,
    filename: &Path,
) -> Result<FileLayout, SafeTensorError>
where
    S: AsRef<str> + Ord + Display,
    V: View,
    I: IntoIterator<Item = (S, V)>,
{
    let (prepared, views) = prepare(data, data_info)?;
    let layout = prepared.layout();
    if layout
        .tensors
        .iter()
        .any(|(name, _)| name == "__metadata__")
    {
        return Err(SafeTensorError::TensorInvalidInfo);
    }
    layout
        .data_len
        .checked_add(layout.header.len())
        .ok_or(SafeTensorError::ValidationOverflow)?;
    let mut buffers = Vec::with_capacity(views.len());
    for (view, (_, range)) in views.iter().zip(&layout.tensors) {
        let bytes = view.data();
        if bytes.len() != range.len() {
            return Err(SafeTensorError::InvalidTensorView(
                view.dtype(),
                view.shape().to_vec(),
                bytes.len(),
            ));
        }
        buffers.push(bytes);
    }
    let regions =
        std::iter::once(layout.header.as_slice()).chain(buffers.iter().map(AsRef::as_ref));
    transfer::write(filename, regions, Some(false)).map_err(|err| match err {
        transfer::Error::Io(err) => err,
        err => io::Error::other(err),
    })?;
    Ok(layout)
}
