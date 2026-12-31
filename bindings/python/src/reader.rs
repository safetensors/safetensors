use std::{
    collections::{HashMap, hash_map::Entry},
    fs::File,
    ops::{Bound, Range},
    path::PathBuf,
};

use byte_mover::transfer::{
    Error,
    reader::{self, Device, Read, Request},
};
use pyo3::{
    Bound as PyBound, intern,
    prelude::*,
    sync::OnceLockExt,
    types::{PyBool, PyEllipsis, PyInt, PyList, PySlice, PyTuple},
};
use safetensors::{
    slice::{TensorIndexer, slice_layout},
    tensor::{Metadata, TensorInfo},
};

use crate::{
    SafetensorError, TORCH_MODULE, current_stream, engine, get_module, get_pydtype, os_error,
    parse_indexers, torch_storage_shape,
};

fn failure(e: Error) -> PyErr {
    SafetensorError::new_err(e.to_string())
}

struct Checkpoint {
    metadata: Metadata,
    data_start: usize,
}

/// Read whole tensors and contiguous slices into reusable PyTorch slots.
///
/// Experimental. Available on little-endian Unix. Keep the files unchanged
/// until close. Each tensor name must occur in exactly one file.
/// After fork, open a new Reader in each child process.
///
/// Reader rejects nonempty reads while PyTorch's
/// `allow_mutation_on_saved_tensors()` is active in the process.
///
/// Pass a path or a sequence of paths. The reader starts `threads` host workers
/// and adds as many device workers on first CUDA use. Set `direct=True` to
/// request uncached reads where the filesystem supports them.
#[pyclass(frozen)]
pub struct Reader {
    checkpoints: Vec<Checkpoint>,
    names: HashMap<String, usize>,
    engine: reader::Reader,
}

#[pymethods]
impl Reader {
    #[new]
    #[pyo3(signature = (filenames, *, threads=8, direct=false))]
    fn new(
        py: Python<'_>,
        filenames: &PyBound<'_, PyAny>,
        threads: usize,
        direct: bool,
    ) -> PyResult<Self> {
        if cfg!(target_endian = "big") {
            return Err(SafetensorError::new_err(
                "Reader needs a little-endian host",
            ));
        }
        let paths: Vec<PathBuf> = match filenames.extract::<PathBuf>() {
            Ok(path) => vec![path],
            Err(_) => filenames.extract()?,
        };
        if paths.is_empty() || threads == 0 {
            return Err(SafetensorError::new_err(
                "Reader needs at least one file and one thread",
            ));
        }
        let torch = py.import(intern!(py, "torch"))?;
        TORCH_MODULE.get_or_init_py_attached(py, || torch.unbind());
        py.detach(move || {
            let mut files = Vec::with_capacity(paths.len());
            let mut checkpoints = Vec::with_capacity(paths.len());
            let mut names = HashMap::new();
            for path in paths {
                let mut file = File::open(&path).map_err(|e| os_error(&e, &path))?;
                let (metadata, data_start) = Metadata::read_from_file(&mut file).map_err(|e| {
                    SafetensorError::new_err(format!("invalid header in {}: {e}", path.display()))
                })?;
                for name in metadata.offset_keys() {
                    if names.insert(name.clone(), files.len()).is_some() {
                        return Err(SafetensorError::new_err(format!(
                            "tensor {name} is in more than one file"
                        )));
                    }
                }
                checkpoints.push(Checkpoint {
                    metadata,
                    data_start,
                });
                files.push(file);
            }
            Ok(Self {
                checkpoints,
                names,
                engine: reader::Reader::new(files, threads, direct)?,
            })
        })
    }

    /// Read name[index] into out. None selects the entire tensor. Integers,
    /// positive-step slices, ellipsis and tuples must select contiguous bytes.
    ///
    /// Use a plain contiguous torch.Tensor with matching dtype and shape on
    /// CPU, CUDA or shared MPS storage on Apple silicon. Outputs must have no
    /// reverse or forward gradients, conjugation or negation.
    /// CUDA waits for earlier work on the current stream. Synchronize other
    /// streams and any prior MPS use before submission.
    ///
    /// Supply writable storage. Keep out and all aliases idle and never
    /// resize their storage until wait() succeeds. Dropping the request
    /// leaves the work running. If wait() fails, discard the output.
    #[pyo3(signature = (name, index, out))]
    fn read(
        &self,
        py: Python<'_>,
        name: String,
        index: PyBound<'_, PyAny>,
        out: PyBound<'_, PyAny>,
    ) -> PyResult<ReadRequest> {
        self.read_many(py, vec![(name, index, out)])
    }

    /// Submit a sequence of (name, index, out) triples as one request.
    /// Each output must meet the requirements of read(). Keep output ranges
    /// disjoint within the batch and across active requests. Reader checks
    /// addresses and cannot detect separate mappings of the same file bytes.
    /// Dropping the request leaves the reads running. Call wait() even if
    /// done() is true. If wait() fails, discard every output in the batch.
    fn read_many(
        &self,
        py: Python<'_>,
        reads: Vec<(String, PyBound<'_, PyAny>, PyBound<'_, PyAny>)>,
    ) -> PyResult<ReadRequest> {
        let torch = get_module(py, &TORCH_MODULE)?;
        let tensor = torch.getattr(intern!(py, "Tensor"))?;
        let strided = torch.getattr(intern!(py, "strided"))?;
        let autograd = torch.getattr(intern!(py, "autograd"))?;
        let graph = autograd.getattr(intern!(py, "graph"))?;
        // Raw writes bypass PyTorch's hook that clones saved tensors on mutation.
        if !reads.is_empty()
            && graph
                .getattr(intern!(py, "_allow_mutation_on_saved_tensors_enabled"))?
                .is_truthy()?
        {
            return Err(SafetensorError::new_err(
                "Reader does not support allow_mutation_on_saved_tensors",
            ));
        }

        let forward_ad = autograd.getattr(intern!(py, "forward_ad"))?;
        let mut unpack_dual = forward_ad.getattr(intern!(py, "unpack_dual"))?;
        // Inference mode hides the tangent of an existing dual tensor.
        let dual_level_active = match forward_ad.getattr_opt(intern!(py, "_current_level"))? {
            Some(level) => level.ge(0)?,
            None => true,
        };
        if dual_level_active {
            unpack_dual = torch
                .call_method1(intern!(py, "inference_mode"), (false,))?
                .call1((unpack_dual,))?;
        }
        let mut devices = HashMap::new();
        let mut slots = Vec::with_capacity(reads.len());
        for (name, index, out) in &reads {
            let &file = self.names.get(name).ok_or_else(|| {
                SafetensorError::new_err(format!("no tensor {name} in the files"))
            })?;
            let checkpoint = &self.checkpoints[file];
            let info = checkpoint.metadata.info(name).expect("indexed tensor");
            let (range, shape) = selection(info, index)?;
            let shape = torch_storage_shape(info.dtype, &shape)?;
            let dtype = get_pydtype(torch, info.dtype, false).map_err(|_| {
                SafetensorError::new_err(format!("unsupported dtype {:?}", info.dtype))
            })?;
            if !out.get_type().is(&tensor)
                || out.getattr(intern!(py, "requires_grad"))?.is_truthy()?
                || !unpack_dual
                    .call1((out,))?
                    .getattr(intern!(py, "tangent"))?
                    .is_none()
            {
                return Err(SafetensorError::new_err(
                    "out must be a plain torch.Tensor without gradients",
                ));
            }
            // A fresh view shares storage and avoids instance-level method overrides.
            let view = tensor.call_method1(intern!(py, "detach"), (out,))?;
            if !view.get_type().is(&tensor)
                || !view.getattr(intern!(py, "layout"))?.is(&strided)
                || view.getattr(intern!(py, "is_nested"))?.is_truthy()?
                || view.call_method0(intern!(py, "is_conj"))?.is_truthy()?
                || view.call_method0(intern!(py, "is_neg"))?.is_truthy()?
                || !view
                    .call_method0(intern!(py, "is_contiguous"))?
                    .is_truthy()?
                || !view.getattr(intern!(py, "dtype"))?.is(dtype.bind(py))
                || view
                    .getattr(intern!(py, "shape"))?
                    .extract::<Vec<usize>>()?
                    != shape
                || view.getattr(intern!(py, "nbytes"))?.extract::<usize>()? != range.len()
            {
                return Err(SafetensorError::new_err(format!(
                    "out must be a contiguous {:?} tensor of shape {shape:?} without conjugation or negation for {name}",
                    info.dtype
                )));
            }
            let (addr, device) = destination(py, &view, range.len(), &mut devices)?;
            slots.push(Read {
                file,
                offset: (checkpoint.data_start + info.data_offsets.0 + range.start) as u64,
                len: range.len(),
                addr,
                device,
                owner: (out.clone().unbind(), view.unbind()),
            });
        }
        let batch = self.engine.reserve(slots).map_err(failure)?;
        if !reads.is_empty() {
            let outputs = PyList::new(py, reads.iter().map(|(_, _, out)| out))?;
            graph.call_method1(intern!(py, "increment_version"), (outputs,))?;
        }
        // SAFETY: each view retains the checked contiguous storage and the
        // batch excludes aliases in this Reader. The caller keeps all other
        // aliases idle, including prior device work outside the captured stream.
        let request = unsafe { batch.submit() };
        Ok(ReadRequest { request })
    }

    /// Wait for all accepted requests and release files and worker threads.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.engine.close()).map_err(failure)
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        _exc_type: Py<PyAny>,
        _exc_value: Py<PyAny>,
        _traceback: Py<PyAny>,
    ) -> PyResult<()> {
        self.close(py)
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        let _ = Python::try_attach(|py| self.close(py));
    }
}

// Normalize Python's clamped bounds. A one-element selection is contiguous
// regardless of its step, and an empty one may start at the dimension's end.
fn selection(
    info: &TensorInfo,
    index: &PyBound<'_, PyAny>,
) -> PyResult<(Range<usize>, Vec<usize>)> {
    if index.is_none() {
        return Ok((
            0..info.data_offsets.1 - info.data_offsets.0,
            info.shape.clone(),
        ));
    }
    let basic = |x: &PyBound<'_, PyAny>| {
        x.is_instance_of::<PySlice>()
            || x.is_instance_of::<PyEllipsis>()
            || (x.is_instance_of::<PyInt>() && !x.is_instance_of::<PyBool>())
    };
    if !basic(index)
        && !index
            .cast::<PyTuple>()
            .is_ok_and(|t| t.iter().all(|x| basic(&x)))
    {
        return Err(SafetensorError::new_err("unsupported advanced index"));
    }
    let indices = parse_indexers(index, &info.shape)?;
    if indices.len() > info.shape.len() {
        return Err(SafetensorError::new_err("too many indices"));
    }
    let mut stepped = false;
    let mut slices = Vec::with_capacity(indices.len());
    for (ix, &dim) in indices.into_iter().zip(&info.shape) {
        use Bound::{Excluded, Included, Unbounded};
        match ix {
            TensorIndexer::Select(_) => slices.push(vec![ix]),
            TensorIndexer::Narrow(left, right, step) => {
                let start = match left {
                    Included(n) => n.min(dim),
                    Unbounded => 0,
                    _ => unreachable!(),
                };
                let stop = match right {
                    Excluded(n) => n.min(dim),
                    Unbounded => dim,
                    _ => unreachable!(),
                };
                let len = stop.saturating_sub(start).div_ceil(step.get());
                stepped |= step.get() != 1 && len > 1;
                slices.push(if len == 0 {
                    vec![]
                } else {
                    vec![(start..start + len).into()]
                });
            }
        }
    }
    let layout = slice_layout(info.dtype, &info.shape, &slices)
        .map_err(|e| SafetensorError::new_err(format!("invalid index: {e}")))?;
    if (stepped && !layout.is_empty()) || layout.len() != layout.read.len() {
        return Err(SafetensorError::new_err(
            "selection is not contiguous in the file",
        ));
    }
    Ok((layout.read, layout.shape))
}

fn destination(
    py: Python<'_>,
    view: &PyBound<'_, PyAny>,
    len: usize,
    devices: &mut HashMap<i32, Device>,
) -> PyResult<(usize, Option<Device>)> {
    let device = view.getattr(intern!(py, "device"))?;
    let kind: String = device.getattr(intern!(py, "type"))?.extract()?;
    let target = match kind.as_str() {
        "cpu" => None,
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        "mps" => None,
        "cuda" => {
            let id = device.getattr(intern!(py, "index"))?.extract::<i32>()?;
            if let Entry::Vacant(entry) = devices.entry(id) {
                let (_, stream) = current_stream(py, id)?;
                entry.insert(
                    py.detach(|| engine::reader_device(id, stream))
                        .map_err(failure)?,
                );
            }
            Some(devices[&id].clone())
        }
        _ => {
            return Err(SafetensorError::new_err(format!(
                "unsupported device {kind}"
            )));
        }
    };
    if len == 0 {
        return Ok((0, target));
    }
    let storage = view.call_method0(intern!(py, "untyped_storage"))?;
    let item = view
        .call_method0(intern!(py, "element_size"))?
        .extract::<usize>()?;
    let offset = view
        .call_method0(intern!(py, "storage_offset"))?
        .extract::<usize>()?;
    let size = storage
        .call_method0(intern!(py, "nbytes"))?
        .extract::<usize>()?;
    let offset = offset
        .checked_mul(item)
        .filter(|&n| n <= size && len <= size - n)
        .ok_or_else(|| SafetensorError::new_err("out exceeds its storage"))?;
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if kind == "mps" {
        let buffer = storage.call_method0(intern!(py, "data_ptr"))?.extract()?;
        // SAFETY: the live MPS storage of this PyTorch view owns its MTLBuffer.
        let addr = unsafe { crate::metal::host_address(buffer, offset, len) }
            .ok_or_else(|| SafetensorError::new_err("MPS requires host-writable shared storage"))?;
        return Ok((addr, target));
    }
    let base = storage
        .call_method0(intern!(py, "data_ptr"))?
        .extract::<usize>()?;
    let addr = view
        .call_method0(intern!(py, "data_ptr"))?
        .extract::<usize>()?;
    if base == 0 || base.checked_add(offset) != Some(addr) {
        return Err(SafetensorError::new_err("invalid tensor storage"));
    }
    Ok((addr, target))
}

/// One batch of reads, including its result after Reader.close().
#[pyclass(frozen)]
pub struct ReadRequest {
    request: Request,
}

#[pymethods]
impl ReadRequest {
    /// Wait for the batch and raise SafetensorError on failure. May be repeated.
    /// If wait() fails, discard all outputs in this request. The first error
    /// does not tell you which other copies completed.
    fn wait(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.request.wait()).map_err(failure)
    }

    /// Return whether wait() can now return or raise without waiting.
    fn done(&self) -> bool {
        self.request.done()
    }
}
