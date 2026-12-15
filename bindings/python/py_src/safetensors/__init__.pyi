# Generated content — partially. The structure and docstrings are produced by
# `python stub.py`. The following are hand-edited additions that must be
# re-applied after each regeneration:
#   - module-level imports (`os`, `typing`)
#   - `__version__: str`
#   - type annotations on `TensorSpec` / `serialize` / `serialize_file`
#   - the `prefetch` method on `safe_open` and the `PrefetchLoader` class
#   - the `PrefetchPlan` alias and the `TensorMeta` / `PySafeSlice` / `Reader` classes
#
# TODO: once we upgrade pyo3 to >= 0.28, replace `stub.py` with a dedicated
# `tools/stub-gen` binary using `pyo3-introspection`,
# mirroring how `huggingface/tokenizers` does it (see PR #1928).
# That generator emits typed stubs directly from Rust
# signatures — no hand-editing, no drift.
import os
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

PrefetchPlan = Dict[str, Optional[Any]]

__version__: str

@staticmethod
def deserialize(bytes):
    """
    Opens a safetensors lazily and returns tensors as asked

    Args:
        data (`bytes`):
            The byte content of a file

    Returns:
        (`List[str, Dict[str, Dict[str, any]]]`):
            The deserialized content is like:
                [("tensor_name", {"shape": [2, 3], "dtype": "F32", "data": b"\0\0.." }), (...)]
    """
    pass

@staticmethod
def serialize(
    tensor_dict: Dict[str, TensorSpec],
    metadata: Optional[Dict[str, str]] = None,
) -> bytes:
    """
    Serializes raw data.

    Args:
        tensor_dict (`Dict[str, TensorSpec]`):
            Mapping of tensor name to its `TensorSpec`, e.g.:
                {"tensor_name": TensorSpec(dtype="float32", shape=[2, 3], data=array)}
        metadata (`Dict[str, str]`, *optional*):
            The optional purely text annotations

    Returns:
        (`bytes`):
            The serialized content.
    """
    pass

@staticmethod
def serialize_file(
    tensor_dict: Dict[str, TensorSpec],
    filename: Union[str, "os.PathLike[str]"],
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    """
    Serializes raw data into file.

    Args:
        tensor_dict (`Dict[str, TensorSpec]`):
            Mapping of tensor name to its `TensorSpec`, e.g.:
                {"tensor_name": TensorSpec(dtype="float32", shape=[2, 3], data=array)}
        filename (`str`, or `os.PathLike`):
            The name of the file to write into.
        metadata (`Dict[str, str]`, *optional*):
            The optional purely text annotations

    Returns:
        (`NoneType`):
            On success return None
    """
    pass

class TensorSpec:
    """
    Describes a single tensor passed to [`serialize`] / [`serialize_file`].

    Constructed from Python as `TensorSpec(dtype, shape, data)`.
    The dtype string is validated at construction; an unknown dtype raises
    immediately rather than failing further inside the serializer.

    `shape` is the logical (header) shape — the number of elements along each
    axis as recorded in the safetensors header. For packed dtypes like
    `float4_e2m1fn_x2` (two F4 values per byte), callers may pass the storage
    shape reported by their framework (e.g. `torch.Size`); the constructor
    transparently doubles the last dimension so `spec.shape` always reflects
    the logical element count.

    `data` is an object exposing the tensor's bytes through the buffer protocol
    (e.g. a numpy array, `bytes` or a `memoryview`): C-contiguous, in
    little-endian order, as many bytes as `dtype` and `shape` take. The spec
    holds the buffer, which keeps the memory alive until the spec is dropped.
    """
    def __init__(
        self,
        *,
        dtype: str,
        shape: Sequence[int],
        data: Any,
    ) -> None:
        pass

    @property
    def data_len(self) -> int:
        """
        The length of the tensor's buffer in bytes.
        """
        pass

    @property
    def dtype(self) -> str:
        """
        The tensor's dtype as its safetensors format code (e.g. `"F32"`, `"BF16"`,
        `"F8_E5M2FNUZ"`). This is the identifier written into the safetensors
        header, not the Python constructor-style name (`"float32"` etc.).
        """
        pass

    @property
    def shape(self) -> List[int]:
        """
        The tensor's logical shape — the element-count shape recorded in the
        safetensors header. For packed dtypes like `float4_e2m1fn_x2`, this is
        the last-dim-doubled version of whatever was passed to the constructor.
        """
        pass

class TensorMeta:
    """A tensor's header entry, as written in the file. No data is read to build it."""

    dtype: str
    """safetensors dtype name, e.g. `"F32"`"""
    shape: List[int]
    data_offsets: Tuple[int, int]
    """`(start, end)` of the tensor's bytes within the data section"""

class PySafeSlice:
    """Lazy view of one tensor returned by `safe_open.get_slice`: reads only the
    bytes an indexing expression asks for at indexation time (hence "lazy view")."""

    def get_shape(self) -> List[int]:
        pass
    def get_dtype(self) -> str:
        pass
    def __getitem__(self, index: Any) -> Any:
        pass

class PrefetchLoader:
    """
    The tensors of one file loading to a CUDA device in the background, returned by
    `safe_open.prefetch`. Each tensor is handed out once, by `take` or by iterating, as a
    tensor torch allocated on the CUDA stream current at `prefetch`, so torch accounts for it and
    frees it when dropped; tensors not taken are released at `close`.

    Tensors are ready on any stream when handed out. Their memory is kept for the stream current
    at hand-out too; reading one on yet another stream needs `record_stream`, as for any torch
    tensor.
    """

    def names(self) -> List[str]:
        """The names this loader hands out, in file order."""
        pass
    def __len__(self) -> int:
        pass
    def take(self, name: str) -> Any:
        """
        Takes `name`'s tensor, waiting if its bytes have not landed yet. Each tensor can be
        taken once, by `take` or by iterating the loader; asking again raises. A tensor
        planned as a slice comes back as that slice.
        """
        pass
    def __iter__(self) -> Iterator[Tuple[str, Any]]:
        """`(name, tensor)` pairs as their bytes land (unspecified order); tensors already taken are skipped."""
        pass
    def close(self) -> None:
        """Stops the background load and releases every tensor not taken yet; tensors already handed out keep their memory."""
        pass
    def __enter__(self) -> "PrefetchLoader":
        pass
    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        pass

class Reader:
    """
    Reads byte ranges of files into memory the caller owns, in parallel and without the GIL.

    Each job is a `(path, offset, nbytes, dest)` tuple, or a `NamedTuple` with those fields:
    `nbytes` bytes at byte `offset` of the file at `path` are copied to the address `dest`, such
    as a tensor's `data_ptr()`. Files are opened on first use and kept open.

    Reads bypass the OS page cache where the platform allows it (`O_DIRECT` on Linux,
    `FILE_FLAG_NO_BUFFERING` on Windows, `F_NOCACHE` on macOS), falling back to cached reads
    where the filesystem refuses them.

    Args:
        threads (`int`, *optional*, defaults to `8`):
            Worker threads, besides the calling thread which reads too.
        direct (`bool`, *optional*, defaults to `True`):
            Whether to bypass the page cache.
    """

    def __init__(self, threads: int = 8, direct: bool = True) -> None:
        pass
    def read_into(self, jobs: Sequence[Tuple[Union[str, "os.PathLike[str]"], int, int, int]]) -> None:
        """
        Copies each job's bytes to its destination and returns once all landed. The GIL is
        released while reading, and several threads may call this at once. Each destination must
        be writable, must not overlap another, and must stay alive until the call returns.

        Raises `OSError` when a file cannot be opened or read, or ends before a range does;
        destinations may then hold partial data.
        """
        pass
    @property
    def read_bytes(self) -> int:
        """Bytes read by the calls that succeeded."""
        pass
    @property
    def read_calls(self) -> int:
        """Calls of `read_into` that succeeded."""
        pass
    @property
    def threads(self) -> int:
        """Worker threads, besides the calling thread."""
        pass
    @property
    def direct(self) -> bool:
        """Whether reads bypass the page cache where the filesystem allows it."""
        pass

class safe_open:
    """
    Opens a safetensors lazily and returns tensors as asked

    Args:
        filename (`str`, or `os.PathLike`):
            The filename to open

        framework (`str`):
            The framework you want you tensors in. Supported values:
            `pt`, `tf`, `flax`, `numpy`.

        device (`str`, defaults to `"cpu"`):
            The device on which you want the tensors.

        backend (`str`, *keyword-only*, defaults to `"mmap"`):
            Storage backend used to serve tensor bytes. `"mmap"` (the default)
            memory-maps the file; `"pread"` reads tensor bytes with `pread(2)`.
            On Apple-silicon MPS, prefer `"pread"`: it reads straight into the
            shared `MTLBuffer` (1x model memory, no page-cache duplication) and
            loads a full model several times faster than `"mmap"`.
    """
    def __init__(
        self,
        filename,
        framework,
        device=...,
        *,
        backend: str = "mmap",
    ):
        pass

    def prefetch(
        self,
        plan: Optional[PrefetchPlan] = None,
        *,
        device: Optional[Union[str, int]] = None,
        threads: int = 16,
        direct: Optional[bool] = None,
    ) -> "PrefetchLoader":
        """
        Start loading the file's tensors to a CUDA device in the background.

        Returns a `PrefetchLoader` that hands each tensor out once, by `take(name)` or by
        iterating it as `(name, tensor)` pairs in readiness order, as tensors torch allocates
        as the load advances, at most about 1 GiB ahead of the reads. The handle itself is
        unchanged: its header queries and `get_slice` keep working, and several loaders can be
        started from one handle (for instance one per device). Requires `framework="pt"`; works
        with either backend. Each loader runs `threads` reader threads; all loaders in the
        process share one pinned staging pool.

        Tensors are allocated on the CUDA stream current at the call, and their copies
        wait for the work queued on that stream when they are allocated. To load
        independently of that work, call `prefetch` under a side stream
        (`with torch.cuda.stream(side):`); torch then keeps a separate cache for it.

        Args:
            plan (`Dict[str, Optional[Any]]`, *optional*):
                Which tensors to load, and which part of each: keys are tensor
                names, values `None` for the whole tensor or any index `get_slice`
                takes (an int, a slice, `...`, or a tuple of those). In a tuple, a
                dimension's entry can also be a list of ints and slices, kept in
                order along that dimension (e.g. the two halves of a fused
                projection); an int in a list keeps its dimension, as in numpy.
                Tensors absent from the plan are not loaded by this loader.
                `None` (the default) loads every tensor whole.
            device (`str` or `int`, *optional*):
                The CUDA device to load to; defaults to the handle's `device`.
            threads (`int`, defaults to 16):
                Reader threads for this loader.
            direct (`bool`, *optional*):
                Whether to read the file directly from the disk, bypassing the page
                cache. Direct reads are faster on fast disks but leave the file
                uncached for later loads. `None` (the default) reads the parts already
                cached from the cache and the rest directly; `True` reads everything
                directly; `False` reads everything through the cache. Filesystems that
                do not support direct reads always go through the cache.

        Raises if a planned tensor has a dtype the installed torch cannot represent
        (F6, F8_E8M0 before torch 2.7, F4 before 2.8), if a slice has a step other
        than 1, if the entries of a dimension overlap or are out of order, if a part
        is too fragmented to load, or if torch can't allocate the first 1 GiB.
        A later allocation failure ends the load: `take` and iteration raise, and the
        tensors not taken are released at once; after any other failure they are
        released at `close`.
        """
        pass

    def __enter__(self):
        """
        Start the context manager
        """
        pass

    def __exit__(self, _exc_type, _exc_value, _traceback):
        """
        Exits the context manager
        """
        pass

    def get_slice(self, name: str) -> PySafeSlice:
        """
        Returns a full slice view object

        Args:
            name (`str`):
                The name of the tensor you want

        Returns:
            (`PySafeSlice`):
                A dummy object you can slice into to get a real tensor
        Example:
        ```python
        from safetensors import safe_open

        with safe_open("model.safetensors", framework="pt", device=0) as f:
            tensor_part = f.get_slice("embedding")[:, ::8]

        ```
        """
        pass

    def get_tensor(self, name):
        """
        Returns a full tensor

        Args:
            name (`str`):
                The name of the tensor you want

        Returns:
            (`Tensor`):
                The tensor in the framework you opened the file for.

        Example:
        ```python
        from safetensors import safe_open

        with safe_open("model.safetensors", framework="pt", device=0) as f:
            tensor = f.get_tensor("embedding")

        ```
        """
        pass

    def get_tensors(self):
        """
        Returns every tensor in the file as a dict keyed by name.

        Equivalent to iterating `offset_keys()` and calling `get_tensor` on
        each, but specific `framework` + `device` combinations take an internal
        fast path. On Apple-silicon MPS with PyTorch and the `"pread"` backend,
        it bulk-allocates shared `MTLBuffer`s, fills them with parallel
        `pread(2)`, and hands them to torch via DLPack with no extra copy. On a
        CUDA device with PyTorch, it loads through `prefetch`.

        Returns:
            (`Dict[str, Tensor]`):
                A dict of all tensors in the file.

        Example:
        ```python
        from safetensors import safe_open

        with safe_open("model.safetensors", framework="pt", device="mps", backend="pread") as f:
            state_dict = f.get_tensors()

        ```
        """
        pass

    def get_tensor_meta(self, name: str) -> TensorMeta:
        """
        Returns a tensor's header entry without reading any data. Works on
        every backend.

        Args:
            name (`str`):
                The name of the tensor
        """
        pass
    def keys(self):
        """
        Returns the names of the tensors in the file.

        Returns:
            (`List[str]`):
                The name of the tensors contained in that file
        """
        pass

    def metadata(self):
        """
        Return the special non tensor information in the header

        Returns:
            (`Dict[str, str]`):
                The freeform metadata.
        """
        pass

    def offset_keys(self):
        """
        Returns the names of the tensors in the file, ordered by offset.

        Returns:
            (`List[str]`):
                The name of the tensors contained in that file
        """
        pass

class SafetensorError(Exception):
    """
    Custom Python Exception for Safetensor errors.
    """
    def add_note(self, object, /):
        """
        Exception.add_note(note) --
            add a note to the exception
        """
        pass

    def with_traceback(self, object, /):
        """
        Exception.with_traceback(tb) --
            set self.__traceback__ to tb and return self.
        """
        pass
