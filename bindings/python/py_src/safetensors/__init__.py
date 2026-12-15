# Re-export this
from ._safetensors_rust import (  # noqa: F401
    FileLayout,
    PrefetchLoader,
    PySafeSlice,
    SafetensorError,
    TensorMeta,
    TensorSpec,
    __version__,
    deserialize,
    safe_open,
    _safe_open_handle,
    serialize,
    serialize_file,
)

from ._safetensors_rust import ReadRequest, Reader  # noqa: F401
