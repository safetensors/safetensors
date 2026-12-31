import os as _os
import sys as _sys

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

if _os.name == "posix" and _sys.byteorder == "little":
    from ._safetensors_rust import Reader, ReadRequest  # noqa: F401
