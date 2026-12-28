import errno
import importlib
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
import torch

from safetensors import (
    SafetensorError,
    TensorSpec,
    deserialize,
    file_layout,
    safe_open,
    serialize,
    serialize_file,
)
from safetensors.numpy import load, load_file, save, save_file
from safetensors.torch import _find_shared_tensors
from safetensors.torch import load_file as load_file_pt
from safetensors.torch import save_file as save_file_pt
from safetensors.torch import storage_ptr, storage_size


def test_safetensor_error_module_is_importable():
    importlib.import_module(SafetensorError.__module__)


class TestCase(unittest.TestCase):
    def test_serialization(self):
        data = np.zeros((2, 2), dtype=np.int32)
        out = save({"test": data})

        self.assertEqual(
            out,
            b'@\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"I32","shape":[2,2],"data_offsets":[0,16]}}   '
            b" \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        )

        save_file({"test": data}, "serialization.safetensors")
        out = open("serialization.safetensors", "rb").read()
        self.assertEqual(
            out,
            b'@\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"I32","shape":[2,2],"data_offsets":[0,16]}}   '
            b" \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        )

        data[1, 1] = 1
        out = save({"test": data})

        self.assertEqual(
            out,
            b'@\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"I32","shape":[2,2],"data_offsets":[0,16]}}   '
            b" \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00",
        )
        save_file({"test": data}, "serialization.safetensors")
        out = open("serialization.safetensors", "rb").read()
        self.assertEqual(
            out,
            b'@\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"I32","shape":[2,2],"data_offsets":[0,16]}}   '
            b" \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00\x00\x00",
        )

    def test_deserialization(self):
        serialized = b"""<\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"I32","shape":[2,2],"data_offsets":[0,16]}}\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"""

        out = load(serialized)
        self.assertEqual(list(out.keys()), ["test"])
        np.testing.assert_array_equal(out["test"], np.zeros((2, 2), dtype=np.int32))

    def test_deserialization_metadata(self):
        serialized = (
            b'f\x00\x00\x00\x00\x00\x00\x00{"__metadata__":{"framework":"pt"},"test1":{"dtype":"I32","shape":[2,2],"data_offsets":[0,16]}}'
            b"       \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"
        )

        with tempfile.NamedTemporaryFile() as f:
            f.write(serialized)
            f.seek(0)

            with safe_open(f.name, framework="np") as g:
                self.assertEqual(g.metadata(), {"framework": "pt"})

    def test_serialization_order_invariant(self):
        data = np.zeros((2, 2), dtype=np.int32)
        out1 = save({"test1": data, "test2": data})
        out2 = save({"test2": data, "test1": data})
        self.assertEqual(out1, out2)

    def test_serialization_non_contiguous(self):
        data = np.arange(6, dtype=np.int32).reshape(2, 3)
        views = {"transposed": data.T, "strided": data[:, ::2], "reversed": data[::-1]}
        copies = {name: view.copy() for name, view in views.items()}
        self.assertEqual(save(views), save(copies))

    def test_load_keeps_values(self):
        tensors = {
            "i32": np.arange(6, dtype=np.int32).reshape(2, 3),
            "f64": np.linspace(0.5, 3.0, 6),
        }
        for name, tensor in load(save(tensors)).items():
            np.testing.assert_array_equal(tensor, tensors[name])

    def test_serialization_metadata_deterministic(self):
        tensors = {"test": np.zeros((2, 2), dtype=np.int32)}
        metadata = {k: k for k in ["e", "b", "d", "a", "c"]}
        out = save(tensors, metadata=metadata)
        self.assertIn(b'{"a":"a","b":"b","c":"c","d":"d","e":"e"}', out)
        for _ in range(5):
            self.assertEqual(save(tensors, metadata=dict(metadata)), out)

        with tempfile.TemporaryDirectory() as tmpdir:
            for i in range(5):
                filename = os.path.join(tmpdir, f"out_{i}.safetensors")
                save_file(tensors, filename, metadata=dict(metadata))
                self.assertEqual(Path(filename).read_bytes(), out)
            with safe_open(filename, framework="np") as f:
                self.assertEqual(list(f.metadata()), ["a", "b", "c", "d", "e"])

    def test_serialization_forces_alignment(self):
        data = np.zeros((2, 2), dtype=np.int32)
        data2 = np.zeros((2, 2), dtype=np.float16)
        out1 = save({"test1": data, "test2": data2})
        out2 = save({"test2": data2, "test1": data})
        self.assertEqual(out1, out2)
        self.assertEqual(
            out1,
            b'\x80\x00\x00\x00\x00\x00\x00\x00{"test1":{"dtype":"I32","shape":[2,2],"data_offsets":[0,16]},"test2":{"dtype":"F16","shape":[2,2],"data_offsets":[16,24]}}'
            b"      \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        )
        self.assertEqual(out1[8:].index(b"\x00") + 8, 136)
        self.assertEqual((out1[8:].index(b"\x00") + 8) % 8, 0)

    def test_serialization_metadata(self):
        data = np.zeros((2, 2), dtype=np.int32)
        out1 = save({"test1": data}, metadata={"framework": "pt"})
        self.assertEqual(
            out1,
            b'`\x00\x00\x00\x00\x00\x00\x00{"__metadata__":{"framework":"pt"},"test1":{"dtype":"I32","shape":[2,2],"data_offsets":[0,16]}}'
            b" \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        )
        self.assertEqual(out1[8:].index(b"\x00") + 8, 104)
        self.assertEqual((out1[8:].index(b"\x00") + 8) % 8, 0)

    def test_keys_are_sorted_by_name(self):
        tensors = {
            "z": np.zeros(1, dtype=np.float32),
            "a": np.zeros(1, dtype=np.uint8),
            "m": np.zeros(1, dtype=np.int16),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "keys.safetensors"
            save_file(tensors, path)
            with safe_open(path, framework="np") as f:
                self.assertEqual(f.keys(), ["a", "m", "z"])
                self.assertEqual(f.offset_keys(), ["z", "m", "a"])

    def test_save_file_returns_layout(self):
        tensors = {
            "b": np.arange(6, dtype=np.float32).reshape(2, 3),
            "a": np.arange(4, dtype=np.int64),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "layout.safetensors")
            layout = save_file(tensors, path, metadata={"framework": "np"})
            with safe_open(path, framework="np") as f:
                self.assertEqual(list(layout.tensors), f.offset_keys())
                for name, meta in layout.tensors.items():
                    read = f.get_tensor_meta(name)
                    self.assertEqual(
                        (meta.dtype, meta.shape, meta.data_offsets),
                        (read.dtype, read.shape, read.data_offsets),
                    )
            raw = Path(path).read_bytes()
            for name, meta in layout.tensors.items():
                start, end = meta.data_offsets
                little_endian = tensors[name].astype(
                    tensors[name].dtype.newbyteorder("<")
                )
                self.assertEqual(
                    raw[layout.data_offset + start : layout.data_offset + end],
                    little_endian.tobytes(),
                )

    def test_save_file_layout_has_the_header(self):
        tensors = {
            "b": np.arange(6, dtype=np.float32).reshape(2, 3),
            "a": np.arange(4, dtype=np.int64),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "header.safetensors")
            layout = save_file(tensors, path)
            raw = Path(path).read_bytes()
        self.assertIsInstance(layout.header, bytes)
        self.assertEqual(layout.data_offset, len(layout.header))
        self.assertEqual(raw[: layout.data_offset], layout.header)

    def test_file_layout_is_the_layout_of_serialize_file(self):
        # the file orders tensors by dtype, then by name: `file_layout` has to as well
        arrays = {
            "w": (np.arange(12, dtype=np.float32).reshape(3, 4), "float32"),
            "ids": (np.arange(5, dtype=np.int64), "int64"),
            "mask": (np.array([True, False, True]), "bool"),
            "bytes": (np.arange(7, dtype=np.uint8), "uint8"),
            "empty": (np.zeros((0, 4), dtype=np.float16), "float16"),
            "one": (np.array([3.0], dtype=np.float64), "float64"),
        }
        metadata = {"format": "pt", "note": "x"}
        specs = {
            name: TensorSpec(dtype=dtype, shape=list(array.shape), data=array)
            for name, (array, dtype) in arrays.items()
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "layout.safetensors")
            written = serialize_file(specs, path, metadata)
            raw = Path(path).read_bytes()
        layout = file_layout(
            {
                name: (dtype, list(array.shape))
                for name, (array, dtype) in arrays.items()
            },
            metadata,
        )
        self.assertEqual(layout.header, written.header)
        self.assertEqual(
            layout.header, serialize(specs, metadata)[: layout.data_offset]
        )
        self.assertEqual(raw[: layout.data_offset], layout.header)
        self.assertEqual(layout.data_offset, written.data_offset)
        self.assertEqual(list(layout.tensors), list(written.tensors))
        for name, meta in layout.tensors.items():
            other = written.tensors[name]
            self.assertEqual(
                (meta.dtype, meta.shape, meta.data_offsets),
                (other.dtype, other.shape, other.data_offsets),
            )
            start, end = meta.data_offsets
            self.assertEqual(
                raw[layout.data_offset + start : layout.data_offset + end],
                arrays[name][0].tobytes(),
            )
        self.assertEqual(
            len(raw),
            layout.data_offset
            + max(m.data_offsets[1] for m in layout.tensors.values()),
        )

    def test_file_layout_accepts_tuples_and_no_tensors(self):
        self.assertEqual(
            file_layout({"a": ("float32", (2, 3))}).tensors["a"].shape, [2, 3]
        )
        empty = file_layout({})
        self.assertEqual(empty.tensors, {})
        self.assertEqual(empty.header, serialize({})[: empty.data_offset])

    def test_file_layout_doubles_the_last_dim_of_packed_dtypes(self):
        layout = file_layout({"fp4": ("float4_e2m1fn_x2", [2, 3])})
        meta = layout.tensors["fp4"]
        self.assertEqual(meta.dtype, "F4")
        self.assertEqual(meta.shape, [2, 6])
        self.assertEqual(meta.data_offsets, (0, 6))
        # the same header as the file `serialize_file` writes for such a tensor
        spec = TensorSpec(
            dtype="float4_e2m1fn_x2", shape=[2, 3], data=np.zeros(6, dtype=np.uint8)
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "fp4.safetensors")
            written = serialize_file({"fp4": spec}, path)
            self.assertEqual(
                Path(path).read_bytes()[: layout.data_offset], layout.header
            )
        self.assertEqual(written.header, layout.header)
        # what `TensorMeta` holds is the header's: it is not input to `file_layout`
        with self.assertRaises(SafetensorError):
            file_layout({"fp4": (meta.dtype, meta.shape)})

    def test_file_layout_errors(self):
        with self.assertRaises(SafetensorError) as cm:
            file_layout({"weird": ("complex-ish", [1])})
        self.assertIn("weird", str(cm.exception))
        with self.assertRaises(TypeError):
            file_layout({"a": "float32"})
        with self.assertRaises(OverflowError):
            file_layout({"a": ("float32", [-1])})
        with self.assertRaises((SafetensorError, OverflowError)) as cm:
            file_layout({"huge": ("float32", [2**62, 2**62])})
        self.assertIn("huge", str(cm.exception))

    def test_safe_open_data_offset(self):
        tensors = {
            "b": np.arange(6, dtype=np.float32).reshape(2, 3),
            "a": np.arange(4, dtype=np.int64),
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "offset.safetensors")
            layout = save_file(tensors, path)
            raw = Path(path).read_bytes()
            for backend in ("mmap", "pread"):
                with safe_open(path, framework="np", backend=backend) as f:
                    self.assertEqual(f.data_offset(), layout.data_offset)
                    for name, array in tensors.items():
                        start, end = f.get_tensor_meta(name).data_offsets
                        # the file is little-endian whatever the platform is
                        little_endian = array.astype(array.dtype.newbyteorder("<"))
                        self.assertEqual(
                            raw[f.data_offset() + start : f.data_offset() + end],
                            little_endian.tobytes(),
                        )
                with self.assertRaises(SafetensorError):
                    f.data_offset()  # closed

    def test_serialization_no_big_endian(self):
        # Big endian tensor
        data = np.zeros((2, 2), dtype=">i4")
        out1 = save({"test1": data}, metadata={"framework": "pt"})
        self.assertEqual(
            out1,
            b'`\x00\x00\x00\x00\x00\x00\x00{"__metadata__":{"framework":"pt"},"test1":{"dtype":"I32","shape":[2,2],"data_offsets":[0,16]}}'
            b" \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        )
        self.assertEqual(out1[8:].index(b"\x00") + 8, 104)
        self.assertEqual((out1[8:].index(b"\x00") + 8) % 8, 0)

    def test_accept_path(self):
        tensors = {
            "a": torch.zeros((2, 2)),
            "b": torch.zeros((2, 3), dtype=torch.uint8),
        }
        filename = f"./out_{threading.get_ident()}.safetensors"
        save_file_pt(tensors, Path(filename))
        load_file_pt(Path(filename))
        os.remove(Path(filename))

    def test_save_file_direct(self):
        # one chunk is 16 MiB: the default writes the first file through the
        # page cache and the second directly
        for size in [1000, (16 << 20) + 1000]:
            tensors = {
                "a": np.arange(size, dtype=np.uint8),
                "b": np.arange(7, dtype=np.float32),
            }
            for direct in [None, True, False]:
                with tempfile.TemporaryDirectory() as dir:
                    path = os.path.join(dir, "out.safetensors")
                    save_file(tensors, path, direct=direct)
                    loaded = load_file(path)
                self.assertEqual(loaded.keys(), tensors.keys())
                for name, tensor in tensors.items():
                    np.testing.assert_array_equal(loaded[name], tensor)

    def test_load_file_reads_every_shape(self):
        # a scalar, an empty tensor, a bool one and one of several 16 MiB chunks:
        # the file is large enough to be read in parallel
        tensors = {
            "scalar": np.array(3, dtype=np.int64),
            "empty": np.zeros((2, 0), dtype=np.float32),
            "bool": np.arange(11) % 3 == 0,
            "large": np.arange(5 << 20, dtype=np.float64),
        }
        with tempfile.TemporaryDirectory() as dir:
            path = os.path.join(dir, "out.safetensors")
            save_file(tensors, path)
            for backend in ["mmap", "pread"]:
                loaded = load_file(path, backend=backend)
                self.assertEqual(loaded.keys(), tensors.keys())
                for name, tensor in tensors.items():
                    self.assertEqual(loaded[name].dtype, tensor.dtype)
                    np.testing.assert_array_equal(loaded[name], tensor)
                    self.assertTrue(loaded[name].flags.writeable)
                # the per-tensor path returns views of a bytearray
                parallel = (
                    sys.platform in ("linux", "darwin") and sys.byteorder == "little"
                )
                self.assertEqual(loaded["large"].flags.owndata, parallel)

    def test_pt_sf_save_model_overlapping_storage(self):
        m = torch.randn(10)
        n = torch.empty([], dtype=m.dtype, device=m.device)
        element_size = torch.finfo(m.dtype).bits // 8
        try:
            smaller_storage = m.untyped_storage()[: 4 * element_size]
        except Exception:
            try:
                # Fallback for torch>=1.13
                smaller_storage = m.storage().untyped()[: 4 * element_size]
            except Exception:
                try:
                    # Fallback for torch>=1.11
                    smaller_storage = m.storage()._untyped()[: 4 * element_size]
                except Exception:
                    # Fallback for torch==1.10
                    smaller_storage = m.storage()[:4]

        n.set_(source=smaller_storage)

        # Check that we can have tensors with storage that have the same `data_ptr` but not the same storage size
        self.assertEqual(storage_ptr(n), storage_ptr(m))
        self.assertNotEqual(storage_size(n), storage_size(m))
        self.assertEqual(storage_size(n), 4 * element_size)
        self.assertEqual(storage_size(m), 10 * element_size)

        shared_tensors = _find_shared_tensors({"m": m, "n": n})
        self.assertEqual(shared_tensors, [{"m"}, {"n"}])


class WindowsTestCase(unittest.TestCase):
    def test_get_correctly_dropped(self):
        tensors = {
            "a": torch.zeros((2, 2)),
            "b": torch.zeros((2, 3), dtype=torch.uint8),
        }
        save_file_pt(tensors, "./out_windows.safetensors")
        with safe_open("./out_windows.safetensors", framework="pt") as f:
            pass

        with self.assertRaises(SafetensorError):
            print(f.keys())

        with open("./out_windows.safetensors", "w") as g:
            g.write("something")


class ErrorsTestCase(unittest.TestCase):
    def test_deserialize_duplicate_tensor_name(self):
        header = (
            b'{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},'
            b'"a":{"dtype":"I8","shape":[1],"data_offsets":[0,1]}}'
        )
        data = len(header).to_bytes(8, "little") + header + b"\x01"
        with self.assertRaisesRegex(SafetensorError, "duplicate key `a`"):
            deserialize(data)

    def test_file_not_found(self):
        with self.assertRaises(FileNotFoundError) as ctx:
            with safe_open("notafile", framework="pt"):
                pass
        self.assertEqual(ctx.exception.errno, errno.ENOENT)
        self.assertEqual(ctx.exception.filename, "notafile")

    @unittest.skipIf(
        sys.platform == "win32" or os.geteuid() == 0,
        "needs a file the user cannot read",
    )
    def test_permission_denied(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "unreadable.safetensors")
            save_file({"a": np.zeros(2)}, path)
            os.chmod(path, 0)
            with self.assertRaises(PermissionError) as ctx:
                with safe_open(path, framework="numpy"):
                    pass
            self.assertEqual(ctx.exception.errno, errno.EACCES)
            self.assertEqual(ctx.exception.filename, path)


class ReadmeTestCase(unittest.TestCase):
    def assertTensorEqual(self, tensors1, tensors2, equality_fn):
        self.assertEqual(tensors1.keys(), tensors2.keys(), "tensor keys don't match")

        for k, v1 in tensors1.items():
            v2 = tensors2[k]

            self.assertTrue(equality_fn(v1, v2), f"{k} tensors are different")

    def test_numpy_example(self):
        tensors = {"a": np.zeros((2, 2)), "b": np.zeros((2, 3), dtype=np.uint8)}

        save_file(tensors, "./out_np.safetensors")
        out = save(tensors)

        # Now loading
        loaded = load_file("./out_np.safetensors")
        self.assertTensorEqual(tensors, loaded, np.allclose)

        loaded = load(out)
        self.assertTensorEqual(tensors, loaded, np.allclose)

    def test_numpy_bool(self):
        tensors = {"a": np.asarray(False)}

        save_file(tensors, "./out_bool.safetensors")
        out = save(tensors)

        # Now loading
        loaded = load_file("./out_bool.safetensors")
        self.assertTensorEqual(tensors, loaded, np.allclose)

        loaded = load(out)
        self.assertTensorEqual(tensors, loaded, np.allclose)

    def test_torch_example(self):
        tensors = {
            "a": torch.randn((2, 2)),
            "b": torch.randint(0, 128, (2, 3), dtype=torch.uint8),
        }
        # Saving modifies the tensors to type numpy, so we must copy for the
        # test to be correct.
        tensors2 = tensors.copy()

        filename = f"./out_pt_{threading.get_ident()}.safetensors"
        save_file_pt(tensors, filename)

        # Now loading
        loaded = load_file_pt(filename)
        self.assertTensorEqual(tensors2, loaded, torch.allclose)

        # XXX: On Windows, if we write to a file that is currently open with mmap, we get "error 1224" (ERROR_USER_MAPPED_FILE)
        # which occurs when trying to write to a file that has an active memory-mapped section.
        # To avoid this, we delete the loaded object before saving again.
        del loaded

        save_file_pt(tensors, filename)

        loaded = load_file_pt(filename)
        self.assertTensorEqual(tensors2, loaded, torch.allclose)

    def test_exception(self):
        # Unknown dtype is rejected by TensorSpec's constructor.
        with self.assertRaises(SafetensorError):
            TensorSpec(dtype="nonsense", shape=[1], data=b"")

        # Raw dicts are no longer accepted by `serialize` (API moved to TensorSpec in 0.8.0).
        with self.assertRaises(TypeError):
            serialize({"test": {"dtype": "float32", "shape": [1], "data": b"\0" * 4}})

    def test_tensor_spec_data(self):
        with self.assertRaisesRegex(SafetensorError, "data is 3 bytes"):
            TensorSpec(dtype="float32", shape=[1], data=b"\0" * 3)

        with self.assertRaisesRegex(SafetensorError, "not C-contiguous"):
            TensorSpec(dtype="uint8", shape=[2, 3], data=np.zeros((3, 2), np.uint8).T)

        with self.assertRaises(TypeError):
            TensorSpec(dtype="uint8", shape=[1], data=[0])

        # the spec keeps the memory it describes alive
        spec = TensorSpec(
            dtype="int64", shape=[4], data=np.arange(4, dtype="<i8").view(np.uint8)
        )
        self.assertEqual(spec.data_len, 32)
        loaded = load(serialize({"test": spec}))
        np.testing.assert_array_equal(loaded["test"], np.arange(4))

    def test_torch_slice(self):
        A = torch.randn((10, 5))
        tensors = {
            "a": A,
        }
        ident = threading.get_ident()
        save_file_pt(tensors, f"./slice_{ident}.safetensors")

        # Now loading
        with safe_open(
            f"./slice_{ident}.safetensors", framework="pt", device="cpu"
        ) as f:
            slice_ = f.get_slice("a")
            tensor = slice_[:]
            self.assertEqual(list(tensor.shape), [10, 5])
            torch.testing.assert_close(tensor, A)

            tensor = slice_[tuple()]
            self.assertEqual(list(tensor.shape), [10, 5])
            torch.testing.assert_close(tensor, A)

            tensor = slice_[:2]
            self.assertEqual(list(tensor.shape), [2, 5])
            torch.testing.assert_close(tensor, A[:2])

            tensor = slice_[:, :2]
            self.assertEqual(list(tensor.shape), [10, 2])
            torch.testing.assert_close(tensor, A[:, :2])

            tensor = slice_[0, :2]
            self.assertEqual(list(tensor.shape), [2])
            torch.testing.assert_close(tensor, A[0, :2])

            tensor = slice_[2:, 0]
            self.assertEqual(list(tensor.shape), [8])
            torch.testing.assert_close(tensor, A[2:, 0])

            tensor = slice_[2:, 1]
            self.assertEqual(list(tensor.shape), [8])
            torch.testing.assert_close(tensor, A[2:, 1])

            tensor = slice_[2:, -1]
            self.assertEqual(list(tensor.shape), [8])
            torch.testing.assert_close(tensor, A[2:, -1])

            tensor = slice_[list()]
            self.assertEqual(list(tensor.shape), [0, 5])
            torch.testing.assert_close(tensor, A[list()])

    def test_numpy_slice(self):
        A = np.random.rand(10, 5)
        tensors = {
            "a": A,
        }
        filename = f"./slice_{threading.get_ident()}.safetensors"
        save_file(tensors, filename)

        # Now loading
        with safe_open(filename, framework="np", device="cpu") as f:
            slice_ = f.get_slice("a")
            tensor = slice_[:]
            self.assertEqual(list(tensor.shape), [10, 5])
            self.assertTrue(np.allclose(tensor, A))

            tensor = slice_[tuple()]
            self.assertEqual(list(tensor.shape), [10, 5])
            self.assertTrue(np.allclose(tensor, A))

            tensor = slice_[:2]
            self.assertEqual(list(tensor.shape), [2, 5])
            self.assertTrue(np.allclose(tensor, A[:2]))

            tensor = slice_[:, :2]
            self.assertEqual(list(tensor.shape), [10, 2])
            self.assertTrue(np.allclose(tensor, A[:, :2]))

            tensor = slice_[0, :2]
            self.assertEqual(list(tensor.shape), [2])
            self.assertTrue(np.allclose(tensor, A[0, :2]))

            tensor = slice_[2:, 0]
            self.assertEqual(list(tensor.shape), [8])
            self.assertTrue(np.allclose(tensor, A[2:, 0]))

            tensor = slice_[2:, 1]
            self.assertEqual(list(tensor.shape), [8])
            self.assertTrue(np.allclose(tensor, A[2:, 1]))

            tensor = slice_[2:, -1]
            self.assertEqual(list(tensor.shape), [8])
            self.assertTrue(np.allclose(tensor, A[2:, -1]))

            tensor = slice_[2:, -5]
            self.assertEqual(list(tensor.shape), [8])
            self.assertTrue(np.allclose(tensor, A[2:, -5]))

            tensor = slice_[list()]
            self.assertEqual(list(tensor.shape), [0, 5])
            self.assertTrue(np.allclose(tensor, A[list()]))

            with self.assertRaises(SafetensorError) as cm:
                tensor = slice_[2:, -6]
            self.assertEqual(
                str(cm.exception), "Invalid index -6 for dimension 1 of size 5"
            )

            with self.assertRaises(SafetensorError) as cm:
                tensor = slice_[[0, 1]]
            self.assertEqual(str(cm.exception), "Non empty lists are not implemented")

            with self.assertRaises(SafetensorError) as cm:
                tensor = slice_[2:, 20]
            self.assertEqual(
                str(cm.exception),
                "Error during slicing [2:, 20] with shape [10, 5]: index 20 out of bounds for tensor dimension #1 of size 5",
            )

            with self.assertRaises(SafetensorError) as cm:
                tensor = slice_[:20]
            self.assertEqual(
                str(cm.exception),
                "Error during slicing [:20] with shape [10, 5]: index 19 out of bounds for tensor dimension #0 of size 10",
            )

            with self.assertRaises(SafetensorError) as cm:
                tensor = slice_[:, :20]
            self.assertEqual(
                str(cm.exception),
                "Error during slicing [:, :20] with shape [10, 5]: index 19 out of bounds for tensor dimension #1 of size 5",
            )

    def test_numpy_slice_negative_bounds(self):
        A = np.random.rand(10, 5)
        filename = f"./slice_neg_{threading.get_ident()}.safetensors"
        save_file({"a": A}, filename)

        with safe_open(filename, framework="np", device="cpu") as f:
            slice_ = f.get_slice("a")
            for index in [
                np.s_[-3:],
                np.s_[:-1],
                np.s_[-4:-2],
                np.s_[:, -2:],
                np.s_[2:, :-3],
                np.s_[-20:],
                np.s_[:-20],
                np.s_[-2:-5],
                np.s_[-1, -3:],
            ]:
                tensor = slice_[index]
                self.assertEqual(tensor.shape, A[index].shape, index)
                self.assertTrue(np.array_equal(tensor, A[index]), index)
