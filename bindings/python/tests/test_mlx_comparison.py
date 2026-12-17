import json
import os
import platform
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np


HAS_MLX = False
if platform.system() == "Darwin":
    # This platform is not supported, we don't want to crash on import
    # This test will be skipped anyway.
    try:
        import mlx.core as mx

        HAS_MLX = True
    except ImportError:
        pass
    if HAS_MLX:
        from safetensors import safe_open
        from safetensors.mlx import load, load_file, save, save_file
        from safetensors.numpy import save_file as np_save_file


# MLX only exists on Mac
@unittest.skipIf(platform.system() != "Darwin", "Mlx is not available on non Mac")
@unittest.skipIf(not HAS_MLX, "Mlx is not available.")
class LoadTestCase(unittest.TestCase):
    def setUp(self):
        data = {
            "test": mx.random.uniform(shape=(1024, 1024), dtype=mx.float32),
            "test2": mx.random.uniform(shape=(1024, 1024), dtype=mx.float32),
            "test3": mx.random.uniform(shape=(1024, 1024), dtype=mx.float32),
            "test4": mx.random.uniform(shape=(1024, 1024), dtype=mx.float32).astype(
                mx.complex64
            ),
        }
        self.mlx_filename = "./tests/data/mlx_load.npz"
        self.sf_filename = "./tests/data/mlx_load.safetensors"

        mx.savez(self.mlx_filename, **data)
        save_file(data, self.sf_filename)

    def test_zero_sized(self):
        data = {
            "test": mx.zeros((2, 0), dtype=mx.float32),
        }
        local = "./tests/data/out_safe_flat_mmap_small2.safetensors"
        save_file(data.copy(), local)
        reloaded = load_file(local)
        # Empty tensor != empty tensor on numpy, so comparing shapes
        # instead
        self.assertEqual(data["test"].shape, reloaded["test"].shape)

    def test_deserialization_safe(self):
        weights = load_file(self.sf_filename)

        mlx_weights = mx.load(self.mlx_filename)

        for k, v in weights.items():
            tv = mlx_weights[k]
            self.assertTrue(mx.allclose(v, tv))

    def test_bfloat16(self):
        data = {"a": mx.arange(-8, 8, dtype=mx.float32).astype(mx.bfloat16)}
        local = "./tests/data/mlx_bfloat16.safetensors"
        save_file(data, local)
        for loaded in [load_file(local), load(save(data)), mx.load(local)]:
            self.assertEqual(loaded["a"].dtype, mx.bfloat16)
            self.assertTrue(mx.array_equal(loaded["a"], data["a"]))

    def test_save_strided(self):
        bf16 = mx.arange(10, dtype=mx.float32).astype(mx.bfloat16)
        data = {
            "a": mx.arange(10)[::2],
            "b": mx.arange(12).reshape(3, 4)[:, ::2],
            "c": bf16[::2],
            "d": mx.arange(6).reshape(2, 3).T,
        }
        loaded = load(save(data))
        for k, v in data.items():
            self.assertEqual(loaded[k].dtype, v.dtype)
            self.assertTrue(mx.array_equal(loaded[k], v))

    def test_save_reads_mlx_arrays_without_numpy(self):
        dtypes = [
            mx.bool_,
            mx.uint8,
            mx.uint16,
            mx.uint32,
            mx.uint64,
            mx.int8,
            mx.int16,
            mx.int32,
            mx.int64,
            mx.float16,
            mx.bfloat16,
            mx.float32,
            mx.complex64,
        ]
        values = mx.arange(24, dtype=mx.float32) % 5
        data = {str(d): values.astype(d).reshape(2, 3, 4) for d in dtypes}
        data["scalar"] = mx.array(3, dtype=mx.int64)
        data["empty"] = mx.zeros((2, 0), dtype=mx.bfloat16)
        data["strided"] = values[::2]
        with mock.patch.object(np, "asarray", side_effect=AssertionError("numpy")):
            saved = save(data)
        loaded = load(saved)
        for k, v in data.items():
            self.assertEqual(loaded[k].dtype, v.dtype, k)
            self.assertEqual(loaded[k].shape, v.shape, k)
            self.assertTrue(mx.array_equal(loaded[k], v), k)

    def test_load_builds_mlx_arrays_without_numpy(self):
        values = mx.arange(24, dtype=mx.float32) % 5
        data = {
            "f32": values.reshape(2, 3, 4),
            "bf16": values.astype(mx.bfloat16),
            "bool": values > 2,
            "c64": values.astype(mx.complex64),
            "scalar": mx.array(3, dtype=mx.int64),
            "empty": mx.zeros((2, 0), dtype=mx.bfloat16),
        }
        local = "./tests/data/mlx_without_numpy.safetensors"
        save_file(data, local)
        with open(local, "rb") as f:
            saved = f.read()
        with mock.patch.object(np, "frombuffer", side_effect=AssertionError("numpy")):
            loaded = [load(saved)]
            for backend in ("mmap", "pread"):
                with safe_open(local, framework="mlx", backend=backend) as f:
                    loaded.append({k: f.get_tensor(k) for k in f.keys()})
                    rows = f.get_slice("f32")[1:, :2]
                    self.assertTrue(mx.array_equal(rows, data["f32"][1:, :2]))
        for tensors in loaded:
            for k, v in data.items():
                self.assertEqual(tensors[k].dtype, v.dtype, k)
                self.assertEqual(tensors[k].shape, v.shape, k)
                self.assertTrue(mx.array_equal(tensors[k], v), k)

    def test_float64_loads_as_float32(self):
        # MLX has no float64 on the GPU: numpy reads it and MLX converts it
        local = "./tests/data/mlx_float64.safetensors"
        np_save_file({"a": np.arange(4, dtype=np.float64)}, local)
        with open(local, "rb") as f:
            from_bytes = load(f.read())["a"]
        with safe_open(local, framework="mlx") as f:
            from_file = f.get_tensor("a")
        for loaded in (from_bytes, from_file, load_file(local)["a"]):
            self.assertEqual(loaded.dtype, mx.float32)
            self.assertTrue(mx.array_equal(loaded, mx.arange(4, dtype=mx.float32)))

    def test_save_big_endian(self):
        loaded = load(save({"a": np.arange(4, dtype=">i4")}))
        self.assertEqual(loaded["a"].dtype, mx.int32)
        self.assertTrue(mx.array_equal(loaded["a"], mx.arange(4)))

    def test_load_file_reads_every_shape(self):
        # a scalar, an empty tensor, and one of several 16 MiB chunks: the file
        # is large enough to be read in parallel
        data = {
            "scalar": mx.array(3, dtype=mx.int64),
            "empty": mx.zeros((2, 0), dtype=mx.float32),
            "bool": mx.arange(11) % 3 == 0,
            "bf16": mx.arange(-8, 8, dtype=mx.float32).astype(mx.bfloat16),
            "large": mx.arange(10 << 20, dtype=mx.float32),
        }
        local = "./tests/data/mlx_shapes.safetensors"
        save_file(data, local)
        mx_zeros = mx.zeros
        for backend in ["mmap", "pread"]:
            allocated = []

            def track(*args, **kwargs):
                allocated.append(mx_zeros(*args, **kwargs))
                return allocated[-1]

            with mock.patch.object(mx, "zeros", side_effect=track) as zeros:
                loaded = load_file(local, backend=backend)
            # the parallel read allocates the arrays on the CPU stream, and they
            # are the ones handed out
            self.assertEqual(zeros.call_count, len(data))
            for call in zeros.call_args_list:
                self.assertEqual(call.kwargs["stream"], mx.cpu)
            self.assertCountEqual(map(id, loaded.values()), map(id, allocated))
            self.assertEqual(loaded.keys(), data.keys())
            for k, v in data.items():
                self.assertEqual(loaded[k].dtype, v.dtype)
                self.assertEqual(loaded[k].shape, v.shape)
                self.assertTrue(mx.array_equal(loaded[k], v))

    def test_prefetch(self):
        data = {
            "scalar": mx.array(3, dtype=mx.int64),
            "empty": mx.zeros((2, 0), dtype=mx.float32),
            "bf16": mx.arange(-8, 8, dtype=mx.float32).astype(mx.bfloat16),
            "large": mx.arange(10 << 20, dtype=mx.float32).reshape(-1, 4),
        }
        local = "./tests/data/mlx_prefetch.safetensors"
        save_file(data, local)
        with safe_open(local, framework="mlx") as f:
            with f.prefetch() as loader:
                loaded = dict(loader)
            self.assertEqual(loaded.keys(), data.keys())
            for k, v in data.items():
                self.assertEqual(loaded[k].dtype, v.dtype)
                self.assertEqual(loaded[k].shape, v.shape)
                self.assertTrue(mx.array_equal(loaded[k], v))
            with f.prefetch({"large": slice(10, 20)}) as loader:
                self.assertTrue(
                    mx.array_equal(loader.take("large"), data["large"][10:20])
                )

    def test_prefetch_allocates_every_array_at_the_call(self):
        # more than the 1 GiB numpy allocates ahead: MLX arrays are all allocated
        # by `prefetch`, on the caller's thread and the CPU stream. A sparse file:
        # only the first byte of each tensor is written.
        count, size = 40, 32 << 20
        header = {
            f"t{i:02d}": {
                "dtype": "U8",
                "shape": [size],
                "data_offsets": [i * size, (i + 1) * size],
            }
            for i in range(count)
        }
        header = json.dumps(header).encode()
        calls = []

        def zeros(*args, **kwargs):
            calls.append((threading.get_ident(), kwargs.get("stream")))
            return mx_zeros(*args, **kwargs)

        mx_zeros = mx.zeros
        with tempfile.TemporaryDirectory() as dir:
            path = os.path.join(dir, "out.safetensors")
            with open(path, "wb") as f:
                f.write(len(header).to_bytes(8, "little") + header)
                data = f.tell()
                for i in range(count):
                    f.seek(data + i * size)
                    f.write(bytes([i + 1]))
                f.truncate(data + count * size)
            with safe_open(path, framework="mlx") as f:
                with mock.patch.object(mx, "zeros", zeros), f.prefetch() as loader:
                    self.assertEqual(calls, [(threading.get_ident(), mx.cpu)] * count)
                    for i in range(count):
                        self.assertEqual(loader.take(f"t{i:02d}")[0].item(), i + 1)

    def test_deserialization_safe_open(self):
        weights = {}
        with safe_open(self.sf_filename, framework="mlx") as f:
            for k in f.keys():
                weights[k] = f.get_tensor(k)

        mlx_weights = mx.load(self.mlx_filename)

        for k, v in weights.items():
            tv = mlx_weights[k]
            self.assertTrue(mx.allclose(v, tv))
