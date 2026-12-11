import os
import sys
import tempfile
import unittest

import torch

from safetensors import SafetensorError, TensorSpec, safe_open, serialize
from safetensors.torch import load, load_file, save, save_file


try:
    import torch_npu  # noqa

    npu_present = True
except Exception:
    npu_present = False


requires_e8m0 = unittest.skipUnless(
    hasattr(torch, "float8_e8m0fnu"), "E8M0 is unavailable"
)
requires_fp4 = unittest.skipUnless(
    hasattr(torch, "float4_e2m1fn_x2"), "FP4 is unavailable"
)


class TorchTestCase(unittest.TestCase):
    def test_serialization(self):
        data = torch.zeros((2, 2), dtype=torch.int32)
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

        data = torch.ones((2, 2), dtype=torch.bfloat16)
        data[0, 0] = 2.25
        out = save({"test": data})
        self.assertEqual(
            out,
            b'@\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}    \x10@\x80?\x80?\x80?',
        )

    def test_odd_dtype(self):
        data = {
            "test": torch.randn((2, 2), dtype=torch.bfloat16),
            "test2": torch.randn((2, 2), dtype=torch.float16),
            "test3": torch.zeros((2, 2), dtype=torch.bool),
            "test4": torch.zeros((2, 2), dtype=torch.complex64),
        }

        # Modify bool to have both values.
        data["test3"][0, 0] = True
        local = "./tests/data/out_safe_pt_mmap_small.safetensors"

        save_file(data, local)
        reloaded = load_file(local)
        self.assertTrue(torch.equal(data["test"], reloaded["test"]))
        self.assertTrue(torch.equal(data["test2"], reloaded["test2"]))
        self.assertTrue(torch.equal(data["test3"], reloaded["test3"]))
        self.assertTrue(torch.equal(data["test4"], reloaded["test4"]))

    def test_complex(self):
        # Test complex separately. Each value consists of two numbers
        # and we want to validate that the representation is the same
        # across platforms.
        data = torch.zeros((2, 2), dtype=torch.complex64)
        out = save({"test": data})

        self.assertEqual(
            out,
            b'@\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"C64","shape":[2,2],"data_offsets":[0,32]}}    '
            b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        )

        real = torch.tensor([-1.0])
        imag = torch.tensor([1.0])
        data[1][1] = torch.complex(real, imag)
        out = save({"test": data})

        self.assertEqual(
            out,
            b'@\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"C64","shape":[2,2],"data_offsets":[0,32]}}    '
            b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x80\xbf\x00\x00\x80?",
        )

    def test_odd_dtype_fp8_e4m3fn(self):
        if not hasattr(torch, "float8_e4m3fn"):
            return  # torch.float8_e4m3fn requires 2.1

        data = {"test": torch.tensor([-0.5], dtype=torch.float8_e4m3fn)}
        local = "./tests/data/out_safe_pt_mmap_small_e4m3fn.safetensors"

        save_file(data, local)
        reloaded = load_file(local)
        self.assertEqual(reloaded["test"].dtype, torch.float8_e4m3fn)
        self.assertEqual(reloaded["test"].item(), -0.5)

    def test_odd_dtype_fp8_e5m2(self):
        if not hasattr(torch, "float8_e5m2"):
            return  # torch.float8_e5m2 requires 2.1

        data = {"test": torch.tensor([-0.5], dtype=torch.float8_e5m2)}
        local = "./tests/data/out_safe_pt_mmap_small_e5m2.safetensors"

        save_file(data, local)
        reloaded = load_file(local)
        self.assertEqual(reloaded["test"].dtype, torch.float8_e5m2)
        self.assertEqual(reloaded["test"].item(), -0.5)

    @requires_e8m0
    def test_odd_dtype_fp8_e8m0(self):
        # E8M0 only represents positive powers of 2, so pick one that casts without loss.
        data = {"test": torch.tensor([0.5], dtype=torch.float8_e8m0fnu)}
        local = "./tests/data/out_safe_pt_mmap_small_e8m0.safetensors"

        save_file(data, local)
        for reloaded in (load_file(local), load(save(data))):
            self.assertEqual(reloaded["test"].dtype, torch.float8_e8m0fnu)
            self.assertEqual(reloaded["test"].item(), 0.5)

    def test_odd_dtype_fp8_fnuz(self):
        if not hasattr(torch, "float8_e4m3fnuz"):
            return  # fnuz dtypes not available in this torch version
        if sys.byteorder == "big":
            # FNUZ is an AMD FP8 format; AMD hardware is little-endian only, so FNUZ
            # on big-endian is never a real deployment target. We only reach this path
            # via the s390x CI job, whose PyTorch conda build lacks FNUZ kernel dispatch.
            return

        data = {
            "test1": torch.tensor([0.5], dtype=torch.float8_e4m3fnuz),
            "test2": torch.tensor([0.5], dtype=torch.float8_e5m2fnuz),
        }
        local = "./tests/data/out_safe_pt_mmap_small_fnuz.safetensors"

        save_file(data, local)
        reloaded = load_file(local)
        self.assertEqual(reloaded["test1"].dtype, torch.float8_e4m3fnuz)
        self.assertEqual(reloaded["test1"].item(), 0.5)
        self.assertEqual(reloaded["test2"].dtype, torch.float8_e5m2fnuz)
        self.assertEqual(reloaded["test2"].item(), 0.5)

    @requires_fp4
    @requires_e8m0
    def test_odd_dtype_fp4(self):
        packed = torch.arange(256, dtype=torch.uint8).reshape(8, 32)
        data = {
            "weights": packed.view(torch.float4_e2m1fn_x2),
            "scales": torch.tensor([0.5], dtype=torch.float8_e8m0fnu),
        }
        local = "./tests/data/out_safe_pt_mmap_fp4.safetensors"

        save_file(data, local)
        for reloaded in (load_file(local), load(save(data))):
            self.assertEqual(reloaded["scales"].dtype, torch.float8_e8m0fnu)
            self.assertEqual(reloaded["scales"].item(), 0.5)
            tensor = reloaded["weights"]
            self.assertEqual(tensor.dtype, torch.float4_e2m1fn_x2)
            self.assertEqual(tensor.shape, packed.shape)
            self.assertTrue(torch.equal(tensor.view(torch.uint8), packed))

    def test_load_empty_low_precision(self):
        for name, code in (("float4_e2m1fn_x2", "F4"), ("float8_e8m0fnu", "F8_E8M0")):
            with self.subTest(dtype=code):
                # TensorSpec can describe the dtype even when torch lacks it.
                spec = TensorSpec(dtype=name, shape=[0, 4], data=b"")
                payload = serialize({"test": spec})
                if not hasattr(torch, name):
                    with self.assertRaisesRegex(KeyError, code):
                        load(payload)
                    continue

                with torch.device("meta"):
                    reloaded = load(payload)["test"]
                self.assertEqual(reloaded.device.type, "cpu")
                self.assertEqual(reloaded.dtype, getattr(torch, name))
                self.assertEqual(reloaded.shape, (0, 4))

    @requires_fp4
    def test_load_fp4_odd_last_dimension(self):
        # The file format allows this empty shape, but PyTorch packs pairs per row.
        header = b'{"test":{"dtype":"F4","shape":[0,3],"data_offsets":[0,0]}}'
        header += b" " * (-len(header) % 8)
        with self.assertRaisesRegex(SafetensorError, "last dim"):
            load(len(header).to_bytes(8, "little") + header)

    def test_zero_sized(self):
        data = {
            "test": torch.zeros((2, 0), dtype=torch.float),
        }
        local = "./tests/data/out_safe_pt_mmap_small2.safetensors"
        save_file(data, local)
        reloaded = load_file(local)
        self.assertTrue(torch.equal(data["test"], reloaded["test"]))
        reloaded = load(open(local, "rb").read())
        self.assertTrue(torch.equal(data["test"], reloaded["test"]))

    def test_multiple_zero_sized(self):
        data = {
            "test": torch.zeros((2, 0), dtype=torch.float),
            "test2": torch.zeros((2, 0), dtype=torch.float),
        }
        local = "./tests/data/out_safe_pt_mmap_small3.safetensors"
        save_file(data, local)
        reloaded = load_file(local)
        self.assertTrue(torch.equal(data["test"], reloaded["test"]))
        self.assertTrue(torch.equal(data["test2"], reloaded["test2"]))

    def assertSavedAsSave(self, data, metadata=None, directory=None):
        with tempfile.TemporaryDirectory(dir=directory) as d:
            path = os.path.join(d, "out.safetensors")
            save_file(data, path, metadata=metadata)
            with open(path, "rb") as f:
                self.assertEqual(f.read(), save(data, metadata=metadata))

    def test_save_file_writes_what_save_returns(self):
        # odd sizes across the 16 MiB blocks the file is written in, zero-size
        # tensors, many small ones, one metadata entry
        data = {
            "a": torch.arange(17 << 20, dtype=torch.uint8),
            "empty": torch.zeros((3, 0)),
            "b": torch.randn(5_000_001),
            **{
                f"small.{i}": torch.full((i % 7,), i, dtype=torch.int16)
                for i in range(1000)
            },
        }
        self.assertSavedAsSave(data, metadata={"format": "pt"})
        self.assertSavedAsSave({})
        self.assertSavedAsSave({"empty": torch.zeros(0)})

    @unittest.skipUnless(os.path.isdir("/dev/shm"), "no tmpfs at /dev/shm")
    def test_save_file_on_tmpfs(self):
        self.assertSavedAsSave({"a": torch.randn(3 << 20)}, directory="/dev/shm")

    @unittest.skipUnless(sys.platform == "linux", "the parallel save is Linux only")
    def test_save_file_permissions(self):
        def mode(path):
            return os.stat(path).st_mode & 0o777

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "model.safetensors")
            plain = os.path.join(d, "plain")
            open(plain, "w").close()

            save_file({"w": torch.zeros(4)}, path)
            self.assertEqual(mode(path), mode(plain))

            os.chmod(path, 0o640)
            save_file({"w": torch.ones(4)}, path)
            self.assertEqual(mode(path), 0o640)

    def test_save_file_over_a_mapped_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.safetensors")
            save_file({"a": torch.zeros(1 << 20)}, path)
            mapped = load_file(path)
            save_file({"a": torch.ones(1 << 20)}, path)
            self.assertTrue(torch.equal(mapped["a"], torch.zeros(1 << 20)))
            self.assertTrue(torch.equal(load_file(path)["a"], torch.ones(1 << 20)))
            self.assertEqual(os.listdir(d), ["out.safetensors"])

    @unittest.skipIf(not torch.cuda.is_available(), "Cuda is not available")
    def test_save_file_from_cuda(self):
        # CUDA tensors next to host ones, across the 16 MiB blocks the file is
        # written in, one written by work still queued on the current stream
        devices = [f"cuda:{i}" for i in range(min(torch.cuda.device_count(), 2))]
        data = {
            "host": torch.randn(1000),
            "empty": torch.zeros((3, 0), device=devices[0]),
            **{
                f"t{i}": torch.randn(5_000_001, device=d)
                for i, d in enumerate(devices * 2)
            },
        }
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.safetensors")
            # a first save from the device sets up what may wait for it
            save_file({"warm": torch.zeros(1, device=devices[0])}, path)
            late = torch.zeros(1 << 20, device=devices[0])
            torch.cuda._sleep(2_000_000_000)
            data["late"] = late.fill_(7)
            save_file(data, path, metadata={"format": "pt"})
            with open(path, "rb") as f:
                written = f.read()
        expected = save(
            {k: v.cpu() for k, v in data.items()}, metadata={"format": "pt"}
        )
        self.assertEqual(written, expected)

    def test_serialize_rejects_device_memory(self):
        spec = TensorSpec.cuda(
            dtype="float32", shape=[1], owner=None, data_ptr=8, device=0
        )
        self.assertEqual(spec.device, 0)
        with self.assertRaises(SafetensorError):
            serialize({"a": spec})

    def test_disjoint_tensors_shared_storage(self):
        A = torch.zeros((10, 10))
        data = {
            "test": A[1:],
            "test2": A[:1],
        }
        local = "./tests/data/out_safe_pt_mmap_small4.safetensors"
        save_file(data, local)

    def test_meta_tensor(self):
        A = torch.zeros((10, 10), device=torch.device("meta"))
        data = {
            "test": A,
        }
        local = "./tests/data/out_safe_pt_mmap_small5.safetensors"
        with self.assertRaises(RuntimeError) as ex:
            save_file(data, local)
        self.assertIn("Cannot copy out of meta tensor", str(ex.exception))

    def test_in_memory(self):
        data = {
            "test": torch.zeros((2, 2), dtype=torch.float32),
        }
        binary = save(data)
        self.assertEqual(
            binary,
            # Spaces are for forcing the alignment.
            b'@\x00\x00\x00\x00\x00\x00\x00{"test":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}   '
            b" \x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
        )
        reloaded = load(binary)
        self.assertTrue(torch.equal(data["test"], reloaded["test"]))

    @unittest.skipIf(
        not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "MPS is not available",
    )
    def test_mps_with_device_index(self):
        # Regression: load_file(..., device="mps:0") used to error out with
        # "device mps:0 is invalid" because the Rust device parser only
        # accepted bare "mps". torch itself accepts "mps:0" (via
        # torch.device("mps:0")), so safetensors should too
        data = {"test": torch.arange(4, dtype=torch.float32).view(2, 2)}
        local = "./tests/data/out_safe_pt_mmap_small_mps_idx.safetensors"
        save_file(data, local)
        reloaded = load_file(local, device="mps:0")
        self.assertEqual(reloaded["test"].device.type, "mps")
        self.assertTrue(torch.equal(data["test"].to("mps"), reloaded["test"]))

        with self.assertRaises(Exception):
            load_file(local, device="mps:1")

    @unittest.skipIf(not torch.cuda.is_available(), "Cuda is not available")
    def test_gpu(self):
        data = {
            "test": torch.arange(4).view((2, 2)).to("cuda:0"),
        }
        local = "./tests/data/out_safe_pt_mmap_small.safetensors"
        save_file(data, local)
        reloaded = load_file(local)
        self.assertTrue(torch.equal(torch.arange(4).view((2, 2)), reloaded["test"]))

    @unittest.skipIf(not torch.cuda.is_available(), "Cuda is not available")
    def test_gpu_default_device(self):
        data = {
            "test": torch.arange(4).view((2, 2)).to("cuda:0"),
        }
        local = "./tests/data/out_safe_pt_mmap_small.safetensors"
        save_file(data, local)
        with torch.device("cuda:0"):
            reloaded = load_file(local)
            assert reloaded["test"].device == torch.device("cpu")
            reloaded = load_file(local, device="cuda:0")
            assert reloaded["test"].device == torch.device("cuda:0")
            self.assertTrue(torch.equal(torch.arange(4).view((2, 2)), reloaded["test"]))

    @unittest.skipIf(
        not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "MPS is not available",
    )
    def test_mps(self):
        data = {
            "test1": torch.arange(16, dtype=torch.float32).reshape(4, 4),
            "test2": torch.arange(8, dtype=torch.float16).reshape(2, 4),
            "test3": torch.tensor([True, False, True, False]),
            "empty": torch.empty((0, 4), dtype=torch.float32),
        }
        local = "./tests/data/out_safe_pt_mmap_small_mps.safetensors"
        save_file(data, local)

        reloaded = load_file(local, device="mps")
        for k, v in data.items():
            self.assertEqual(reloaded[k].device.type, "mps")
            self.assertTrue(torch.equal(v.to("mps"), reloaded[k]))

    @unittest.skipIf(
        not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "MPS is not available",
    )
    @requires_fp4
    def test_mps_fp4(self):
        # Packed dtype: safetensors records the logical element count, torch
        # stores it at half the last-dim length. The MPS loader must halve the
        # last dim before calling torch.empty; otherwise the resulting tensor
        # is 2x the correct storage and only half the bytes get filled.
        data = {
            "packed": torch.empty(2, 4, device="cpu", dtype=torch.float4_e2m1fn_x2),
        }
        local = "./tests/data/out_safe_pt_mmap_small_mps_fp4.safetensors"
        save_file(data, local)
        reloaded = load_file(local, device="mps")
        self.assertEqual(reloaded["packed"].dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(reloaded["packed"].device.type, "mps")
        self.assertEqual(tuple(reloaded["packed"].shape), (2, 4))

    @unittest.skipIf(
        not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "MPS is not available",
    )
    def test_mps_slice(self):
        # Exercises the slice_mps fast path: contiguous (leading-dim slab) and
        # strided (column) slices must match the CPU reference, on both the
        # mmap and pread backends.
        data = {
            "emb": torch.arange(32 * 16, dtype=torch.float32).reshape(32, 16),
            "vec": torch.arange(10, dtype=torch.float32),
        }
        local = "./tests/data/out_safe_pt_mmap_small_mps_slice.safetensors"
        save_file(data, local)

        for backend in ("mmap", "pread"):
            with safe_open(local, framework="pt", device="mps", backend=backend) as f:
                # contiguous leading-dim slab
                contiguous = f.get_slice("emb")[8:20, :]
                self.assertEqual(contiguous.device.type, "mps")
                self.assertTrue(
                    torch.equal(contiguous.cpu(), data["emb"][8:20, :]),
                    f"contiguous slice mismatch ({backend})",
                )
                # strided column slice (multi-segment fill)
                strided = f.get_slice("emb")[:, 4:12]
                self.assertTrue(
                    torch.equal(strided.cpu(), data["emb"][:, 4:12]),
                    f"strided slice mismatch ({backend})",
                )
                # 1-D slice
                vec = f.get_slice("vec")[2:7]
                self.assertTrue(
                    torch.equal(vec.cpu(), data["vec"][2:7]),
                    f"1d slice mismatch ({backend})",
                )
                # single get_tensor on MPS
                whole = f.get_tensor("emb")
                self.assertEqual(whole.device.type, "mps")
                self.assertTrue(torch.equal(whole.cpu(), data["emb"]))

    @unittest.skipIf(not npu_present, "Npu is not available")
    def test_npu(self):
        data = {
            "test1": torch.zeros((2, 2), dtype=torch.float32).to("npu:0"),
            "test2": torch.zeros((2, 2), dtype=torch.float16).to("npu:0"),
        }
        local = "./tests/data/out_safe_pt_mmap_small_npu.safetensors"
        save_file(data, local)

        reloaded = load_file(local, device="npu:0")
        for k, v in reloaded.items():
            self.assertTrue(torch.allclose(data[k], reloaded[k]))

    def test_hpu(self):
        # must be run to load torch with Intel Gaudi bindings
        try:
            import habana_frameworks.torch.core as htcore  # noqa: F401
        except ImportError:
            self.skipTest("HPU is not available")

        data = {
            "test1": torch.zeros((2, 2), dtype=torch.float32).to("hpu"),
            "test2": torch.zeros((2, 2), dtype=torch.float16).to("hpu"),
        }
        local = "./tests/data/out_safe_pt_mmap_small_hpu.safetensors"
        save_file(data, local)

        reloaded = load_file(local, device="hpu")
        for k, v in reloaded.items():
            self.assertTrue(torch.allclose(data[k], reloaded[k]))

    @unittest.skipIf(not torch.cuda.is_available(), "Cuda is not available")
    def test_anonymous_accelerator(self):
        data = {
            "test1": torch.zeros((2, 2), dtype=torch.float32).to(device=0),
            "test2": torch.zeros((2, 2), dtype=torch.float16).to(device=0),
        }
        local = "./tests/data/out_safe_pt_mmap_small_anonymous.safetensors"
        save_file(data, local)

        reloaded = load_file(local, device=0)
        for k, v in reloaded.items():
            self.assertTrue(torch.allclose(data[k], reloaded[k]))

    def test_sparse(self):
        data = {"test": torch.sparse_coo_tensor(size=(2, 3))}
        local = "./tests/data/out_safe_pt_sparse.safetensors"
        with self.assertRaises(ValueError) as ctx:
            save_file(data, local)
        self.assertEqual(
            str(ctx.exception),
            "You are trying to save a sparse tensors: `['test']` which this library does not support. You can make it"
            " a dense tensor before saving with `.to_dense()` but be aware this might make a much larger file than"
            " needed.",
        )

    def test_bogus(self):
        data = {"test": {"some": "thing"}}
        local = "./tests/data/out_safe_pt_sparse.safetensors"
        with self.assertRaises(ValueError) as ctx:
            save_file(data, local)
        self.assertEqual(
            str(ctx.exception),
            "Key `test` is invalid, expected torch.Tensor but received <class 'dict'>",
        )

        with self.assertRaises(ValueError) as ctx:
            save_file("notadict", local)
        self.assertEqual(
            str(ctx.exception),
            "Expected a dict of [str, torch.Tensor] but received <class 'str'>",
        )


class LoadTestCase(unittest.TestCase):
    def setUp(self):
        data = {
            "test": torch.zeros((1024, 1024), dtype=torch.float32),
            "test2": torch.zeros((1024, 1024), dtype=torch.float32),
            "test3": torch.zeros((1024, 1024), dtype=torch.float32),
        }
        self.pt_filename = "./tests/data/pt_load.pt"
        self.sf_filename = "./tests/data/pt_load.safetensors"

        with open(self.pt_filename, "wb") as f:
            torch.save(data, f)

        save_file(data, self.sf_filename)

    def test_deserialization_safe(self):
        tweights = torch.load(self.pt_filename)
        weights = load_file(self.sf_filename)

        for k, v in weights.items():
            tv = tweights[k]
            self.assertTrue(torch.allclose(v, tv))
            self.assertEqual(v.device, torch.device("cpu"))

    @unittest.skipIf(not torch.cuda.is_available(), "Cuda is not available")
    def test_deserialization_device(self):
        with torch.device("cuda:0"):
            weights = load_file(self.sf_filename)
            self.assertEqual(weights["test"].device, torch.device("cpu"))

        torch.set_default_device(torch.device("cuda:0"))
        weights = load_file(self.sf_filename)
        self.assertEqual(weights["test"].device, torch.device("cpu"))
        torch.set_default_device(torch.device("cpu"))

        torch.set_default_device(torch.device(0))
        weights = load_file(self.sf_filename)
        self.assertEqual(weights["test"].device, torch.device("cpu"))
        torch.set_default_device(torch.device("cpu"))

    def test_empty_tensor_cpu_under_non_cpu_default_device(self):
        tensors = {
            "empty": torch.empty(0, dtype=torch.float32),
            "empty_2d": torch.empty((2, 0), dtype=torch.int64),
            "full": torch.tensor([1.0, 2.0], dtype=torch.float32),
        }
        binary = save(tensors)
        with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
            save_file(tensors, tmp.name)

            with torch.device("meta"):
                reloaded_bytes = load(binary)
                for name, expected in tensors.items():
                    self.assertEqual(
                        reloaded_bytes[name].device, torch.device("cpu"), name
                    )
                    self.assertEqual(reloaded_bytes[name].dtype, expected.dtype, name)
                    self.assertEqual(reloaded_bytes[name].shape, expected.shape, name)
                self.assertTrue(
                    torch.equal(reloaded_bytes["full"], tensors["full"].cpu())
                )

                for backend in ("mmap", "pread"):
                    reloaded = load_file(tmp.name, device="cpu", backend=backend)
                    for name, expected in tensors.items():
                        self.assertEqual(
                            reloaded[name].device,
                            torch.device("cpu"),
                            f"{backend}:{name}",
                        )
                        self.assertEqual(
                            reloaded[name].dtype, expected.dtype, f"{backend}:{name}"
                        )
                        self.assertEqual(
                            reloaded[name].shape, expected.shape, f"{backend}:{name}"
                        )
                    self.assertTrue(
                        torch.equal(reloaded["full"], tensors["full"].cpu())
                    )

                    with safe_open(
                        tmp.name, framework="pt", device="cpu", backend=backend
                    ) as f:
                        for name, expected in tensors.items():
                            got = f.get_tensor(name)
                            self.assertEqual(
                                got.device,
                                torch.device("cpu"),
                                f"{backend}:get_tensor:{name}",
                            )
                            self.assertEqual(
                                got.shape,
                                expected.shape,
                                f"{backend}:get_tensor:{name}",
                            )

                        sliced_empty = f.get_slice("empty")[:]
                        self.assertEqual(
                            sliced_empty.device,
                            torch.device("cpu"),
                            f"{backend}:slice:empty",
                        )
                        self.assertEqual(sliced_empty.shape, (0,))

                        sliced_empty_2d = f.get_slice("empty_2d")[1:, :]
                        self.assertEqual(
                            sliced_empty_2d.device,
                            torch.device("cpu"),
                            f"{backend}:slice:empty_2d",
                        )
                        self.assertEqual(sliced_empty_2d.shape, (1, 0))

                        sliced_full = f.get_slice("full")[:1]
                        self.assertEqual(
                            sliced_full.device,
                            torch.device("cpu"),
                            f"{backend}:slice:full",
                        )
                        self.assertTrue(
                            torch.equal(sliced_full, torch.tensor([1.0], device="cpu"))
                        )

            try:
                torch.set_default_device("meta")
                reloaded_default = load(binary)
                for name in tensors:
                    self.assertEqual(
                        reloaded_default[name].device,
                        torch.device("cpu"),
                        f"default_device:{name}",
                    )
            finally:
                torch.set_default_device("cpu")

    @unittest.skipIf(not torch.cuda.is_available(), "Cuda is not available")
    def test_deserialization_safe_gpu(self):
        # First time to hit disk
        tweights = torch.load(self.pt_filename, map_location="cuda:0")

        load_file(self.sf_filename, device=0)
        weights = load_file(self.sf_filename, device="cuda:0")

        for k, v in weights.items():
            tv = tweights[k]
            self.assertTrue(torch.allclose(v, tv))
            self.assertEqual(v.device, torch.device("cuda:0"))

    @unittest.skipIf(not torch.cuda.is_available(), "Cuda is not available")
    def test_deserialization_safe_gpu_slice(self):
        weights = {}
        with safe_open(self.sf_filename, framework="pt", device="cuda:0") as f:
            for k in f.keys():
                weights[k] = f.get_slice(k)[:1]
        tweights = torch.load(self.pt_filename, map_location="cuda:0")
        tweights = {k: v[:1] for k, v in tweights.items()}
        for k, v in weights.items():
            tv = tweights[k]
            self.assertTrue(torch.allclose(v, tv))
            self.assertEqual(v.device, torch.device("cuda:0"))

    @unittest.skipIf(torch.cuda.device_count() < 2, "Only 1 device available")
    def test_deserialization_safe_device_1(self):
        load_file(self.sf_filename, device=1)
        weights = load_file(self.sf_filename, device="cuda:1")
        tweights = torch.load(self.pt_filename, map_location="cuda:1")
        for k, v in weights.items():
            tv = tweights[k]
            self.assertTrue(torch.allclose(v, tv))
            self.assertEqual(v.device, torch.device("cuda:1"))


class SliceTestCase(unittest.TestCase):
    def setUp(self):
        self.tensor = torch.arange(6, dtype=torch.float32).reshape((1, 2, 3))
        self.data = {"test": self.tensor}
        self.local = "./tests/data/out_safe_pt_mmap_slice.safetensors"
        # Need to copy since that call mutates the tensors to numpy
        save_file(self.data.copy(), self.local)

    def test_cannot_serialize_a_non_contiguous_tensor(self):
        tensor = torch.arange(6, dtype=torch.float32).reshape((1, 2, 3))
        x = tensor[:, :, 1]
        data = {"test": x}
        self.assertFalse(
            x.is_contiguous(),
        )
        with self.assertRaises(ValueError):
            save_file(data, "./tests/data/out.safetensors")

    def test_cannot_serialize_shared(self):
        A = torch.arange(6, dtype=torch.float32).reshape((2, 3))
        B = A[:1]
        data = {"A": A, "B": B}
        with self.assertRaises(RuntimeError):
            save_file(data, "./tests/data/out.safetensors")

        B = A[1:]
        data = {"A": A, "B": B}
        with self.assertRaises(RuntimeError):
            save_file(data, "./tests/data/out.safetensors")

    def test_deserialization_slice(self):
        with safe_open(self.local, framework="pt") as f:
            _slice = f.get_slice("test")
            self.assertEqual(_slice.get_shape(), [1, 2, 3])
            self.assertEqual(_slice.get_dtype(), "F32")
            tensor = _slice[:, :, 1:2]

        self.assertTrue(torch.equal(tensor, torch.Tensor([[[1.0], [4.0]]])))
        self.assertTrue(torch.equal(tensor, self.tensor[:, :, 1:2]))

        buffer = tensor.numpy()
        if sys.byteorder == "big":
            buffer.byteswap(inplace=True)
        buffer = buffer.tobytes()
        self.assertEqual(
            buffer,
            b"\x00\x00\x80?\x00\x00\x80@",
        )

    def test_deserialization_metadata(self):
        with safe_open(self.local, framework="pt") as f:
            metadata = f.metadata()
        self.assertEqual(metadata, None)

        # Save another one *with* metadata
        tensor = torch.arange(6, dtype=torch.float32).reshape((1, 2, 3))
        data = {"test": tensor}
        local = "./tests/data/out_safe_pt_mmap2.safetensors"
        # Need to copy since that call mutates the tensors to numpy
        save_file(data, local, metadata={"Something": "more"})
        with safe_open(local, framework="pt") as f:
            metadata = f.metadata()
        self.assertEqual(metadata, {"Something": "more"})
