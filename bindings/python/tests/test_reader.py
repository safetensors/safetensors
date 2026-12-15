import json
import os
import struct
import tempfile
import threading
import unittest
from typing import NamedTuple

import numpy as np

from safetensors import Reader, safe_open
from safetensors.numpy import save_file


class ReadJob(NamedTuple):
    path: str
    offset: int
    nbytes: int
    dest: int


def addr(array: np.ndarray) -> int:
    return array.ctypes.data


class ReaderTestCase(unittest.TestCase):
    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".bin")
        os.close(fd)
        rng = np.random.default_rng(0)
        # 3 chunks and a bit: big jobs are split across workers
        self.data = rng.integers(0, 256, size=(25 << 20) + 12345, dtype=np.uint8)
        self.data.tofile(self.path)

    def tearDown(self):
        os.remove(self.path)

    def check(self, reader, ranges):
        outs = [np.zeros(n, dtype=np.uint8) for _, n in ranges]
        reader.read_into(
            [(self.path, off, n, addr(o)) for (off, n), o in zip(ranges, outs)]
        )
        for (off, n), out in zip(ranges, outs):
            np.testing.assert_array_equal(out, self.data[off : off + n])

    def test_unaligned_and_large_ranges(self):
        ranges = [(0, 4096), (1, 7), (4095, (17 << 20) + 3), (12, len(self.data) - 12)]
        for direct in (True, False):
            for threads in (0, 1, 8):
                with self.subTest(direct=direct, threads=threads):
                    self.check(Reader(threads=threads, direct=direct), ranges)

    def test_named_tuple_jobs_and_stats(self):
        reader = Reader()
        out = np.zeros(1000, dtype=np.uint8)
        reader.read_into([ReadJob(self.path, 500, 1000, addr(out))])
        np.testing.assert_array_equal(out, self.data[500:1500])
        reader.read_into([])
        reader.read_into([ReadJob(self.path, 0, 0, 0)])
        self.assertEqual(reader.read_bytes, 1000)
        self.assertEqual(reader.read_calls, 3)
        self.assertEqual(repr(reader), "Reader(threads=8, direct=True)")

    def test_concurrent_callers(self):
        reader = Reader(threads=4)
        errors = []

        def run(seed):
            try:
                rng = np.random.default_rng(seed)
                for _ in range(20):
                    ranges = []
                    for _ in range(8):
                        n = int(rng.integers(1, 3 << 20))
                        off = int(rng.integers(0, len(self.data) - n))
                        ranges.append((off, n))
                    self.check(reader, ranges)
            except Exception as e:  # pragma: no cover
                errors.append(e)

        threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])

    def test_past_the_end(self):
        out = np.zeros(200, dtype=np.uint8)
        for direct in (True, False):
            with self.subTest(direct=direct):
                with self.assertRaises(OSError):
                    Reader(direct=direct).read_into(
                        [(self.path, len(self.data) - 100, 200, addr(out))]
                    )

    def test_missing_file(self):
        out = np.zeros(4, dtype=np.uint8)
        missing = self.path + ".missing"
        with self.assertRaises(FileNotFoundError) as cm:
            Reader().read_into([(missing, 0, 4, addr(out))])
        self.assertEqual(cm.exception.filename, missing)

    def test_invalid_jobs(self):
        reader = Reader()
        with self.assertRaises(ValueError):
            reader.read_into([(self.path, 0, 4, 0)])
        with self.assertRaises(ValueError):
            Reader(threads=1000)
        with self.assertRaises(ValueError):
            reader.read_into([(self.path, 0, 4)])
        with self.assertRaises(TypeError):
            reader.read_into([(self.path, "0", 4, 1)])

    def test_tensor_bytes_match_get_tensor(self):
        fd, path = tempfile.mkstemp(suffix=".safetensors")
        os.close(fd)
        try:
            tensors = {
                "a": np.arange(3 * 1000, dtype=np.float32).reshape(3, 1000),
                "b": np.arange(7, dtype=np.int16),
            }
            save_file(tensors, path)
            with open(path, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n))
            reader = Reader()
            for name, tensor in tensors.items():
                start, end = header[name]["data_offsets"]
                out = np.empty_like(tensor)
                reader.read_into([(path, 8 + n + start, end - start, addr(out))])
                with safe_open(path, framework="np") as f:
                    np.testing.assert_array_equal(out, f.get_tensor(name))
            # one expert row of "a"
            row = np.empty(1000, dtype=np.float32)
            start = header["a"]["data_offsets"][0] + row.nbytes
            reader.read_into([(path, 8 + n + start, row.nbytes, addr(row))])
            np.testing.assert_array_equal(row, tensors["a"][1])
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
