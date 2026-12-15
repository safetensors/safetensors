"""Throughput of `safetensors.Reader` on expert-sized random reads.

    python benches/reader_bench.py path/to/model.safetensors [--row-mib 3] [--rows 64] [--rounds 5]

Each round reads `--rows` random ranges of `--row-mib` MiB (the shape of one
decode step's expert misses) into numpy buffers, with:

- `python`:  one thread, `f.seek` + `f.readinto` (what works everywhere, Windows included)
- `cached`:  `Reader(direct=False)`, through the page cache
- `direct`:  `Reader(direct=True)`, around the page cache where the OS allows it

Use a file larger than RAM, or drop the page cache between runs, to see the
disk rather than the cache: `cached` and `python` warm the cache for each other.
"""

import argparse
import os
import time

import numpy as np

from safetensors import Reader


def ranges(size, row, rows, rng):
    starts = rng.integers(0, size - row, size=rows)
    return [(int(s), row) for s in starts]


def python_read(path, jobs, outs):
    with open(path, "rb", buffering=0) as f:
        for (off, n), out in zip(jobs, outs):
            f.seek(off)
            f.readinto(memoryview(out))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--row-mib", type=float, default=3)
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    size = os.path.getsize(args.path)
    row = int(args.row_mib * (1 << 20))
    rng = np.random.default_rng(0)
    outs = [np.empty(row, dtype=np.uint8) for _ in range(args.rows)]
    readers = {
        "cached": Reader(threads=args.threads, direct=False),
        "direct": Reader(threads=args.threads, direct=True),
    }
    print(
        f"{args.path}: {size / 2**30:.1f} GiB, {args.rows} rows of {args.row_mib} MiB per round"
    )
    for name in ["python", "cached", "direct"]:
        times = []
        for _ in range(args.rounds):
            jobs = ranges(size, row, args.rows, rng)
            t = time.perf_counter()
            if name == "python":
                python_read(args.path, jobs, outs)
            else:
                readers[name].read_into(
                    [
                        (args.path, off, n, out.ctypes.data)
                        for (off, n), out in zip(jobs, outs)
                    ]
                )
            times.append(time.perf_counter() - t)
        best = min(times)
        gbs = args.rows * row / best / 1e9
        print(
            f"  {name:7s} best {best * 1e3:8.1f} ms  {gbs:6.2f} GB/s  (median {sorted(times)[len(times) // 2] * 1e3:.1f} ms)"
        )


if __name__ == "__main__":
    main()
