import multiprocessing
import os
import sys
import tempfile
import threading

import numpy as np
import pytest
import torch

from safetensors import safe_open
from safetensors.numpy import load_file as load_file_np
from safetensors.numpy import save_file as save_file_np
from safetensors.torch import load_file as load_file_pt
from safetensors.torch import save_file as save_file_pt


NUM_THREADS = 4
NUM_ITERATIONS = 10


def run_thread_pool(save_worker, barrier, tensors):
    try:
        # the default thread switch interval is 5 milliseconds
        orig_switch = sys.getswitchinterval()
        sys.setswitchinterval(0.000001)  # in seconds

        tasks = [
            threading.Thread(target=save_worker, args=(tensors, barrier))
            for _ in range(NUM_THREADS)
        ]
        [t.start() for t in tasks]
        [t.join() for t in tasks]
    finally:
        sys.setswitchinterval(orig_switch)
        # just in case one of the threads never started, to avoid a deadlock
        barrier.abort()


def test_multithreaded_roundtripping_numpy():
    def save_worker(tensors, barrier):
        barrier.wait()
        for _ in range(NUM_ITERATIONS):
            # NamedTemporaryFile can't be reopened on Windows (ERROR_SHARING_VIOLATION
            # due to delete-on-close semantics), so use a TemporaryDirectory + path join.
            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "test.safetensors")
                save_file_np(tensors, path)
                loaded_tensors = load_file_np(path)
                for name, tensor in tensors.items():
                    assert np.all(loaded_tensors[name] == tensor)

    tensors = {
        "1": np.random.randn(5, 25),
        "2": np.random.randn(876, 768, 2),
        "3": np.ones(5000),
        "4": np.array(5000.0),
        "5": np.array(768, dtype=np.int32),
    }

    run_thread_pool(save_worker, threading.Barrier(NUM_THREADS), tensors)


def test_multithreaded_roundtripping_torch():
    def save_worker(tensors, barrier):
        barrier.wait()
        for _ in range(NUM_ITERATIONS):
            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "test.safetensors")
                save_file_pt(tensors, path)
                loaded_tensors = load_file_pt(path)
                for name, tensor in tensors.items():
                    assert torch.all(loaded_tensors[name] == tensor)

    tensors = {
        "1": torch.randn(5, 25),
        "2": torch.randn(876, 768, 2),
        "3": torch.ones(5000),
        "4": torch.tensor(5000.0),
        "5": torch.tensor(768, dtype=torch.int32),
    }

    run_thread_pool(save_worker, threading.Barrier(NUM_THREADS), tensors)


def first_mps_slices(path):
    sys.setswitchinterval(1e-6)
    f = safe_open(path, framework="pt", device="mps")
    barrier = threading.Barrier(16)

    def work(i):
        barrier.wait()
        assert f.get_slice("a")[i : i + 2].shape == (2, 8)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


@pytest.mark.skipif(
    not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
    reason="MPS is not available",
)
def test_first_mps_slices_from_many_threads():
    # the first read to MPS in a process checks torch's version once: threads
    # doing it together used to deadlock about every other run. Only a fresh
    # process does a first read, and only a child can be killed when it hangs.
    spawn = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "a.safetensors")
        save_file_pt({"a": torch.zeros(32, 8)}, path)
        for _ in range(4):
            child = spawn.Process(target=first_mps_slices, args=(path,))
            child.start()
            child.join(30)
            hung = child.is_alive()
            if hung:
                child.kill()
                child.join()
            assert not hung and child.exitcode == 0
