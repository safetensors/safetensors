import os
import sys
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

import safetensors
from safetensors import SafetensorError
from safetensors.torch import save_file

pytestmark = pytest.mark.skipif(
    os.name != "posix" or sys.byteorder != "little",
    reason="Reader requires little-endian Unix",
)
DEVICES = ["cpu"]
if torch.cuda.is_available():
    DEVICES.append("cuda")
if torch.backends.mps.is_available() and tuple(
    int(n) for n in torch.__version__.split(".")[:2]
) >= (2, 12):
    DEVICES.append("mps")


@pytest.fixture
def bank(tmp_path):
    data = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3)
    path = tmp_path / "bank.safetensors"
    save_file({"bank": data, "z": torch.tensor([1 + 2j])}, path)
    return path, data


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_slot_reuse_and_batch_close(bank, tmp_path, device, direct):
    path, data = bank
    other = tmp_path / "other.safetensors"
    whole = torch.arange(64)
    save_file({"other": whole}, other)
    with safetensors.Reader([path, other], threads=1, direct=direct) as reader:
        slots = torch.full((42, 2, 3), -1.0, device=device)
        out = torch.empty_like(whole, device=device)
        if device == "mps":
            torch.mps.synchronize()
        first = reader.read("bank", 2, slots[1])
        second = reader.read("bank", 0, slots[2])
        second.wait()
        first.wait()
        assert torch.equal(slots[1:3].cpu(), data[[2, 0]])
        reader.read_many([]).wait()
        rows = [i % len(data) for i in range(40)]
        request = reader.read_many(
            [("bank", i, slots[j]) for j, i in enumerate(rows, start=1)]
            + [("other", None, out)]
        )
    assert request.done()
    request.wait()
    request.wait()
    assert torch.equal(slots[1:-1].cpu(), data[rows])
    assert torch.all(slots[[0, -1]].cpu() == -1)
    assert torch.equal(out.cpu(), whole)
    reader.close()
    with pytest.raises(SafetensorError, match="closed"):
        reader.read("bank", 2, slots[1])


@pytest.mark.parametrize(
    "index",
    [
        None,
        -1,
        slice(4, 4),
        slice(0, 1, 2),
        slice(-2, 20),
        (1, -1, slice(1, None)),
        (1, Ellipsis),
        (slice(3, 3), slice(None, None, 2)),
    ],
)
def test_contiguous_selection(bank, index):
    path, data = bank
    expected = data if index is None else data[index]
    out = torch.empty_like(expected)
    with (
        safetensors.Reader(path) as reader,
        safetensors.safe_open(path, framework="pt", device="cpu") as handle,
    ):
        reader.read("bank", index, out).wait()
        if index is not None:
            assert torch.equal(out, handle.get_slice("bank")[index])
    assert torch.equal(out, expected)


def test_validation_precedes_writes_and_version_changes(bank):
    path, data = bank
    out = torch.full_like(data, -1)
    with safetensors.Reader(path) as reader:
        first = ("bank", slice(0, 2), out[:2])
        for invalid in [
            ("bank", 2, out[1]),
            ("bank", 2, out[2, 0]),
            ("bank", 2, out[2].double()),
            ("bank", 2, torch.empty(3, 2).t()),
            ("bank", 2, torch.empty((2, 3), device="meta")),
            ("bank", 2, torch._neg_view(out[2])),
            ("z", None, torch.empty(1, dtype=torch.complex64).conj()),
            ("bank", 2, object()),
            ("bank", 2, torch.empty(2, 3, requires_grad=True)),
            ("bank", (slice(None), 1), torch.empty(4, 3)),
            ("bank", slice(None, None, 2), out[2:]),
            ("bank", True, out[2]),
            ("missing", None, out),
        ]:
            before = out._version
            with pytest.raises(SafetensorError):
                reader.read_many([first, invalid])
            assert out._version == before
            assert torch.all(out == -1)
        reader.read(*first).wait()
        assert torch.equal(out[:2], data[:2])


def test_active_reservation_rejects_alias_before_notification(bank, monkeypatch):
    path, data = bank
    out = torch.full_like(data, -1)
    entered, release = threading.Event(), threading.Event()
    increment = torch.autograd.graph.increment_version

    def pause(outputs):
        entered.set()
        assert release.wait(5)
        increment(outputs)

    monkeypatch.setattr(torch.autograd.graph, "increment_version", pause)
    with safetensors.Reader(path) as reader, ThreadPoolExecutor(1) as workers:
        first = workers.submit(reader.read, "bank", slice(0, 2), out[:2])
        try:
            assert entered.wait(5)
            before = out._version
            with pytest.raises(SafetensorError, match="overlap"):
                reader.read("bank", 2, out[1])
            assert out._version == before
            assert torch.all(out == -1)
        finally:
            release.set()
        first.result().wait()
        assert torch.equal(out[:2], data[:2])


def test_close_includes_a_read_during_version_notification(bank, monkeypatch):
    path, data = bank
    out = torch.full_like(data, -1)
    entered, release = threading.Event(), threading.Event()
    increment = torch.autograd.graph.increment_version

    def pause(outputs):
        with pytest.raises(SafetensorError, match="cannot close"):
            reader.close()
        entered.set()
        assert release.wait(5)
        increment(outputs)

    monkeypatch.setattr(torch.autograd.graph, "increment_version", pause)
    with safetensors.Reader(path) as reader, ThreadPoolExecutor(2) as workers:
        read = workers.submit(reader.read, "bank", None, out)
        try:
            assert entered.wait(5)
            close = workers.submit(reader.close)
            until = time.monotonic() + 5
            while True:
                try:
                    reader.read_many([])
                except SafetensorError as exc:
                    assert "closed" in str(exc)
                    break
                assert time.monotonic() < until
            assert not close.done()
        finally:
            release.set()
        close.result(timeout=5)
        request = read.result(timeout=5)
        assert request.done()
        request.wait()
        assert torch.equal(out, data)


def test_autograd_detects_writes_to_saved_output(bank):
    path, data = bank
    out = torch.ones_like(data)
    x = torch.ones_like(data, requires_grad=True)
    y = (x * out).sum()
    with safetensors.Reader(path) as reader:
        reader.read("bank", None, out).wait()
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.backward()


def test_reader_rejects_mutation_of_saved_tensors(bank):
    path, data = bank
    out = torch.ones_like(data)
    x = torch.ones_like(out, requires_grad=True)
    with safetensors.Reader(path) as reader:
        with torch.autograd.graph.allow_mutation_on_saved_tensors():
            loss = (x * out).sum()
            version = out._version
            reader.read_many([]).wait()
            with pytest.raises(SafetensorError):
                reader.read("bank", None, out)
            assert out._version == version
            assert torch.all(out == 1)
            loss.backward()
            assert torch.equal(x.grad, out)
        reader.read("bank", None, out).wait()
        assert torch.equal(out, data)


@pytest.mark.parametrize("inference", [False, True])
def test_forward_gradient_rejected_before_any_output_changes(bank, inference):
    path, data = bank
    out = torch.full_like(data[0], -1)
    forward = torch.autograd.forward_ad
    with safetensors.Reader(path) as reader, forward.dual_level():
        dual = forward.make_dual(torch.zeros_like(out), torch.ones_like(out))
        versions = out._version, dual._version
        with torch.inference_mode(inference):
            with pytest.raises(SafetensorError, match="gradient"):
                reader.read_many([("bank", 0, out), ("bank", 1, dual)])
            assert (out._version, dual._version) == versions
            assert torch.all(out == -1)
            assert torch.all(dual == 0)
            reader.read("bank", 0, out).wait()
            assert torch.equal(out, data[0])


def test_dropped_handles_and_direct_file_identity(bank):
    path, data = bank
    reader = safetensors.Reader(path, direct=True)
    path.rename(path.with_suffix(".old"))
    save_file({"bank": data + 1}, path)
    out = torch.empty_like(data)
    reader.read("bank", 2, out[0])
    request = reader.read("bank", 3, out[1])
    del reader
    assert request.done()
    request.wait()
    assert torch.equal(out[:2], data[2:])


def test_completed_request_does_not_pin_its_output(bank):
    path, data = bank
    with safetensors.Reader(path) as reader:
        out = torch.empty_like(data)
        owner = weakref.ref(out)
        request = reader.read("bank", None, out)
        del out
        request.wait()
    assert request.done()
    assert owner() is None


def test_bad_paths(bank):
    path, _ = bank
    with pytest.raises(SafetensorError, match="more than one file"):
        safetensors.Reader([path, path])
    with pytest.raises(FileNotFoundError):
        safetensors.Reader(path.with_suffix(".missing"))
    with pytest.raises(SafetensorError):
        safetensors.Reader([])
    with pytest.raises(SafetensorError):
        safetensors.Reader(path, threads=0)


@pytest.mark.parametrize("device", DEVICES)
def test_read_across_a_chunk_boundary(tmp_path, device):
    path = tmp_path / "big.safetensors"
    data = torch.arange((1 << 22) + 1, dtype=torch.float32)
    save_file({"data": data}, path)
    with (
        torch.inference_mode(),
        safetensors.Reader(path, threads=1, direct=True) as reader,
    ):
        out = torch.empty_like(data, device=device)
        if device == "mps":
            torch.mps.synchronize()
        reader.read("data", None, out).wait()
        assert torch.equal(out.cpu(), data)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_waits_for_prior_stream_work(bank):
    path, data = bank
    stream = torch.cuda.Stream()
    with safetensors.Reader(path) as reader, torch.cuda.stream(stream):
        out = torch.empty_like(data, device="cuda")
        reader.read("bank", None, out).wait()
        out.zero_()
        torch.cuda._sleep(10_000_000)
        out.zero_()
        reader.read("bank", None, out).wait()
        assert torch.equal(out.cpu(), data)


def test_read_failure_is_replayable_after_close(bank):
    path, data = bank
    with safetensors.Reader(path) as reader:
        path.write_bytes(b"")
        request = reader.read("bank", None, torch.empty_like(data))
    assert request.done()
    for _ in range(2):
        with pytest.raises(SafetensorError, match="read 0"):
            request.wait()


def test_invalid_storage_and_failed_notification_leave_slot_reusable(bank, monkeypatch):
    path, data = bank
    out = torch.full_like(data, -1)
    bad = torch.empty_like(data)
    bad.untyped_storage().resize_(1)

    def fail(_):
        raise RuntimeError("cannot notify autograd")

    with safetensors.Reader(path) as reader:
        with pytest.raises(SafetensorError, match="storage"):
            reader.read("bank", None, bad)
        with monkeypatch.context() as patch:
            patch.setattr(torch.autograd.graph, "increment_version", fail)
            with pytest.raises(RuntimeError, match="cannot notify"):
                reader.read("bank", None, out)
        assert torch.all(out == -1)
        reader.read("bank", None, out).wait()
        assert torch.equal(out, data)
