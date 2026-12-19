import importlib
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file


@pytest.fixture
def convert_module(monkeypatch):
    pytest.importorskip("huggingface_hub")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return importlib.import_module("convert")


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    ],
    ids=str,
)
def test_convert_file_preserves_nan(tmp_path, convert_module, dtype):
    tensors = {
        "weight": torch.tensor(
            [[float("nan"), 1.0], [float("inf"), -0.0]], dtype=dtype
        ),
        "scalar": torch.tensor(float("nan"), dtype=dtype),
        "empty": torch.empty((2, 0), dtype=dtype),
    }
    pt_filename = str(tmp_path / "pytorch_model.bin")
    sf_filename = str(tmp_path / "model.safetensors")
    torch.save(tensors, pt_filename)

    convert_module.convert_file(pt_filename, sf_filename, discard_names=[])

    reloaded = load_file(sf_filename)
    for name, expected in tensors.items():
        actual = reloaded[name]
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert torch.equal(
            actual.reshape(-1).view(torch.uint8),
            expected.reshape(-1).view(torch.uint8),
        )


@pytest.mark.parametrize(
    "original,reloaded",
    [
        (torch.zeros(2), torch.ones(2)),
        (torch.zeros(2), torch.zeros(1, 2)),
        (torch.zeros(2), torch.zeros(2, dtype=torch.int32)),
        (
            torch.tensor([0x7FC00000], dtype=torch.int32).view(torch.float32),
            torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32),
        ),
    ],
    ids=["values", "shape", "dtype", "nan_payload"],
)
def test_convert_file_rejects_mismatched_tensors(
    tmp_path, monkeypatch, convert_module, original, reloaded
):
    pt_filename = str(tmp_path / "pytorch_model.bin")
    sf_filename = str(tmp_path / "model.safetensors")
    torch.save({"weight": original}, pt_filename)
    monkeypatch.setattr(convert_module, "load_file", lambda _: {"weight": reloaded})

    with pytest.raises(
        RuntimeError, match="The output tensors do not match for key weight"
    ):
        convert_module.convert_file(pt_filename, sf_filename, discard_names=[])
