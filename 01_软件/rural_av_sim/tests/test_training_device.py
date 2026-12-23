"""Offline training device selection; never initialize accelerator hardware."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tools import train_rural_segformer as rural
from tools import train_turn_segformer as turn


@pytest.mark.parametrize("module", [rural, turn])
@pytest.mark.parametrize("location", ["torch", "torch_npu"])
def test_select_exact_npu(monkeypatch, module, location):
    runtime = SimpleNamespace(is_available=lambda: True, device_count=lambda: 3,
                              set_device=Mock())
    extension = SimpleNamespace()
    monkeypatch.delattr(torch, "npu", raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", extension)
    monkeypatch.setattr(torch if location == "torch" else extension, "npu", runtime, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("CUDA probe"))
    monkeypatch.setattr(torch, "device", str)
    assert module.training_device("npu", 2) == "npu:2"
    runtime.set_device.assert_called_once_with(2)


@pytest.mark.parametrize("available,index", [(False, 0), (True, -1), (True, 1)])
def test_bad_npu_never_selects_another_device(monkeypatch, available, index):
    runtime = SimpleNamespace(is_available=lambda: available, device_count=lambda: 1,
                              set_device=Mock())
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=runtime))
    with pytest.raises(RuntimeError, match=f"npu:{index}"):
        rural.training_device("npu", index)
    runtime.set_device.assert_not_called()


@pytest.mark.parametrize("cuda", [True, False])
def test_auto_keeps_original_policy(monkeypatch, cuda):
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    assert turn.training_device("auto").type == ("cuda" if cuda else "cpu")
    assert turn.training_device("cpu").type == "cpu"


def test_broken_extension(monkeypatch):
    monkeypatch.delattr(torch, "npu", raising=False)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    with pytest.raises(RuntimeError, match="torch_npu"):
        rural.training_device("npu")
