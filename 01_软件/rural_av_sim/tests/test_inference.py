"""Check that graph replay consumes current input, including after shape changes."""
import pytest
import torch
from torch import nn

from ruralav.perception.inference import FixedShapeInference
from ruralav.perception.metric_depth import _use_sdpa


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"))])
def test_current_input_and_shape_changes(device):
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU()).to(device).eval()
    runner = FixedShapeInference(model)
    with torch.inference_mode():
        for size in (16, 16, 24, 16):
            value = torch.randn(1, 3, size, size, device=device)
            expected = model(value)
            actual = runner(value).clone()
            torch.testing.assert_close(actual, expected)
    if device == "cuda":
        assert runner.graph is not None and not runner.error


def test_capture_failure_falls_back_on_the_current_frame(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    runner = FixedShapeInference(lambda x: x * 2)

    def fail(_):
        raise RuntimeError("capture unsupported")

    monkeypatch.setattr(runner, "_capture", fail)
    for value in (3., 7.):
        tensor = torch.tensor([value], device="cuda")
        torch.testing.assert_close(runner(tensor), tensor * 2)
    assert not runner.enabled and runner.error == "capture unsupported"


def test_sdpa_reaches_attention_inside_chunked_blocks():
    from ruralav.config import resolve_path
    from ruralav.perception.metric_depth import _module

    vendor = _module(resolve_path("third_party/Metric3D/mono/model/backbones/ViT_DINO_reg.py"),
                     "test_metric3d_attention")
    attention = vendor.Attention(48, 3, qkv_bias=True).eval()
    encoder = nn.Module()
    encoder.blocks = nn.ModuleList([nn.ModuleList([nn.Identity(), nn.Module()])])
    encoder.blocks[0][1].attn = attention
    value = torch.randn(2, 37, 48)
    with torch.inference_mode():
        expected = attention(value)
        assert _use_sdpa(encoder) == 1
        torch.testing.assert_close(attention(value), expected, atol=1e-6, rtol=1e-5)
        assert _use_sdpa(encoder) == 0
