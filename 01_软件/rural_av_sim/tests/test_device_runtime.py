"""Explicit inference profiles must never select a different accelerator."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ruralav.config import ConfigError, apply_camera_profile, load_config, resolve_device


def test_unavailable_explicit_cuda_is_an_error_but_auto_still_works(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device({"device": "auto"}) == "cpu"
    with pytest.raises(ConfigError, match="CUDA"):
        resolve_device({"device": "cuda"})


def test_npu_never_falls_through_to_cuda_or_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    with pytest.raises(ConfigError, match="torch_npu"):
        resolve_device({"device": "npu"})
    assert resolve_device({"device": "cpu"}) == "cpu"


@pytest.mark.parametrize("location", ["torch_npu", "torch"])
def test_select_second_visible_npu_and_reject_missing_card(monkeypatch, location):
    runtime = SimpleNamespace(is_available=lambda: True, device_count=lambda: 2,
                              set_device=lambda i: setattr(runtime, "current", i))
    extension = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "torch_npu", extension)
    monkeypatch.setattr(torch if location == "torch" else extension, "npu", runtime, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("CUDA probe"))
    assert resolve_device({"device": "npu:1"}) == "npu:1"
    assert runtime.current == 1
    with pytest.raises(ConfigError, match="npu:2"):
        resolve_device({"device": "npu:2"})
    assert runtime.current == 1


@pytest.mark.parametrize("base,env,camera,expected", [
    ("auto", "npu:1", "auto", "npu:1"),
    ("npu:1", "", "cuda", "npu:1"),
    ("cpu", "npu:1", "npu:0", "cpu"),
    ("cuda", "", "cpu", "cuda"),
    ("auto", "", "cpu", "cpu"),
    ("auto", "", "auto", "auto"),
])
def test_matching_camera_respects_explicit_device_and_keeps_auto_selection(monkeypatch, base, env, camera, expected):
    monkeypatch.setenv("RURALAV_DEVICE", env)
    profile = dict(match=["live_*"], device=camera, camera=dict(horizon_ratio=.37))
    cfg = load_config(overrides=dict(device=base, camera_profiles=[profile]))
    selected, _ = apply_camera_profile(cfg, "live_camera0")
    assert selected["device"] == expected
    assert selected["camera"]["horizon_ratio"] == .37
    assert cfg["camera_profiles"][0] == profile


@pytest.mark.parametrize("base,camera", [("npu:1", {}), ("auto", {"device": "npu"})])
def test_camera_cannot_restore_cuda_only_inference_on_npu(monkeypatch, base, camera):
    monkeypatch.delenv("RURALAV_DEVICE", raising=False)
    profile = dict(match=["live_*"], frontend_process=True, **camera,
                   segmentation=dict(segformer=dict(fp16=True, cuda_graph=True)),
                   obstacles=dict(fp16=True, cuda_graph=True, hazards=dict(cuda_only=True, fp16=True),
                                  distance=dict(metric_depth=dict(cuda_only=True, half=True, cuda_graph=True,
                                                                  attention="sdpa", depth_only=False))))
    cfg = load_config("configs/fast.yaml", overrides=dict(device=base, camera_profiles=[profile]))
    selected, _ = apply_camera_profile(cfg, "live_camera0")
    assert selected["device"] == ("npu:1" if base == "npu:1" else "npu:0")
    assert not selected["frontend_process"]
    seg, obs = selected["segmentation"], selected["obstacles"]
    assert not seg["segformer"]["fp16"] and not seg["segformer"]["cuda_graph"]
    assert not obs["fp16"] and not obs["cuda_graph"]
    assert obs["hazards"]["enabled"] and not obs["hazards"]["cuda_only"] and not obs["hazards"]["fp16"]
    depth = obs["distance"]["metric_depth"]
    assert depth["attention"] == "eager" and depth["depth_only"]
    assert not depth["cuda_only"] and not depth["half"] and not depth["cuda_graph"]
    assert not depth["enabled"] and not seg["refinement"]["enabled"]


@pytest.mark.parametrize("invalid", ["npu:-1", "npu:1:2", "gpu", "cpU:4", "", None])
def test_reject_invalid_device_before_running_pipeline(invalid):
    with pytest.raises(ConfigError, match="device"):
        load_config(overrides={"device": invalid})


@pytest.mark.parametrize("name,want", [("carla_cuda", "cuda"), ("cloud_ascend", "npu:0"),
                                      ("vehicle_ascend", "npu:0")])
def test_replay_profiles_do_not_open_vehicle_transport(name, want):
    cfg = load_config(f"configs/{name}.yaml")
    assert cfg["device"] == want
    assert not cfg["vehicle"]["enabled"] and cfg["vehicle"]["transport"]["dry_run"]
    if want.startswith("npu"):
        assert not cfg["obstacles"]["hazards"]["cuda_only"]
        assert not cfg["obstacles"]["distance"]["metric_depth"]["cuda_only"]


def test_device_selection_preserves_camera_and_safety_profiles(monkeypatch):
    from pathlib import Path
    from ruralav.config import LIVE_VEHICLE_CONFIG
    carla = Path(__file__).resolve().parents[3]/"CARLA"
    reference = load_config("configs/cloud_ascend.yaml")
    for path in (None, LIVE_VEHICLE_CONFIG, carla/"client_lane.yaml", carla/"client_vision.yaml",
                 carla/"client_carla.yaml", "configs/vehicle_ascend.yaml"):
        monkeypatch.delenv("RURALAV_DEVICE", raising=False)
        before = load_config(path)
        monkeypatch.setenv("RURALAV_DEVICE", "npu:1")
        cfg = load_config(path)
        assert cfg["device"] == ("npu:1" if before["device"] == "auto" else before["device"])
        assert cfg["segmentation"]["refinement"]["enabled"]
        for key in ("obstacles", "segmentation", "advisory", "road_guidance"):
            assert cfg[key] == reference[key], (path, key)
        for key in ("vehicle", "camera", "calibration", "road"):
            assert cfg[key] == before[key]
    assert load_config("configs/carla_cuda.yaml")["device"] == "cuda"


def test_model_forward_and_host_postprocess_preserve_classes_coordinates_and_input_color():
    from ruralav.perception.inference import torch_detection_rows

    class Network(torch.nn.Module):
        stride = torch.tensor([32])
        end2end = True

        def forward(self, x):
            # First confidence is the red channel of the input. The second class is excluded.
            return (x.new_tensor([[[8., 8., 40., 24., 0., 9.], [9., 9., 40., 24., .9, 1.]]])
                    + x[0, 0, 10, 10] * x.new_tensor([0., 0., 0., 0., 1., 0.])), {}

    image = np.zeros((16, 32, 3), np.uint8)
    image[:, :, 2] = 255
    out = torch_detection_rows(Network(), image, device="cpu", imgsz=64, conf=.2, classes=[9], max_det=5)
    np.testing.assert_allclose(out, [[4., 4., 20., 12., 1., 9.]])
    assert torch_detection_rows(Network(), image*0, device="cpu", imgsz=64, conf=.2,
                                classes=[9], max_det=5).shape == (0, 6)


def test_non_cuda_metric_depth_anchors_follow_features():
    from ruralav.perception.metric_depth import _depth_anchors
    decoder = torch.nn.Module()
    decoder.num_depth_regressor_anchor = 3
    decoder.min_val, decoder.max_val = 1., 100.
    values = _depth_anchors(decoder, torch.zeros(2, 3, 4, 4))
    torch.testing.assert_close(values[:, :, 0, 0], torch.tensor([[1., 10., 100.]]*2))
    assert "depth_expectation_anchor" not in decoder.state_dict()
