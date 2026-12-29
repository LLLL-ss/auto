"""Offline contracts for the direct accelerator detector and replay profiling."""
import numpy as np
import torch

from ruralav.perception import inference
from tools import benchmark_pipeline


def test_only_dense_class_predictions_use_host_postprocessing():
    from types import SimpleNamespace
    predictor = SimpleNamespace(model=SimpleNamespace(names=['car', 'person'], end2end=False))
    prediction = torch.randn(1, 6, 720, dtype=torch.float16)
    outputs = (prediction, {})
    assert inference._camera_predictions(outputs, predictor) is prediction
    for other in (torch.ones(1, 6, 6), torch.ones(1, 720, 6), torch.ones(2, 6, 720),
                  torch.ones(1, 9, 720), torch.ones(1, 6, 720, dtype=torch.int32)):
        data = (other, {})
        assert inference._camera_predictions(data, predictor) is data
    predictor.model.end2end = True
    assert inference._camera_predictions(outputs, predictor) is outputs


def test_fused_detector_keeps_outputs_and_needs_no_stride_readback():
    from ultralytics.nn.tasks import DetectionModel

    # Real YOLO inference on a small input, no downloads and no accelerator required.
    torch.manual_seed(24)
    model = DetectionModel("yolo26n.yaml", nc=2, verbose=False).eval()
    image = np.random.default_rng(2).integers(0, 256, (64, 96, 3), dtype=np.uint8)
    settings = dict(device="cpu", imgsz=96, conf=0., max_det=12, classes=[0, 1])
    expected = inference.torch_detection_rows(model, image, **settings)
    assert len(expected) and any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())
    inference.prepare_direct_detector(model, "cpu")
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())
    # The stride of this fixed network was resolved at startup. No per-image
    # host scalar transfer should be needed for padding.
    model.stride = None
    actual = inference.torch_detection_rows(model, image, **settings)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4)


def test_profile_keeps_stage_boundaries_and_omits_unmeasured_fields():
    result = benchmark_pipeline.stage_summary([
        {"detect": 20., "pipeline": 100., "ranging": 35., "wiper_active": 1},
        {"detect": 10., "pipeline": 80.},
    ])
    assert result["detect"] == {"p50_ms": 15., "p95_ms": 19.5, "samples": 2}
    assert result["ranging"]["samples"] == 1
    assert "wiper_active" not in result and "guidance" not in result
