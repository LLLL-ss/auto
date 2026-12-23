"""Compare the camera's Ascend forward adapter with Ultralytics on CPU."""
import numpy as np
import pytest
import torch

from ruralav.perception.inference import prepare_direct_detector, torch_detection_rows


@pytest.mark.parametrize("variant", ["saved_end2end", "fused_end2end", "small_stride"])
def test_direct_detector_matches_predictor_for_nondefault_heads_and_camera_sizes(variant, tmp_path):
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from ultralytics.nn.tasks import DetectionModel

    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(117)
        if variant != "small_stride":
            network = DetectionModel("yolo26n.yaml", nc=2, verbose=False)
            # A dual-head checkpoint last used for NMS-free inference.
            network.end2end = True
            network.set_head_attr(max_det=1, agnostic_nms=True)
            if variant == "fused_end2end":
                network.eval().fuse(verbose=False)  # Only the one-to-one head remains.
        else:
            # A lightweight camera model whose largest stride is 16.
            network = DetectionModel({
                "nc": 2,
                "backbone": [[-1, 1, "Conv", [c, 3, 2]] for c in (16, 32, 48, 64)],
                "head": [[[1, 2, 3], 1, "Detect", ["nc"]]],
            }, verbose=False)
    image = np.random.default_rng(42).integers(0, 256, (57, 101, 3), dtype=np.uint8)
    settings = dict(device="cpu", imgsz=80, conf=0., classes=[0, 1], max_det=12)
    predictor = DetectionPredictor(overrides=dict(
        **settings, rect=True, verbose=False, save=False, project=str(tmp_path), channels_last=False))
    threads = torch.get_num_threads()  # Ultralytics resets this for CPU inference.
    try:
        expected = predictor(source=image, model=network)[0].boxes.data.numpy()
        assert len(expected) > 1
        prepare_direct_detector(network, "cpu")
        actual = torch_detection_rows(network, image, **settings)
    finally:
        torch.set_num_threads(threads)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4)
