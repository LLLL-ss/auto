"""Exercise the Ascend detector's direct forward path offline on CPU."""
import numpy as np
import torch

from ruralav.perception.inference import prepare_direct_detector, torch_detection_rows


def test_direct_detector_rounds_custom_camera_size_up_to_the_next_stride():
    from ultralytics.nn.tasks import DetectionModel

    # A custom YAML can specify 81 pixels. The standard YOLO predictor rounds
    # that up to 96 before rectangular padding. Exercise a real untrained head.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(113)
        model = DetectionModel("yolo26n.yaml", nc=2, verbose=False)
    prepare_direct_detector(model, "cpu")
    image = np.random.default_rng(12).integers(0, 256, (64, 96, 3), dtype=np.uint8)
    settings = dict(device="cpu", conf=0., max_det=12, classes=[0, 1])
    expected = torch_detection_rows(model, image, imgsz=96, **settings)
    assert len(expected)
    actual = torch_detection_rows(model, image, imgsz=81, **settings)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4)
