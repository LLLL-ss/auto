"""Metric3D must see identical RGB planes after resizing a native camera frame."""
import cv2
import numpy as np
import pytest
import torch

from ruralav.perception.metric_depth import MetricDepth


@pytest.mark.parametrize("height,width", [(480, 640), (720, 1280), (341, 173), (211, 813)])
def test_depth_input_matches_rgb_first_interpolation_and_padding(height, width):
    model = MetricDepth.__new__(MetricDepth)
    model.device, model.size, model.amp = "cpu", (392, 700), False
    mean = [123.675, 116.28, 103.53]
    model.mean = torch.tensor(mean)[:, None, None]
    model.std = torch.tensor([58.395, 57.12, 57.375])[:, None, None]
    # A cropped view may have a larger row stride than the visible image.
    frame = np.random.default_rng(11).integers(0, 256, (height, width+8, 3), dtype=np.uint8)[:, 4:-4]
    frame.setflags(write=False)
    scale = min(model.size[0]/height, model.size[1]/width)
    rw, rh = int(width*scale), int(height*scale)
    rgb = cv2.resize(frame[:, :, ::-1], (rw, rh), interpolation=cv2.INTER_LINEAR)
    ph, pw = model.size[0]-rh, model.size[1]-rw
    padded = cv2.copyMakeBorder(rgb, ph//2, ph-ph//2, pw//2, pw-pw//2,
                                cv2.BORDER_CONSTANT, value=mean)
    expected = torch.from_numpy(padded.transpose(2, 0, 1).copy()).float()
    expected = ((expected - model.mean) / model.std)[None]

    def infer(value):
        assert value.is_contiguous()
        assert torch.equal(value, expected)
        return torch.ones((1, 1, *model.size))

    model.inference = infer
    depth = model.predict(frame, fx=501.)
    assert depth.shape == frame.shape[:2]
    np.testing.assert_allclose(depth, 501. * scale / 1000., rtol=1e-6)
