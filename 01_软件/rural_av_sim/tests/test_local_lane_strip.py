"""Keep full-resolution curb evidence while restricting grayscale work to the sampled strip."""
import cv2
import numpy as np
import pytest

from ruralav.perception.local_lane import LaneCamera
from test_local_lane_curb import street


def test_both_curbs_share_one_gray_strip_including_interpolation_neighbors(monkeypatch):
    image = street(offset=.08, slope=.007)
    original = cv2.cvtColor
    strips = []

    def record(source, *args, **kwargs):
        strips.append(source)
        return original(source, *args, **kwargs)

    monkeypatch.setattr(cv2, 'cvtColor', record)
    lane = LaneCamera().estimate(image)
    assert lane.valid and lane.center(7.) == pytest.approx(.129, abs=.06)
    # The full curb scan runs from 3 to 14 m, projecting to v=360.83..265.89.
    # Both shoulders and the median pavement reference need rows 265..361.
    assert len(strips) == 1
    np.testing.assert_array_equal(strips[0], image[265:362])
