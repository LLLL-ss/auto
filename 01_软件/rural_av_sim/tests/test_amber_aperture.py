"""Distinguish a local dim amber lens from continuous printed pigment."""
import cv2
import numpy as np
import pytest

from ruralav.perception.lamp_surface import is_amber_surface
from test_carla_lane_lamps import printed_panel


@pytest.mark.parametrize("scale", [1, 2, 3])
@pytest.mark.parametrize("radius", [0, 1, 2, 3])
def test_saturated_pixel_is_not_a_lens_but_a_dim_round_aperture_is(scale, radius):
    panel = printed_panel()
    panel[9:17, 4:10] = (36, 82, 116)
    panel = cv2.resize(panel, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    h, w = panel.shape[:2]
    cv2.circle(panel, (w//2, h//2), radius*scale, (0, 97, 135), -1)
    assert bool(is_amber_surface(panel, (0, 0, w, h), fallback=True, score=.6)) == (radius == 0)
