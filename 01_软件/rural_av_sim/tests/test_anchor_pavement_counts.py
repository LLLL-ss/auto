"""Whole-mask reference checks for the vehicle-anchored pavement gate."""

import math

import cv2
import numpy as np
import pytest

from ruralav.geometry.camera import CameraModel
from ruralav.planning.anchored_guidance import VehicleAnchoredGuidance


CAMERA = CameraModel(128, 96, 64., 64., 64., 48., 0., 0., 1.35, True)


@pytest.mark.parametrize('dtype, value', [(np.uint8, 1), (np.uint8, 2), (np.uint8, 255),
                                          (bool, True), (np.float32, .5)])
@pytest.mark.parametrize('bottom', [None, 37])
def test_clipped_anchor_matches_full_raster_at_an_exact_one_percent_gap(dtype, value, bottom):
    anchor = VehicleAnchoredGuidance({}, [CAMERA])
    mask = np.full((48, 128), value, dtype)[:, ::2]
    # 10x10 visible pixels, clipped at the left edge and the last usable row.
    last = (bottom or mask.shape[0])-1
    pixels = 2.*np.array([[-3, last-9], [9, last-9], [9, last+3], [-3, last+3]])
    for holes, valid in [((), True), (((last, 9),), True), (((last, 5),), False),
                         (((last, 9), (last-1, 9)), False)]:
        mask.fill(value)
        for row, col in holes:
            mask[row, col] = np.nan if dtype == np.float32 else 0
        original = mask.copy()
        fraction, raster = anchor._fraction(pixels, CAMERA, mask, bottom=bottom)
        expected = np.zeros_like(mask[:bottom], dtype=np.uint8)
        cv2.fillPoly(expected, [np.rint(pixels/2).astype(np.int32)], 1)
        np.testing.assert_array_equal(raster, expected)
        assert fraction == np.mean(mask[:bottom][expected > 0] >= .5) == (100-len(holes))/100
        assert anchor._covered(pixels, CAMERA, mask, bottom=bottom) == valid
        np.testing.assert_array_equal(mask, original)


def test_out_of_view_anchor_has_no_pavement_evidence():
    anchor = VehicleAnchoredGuidance({}, [CAMERA])
    mask = np.ones((48, 64), np.uint8)
    pixels = np.array([[100., 84.], [110., 84.], [105., 95.]])
    fraction, _ = anchor._fraction(pixels, CAMERA, mask, bottom=37)
    assert math.isnan(fraction)
    assert not anchor._covered(pixels, CAMERA, mask, bottom=37)
