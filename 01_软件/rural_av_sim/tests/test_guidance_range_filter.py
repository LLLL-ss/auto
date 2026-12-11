"""A source change cannot instantly expand an otherwise supported blue band."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.planning.guidance_selection import GuidanceRangeFilter
from ruralav.planning.road_guidance import VisibleRoadGuidance
from test_road_guidance import scene, warm


def subset(guidance, near, far):
    points = guidance.center_ground
    n = len(points)
    ids = np.flatnonzero((points[:, 0] >= near) & (points[:, 0] <= far))
    sides = np.r_[ids, 2*n-1-ids[::-1]]
    return replace(guidance, center_ground=points[ids], polygon_ground=guidance.polygon_ground[sides],
                   polygon_px=guidance.polygon_px[sides])


def test_source_switch_expands_only_within_current_band_and_preserves_width():
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["min_visible_height_ratio"] = .01
    whole = warm(VisibleRoadGuidance(cfg, camera), road, speed=8.)
    part = subset(whole, 15., 25.)
    stabilizer = GuidanceRangeFilter(cfg, camera.height)
    assert stabilizer.update(part, 0.) is part
    current = replace(whole, source="pavement_supported_motion_preview")
    out = stabilizer.update(current, 1./16.)
    assert out.valid and out.source == current.source
    assert 10. < out.center_ground[0, 0] < part.center_ground[0, 0]
    assert out.center_ground[-1, 0] <= current.center_ground[-1, 0]
    assert out.temporally_smoothed
    n = len(out.center_ground)
    assert np.linalg.norm(out.polygon_ground[:n]-out.polygon_ground[n:][::-1], axis=1) == pytest.approx(2.3)
    assert out.target_x_m >= out.center_ground[0, 0]
    assert out.target_x_m <= out.center_ground[-1, 0]


def test_unsupported_range_contracts_immediately_and_missing_stays_missing():
    cfg, camera, road = scene(0.)
    whole = warm(VisibleRoadGuidance(cfg, camera), road, speed=8.)
    stabilizer = GuidanceRangeFilter(cfg, camera.height)
    stabilizer.update(whole, 0.)
    short = subset(whole, 12., 20.)
    out = stabilizer.update(short, 1./16.)
    assert out.center_ground[0, 0] >= short.center_ground[0, 0]
    assert out.center_ground[-1, 0] <= short.center_ground[-1, 0]
    missing = replace(whole, valid=False, polygon_px=None)
    assert stabilizer.update(missing, 2./16.) is missing
    # Seek/backward time discards former endpoint limits.
    assert stabilizer.update(whole, -.5) is whole
