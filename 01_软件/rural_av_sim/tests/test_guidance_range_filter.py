"""A source change cannot instantly expand an otherwise supported blue band."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.planning.guidance_selection import GuidanceRangeFilter, extend_painted_guidance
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


def test_painted_lane_keeps_the_current_visible_road_extension_when_the_bands_align():
    cfg, camera, road = scene(0.)
    whole = warm(VisibleRoadGuidance(cfg, camera), road, speed=8.)
    lane = subset(whole, 5., 10.)
    lane = replace(lane, source="painted_lane", distance_m=5.)

    joined = extend_painted_guidance(whole, lane, camera, road.support_mask, 1.8)

    assert joined is not lane
    assert joined.source == "painted_lane"
    assert joined.center_ground[0, 0] <= 5.
    assert joined.center_ground[-1, 0] >= whole.center_ground[-1, 0]-.01
    assert joined.distance_m > 3*lane.distance_m
    assert joined.width_m >= 1.9
    assert np.isfinite(joined.target_y_m)


def test_painted_lane_will_not_bridge_a_different_path_or_unobserved_road():
    cfg, camera, road = scene(0.)
    whole = warm(VisibleRoadGuidance(cfg, camera), road, speed=8.)
    lane = replace(subset(whole, 5., 10.), source="painted_lane", distance_m=5.)
    shifted = replace(whole, center_ground=whole.center_ground+[0., 2.],
                      polygon_ground=whole.polygon_ground+[0., 2.])

    assert extend_painted_guidance(shifted, lane, camera, road.support_mask, 1.8) is lane
    assert extend_painted_guidance(whole, lane, camera, np.zeros_like(road.support_mask), 1.8) is lane


@pytest.mark.parametrize("start", [2.25, 2.24999999, 2.05, 3.03])
def test_quarter_metre_paint_join_is_forward_and_anchorable(start):
    from ruralav import config
    from ruralav.planning.anchored_guidance import VehicleAnchoredGuidance
    from ruralav.planning.marked_lane import MarkedLane
    from test_marked_lane import CAM, VEH, PAVEMENT, observe, road_image

    cfg = config.load_config()
    model = MarkedLane(cfg, CAM, VEH)
    for t in (0., .228, .456):
        lane = observe(model, road_image(), t)
    assert lane.valid
    # A dense, separately fitted road shares stations with the 25 cm paint grid.
    x = np.r_[np.arange(start, 24., .2), 24.+1e-10]
    y = np.full_like(x, .04)
    band = np.column_stack((np.r_[x, x[::-1]], np.r_[y+1.16, (y-1.16)[::-1]]))
    road = replace(lane, source="visible_road_guidance", distance_m=x[-1]-x[0],
                   center_ground=np.column_stack((x, y)), polygon_ground=band,
                   polygon_px=np.column_stack(CAM.ground_to_image(*band.T)), target_x_m=11.)
    joined = extend_painted_guidance(road, lane, CAM, PAVEMENT, VEH["width_m"])
    xx = joined.center_ground[:, 0]
    assert xx[0] == min(start, 2.25) and xx[-1] == x[-1]
    assert np.all(np.diff(xx) > 1e-6)
    stage = VehicleAnchoredGuidance(cfg, [CAM], vehicle=VEH)
    assert len(stage._monotonic(joined.center_ground)) == len(xx)
    out = stage.update(joined, None, .456, PAVEMENT, 2.8)
    assert out.valid and out.vehicle_anchored and out.observation_age_s == 0.
    assert out.center_ground[-1, 0] > 23.
    assert out.target_x_m == lane.target_x_m and out.target_y_m == lane.target_y_m
    stabilizer = GuidanceRangeFilter(cfg, CAM.height)
    stabilizer.update(lane, .456)
    growing = stabilizer.update(joined, .684)
    assert lane.target_x_m < growing.center_ground[-1, 0] < xx[-1]
    assert growing.target_x_m == lane.target_x_m and growing.target_y_m == lane.target_y_m
    # The join cannot bridge an obstacle or legalize a genuine reversal.
    blocked = stage.update(joined, None, .684, PAVEMENT, 2.8, boxes=[(285., 215., 355., 277.)])
    assert blocked.valid and blocked.center_ground[-1, 0] < 10.
    reverse = joined.center_ground.copy()
    reverse[3, 0] = reverse[2, 0]-.1
    assert len(stage._monotonic(reverse)) == 3
    assert extend_painted_guidance(replace(road, observation_age_s=.1), lane, CAM,
                                   PAVEMENT, VEH["width_m"]) is lane
