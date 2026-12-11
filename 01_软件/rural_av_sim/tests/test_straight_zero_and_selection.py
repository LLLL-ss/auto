"""Straight recommendations reject chatter while real bends retain their gain."""
from dataclasses import replace
import math

import numpy as np
import pytest

from ruralav.config import ConfigError, load_config
from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.planning.guidance_selection import RoadGuidanceSelector, select_current_guidance
from ruralav.types import PredictionOutput, RoadGuidanceOutput


def guidance(angle=0., confidence=.9, **changes):
    # Solve the pursuit equation for the smaller lateral root at fixed x.
    curvature = math.tan(math.radians(angle/15.))/2.7
    x = 12.
    y = 0. if abs(curvature) < 1e-12 else curvature*x*x/(1.+math.sqrt(1.-(curvature*x)**2))
    return RoadGuidanceOutput(valid=True, confidence=confidence, speed_mps=10.,
                              target_x_m=x, target_y_m=y, **changes)


def estimator(**options):
    return CorridorSteeringEstimator({"steering_wheel": {
        "wheelbase_m": 2.7, "steering_ratio": 15., "corridor_control": options}})


@pytest.mark.parametrize("fps", [10, 16, 30, 60])
def test_straight_oscillations_and_isolated_spikes_stay_exactly_zero(fps):
    est = estimator()
    rows = []
    for k in range(2*fps):
        raw = 18. if k == fps else (-1.)**k*6.45
        rows.append(est.update(None, k/fps, guidance(raw)))
    assert all(row.valid and row.angle_deg == 0. and row.direction == "straight" for row in rows)
    assert rows[-1].raw_angle_deg == pytest.approx(-6.45)
    assert rows[-1].status == "straight_zero"


@pytest.mark.parametrize("sign", [-1., 1.])
def test_confirmed_bend_leaves_zero_band_and_returns_smoothly(sign):
    est = estimator()
    for k in range(16):
        est.update(None, k/16., guidance(sign*6.45))
    rows = [est.update(None, 1.+k/16., guidance(sign*35.)) for k in range(48)]
    assert rows[0].angle_deg == 0.
    assert rows[1].angle_deg == 0.
    assert rows[-1].angle_deg == pytest.approx(sign*35., abs=.05)
    assert all(row.direction == ("left" if sign > 0 else "right")
               for row in rows if abs(row.angle_deg) >= .005)
    assert max(abs(row.angle_rate_deg_s) for row in rows) <= 45.+1e-8
    returned = [est.update(None, 4.+k/16., guidance(sign*6.45)) for k in range(32)]
    assert returned[0].angle_deg*sign > 8.
    assert abs(returned[-1].angle_deg) < .005
    assert returned[-1].raw_angle_deg == pytest.approx(sign*6.45)
    assert returned[-1].direction == "straight"
    assert all(abs(row.angle_deg) < .005 for row in returned if row.direction == "straight")


def test_explicit_legacy_small_correction_option_and_seek_reset():
    assert estimator(straight_zero_enabled=False).update(None, 1., guidance(-6.45)).angle_deg == pytest.approx(-6.45)
    est = estimator()
    est.update(None, 1., guidance(35.))
    assert est.update(None, .5, guidance(-6.45)).angle_deg == 0.
    assert est.update(None, 2., guidance(-6.45)).angle_deg == 0.


def test_fresh_road_can_confirm_a_bend_while_independent_motion_is_guarded():
    est = estimator()
    guarded_motion = PredictionOutput(wiper_guard_active=True)
    for k in range(16):
        est.update(guarded_motion, k/16., guidance(0.))
    rows = [est.update(guarded_motion, 1.+k/16., guidance(35.)) for k in range(32)]
    assert rows[-1].valid and rows[-1].angle_deg == pytest.approx(35., abs=.2)
    assert rows[-1].direction == "left"


@pytest.mark.parametrize("sign", [-1., 1.])
def test_opposite_subthreshold_correction_cannot_leave_straight_nonzero(sign):
    est = estimator()
    for k in range(32):
        est.update(None, k/16., guidance(sign*25.))
    rows = [est.update(None, 2.+k/16., guidance(-sign*9.)) for k in range(48)]
    assert abs(rows[-1].angle_deg) < .005
    assert rows[-1].raw_angle_deg == pytest.approx(-sign*9.)
    assert rows[-1].direction == "straight"


def test_close_confidence_crossovers_do_not_switch_current_road_branches():
    selector = RoadGuidanceSelector()
    for k in range(32):
        primary = guidance(30., .81 if k % 2 == 0 else .79)
        preview = guidance(-30., .80)
        assert selector.update(primary, preview, k/16.) is primary
    assert selector.branch == "primary"


def test_clearly_better_branch_confirms_but_invalid_or_bridged_one_yields_immediately():
    selector = RoadGuidanceSelector()
    primary, preview = guidance(30., .9), guidance(-30., .7)
    assert selector.update(primary, preview, 0.) is primary
    stronger = replace(preview, confidence=1.)
    weak = replace(primary, confidence=.7)
    assert selector.update(weak, stronger, 1./16.) is weak
    assert selector.update(weak, stronger, 2./16.) is weak
    assert selector.update(weak, stronger, 3./16.) is stronger
    assert selector.update(primary, replace(stronger, valid=False), 4./16.) is primary
    bridge = replace(primary, source="wiper_road_guidance", confidence=1.)
    assert selector.update(bridge, preview, 5./16.) is preview


@pytest.mark.parametrize("overrides", [
    {"steering_wheel": {"corridor_control": {"straight_zero_enabled": 1}}},
    {"steering_wheel": {"corridor_control": {"straight_zero_confirm_s": 0.}}},
    {"road_guidance": {"geometry_tau_s": math.nan}},
    {"road_guidance": {"lateral_continuity_weight": -1.}},
    {"road_guidance": {"wiper_bridge_max_age_s": 1.}},
    {"road_guidance": {"wiper_bridge_min_visible_fraction": .1}},
    {"road_guidance": {"geometry_turn_curvature_1pm": 0.}},
    {"road_guidance": {"source_max_start_gap_m": math.inf}},
])
def test_bad_stability_options_are_rejected(overrides):
    with pytest.raises(ConfigError):
        load_config(overrides=overrides)


@pytest.mark.parametrize("duration,previous,current,valid", [
    (1./16., 1., 1.+1./16., True),
    (2./16., 1., 1.+1./16., False),
    (math.nan, 1., 1.+1./16., False),
    (1./16., None, 1., False),
    (1./16., 1., 1., False),
    (1./16., 1., .5, False),
])
def test_road_transport_requires_motion_from_the_exact_frame_interval(duration, previous, current, valid):
    from ruralav.pipeline import _frame_ground_transform
    matrix = np.eye(3)
    result = _frame_ground_transform(matrix, duration, previous, current)
    assert (result is matrix) == valid


def test_known_object_overlapping_wiper_is_not_a_permitted_bridge_hole():
    from ruralav.pipeline import _guidance_road_and_occlusion
    from ruralav.types import Obstacle, RoadGeometry
    mask = np.ones((180, 320), np.uint8)
    blade = np.ones((720, 1280), np.uint8)
    obstacle = Obstacle(1, "car", .9, (400., 400., 600., 600.))
    road = RoadGeometry(support_mask=mask)
    checked, allowed = _guidance_road_and_occlusion(road, mask, blade, [obstacle], 1280, 720)
    assert checked.support_mask[125, 125] == 0
    assert allowed[500, 500] == 0
    assert allowed[100, 100] == 1
    assert mask[125, 125] == 1 and blade[500, 500] == 1


@pytest.mark.parametrize("angle", [0., 35.])
def test_detached_distant_road_does_not_replace_a_current_supported_near_band(angle):
    cfg = load_config()
    road = guidance(35., center_ground=np.array([[39., 0.], [58., 2.]]))
    motion = guidance(angle, source="pavement_supported_motion_preview", center_ground=np.array([[9., 0.], [21., 0.]]))
    assert select_current_guidance(road, motion, cfg) is motion
    assert select_current_guidance(road, replace(motion, valid=False), cfg) is road


@pytest.mark.parametrize("angle,use_motion", [(0., False), (6., False), (35., True), (-35., True)])
def test_large_overlapping_start_gap_prefers_near_band_only_for_clear_current_bend(angle, use_motion):
    cfg = load_config()
    road = guidance(35., center_ground=np.array([[19., 0.], [35., 2.]]))
    motion = guidance(angle, source="pavement_supported_motion_preview", center_ground=np.array([[9., 0.], [21., 0.]]))
    assert (select_current_guidance(road, motion, cfg) is motion) == use_motion
