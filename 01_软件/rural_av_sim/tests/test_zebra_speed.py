"""Simulation speed shaping and camera-only crossing checks."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from ruralav import config
from ruralav.perception.local_lane import LaneEstimate
from ruralav.perception.zebra import ZebraPreview
from ruralav.planning.marked_lane import MarkedLane
from ruralav.planning.visual_stop import VisualStop
from ruralav.types import Advisory, FrameResult, Obstacle, PredictionOutput, RoadGeometry, SteeringOutput, VehicleTurn
from ruralav.vehicle.link import VehicleLink
from test_carla_vision import PROFILE, REPLY
from test_marked_lane import CAM, VEH


def crossing(start, end, period=1.):
    image = np.full((480, 640, 3), 120, np.uint8)
    rows, cols = np.mgrid[240:420, :640]
    x, y = CAM.image_to_ground(cols, rows)
    valid = (x >= start) & (x <= end)
    valid[valid] &= y[valid] % period < .5*period
    image[240:420][valid.reshape(rows.shape)] = 192
    return image


@pytest.mark.parametrize("distance", [3., 5., 8., 10.])
def test_zebra_confirmation_and_expiry(distance):
    model = ZebraPreview(CAM)
    image = crossing(distance, distance+3.)
    assert model.locate(image) == pytest.approx(distance, abs=.65)
    assert not model.update(image, 0.)
    assert not model.update(image, .8)
    assert model.update(image, 1.)
    assert model.update(np.zeros_like(image), 1.5)
    assert not model.update(np.zeros_like(image), 2.)
    assert not model.update(image, 1.)


@pytest.mark.parametrize("case", ["blind", "dash", "bar", "side", "thin", "empty"])
def test_no_crossing_for_wrong_scale_and_partial_patterns(case):
    model = ZebraPreview(replace(CAM, calibrated=case != "blind"))
    im = crossing(5., 5.2 if case == "thin" else 8., .27 if case == "dash" else 1.)
    if case == "bar":
        im[:] = 120
        im[300:310] = 220
    if case == "side":
        im[:, :320] = 120
    if case == "empty":
        im[:] = 120
    assert not model.update(im, 0.)
    assert not model.update(im, .2)


@pytest.mark.parametrize("case", ["across", "center", "blocking", "lost", "near", "stale", "person", "no_bar"])
def test_opposite_queue_is_not_a_lead_only_when_clear_of_crosswalk(case):
    m = MarkedLane(config.load_config(PROFILE), CAM, VEH)
    m.locked = m.straight_entry = True
    m.crosswalk = case != "lost"
    m.lane = LaneEstimate(True, "stop_approach", extent_m=7.)
    m.approach.current = None if case == "no_bar" else VisualStop("stop_line", 4., row_v=315.)
    box = (293, 239, 307, 249)
    if case == "center":
        box = (295, 239, 325, 249)
    if case == "near":
        box = (150, 229, 265, 338)
    ob = Obstacle(274, "person" if case == "person" else "car", .78, box,
                  distance_forward_m=13.37, distance_lateral_m=1.07, distance_m=13.4,
                  in_corridor=case == "blocking", observation_age_s=.3 if case == "stale" else 0.)
    assert bool(m.beside_approach(crossing(6., 9.), np.ones((480,640)), [ob])) == (case == "across")


@pytest.mark.parametrize("state,age,mode", [("SLOW", .1, "slow"), ("WAIT", .1, "hold"),
                                            ("STOP", .1, "estop"), ("SLOW", .61, "hold")])
def test_crossing_cannot_override_stopping_or_expiry(tmp_path, state, age, mode):
    link = VehicleLink(config.load_config(PROFILE), SimpleNamespace(kind="tcp"), clock=lambda: 100., log_dir=tmp_path)
    # Match the complete speed field, never the suffix of NAV=0.
    link._consume_reply(REPLY.replace(" V=0 ", " V=9.7 "), False)
    link.set_auto(True)
    turn = VehicleTurn(valid=True, source="steering_wheel_corridor", measurement_kind="suggested",
                       steering_ratio=15., angle_deg=20., filter_target_deg=60.)
    adv = Advisory(state, "crosswalk", crosswalk=True, crosswalk_only=True)
    link.update(FrameResult(1, .1, RoadGeometry(), SteeringOutput(), advisory=adv,
                            lane_capture_time=100.-age, steering_wheel_turn=turn,
                            prediction=PredictionOutput(raw_speed_mps=2.8, speed_source="live_operator")))
    assert link.target.mode == mode
    assert (link.target.throttle_floor >= 219) == (mode == "slow")
