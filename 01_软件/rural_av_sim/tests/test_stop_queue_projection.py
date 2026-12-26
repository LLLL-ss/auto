"""Queue selection uses the current camera observation, including during signal votes."""
from dataclasses import replace
import math

import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.visual_stop import VisualStop
from ruralav.types import Obstacle, StopTarget, TrafficSignal
from test_camera_stop_stability import profile
from test_marked_lane import CAM


IMAGE = np.full((480, 640, 3), 80, np.uint8)
SIDE = Obstacle(8, "car", .4, (333., 237., 342., 246.), distance_status="low",
                distance_m=21., distance_forward_m=20.97, distance_lateral_m=-1.22)


@pytest.mark.parametrize("color", ["red", "yellow"])
@pytest.mark.parametrize("with_lead", [True, False])
def test_weak_side_box_during_colour_vote_cannot_replace_a_missed_lead(color, with_lead):
    reader = TrafficLightRecognizer(profile(None), CAM.width, CAM.height)
    lead = Obstacle(3, "car", .9, (275., 220., 350., 310.), in_corridor=True,
                    distance_m=5., distance_forward_m=5., distance_lateral_m=.1)
    for t, boxes in [(0., [lead] if with_lead else []), (.15, [SIDE])]:
        pending = TrafficSignal(raw_state=color)
        reader.locate_stop(pending, IMAGE, CAM, boxes, t, ("car",))
        assert pending.stop is None
    confirmed = TrafficSignal(state=color, raw_state=color)
    reader.locate_stop(confirmed, IMAGE, CAM, [], .3, ("car",))
    if with_lead:
        assert confirmed.stop.kind == "lead_vehicle" and confirmed.stop.distance_m == 3.
    else:
        assert confirmed.stop.kind == "none"


@pytest.mark.parametrize("change", [
    dict(detector_box=(318., 237., 327., 246.)), dict(observation_age_s=.2),
    dict(detection_source="optical_flow"), dict(distance_lateral_m=1.2),
    dict(distance_lateral_m=-.25), dict(box=(323., 237., 336., 246.)),
    dict(distance_limited=True), dict(ttc_s=math.nan), dict(wiper_overlap=.5),
    dict(box=(333., 230., 342., 239.9)), dict(box=(333., 200., 390., 246.)),
    dict(distance_ground_m=5.), dict(distance_depth_m=4.),
])
def test_uncertain_separation_retains_the_queue(change):
    reader = TrafficLightRecognizer(profile(None), CAM.width, CAM.height)
    signal = TrafficSignal(state="red", raw_state="red")
    reader.locate_stop(signal, IMAGE, CAM, [replace(SIDE, **change)], 0., ("car",))
    assert signal.stop.kind == "lead_vehicle"


@pytest.mark.parametrize("cam", [None, replace(CAM, calibrated=False), replace(CAM, yaw=.06)])
def test_separation_needs_current_camera_geometry(cam):
    reader = TrafficLightRecognizer(profile(None), CAM.width, CAM.height)
    signal = TrafficSignal(state="red", raw_state="red")
    reader.locate_stop(signal, IMAGE, cam, [SIDE], 0., ("car",))
    assert signal.stop.kind == "lead_vehicle"


def test_visual_approach_cannot_replace_a_queue_or_detach_a_kept_measurement():
    reader = TrafficLightRecognizer(profile(None), CAM.width, CAM.height)
    approach = VisualStop("stop_line", 12., approach=True)
    current = StopTarget("stop_line", 5.)
    signal = TrafficSignal(state="red", raw_state="red", stop=current, stop_measured=True)
    reader.locate_stop(signal, IMAGE, CAM, [], .1, visual_stop=approach)
    assert signal.stop is current and signal.stop_measured
    lead = replace(SIDE, in_corridor=True, distance_m=4., distance_forward_m=4.)
    reader.locate_stop(signal, IMAGE, CAM, [lead], .2, visual_stop=approach)
    assert signal.stop.kind == "lead_vehicle" and not signal.stop_measured


def test_currently_separated_vehicle_clears_a_previous_lead_memory():
    reader = TrafficLightRecognizer(profile(None), CAM.width, CAM.height)
    signal = TrafficSignal(state="red", raw_state="red")
    first = replace(SIDE, track_id=250, in_corridor=True, lane_outside=False,
                    distance_lateral_m=.1, distance_forward_m=4., distance_m=4.)
    reader.locate_stop(signal, IMAGE, CAM, [first], 0., ("car",))
    assert signal.stop.kind == "lead_vehicle"

    current = replace(first, in_corridor=False, lane_outside=True, distance_forward_m=.9,
                      distance_lateral_m=1.18, distance_m=.9)
    reader.locate_stop(signal, IMAGE, CAM, [current], .15, ("car",),
                       outside_lane={id(current)})
    assert signal.stop.kind == "none"


def test_queue_target_age_advances_when_its_detection_is_temporarily_missing():
    reader = TrafficLightRecognizer(profile(None), CAM.width, CAM.height)
    lead = replace(SIDE, in_corridor=True, distance_m=12., distance_forward_m=12.,
                   distance_lateral_m=.1)
    first = TrafficSignal(state="red", raw_state="red")
    reader.locate_stop(first, IMAGE, CAM, [lead], 1., ("car",))
    assert first.stop.kind == "lead_vehicle"
    assert first.stop.observation_age_s == 0.

    held = TrafficSignal(state="red", raw_state="none", observation_age_s=.15)
    reader.locate_stop(held, IMAGE, CAM, [], 1.5, ("car",))
    assert held.stop.kind == "lead_vehicle"
    assert held.stop.observation_age_s == pytest.approx(.5)