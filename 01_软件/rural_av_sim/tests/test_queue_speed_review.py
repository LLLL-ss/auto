"""A queue stop must be checked against both frame and chassis speeds."""
from types import SimpleNamespace

import pytest

from ruralav.types import TrafficSignal, StopTarget, RoadGuidanceOutput
from ruralav.vehicle.controller import DriveTarget
from ruralav.vehicle.camera_policy import CameraPolicy
from test_camera_stop_stability import PROFILES, profile
from test_vehicle_link import frame


@pytest.mark.parametrize('path', PROFILES)
def test_latest_speed_can_veto_an_approach_to_a_queue(path):
    policy = CameraPolicy(profile(path), SimpleNamespace(motion='rolling'), True)
    result = frame(3, .5, 'SLOW', kmh=5.)
    result.signal = TrafficSignal(state='red', raw_state='red', stop=StopTarget('lead_vehicle', 4., observation_age_s=0.))
    result.calibrated = True
    result.road_guidance = RoadGuidanceOutput(valid=True, vehicle_anchored=True, polygon_ground=[(1., 0.)])
    result.prediction.speed_source = 'vehicle_feedback'
    target = DriveTarget('slow', 0., 'queue')
    assert policy._camera_speed_target(result, target, 5., 'vehicle_feedback').mode == 'slow'
    assert policy.feedback_veto(10.)
    assert policy._camera_speed_target(result, target, 10., 'vehicle_feedback').mode == 'hold'
    assert policy._camera_speed_target(result, target, None, 'vehicle_feedback').mode == 'hold'


@pytest.mark.parametrize("age", [1.51, float("inf"), float("nan"), -.1])
def test_invalid_or_expired_queue_cannot_authorize_motion(age):
    from ruralav.planning.advisory import AdvisoryFSM
    from test_traffic_light import ok_road

    stop = StopTarget("lead_vehicle", 12., observation_age_s=age)
    signal = TrafficSignal(state="red", raw_state="red", stop=stop)
    advice = AdvisoryFSM(profile(None)).update(ok_road(), [], .2, True, signal, 2., corridor_verified=True)
    assert advice.state == "WAIT"
