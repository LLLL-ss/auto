"""A possible side vehicle limits travel without locating a signal stop."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer, repeated_amber_strokes
from ruralav.planning.advisory import AdvisoryFSM, stop_approach, stop_place_text
from ruralav.planning.visual_stop import VisualStop
from ruralav.types import Obstacle, TrafficLamp, TrafficSignal
from ruralav.vehicle.camera_policy import CameraPolicy
from ruralav.vehicle.controller import VehicleController
from test_camera_stop_stability import PROFILES, profile
from test_marked_lane import CAM
from test_traffic_light import ok_road


IMAGE = np.full((480, 640, 3), 90, np.uint8)
SIDE = Obstacle(4, 'car', .42, (295., 236., 308., 248.), in_corridor=False, zone='far',
                distance_m=11.4, distance_forward_m=11.35, distance_lateral_m=.82,
                distance_status='low', distance_source='metric3d', distance_depth_m=20.7, distance_scale=.55)


def sample(reader, t, cars, reference=None):
    signal = TrafficSignal(state='red', raw_state='red', light_distance_m=47.)
    reader.locate_stop(signal, IMAGE, CAM, cars, t, ('car',), visual_stop=reference)
    return signal


@pytest.mark.parametrize('path', PROFILES)
def test_queue_uncertainty_survives_a_miss_and_can_only_reduce_visible_approach(path):
    cfg = profile(path)
    reader = TrafficLightRecognizer(cfg, 640, 480)
    policy = CameraPolicy(cfg, VehicleController(cfg['vehicle']), True)
    fsm = AdvisoryFSM(cfg)
    for t, scene in [(0., [SIDE]), (.3, [])]:
        ref = VisualStop('none', approach=True, note='远端双灯')
        signal = sample(reader, t, scene, ref)
        assert signal.stop is ref and not signal.stop_measured
        assert signal.queue_guard.observation_age_s == pytest.approx(t)
        assert signal.queue_guard.distance_m == pytest.approx(9.35)
        bound = stop_approach(signal, 2., verified_path=True, **policy._signal_limits)
        assert bound.remaining_m == pytest.approx(9.35-2*t)
        assert fsm.update(ok_road(), scene, t, True, signal, 2., corridor_verified=True).state == 'SLOW'
        policy._approach_signal = signal
        for speed in (0., .2, 1.5, 3., 3.6):
            permitted = stop_approach(signal, speed, verified_path=True, **policy._signal_limits)
            assert bool(policy.feedback_veto(speed*3.6)) == (permitted is None)
    # A nearer line survives the queue detector, including at rest.
    line = VisualStop('stop_line', 2.4, approach=True)
    signal = sample(reader, .5, [SIDE], line)
    assert signal.stop is line
    assert fsm.update(ok_road(), [SIDE], .5, True, signal, 1., corridor_verified=True).state == 'WAIT'
    assert sample(reader, 2.1, []).queue_guard is None


def test_side_observation_does_not_overwrite_a_missed_queue_or_cut_in():
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    lead = replace(SIDE, track_id=22, in_corridor=True, box=(290., 230., 365., 290.),
                   distance_forward_m=6., distance_lateral_m=.1)
    sample(reader, 0., [lead])
    signal = sample(reader, .2, [SIDE])
    assert signal.stop.kind == 'lead_vehicle' and signal.stop.distance_m == 4.
    assert signal.stop.observation_age_s == pytest.approx(.2)
    assert signal.queue_guard.distance_m == pytest.approx(9.35)
    second = replace(SIDE, track_id=9, distance_forward_m=5.)
    signal = sample(reader, .4, [second])
    assert signal.queue_guard.distance_m == 3. and signal.queue_guard.observation_age_s == pytest.approx(.2)
    signal = sample(reader, .6, [replace(second, in_corridor=True)])
    assert signal.stop.distance_m == 3. and signal.queue_guard.distance_m == pytest.approx(9.35)


@pytest.mark.parametrize('change', [dict(in_corridor=True), dict(distance_ground_m=12.),
                                    dict(detector_box=(300., 236., 323., 248.)),
                                    dict(zone='near'), dict(distance_status='measured')])
def test_cut_in_or_reliable_lead_still_places_queue(change):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    assert sample(reader, 0., [SIDE]).queue_guard is not None
    signal = sample(reader, .2, [replace(SIDE, **change)], VisualStop('none', approach=True))
    assert signal.stop.kind == 'lead_vehicle' and signal.queue_guard is None
    assert '前车' in stop_place_text(VisualStop(**vars(signal.stop)))


def test_unlocated_queue_cannot_grant_motion_or_override_a_short_gap():
    cfg = profile(None)
    reader = TrafficLightRecognizer(cfg, 640, 480)
    fsm = AdvisoryFSM(cfg)
    signal = sample(reader, 0., [SIDE])
    assert signal.stop.kind == 'none' and signal.queue_guard is not None
    assert fsm.update(ok_road(), [SIDE], 0., True, signal, 1., corridor_verified=True).state == 'WAIT'
    ref = VisualStop('none', approach=True)
    signal = sample(reader, .2, [replace(SIDE, distance_forward_m=5.)], ref)
    assert signal.stop is ref and signal.queue_guard.distance_m == 3.
    policy = CameraPolicy(cfg, VehicleController(cfg['vehicle']), True)
    policy._approach_signal = signal
    assert not policy.feedback_veto(3.6)
    assert policy.feedback_veto(7.2)
    signal.queue_guard.observation_age_s = 1.6
    assert policy.feedback_veto(3.6)


@pytest.mark.parametrize('case', ['graphic', 'lens', 'bright', 'old_lens', 'missing', 'center',
                                  'red', 'up', 'short', 'strong', 'seam', 'shift'])
def test_oversized_vote_needs_the_same_strokes_across_both_exposures(case):
    x = 315 if case == 'center' else 390
    scene = np.full((480, 640, 3), (20, 25, 80), np.uint8)
    face = scene[185:207, x:x+10]
    face[:, 2:7] = (23, 180, 190)
    face[2:5, 2:7] = (14, 167, 205)
    face[7:11, 5:8] = (24, 180, 192)
    face[1:9, 0] = (174, 206, 130)
    face[3:5, 0] = (1, 130, 90)
    before = scene.copy()
    if case == 'lens':
        face[9:12, 3:6] = (22, 240, 175)
    if case == 'bright':
        face[11, 5] = (21, 145, 255)
    if case == 'old_lens':
        before[194:197, x+3:x+6] = (22, 240, 175)
    if case == 'seam':
        face[4, 0] = (60, 175, 143)
    if case == 'missing':
        before[:] = 0
    prior = cv2.cvtColor(np.roll(before, 2 if case == 'shift' else 1, axis=1), cv2.COLOR_HSV2BGR)
    image = cv2.cvtColor(scene, cv2.COLOR_HSV2BGR)
    lamp = TrafficLamp((x, 185, x+10, 207), .7 if case == 'strong' else .36,
                       'red' if case == 'red' else 'yellow', 'arrow_up' if case == 'up' else 'arrow',
                       True, 22. if case == 'short' else 26.)
    assert bool(repeated_amber_strokes(prior, image, lamp, 2)) == (case == 'graphic')
