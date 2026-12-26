"""A new transverse edge must agree with the already measured bumper-to-line gap."""
from dataclasses import replace

import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.visual_stop import VisualApproach
from ruralav.types import Obstacle, StopTarget
from test_camera_stop_stability import PROFILES, profile
from test_live_flank import _approach_fixture
from test_marked_lane import CAM
from test_traffic_light import ok_road


def exposure(gap):
    image, lane, signal = _approach_fixture(gap)
    image.fill(95)
    # Rounding a 60 cm bar onto whole rows makes its apparent width straddle
    # the transverse detector's cutoff. The ground-grid detector sees the
    # same near edge on every exposure. A narrower parallel edge is 2 m beyond.
    for depth, length, half_width in ((gap + .84, .60, 2.), (gap + 2.84, .16, 1.1)):
        left, rows = CAM.ground_to_image([depth, depth + length], [half_width, half_width])
        x, y, top = round(left[0]), round(rows[0]), round(rows[1])
        image[top:y+1, x:CAM.width-x] = 195
    signal.lamps = [replace(lamp, shape='round') for lamp in signal.lamps]
    signal.light_distance_m = 36.
    return image, lane, signal


@pytest.mark.parametrize('path', PROFILES)
def test_camera_detectors_keep_the_nearer_measured_line_until_braking(path):
    cfg = profile(path)
    reader = TrafficLightRecognizer(cfg, CAM.width, CAM.height)
    tracker, fsm = VisualApproach(), AdvisoryFSM(cfg)
    states = []
    for i, gap in enumerate((7.8, 7.4, 7., 6.6, 6.2, 5.8, 5.4, 5., 4.6, 4.2)):
        t = .2*i
        image, lane, signal = exposure(gap)
        tracker.update(image, CAM, lane, signal, t, 2., True, False)
        reader.locate_stop(signal, image, CAM, [], t, offset_m=.84)
        if i:
            assert signal.stop_measured and signal.stop.kind == 'stop_line'
            measured = signal.stop.distance_m
        if tracker.current:
            signal.stop = tracker.current.reconcile(signal.stop, CAM, measured=signal.stop_measured)
        states.append(fsm.update(ok_road(), [], t, True, signal, 2., corridor_verified=True).state)
        if i:
            assert signal.stop.distance_m <= measured + 1e-6
            assert signal.stop.distance_m == pytest.approx(gap, abs=.2)
    # v * 1 s + v² / (2 * 2.5 m/s²) + 1.5 m = 4.3 m at 2 m/s.
    assert states == ['SLOW'] * 9 + ['WAIT']


@pytest.mark.parametrize('case', ['unmeasured', 'wrong_row', 'wrong_offset', 'wrong_range', 'uncalibrated',
                                  'different_pair', 'previous_stale', 'previous_stopped', 'interrupted',
                                  'unresolved', 'single', 'stale', 'lost', 'unknown', 'conflict', 'turning',
                                  'one_side', 'previous_nearer', 'replayed', 'gap', 'queue', 'crosswalk',
                                  'reached', 'nearer',
                                  'stopped', 'braking', 'unverified', 'pedestrian'])
def test_first_transverse_edge_cannot_cancel_a_stop_veto(case):
    tracker = VisualApproach()
    image, lane, first = exposure(7.8)
    if case == 'previous_stale':
        first.observation_age_s = .1
    if case == 'different_pair':
        first.lamps = [replace(l, box=(x, 185, x+6, 201)) for l, x in zip(first.lamps, (284, 324))]
    if case == 'previous_nearer':
        close, _, red = exposure(4.2)
        tracker.update(close, CAM, lane, red, -.2, 2., True, False)
    tracker.update(image, CAM, lane, first, 0., 0. if case == 'previous_stopped' else 2., True, False)
    if case == 'interrupted':
        tracker.update(image, CAM, lane, replace(first, raw_state='none'), .1, 2., True, False)
    image, lane, signal = exposure(7.4)
    if case == 'one_side':
        lane = replace(lane, left_rows=2)
    if case == 'unresolved':
        signal.lamps[0].shape = 'unknown'
    if case == 'single':
        signal.lamps.pop()
    if case == 'stale':
        signal.observation_age_s = .1
    if case == 'lost':
        signal.raw_state = 'none'
    if case == 'unknown':
        signal.state = 'unknown'
    if case == 'conflict':
        signal.raw_state = 'yellow'
    signal.turning = case == 'turning'
    speed = {'stopped': 0., 'braking': 3.48}.get(case, 2.)
    t = {'replayed': 0., 'gap': .41}.get(case, .2)
    tracker.update(image, CAM, lane, signal, t, speed, True, False)
    # Isolate the handoff. A failed measurement or a separate stop target
    # cannot turn a first sighting into a tracked approach.
    kind = {'queue': 'lead_vehicle', 'crosswalk': 'crosswalk'}.get(case, 'stop_line')
    target = StopTarget(kind, {'wrong_range': 6.9, 'nearer': 2.}.get(case, 7.28),
                        row_v=280. if case == 'wrong_row' else 284.66, reached=case == 'reached',
                        observation_age_s=0. if case == 'queue' else float('inf'))
    camera = replace(CAM, calibrated=case != 'uncalibrated')
    signal.stop = target
    signal.stop_measured = case != 'unmeasured' and kind == 'stop_line' and not target.reached
    if tracker.current:
        signal.stop = tracker.current.reconcile(target, camera, .35 if case == 'wrong_offset' else .84,
                                                measured=signal.stop_measured)
    if case in ('queue', 'reached'):
        assert signal.stop is target
    obstacles = [Obstacle(1, 'person', .95, (290., 205., 337., 427.),
                          in_corridor=True, zone='truncated')] if case == 'pedestrian' else []
    advice = AdvisoryFSM(profile(None)).update(ok_road(), obstacles, t, True, signal, speed,
                                               corridor_verified=case != 'unverified')
    expected = 'STOP' if case == 'pedestrian' else 'SLOW' if case == 'queue' else 'WAIT'
    assert advice.state == expected
