"""A short dash alongside a solid edge can still give a stable approach lane."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.perception.local_lane import LaneEstimate
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.marked_lane import MarkedLane
from ruralav.planning.visual_stop import VisualApproach
from ruralav.types import Obstacle, StopTarget, TrafficLamp, TrafficSignal
from test_camera_stop_stability import PROFILES, profile
from test_clipped_queue import dim_pair
from test_local_cruise import road_image
from test_marked_lane import CAM, PAVEMENT, VEH
from test_traffic_light import light, ok_road


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('side', [-1, 1])
def test_confirmed_distant_red_on_a_short_dash_slows_before_braking(path, side):
    cfg = profile(path)
    reader = TrafficLightRecognizer(cfg, CAM.width, CAM.height)
    marked, fsm = MarkedLane(cfg, CAM, VEH), AdvisoryFSM(cfg)
    states = []
    for i in range(10):
        t = i * .18
        image = road_image()
        if 4 <= i <= 7:
            # Only a short segment of one divider lies in the ground grid.
            # The opposite edge still extends continuously to ten metres.
            flank = slice(0, 320) if side < 0 else slice(320, 640)
            image[:301, flank] = 45
            image[310:, flank] = 45
        lamps = []
        if i >= 2:
            image[:230] = dim_pair('red')[:230]
            lamps = [light((286., 207., 290., 217.), .84)]
        signal = reader.update(image, lamps, t, 0., CAM.fx)
        guide = marked.update(image, PAVEMENT, t, 2.7, False, crossing_signal=signal)
        reader.locate_stop(signal, image, CAM, [], t, offset_m=.84)
        if guide.valid and marked.approach.current:
            signal.stop = marked.approach.current.reconcile(signal.stop, CAM, measured=signal.stop_measured)
        if i == 5:
            assert guide.valid and min(marked.lane.left_rows, marked.lane.right_rows) == 4
            assert signal.state == 'red' and signal.light_distance_m > 30.
        states.append(fsm.update(ok_road(), [], t, True, signal, 2.7, corridor_verified=guide.valid).state)
    assert states == ['CRUISE'] * 5 + ['SLOW'] * 5


@pytest.mark.parametrize('case', ['clear', 'missing', 'gap', 'replay', 'changed', 'scattered', 'one_side',
                                  'interrupted', 'short', 'turning', 'stale', 'yellow', 'unconfirmed',
                                  'stopped', 'uncalibrated', 'unverified', 'queue', 'crosswalk', 'person'])
def test_a_short_dash_needs_two_fresh_straight_fits_and_no_stop_veto(case):
    tracker = VisualApproach()
    image = dim_pair('red')
    lane = LaneEstimate(True, 'tracking', offset_m=.12, slope=.008, left_rows=4, right_rows=32,
                        left_continuous_m=.75, right_continuous_m=7.75, residual_m=.01, extent_m=10.)
    signal = TrafficSignal(state='red', raw_state='red', light_distance_m=42., lamps=[
        TrafficLamp((x, 207., x+4, 217.), .65, 'red', 'round', True) for x in (286., 315.)])
    prior = replace(lane, offset_m=-.07) if case == 'changed' else lane
    if case != 'missing':
        tracker.update(image, CAM, prior, replace(signal, state='none'), 0., 2.7, True, False)
    if case == 'interrupted':
        tracker.update(image, CAM, replace(lane, valid=False), signal, .1, 2.7, True, False)
    if case == 'scattered':
        lane = replace(lane, left_continuous_m=.25)
    if case == 'one_side':
        lane = replace(lane, left_rows=0, left_continuous_m=0.)
    if case == 'short':
        lane = replace(lane, right_continuous_m=4.)
    if case == 'stale':
        signal.observation_age_s = .25
    if case == 'yellow':
        signal.lamps.append(TrafficLamp((280., 212., 284., 222.), .8, 'yellow', 'round', True))
    if case == 'unconfirmed':
        signal.lamps.pop()
    speed = 0. if case == 'stopped' else 2.7
    t = {'replay': 0., 'gap': .41}.get(case, .34)
    cam = replace(CAM, calibrated=case != 'uncalibrated')
    phase = tracker.update(image, cam, lane, signal, t, speed, case != 'turning', False)
    assert phase is None  # The dash never supplies a crossing path.
    kind = {'queue': 'lead_vehicle', 'crosswalk': 'crosswalk'}.get(case, 'none')
    signal.stop = StopTarget(kind, 6.) if kind != 'none' else StopTarget()
    if tracker.current:
        signal.stop = tracker.current.reconcile(signal.stop, cam)
    obstacles = [Obstacle(1, 'person', .95, (290., 205., 337., 427.),
                          in_corridor=True, zone='truncated')] if case == 'person' else []
    advice = AdvisoryFSM(profile(None)).update(ok_road(), obstacles, t, True, signal, speed,
                                               corridor_verified=case != 'unverified')
    assert advice.state == {'clear': 'SLOW', 'person': 'STOP'}.get(case, 'WAIT')


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('visible', ['near', 'far'])
def test_a_measured_stripe_beyond_a_lost_bar_cannot_extend_the_approach(path, visible):
    cfg = profile(path)
    reader = TrafficLightRecognizer(cfg, CAM.width, CAM.height)
    marked, fsm = MarkedLane(cfg, CAM, VEH), AdvisoryFSM(cfg)
    states = []
    for i in range(14):
        t, gap = .2*i, 6.5-.28*i
        image = road_image()
        # The narrow detector sees both stripes. The full-lane detector
        # measures just the wider one, even after the other becomes obscured.
        for stripe, x in [('near', gap+.84), ('far', gap+2.84)]:
            if i >= 11 and visible != stripe:
                continue
            half = 1.75 if stripe == visible else 1.10
            u, v = CAM.ground_to_image([x, x+.2, x+.2, x], [half, half, -half, -half])
            polygon = np.rint(np.column_stack((u, v))).astype(np.int32)
            cv2.fillPoly(image, [polygon], (202,)*3)
        image[:230] = dim_pair('red')[:230]
        signal = (reader.update(image, [light((286., 207., 290., 217.), .84)], t, 0., CAM.fx)
                  if i >= 2 else TrafficSignal())
        guide = marked.update(image, PAVEMENT, t, 1.4, False, crossing_signal=signal)
        reader.locate_stop(signal, image, CAM, [], t, offset_m=.84)
        if i == 11:
            assert guide.valid and signal.stop_measured
            assert signal.stop.distance_m == pytest.approx(3.42 if visible == 'near' else 5.42, abs=.12)
        if guide.valid and marked.approach.current:
            signal.stop = marked.approach.current.reconcile(signal.stop, CAM, measured=signal.stop_measured)
        if i == 10:
            assert signal.stop.distance_m == pytest.approx(3.70, abs=.1)
        states.append(fsm.update(ok_road(), [], t, True, signal, 1.4, corridor_verified=guide.valid).state)
    assert states[5:11] == ['SLOW'] * 6
    # At 3.42 m the same stripe still leaves enough braking margin. At
    # 3.14 m stop in either case, even with fresh measurements beyond it.
    assert states[11:] == (['SLOW', 'WAIT', 'WAIT'] if visible == 'near' else ['WAIT'] * 3)


@pytest.mark.parametrize('case', ['clear', 'near', 'blocked', 'lost', 'conflict', 'stale'])
def test_short_dash_can_only_coast_once_with_the_same_distant_pair(case):
    tracker = VisualApproach()
    lane = LaneEstimate(True, 'tracking', offset_m=.04, slope=.01, left_rows=32, right_rows=10,
                        left_continuous_m=7.75, right_continuous_m=2., residual_m=.02, extent_m=10.)
    signal = TrafficSignal(state='red', raw_state='red', light_distance_m=43., lamps=[
        TrafficLamp((x, 207., x+4, 217.), .65, 'red', 'round', True) for x in (286., 315.)])
    image = np.full((CAM.height, CAM.width, 3), 95, np.uint8)
    tracker.update(image, CAM, lane, signal, 0., 1.9, True, False)
    assert tracker.current.approach
    lane = replace(lane, right_rows=5, right_continuous_m=1., residual_m=.08)
    if case == 'blocked':
        image[270:] = 255
    if case == 'lost':
        lane = replace(lane, right_rows=0)
    if case == 'conflict':
        signal.lamps.append(TrafficLamp((294., 206., 298., 215.), .9, 'yellow', 'round', True))
    if case == 'near':
        signal.light_distance_m = 12.
    t = .45 if case == 'stale' else .2
    tracker.update(image, CAM, lane, signal, t, 1.7, True, False)
    signal.stop = tracker.current
    advice = AdvisoryFSM(profile(None)).update(ok_road(), [], t, True, signal, 1.7, corridor_verified=True)
    assert advice.state == ('SLOW' if case == 'clear' else 'WAIT')
    if case == 'clear':
        assert 25. < signal.stop.coast_range_m < 43.
        tracker.update(image, CAM, lane, signal, t+.2, 1.5, True, False)
        assert tracker.current is None
