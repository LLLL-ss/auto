"""Regression for sending AT+B200 as soon as a route light entered the 12 m window."""
import struct

import cv2
import numpy as np
import pytest

from ruralav.carla_camera import decode_frame, lane_signal
from ruralav.config import load_config
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry, StopTarget, TrafficSignal


def frame(code, cm, version=2):
    jpeg = cv2.imencode('.jpg', np.zeros((64, 64, 3), np.uint8))[1].tobytes()
    data = f'CARLA-LAMP-{version}'.encode() + struct.pack('>BH', code, cm)
    packet = jpeg[:2] + bytes([255, 254, 0, len(data)+2]) + data + jpeg[2:]
    return decode_frame(np.frombuffer(packet, np.uint8))


def advisor(route=True):
    cfg = load_config(None)
    cfg['vehicle']['carla_navigation'] = route
    cfg.setdefault('live', {})['active'] = True
    return AdvisoryFSM(cfg)


ROAD = RoadGeometry(status='ok', confidence=.9)


@pytest.mark.parametrize('code,color', [(1, 'red'), (2, 'yellow')])
def test_route_markers_cannot_bypass_the_common_visual_stop_threshold(code, color):
    fsm = advisor()
    camera = advisor(False)
    approach = [(6400, 6.), (3900, 6.), (2401, 6.), (2400, 6.), (900, 4.), (400, 2.),
                (210, .6), (155, .3), (100, .3), (75, .1), (70, 0.)]
    for i, (cm, speed) in enumerate(approach):
        signal = lane_signal(frame(code, cm), TrafficSignal())
        assert signal.state == color and signal.stop.distance_m == pytest.approx(cm / 100.)
        expected = 'SLOW' if cm > 2500 else 'WAIT'
        for policy in (camera, fsm):
            assert policy.update(ROAD, [], i*.2, True, signal=signal, speed_mps=speed).state == expected
    green = lane_signal(frame(3, 400, 1), TrafficSignal())
    assert fsm.update(ROAD, [], len(approach)*.2, True, signal=green, speed_mps=0.).state == 'CRUISE'


def test_distant_lane_green_releases_visual_red_but_preserves_nearer_lead():
    image = frame(3, 6400, version=1)
    vision = TrafficSignal(state='red', stop=StopTarget('stop_line', 7.))
    green = lane_signal(image, vision)
    assert green.state == 'green' and green.stop is None
    assert advisor().update(ROAD, [], 0., True, signal=green, speed_mps=2.).state == 'CRUISE'
    lead = TrafficSignal(state='red', stop=StopTarget('lead_vehicle', 2.))
    assert lane_signal(image, lead) is lead


def test_missing_telemetry_legacy_marker_and_non_route_clients_retain_stop():
    signal = lane_signal(frame(1, 820), TrafficSignal())
    for fsm, obs, speed in ((advisor(), signal, float('nan')), (advisor(False), signal, 1.),
                            (advisor(), lane_signal(frame(1, 820, 1), TrafficSignal()), 1.)):
        assert fsm.update(ROAD, [], 0., True, signal=obs, speed_mps=speed).state == 'WAIT'


@pytest.mark.parametrize('version,code,cm', [
    (1, 0, 1201), (1, 1, 1201), (1, 2, 1201), (1, 4, 1201), (1, 3, 6401),
    (2, 3, 820), (2, 0, 0), (2, 1, 6401), (2, 2, 6401), (2, 4, 6401), (2, 5, 820),
])
def test_invalid_marker_preserves_visual_signal(version, code, cm):
    vision = TrafficSignal(state='red', stop=StopTarget('stop_line', 7.))
    assert lane_signal(frame(code, cm, version), vision) is vision


@pytest.mark.parametrize('cm', [800, 6400])
def test_nearer_lead_or_emergency_obstacle_still_stops_the_car(cm):
    lead = TrafficSignal(state='red', stop=StopTarget('lead_vehicle', 2.))
    signal = lane_signal(frame(2, cm), lead)
    assert signal.state == 'yellow' and signal.stop is lead.stop
    assert advisor().update(ROAD, [], 0., True, signal=signal, speed_mps=1.).state == 'WAIT'
    emergency = Obstacle(4, 'car', .95, (0, 0, 20, 60), in_corridor=True, zone='truncated')
    signal = lane_signal(frame(1, cm), TrafficSignal())
    assert advisor().update(ROAD, [emergency], 0., True, signal=signal, speed_mps=1.).state == 'STOP'


@pytest.mark.parametrize('cm', [300, 6400])
def test_unknown_verified_route_light_state_still_waits_and_identifies_uncertainty(cm):
    route = advisor()
    image = frame(4, cm)
    signal = lane_signal(image, TrafficSignal())
    assert signal.state == 'unknown'
    decision = route.update(ROAD, [], 0., True, signal=signal, speed_mps=3.)
    assert decision.state == 'WAIT'
    assert '未知' in decision.reason and '地图停止点' in decision.reason


@pytest.mark.parametrize('cm', [820, 75, 0])
def test_route_stop_distance_identifies_the_map_reference_not_a_painted_line(cm):
    from ruralav.planning.advisory import stop_place_text
    signal = lane_signal(frame(1, cm), TrafficSignal())
    decision = advisor().update(ROAD, [], 0., True, signal=signal, speed_mps=1.)
    assert '地图停止点' in decision.reason
    assert '地图停止点' in stop_place_text(signal.stop)
    assert '停止线前' in stop_place_text(StopTarget('stop_line', 8.2))


@pytest.mark.parametrize('code', [1, 2])
def test_final_halt_within_a_metre_is_shown_as_waiting_and_green_releases_it(code):
    fsm = advisor()
    near = lane_signal(frame(code, 88), TrafficSignal())
    assert fsm.update(ROAD, [], 0., True, signal=near, speed_mps=.45).state == 'WAIT'
    assert fsm.update(ROAD, [], .2, True, signal=near, speed_mps=.01).state == 'WAIT'
    green = lane_signal(frame(3, 88, 1), TrafficSignal())
    assert fsm.update(ROAD, [], .4, True, signal=green, speed_mps=0.).state == 'CRUISE'
    far = lane_signal(frame(code, 180), TrafficSignal())
    assert advisor().update(ROAD, [], 0., True, signal=far, speed_mps=0.).state == 'WAIT'


def test_unknown_route_signal_cannot_clear_a_lead_vehicle_or_emergency_stop():
    route = advisor()
    image = frame(4, 300)
    signal = lane_signal(image, TrafficSignal())
    obstacle = Obstacle(4, 'car', .95, (0, 0, 20, 60), in_corridor=True, zone='truncated')
    assert route.update(ROAD, [obstacle], 0., True, signal=signal, speed_mps=3.).state == 'STOP'


def test_unknown_legacy_trigger_light_cannot_become_an_open_road():
    signal = lane_signal(frame(4, 0, version=1), TrafficSignal())
    assert signal.state == 'unknown' and signal.stop is not None
    decision = advisor().update(ROAD, [], 0., True, signal=signal, speed_mps=2.)
    assert decision.state == 'WAIT' and '未知' in decision.reason
