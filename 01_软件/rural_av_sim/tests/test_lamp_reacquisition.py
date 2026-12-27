"""Reacquire a one-column and a two-column lens on the same stationary heads."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from test_camera_stop_stability import PROFILES, profile
from test_traffic_light import light, ok_road


def exposure(green, mirror=False, fault=None):
    image = np.full((480, 640, 3), 53, np.uint8)
    paint = (16, 207, 243)
    for x, width in ((299, 1), (329, 2)):
        face = image[196:206, x:x+width]
        face[[0, 3, 6, 9]] = paint
        if width == 1:
            image[199, x-1:x+2] = paint
            face[3] = 32
        else:
            face[5, 0] = (62, 80, 98)
            face[5, 1] = (104, 129, 136)
        if green:
            face[7:9] = (163, 252, 208)
        else:
            face[1, -1] = (80, 171, 243 if width == 2 else 255)
            face[2] = (89, 179, 252)
    if green:
        if fault == 'shift':
            image = np.roll(image, 2, axis=1)
        if fault == 'red':
            image[197, 299] = (89, 171, 255)
        if fault == 'amber':
            image[201, 330] = (36, 209, 247)
        if fault == 'glare':
            image[200, 299] = 245
        if fault == 'missing':
            image[203:205, 299] = 50
        if fault == 'partial':
            image[204, 330] = 50
        if fault == 'divider':
            image[202, 329:331] = 50
        if fault == 'rim':
            image[199, 298] = 50
    if mirror:
        image = image[:, ::-1].copy()
    x = 340 if mirror else 299
    return image, [] if green else [light((x-2, 195, x+2, 206), .61)]


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('mirror', [True, False])
def test_two_current_lower_lenses_release_only_after_four_fresh_frames(path, mirror):
    cfg = profile(path)
    reader, planner = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    for i in range(13):
        image, lights = exposure(i >= 5, mirror)
        signal = reader.update(image, lights, i*.24)
        decision = planner.update(ok_road(), [], i*.24, True, signal, 0., corridor_verified=True)
        if i == 4:
            assert signal.state == 'red' and reader.sim_red_heads
        if 4 <= i < 8:
            assert decision.state == 'WAIT'
        if i >= 8:
            assert signal.state == signal.raw_state == 'green'
            assert signal.green_pair_frames >= 4 and signal.observation_age_s == 0.
            assert decision.state == 'CRUISE'


@pytest.mark.parametrize('fault', ['shift', 'red', 'amber', 'glare', 'missing', 'partial',
                                   'divider', 'rim', 'turn', 'stale', 'duplicate', 'conflict'])
def test_failed_stationary_match_cannot_fall_back_to_dark_old_slots(fault):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(12):
        green = i >= 5
        image, lights = exposure(green, fault=fault)
        stamp = i*.22
        if green and fault == 'conflict':
            image[197:200, 314:317] = (18, 37, 250)
            lights.append(light((313, 196, 318, 204), .81))
        if green and fault == 'stale':
            stamp += 3.
        if green and fault == 'duplicate':
            stamp = 1.1
        signal = reader.update(image, lights, stamp, 23. if green and fault == 'turn' else 0.)
        if i == 4:
            assert signal.state == 'red' and reader.sim_red_heads
        assert signal.state != 'green'


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('bad_time', [1.2, .9, float('nan'), float('inf')])
def test_replayed_frame_breaks_the_vote_but_keeps_the_stopped_pair(path, bad_time):
    cfg = profile(path)
    reader, planner = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)

    def observe(frame, stamp):
        image, lights = frame
        signal = reader.update(image, lights, stamp)
        advice = planner.update(ok_road(), [], stamp, True, signal, 0., corridor_verified=True)
        return signal, advice.state

    for stamp in (0., .2, .4, .6, .8):
        red, state = observe(exposure(False), stamp)
    assert red.state == 'red' and state == 'WAIT'
    reference = reader.sim_red_heads
    for stamp in (1., 1.2):
        assert observe(exposure(True), stamp)[1] == 'WAIT'
    assert len(reader.pair_votes) == 2
    replay, state = observe(exposure(True), bad_time)
    assert state == 'WAIT' and replay.state != 'green' and not reader.pair_votes
    assert reader.sim_red_pending and reader.sim_red_heads == reference
    assert reader.last_t == 1.2
    for i, stamp in enumerate((1.4, 1.6, 1.8, 2.), 1):
        signal, state = observe(exposure(True), stamp)
        assert (signal.state == 'green') == (i == 4)
        assert state == ('CRUISE' if i == 4 else 'WAIT')


@pytest.mark.parametrize('bad_time', [.8, .7, float('nan')])
def test_a_replay_cannot_substitute_an_unrelated_pair_of_green_lights(bad_time):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for stamp in (0., .2, .4, .6, .8):
        signal = reader.update(*exposure(False), stamp)
    assert signal.state == 'red'
    reader.update(*exposure(False), bad_time)
    image = np.full((480, 640, 3), 60, np.uint8)
    boxes = []
    for x in (270, 309):
        image[190:204, x-2] = (45, 190, 235)
        image[200:202, x:x+2] = (170, 252, 205)
        boxes.append(light((x-3, 190, x+3, 204), .8))
    unrestricted = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(6, 15):
        other = unrestricted.update(image, boxes, i*.2)
        assert reader.update(image, boxes, i*.2).state != 'green'
    assert other.state == 'green'


@pytest.mark.parametrize('path', PROFILES + ('configs/vehicle_ascend.yaml', 'configs/cloud_ascend.yaml'))
@pytest.mark.parametrize('origin', [0., 120., 1500000000.])
def test_four_frames_at_the_inclusive_camera_interval_confirm_both_colours(path, origin):
    cfg = profile(path)
    reader, planner = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    for i in range(12):
        t = origin + i*.4
        signal = reader.update(*exposure(i >= 6), t)
        advice = planner.update(ok_road(), [], t, True, signal, 0., corridor_verified=True)
        if 3 <= i < 9:
            assert signal.state == 'red'
        if i >= 9:
            assert signal.state == 'green' and signal.green_pair_frames >= 4
        assert advice.state == ('WAIT' if i < 9 else 'CRUISE')


@pytest.mark.parametrize('origin', [0., 120., 1500000000.])
def test_late_fourth_frame_interrupts_a_slow_green_vote(origin):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(5):
        signal = reader.update(*exposure(False), origin + i*.2)
    assert signal.state == 'red'
    for offset in (1., 1.3, 1.6, 2.00001):
        signal = reader.update(*exposure(True), origin + offset)
        assert signal.state != 'green'
    assert reader.sim_red_pending and len(reader.pair_votes) == 1
