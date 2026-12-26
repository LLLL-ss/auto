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
