"""Paired narrow lamps with a pale rim need current pixels in every slot."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from test_camera_stop_stability import PROFILES, profile
from test_traffic_light import light


def narrow(color, mirror=False, fault=''):
    image = np.full((480, 640, 3), 52, np.uint8)
    for x in (307, 329):
        image[204:210, x] = [(25, 40, 62), (81, 92, 106)] * 3
        start = {'red': 204, 'yellow': 206, 'green': 208}[color]
        image[start:start+2, x] = {'red': (90, 174, 254), 'green': (169, 252, 207),
                                    'yellow': (164, 251, 248)}[color]
        image[204:210, x+1] = (140, 198, 231)
        if x == 307:
            image[204:210:2, x+1] = (152, 175, 188)
        if fault == 'seed':
            image[205:210:2, x+1] = (96, 205, 235)
    if fault == 'red':
        image[204, 307] = (85, 177, 252)
    if fault == 'amber':
        image[206, 329] = (0, 99, 152)
    if fault == 'occluded':
        image[204:210, 329:331] = 48
    if fault == 'partial':
        image[209, 329] = 47
    if fault == 'moved':
        image = np.roll(image, 2, axis=1)
    if fault == 'rim':
        image[204:210, 330] = 44
    if fault == 'extra':
        image[206, 308] = (15, 176, 255)
    if mirror:
        image = image[:, ::-1].copy()
    u = 639-307 if mirror else 307
    return image, [light((u-1, 203, u+2, 211), .42)] if fault == 'seed' else []


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('mirror', [False, True])
def test_narrow_housings_retain_a_visible_red_through_detector_loss(path, mirror):
    reader = TrafficLightRecognizer(profile(path), 640, 480)
    for i, color in enumerate(['red']*23 + ['green']*10 + ['yellow']*6 + ['red']*7):
        image, boxes = narrow(color, mirror, 'seed' if i < 5 else '')
        if i >= 5:
            image = np.roll(image, 1, axis=0)
        signal = reader.update(image, boxes, .16*i)
        if i >= 4:
            assert signal.raw_state == color, i
        if 4 <= i < 23 or 26 <= i < 33 or 36 <= i < 39 or i >= 42:
            assert signal.state == color and signal.observation_age_s == 0., i
        if 23 <= i < 26:
            assert signal.state != 'green'
        if i == 26:
            assert signal.green_pair_frames == 4


@pytest.mark.parametrize('fault', ['red', 'amber', 'occluded', 'partial', 'moved', 'rim',
                                   'extra', 'expired', 'duplicate', 'turn', 'untracked', 'conflict'])
@pytest.mark.parametrize('mirror', [False, True])
def test_incomplete_change_is_not_permission_to_move(fault, mirror):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(13):
        start = i >= 6 or fault == 'untracked'
        image, boxes = narrow('green' if start else 'red', mirror, fault if start else 'seed')
        t = .16*i
        if start:
            if fault == 'expired':
                t += 2.1
            if fault == 'duplicate':
                t = .96
            if fault == 'conflict':
                image[202:205, 352:355] = (5, 5, 253)
                boxes.append(light((351, 201, 356, 213), .9))
        signal = reader.update(image, boxes, t, 30. if start and fault == 'turn' else 0.)
        if i == 5 and not start:
            assert signal.state == 'red'
        assert signal.state != 'green', i


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('fault, expected', [
    ('faint', 'green'), ('strong', 'none'), ('multiple', 'none'), ('isolated', 'none'),
    ('hot', 'none'), ('bright_amber', 'none'), ('white', 'none'),
])
def test_highlight_must_belong_to_a_continuous_pale_rim(mirror, fault, expected):
    from ruralav.perception.traffic_light import _pale_rim_phase
    image, _ = narrow('green')
    image[205, 330] = (149, 187, 245)
    if fault == 'strong':
        image[205, 330] = (100, 167, 255)
    if fault == 'multiple':
        image[204, 330] = image[205, 330]
    if fault == 'isolated':
        image[204, 330] = 40
    if fault == 'hot':
        image[205, 330] = (149, 196, 255)
    if fault == 'bright_amber':
        image[205, 330] = (92, 240, 249)
    if fault == 'white':
        image[205, 330] = 250
    upper = ((307.5, 205.), (329.5, 205.))
    if mirror:
        image = image[:, ::-1].copy()
        upper = tuple((640-x, y) for x, y in upper)
    assert (_pale_rim_phase(image, upper) or 'none') == expected
