"""A pair can resolve to one red row on one housing and two on the other."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from test_camera_stop_stability import profile, PROFILES
from test_traffic_light import light


def exposure(green=False, mirror=False, fault=None):
    image = np.full((480, 640, 3), 48, np.uint8)
    for x in (305, 331):
        face = image[200:208, x-1:x+1]
        face[1:3] = (40, 46, 56)
        face[3:5] = (44, 52, 67)
        face[5::2] = (12, 209, 242)
        if x == 305:
            face[2:4, 0] = (8, 211, 242)
            face[0, 1] = (78, 202, 233)
            red = face[1:3, 1]
        else:
            face[2, 1] = (124, 223, 242)
            red = face[1]
        red[:] = (43, 56, 68) if green else (91, 172, 255)
        if green:
            face[6] = (166, 252, 208)
    if green:
        if fault == 'partial':
            image[206, 330] = 48
        if fault == 'red':
            image[201, 305] = (0, 15, 245)
        if fault == 'amber':
            image[204, 330] = (0, 97, 135)
        if fault == 'glare':
            image[204, 305] = 232
        if fault == 'shift':
            image[:, 322:] = np.roll(image[:, 322:], 1, axis=1)
        if fault == 'missing':
            image[:, 322:] = 48
    if mirror:
        image = image[:, ::-1].copy()
    x = 640-305 if mirror else 305
    return image, [] if green else [light((x-2, 200, x+2, 209), .63)]


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("mirror", [False, True])
def test_two_lower_apertures_must_be_seen_on_four_distinct_frames(path, mirror):
    reader = TrafficLightRecognizer(profile(path), 640, 480)
    for i in range(10):
        img, lamps = exposure(i >= 5, mirror)
        signal = reader.update(img, lamps, .18*i, fx=268.5)
        if i == 4:
            assert signal.state == 'red' and reader.sim_red_heads
        if i < 8:
            assert signal.state != 'green'
        else:
            assert signal.state == signal.raw_state == 'green'
            assert signal.green_pair_frames >= 4 and signal.observation_age_s == 0.


@pytest.mark.parametrize("fault", ["partial", "red", "amber", "glare", "shift", "missing",
                                   "duplicate", "expired", "turn", "conflict"])
def test_ambiguous_pair_must_stay_stopped(fault):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(11):
        green = i >= 5
        img, lamps = exposure(green, fault=fault)
        if green and fault == "conflict":
            img[201:204, 317:320] = (12, 24, 247)
            lamps.append(light((316, 200, 321, 209), .9))
        stamp = i*.18
        if green and fault == 'duplicate':
            stamp = .90
        if green and fault == 'expired':
            stamp += 3.
        signal = reader.update(img, lamps, stamp, 22. if green and fault == 'turn' else 0.)
        assert signal.state != 'green'
