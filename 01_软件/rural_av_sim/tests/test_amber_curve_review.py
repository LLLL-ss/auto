"""A dull vertical print in the camera crop must not vote for a stop."""
import cv2
import numpy as np
import pytest

from ruralav.perception.lamp_surface import is_amber_surface
from test_camera_stop_stability import PROFILES, profile
from test_traffic_light import TrafficLightRecognizer, light


def faded_banner(mirror=False):
    image = np.full((480, 640, 3), 65, np.uint8)
    face = image[160:196, 300:313]
    face[:] = (122, 134, 148)
    face[:, 0] = (28, 95, 110)
    face[5:8, 2:9] = (58, 75, 89)
    face[16:24, 2:4] = (82, 100, 118)
    face[24:, 2:10] = (75, 100, 113)
    face[2:26, 9:12] = (178, 192, 205)
    face[25:28, 0] = (189, 211, 229)
    if mirror:
        face[:] = face[:, ::-1].copy()
    return image, (300, 160, 313, 196)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("core", [None, (0, 97, 135), (0, 5, 170), (19, 183, 247), (225, 225, 225)])
def test_dull_print_with_a_pale_edge_preserves_a_central_aperture(mirror, core):
    image, box = faded_banner(mirror)
    if core:
        image[178, 306] = core
    assert bool(is_amber_surface(image, box, fallback=False, score=.32)) == (core is None)


@pytest.mark.parametrize("path", PROFILES)
def test_faded_print_cannot_supply_an_amber_candidate(path):
    image, box = faded_banner()
    reader = TrafficLightRecognizer(profile(path), 640, 480)
    for i in range(6):
        signal = reader.update(image, [light(box, .32)], .15*i)
        assert signal.raw_state == signal.state == "none"
    cv2.circle(image, (306, 178), 3, (0, 182, 245), -1)
    for i in range(6, 12):
        signal = reader.update(image, [light(box, .32)], .15*i)
    assert signal.raw_state == signal.state == "yellow"
