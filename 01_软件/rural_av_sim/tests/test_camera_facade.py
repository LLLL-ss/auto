"""Shared colour classifier must preserve actual red apertures over trim."""
import cv2
import numpy as np
import pytest

from ruralav.perception.lamp_surface import red_trim_above_box, repeating_facade
from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.types import TrafficLamp
from test_camera_stop_stability import profile
from test_traffic_light import light


def facade(w=14, dim=134, overlap=1):
    x, y = 310, 164
    box = x, y, x + w, y + 3*w
    img = np.full((480, 640, 3), 48, np.uint8)
    for row in range(y+w//3, box[3], w):
        img[row, x-2*w:x+3*w] = (dim-50, dim-44, dim)
    if overlap is not None:
        img[box[3]-overlap:box[3]+4, x:x+w] = (137, 149, 202)
    return img, box


@pytest.mark.parametrize("width", [10, 13, 16, 22])
@pytest.mark.parametrize("overlap", [0, 1, 2])
@pytest.mark.parametrize("dim", [109, 141])
def test_dim_repeated_bands_across_box_and_surroundings(width, overlap, dim):
    img, box = facade(width, dim, overlap)
    assert repeating_facade(img, box, .53)
    assert not repeating_facade(img, box, .88)
    isolated = np.full_like(img, 48)
    x, y, right, bottom = box
    isolated[y:bottom+3, x:right] = img[y:bottom+3, x:right]
    assert not repeating_facade(isolated, box, .28)


@pytest.mark.parametrize("color", [(0, 0, 255), (33, 55, 186), (88, 91, 146), (114, 136, 203)])
@pytest.mark.parametrize("offset", [6, 18, 33])
def test_preserve_real_lenses_over_building(color, offset):
    img, box = facade()
    cv2.circle(img, (317, box[1]+offset), 3, color, -1)
    assert not repeating_facade(img, box, .29)


def test_recognizer_retains_confirmed_red_over_trim():
    img, box = facade()
    cv2.circle(img, (317, box[1]+6), 4, (0, 0, 255), -1)
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(6):
        signal = reader.update(img, [light(box, .57)], .1*i)
    assert signal.state == "red"


@pytest.mark.parametrize("case", ["band", "point", "bright", "interior", "off_axis", "dim_red",
                                  "whitened", "resolved", "strong", "lower", "cropped"])
def test_single_dim_trim_must_be_entirely_above_the_original_box(case):
    image = np.full((480, 640, 3), 40, np.uint8)
    image[199, 298:310] = (45, 61, 130)
    lamp = TrafficLamp((300, 200, 308, 220), .25, "red", "unknown", True, 12.)
    if case == "point":
        image[199, 298:301] = 40
    if case == "bright":
        image[199, 304] = (66, 100, 242)
    if case == "interior":
        image[200, 300:308] = image[199, 300:308]
    if case == "off_axis":
        image[204, 298] = (27, 74, 225)
    if case == "dim_red":
        image[201, 304] = (54, 65, 112)
    if case == "whitened":
        image[202, 303] = 225
    if case == "resolved":
        lamp.shape = "round"
    if case == "strong":
        lamp.score = .7
    if case == "lower":
        image[220, 305] = (80, 115, 162)
    if case == "cropped":
        lamp.box = (0, 200, 8, 220)
    assert red_trim_above_box(image, lamp, 2) == (case == "band")


def test_unlit_box_cannot_latch_red_from_trim_or_clear_a_real_red():
    image = np.full((480, 640, 3), 40, np.uint8)
    image[199, 298:310] = (45, 61, 130)
    box = (300, 200, 308, 220)
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    signal = reader.update(image, [light(box, .25)], 0.)
    assert signal.raw_state == "none"
    lit = image.copy()
    cv2.circle(lit, (304, 204), 3, (0, 0, 255), -1)
    for i in range(1, 7):
        signal = reader.update(lit, [light(box, .6)], .1*i)
    assert signal.state == 'red'
    assert reader.update(image, [light(box, .25)], .7).state == 'red'
