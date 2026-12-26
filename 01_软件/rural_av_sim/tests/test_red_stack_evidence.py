"""A faint red top is only recoverable from two complete stacks in one image."""
import numpy as np
import pytest

from ruralav.perception.lamp_surface import paired_red_stack_pixel


def stacks():
    # RGB channels in the current search window. One top is two pixels
    # wide. The other is a single red pixel beside a continuous yellow rim.
    image = np.full((32, 85, 3), 48, np.int16)
    for x in (24, 48):
        image[[8, 10, 12], x:x+2] = (241, 206, 66)
        image[14, x] = (235, 208, 80)
    image[9, 24:26] = (252, 174, 93)
    image[9, 49] = (240, 174, 78)
    image[[11, 13], 48] = (231, 199, 120)
    image[9, 48] = (215, 185, 132)
    return image


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("shift", [-2, 0, 1])
def test_red_pixel_can_be_recovered_without_prior_coordinates(mirror, shift):
    image = np.roll(stacks(), shift, axis=0)
    if mirror:
        image = image[:, ::-1]
    assert paired_red_stack_pixel(*image.transpose(2, 0, 1)) == (9+shift, 35 if mirror else 49)


@pytest.mark.parametrize("x", [24, 49])
@pytest.mark.parametrize("row", [8, 9, 10, 11, 12, 13])
def test_both_caps_both_dividers_and_every_aperture_must_be_current(x, row):
    image = stacks()
    image[row, x] = (100, 247, 145) if row in (11, 13) else (42,)*3
    assert paired_red_stack_pixel(*image.transpose(2, 0, 1)) is None


@pytest.mark.parametrize("fault", ["amber", "weak_both", "bar", "white", "offset", "too_close",
                                   "too_far", "no_foot", "same_hue", "edge", "vertical", "ambiguous"])
def test_strip_or_unresolved_stack_cannot_make_a_red_pair(fault):
    image = stacks()
    if fault == "amber":
        image[9, 49] = (241, 209, 42)
    elif fault == "weak_both":
        image[9, 24:26] = (238, 171, 68)
    elif fault == "bar":
        image[9, 23] = (252, 174, 93)
    elif fault == "white":
        image[11, 49] = (235,)*3
    elif fault == "offset":
        image[:, 47:51] = np.roll(image[:, 47:51], 2, axis=0)
    elif fault in ("too_close", "too_far"):
        image = np.hstack((image[:, :30], image[:, 40:])) if fault == "too_close" else np.pad(
            image[:, :35], ((0, 0), (0, 50), (0, 0)), constant_values=48)
        if fault == "too_far":
            image[:, 59:63] = stacks()[:, 47:51]
    elif fault == "no_foot":
        image[14, 48] = 60
    elif fault == "same_hue":
        image[8:15, 49] = (240, 174, 78)
    elif fault == "edge":
        image = image[9:]
    elif fault == "vertical":
        image[8, 49] = (240, 174, 78)
    elif fault == "ambiguous":
        image[:, 72:74] = image[:, 24:26]
    assert paired_red_stack_pixel(*image.transpose(2, 0, 1)) is None


@pytest.mark.parametrize("x", [23, 26, 48, 50])
@pytest.mark.parametrize("color", [(145, 248, 125), (255, 240, 43), (250, 250, 250), (248, 87, 54)])
def test_an_adjacent_lit_lower_aperture_vetoes_the_extra_pixel(x, color):
    image = stacks()
    image[11, x] = color
    assert paired_red_stack_pixel(*image.transpose(2, 0, 1)) is None


def test_uint8_underflow_cannot_make_a_yellow_cap():
    image = stacks().astype(np.uint8)
    image[8, 49] = (226, 224, 67)
    assert paired_red_stack_pixel(*image.transpose(2, 0, 1)) is None
