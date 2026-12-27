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


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("fault", ["clear", "missing", "weak_before", "width", "skew", "weak_both",
                                   "only_one_row", "slot", "divider", "glare", "amber", "green",
                                   "rival", "off_center", "truncated", "no_anchor", "green_anchor"])
def test_tracked_red_split_over_scanlines_requires_both_complete_stacks(reverse, fault):
    from ruralav.perception.traffic_light import _red_faces, _split_red_sample
    from ruralav.types import TrafficLamp

    wide, thin = (100, 76) if reverse else (76, 100)
    img = np.full((128, 160, 3), 54, np.uint8)
    img[40, wide-1:wide+1] = img[40, thin] = (88, 167, 255)
    if fault == "weak_before":
        img[40, wide] = 65
    heads = [(wide, 40.5), (thin+.5, 40.5)]
    faces = _red_faces(img, heads)
    anchors = [TrafficLamp((x-2, 38, x+2, 47), .47, 'yellow', 'unknown', True)
               for x in (wide, thin)]
    img[39:41, thin] = (98, 177, 255)
    img[39, wide-1] = (78, 121, 205)
    img[40, wide-1] = (98, 198, 243)
    img[40, wide] = (45, 170, 200)
    for x in (wide-1, thin):
        img[41:44:2, x] = (35, 143, 166)
    if fault == "missing":
        faces.pop()
    elif fault == "width":
        faces[0] = (faces[1][0]-35, *faces[0][1:])
    elif fault == "skew":
        faces[0] = (faces[0][0], 41.5, faces[0][2])
    elif fault == "weak_both":
        img[39, thin] = (87, 144, 213)
    elif fault == "only_one_row":
        img[39, wide-1] = 56
    elif fault == "slot":
        img[42, wide-1] = 126
    elif fault == "divider":
        img[43, thin] = 40
    elif fault == "glare":
        img[42, thin+1] = 247
    elif fault == "amber":
        img[42, wide] = (45, 239, 255)
    elif fault == "green":
        img[44, wide] = (77, 195, 93)
    elif fault == "rival":
        img[39:45, wide] = img[39:45, wide-1]
    elif fault == "off_center":
        img[39:45, wide-2] = img[39:45, wide-1]
        img[39:45, wide-1] = 60
    elif fault == "truncated":
        img = img[:45]
    elif fault == "no_anchor":
        anchors.pop()
    elif fault == "green_anchor":
        anchors[0].color = 'green'
    assert _split_red_sample(img, faces, anchors) == ((40, wide-1) if fault == "clear" else None)


@pytest.mark.parametrize("case", ["tracked", "no_faces", "unconfirmed", "stale", "follow_green", "disabled"])
def test_split_sample_only_renews_the_same_confirmed_pair(case):
    from ruralav.perception.traffic_light import _red_faces, _simulator_heads
    from ruralav.types import TrafficLamp

    image = np.full((480, 640, 3), 60, np.uint8)
    previous = [(309., 191.5), (334.5, 191.5)]
    image[191, 308:310] = image[191, 334] = (108, 169, 252)
    faces = _red_faces(image, previous)
    image[190:192, 334] = (97, 174, 252)
    image[190, 308] = (73, 138, 208)
    image[191, 308] = (95, 197, 243)
    image[191, 309] = (53, 151, 196)
    for x in (308, 334):
        image[192:195:2, x] = (31, 171, 196)
    lamps = [TrafficLamp((x-2, 189, x+2, 198), .48, 'yellow', 'unknown', True)
             for x in (309, 334)]
    if case == 'stale':
        previous = [(x+1., y) for x, y in previous]
    pair = _simulator_heads(image, lamps, previous, allow_new_green=case == 'unconfirmed',
                            follow_green=case == 'follow_green', compact_pair_recheck=case != 'disabled',
                            red_faces=() if case == 'no_faces' else faces)
    if case == 'tracked':
        assert sorted(pair) == [(308.5, 191.), (334.5, 191.)]
        assert all(lamp.color == 'red' for lamp in lamps)
    else:
        assert not pair
