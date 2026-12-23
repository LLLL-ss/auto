"""Dark bridge supports beside amber scenery must not seed a stop vote."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer, classify_lamp
from ruralav.types import Obstacle


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("case", ["background", "dim", "white", "isolated", "strong"])
def test_horizontal_background_glint_at_a_stopped_queue(mirror, case):
    from ruralav.perception.traffic_light import _unlit_amber_box
    image = np.full((480, 640, 3), 36, np.uint8)
    image[217, 250:253] = (109, 175, 214)
    image[221, 250] = (111, 110, 104)  # neutral reflection at the foot
    if case == "dim":
        image[219, 248] = (38, 96, 128)
    elif case == "white":
        image[219, 248] = 246
    elif case == "isolated":
        image[217, 251:] = 36
    box = (245, 215, 251, 223)
    if mirror:
        image = image[:, ::-1].copy()
        box = (389, 215, 395, 223)
    assert _unlit_amber_box(image, box, .65 if case == "strong" else .326) == (case == "background")


@pytest.mark.parametrize("case", ["edge", "lens", "diffuse", "white"])
def test_bright_outer_column_on_a_dark_support(case):
    from ruralav.perception.traffic_light import _unlit_amber_box
    image = np.full((480, 640, 3), 30, np.uint8)
    image[191:193, 354] = (100, 149, 165)
    image[191:195, 355] = 225
    if case == "lens":
        image[197, 352] = (33, 91, 113)
    if case == "white":
        image[197, 353] = 245
    if case == "diffuse":
        image[191:195, 355] = 125
    assert _unlit_amber_box(image, (350, 191, 356, 204), .21) == (case == "edge")


@pytest.mark.parametrize("lens", [None, (38, 102, 140), (225, 225, 225), (0, 150, 245)])
def test_yellow_flecks_outside_a_dark_post_do_not_supply_lamp_range(lens):
    from ruralav.perception.traffic_light import _unlit_amber_box
    image = np.full((480, 640, 3), 24, np.uint8)
    image[181:184, 348] = (122, 182, 185)
    image[190:192, 347] = (168, 200, 222)
    if lens:
        image[194, 352] = lens
    assert _unlit_amber_box(image, (347, 181, 357, 208), .30) == (lens is None)


@pytest.mark.parametrize("case", ["foliage", "lens", "saturated", "strong"])
def test_dark_face_below_scattered_highlights(case):
    from ruralav.perception.traffic_light import _unlit_amber_box
    image = np.full((480, 640, 3), 32, np.uint8)
    image[211:215, 334:336] = (102, 159, 168)
    if case == "lens":
        image[219, 329] = (30, 91, 113)
    if case == "saturated":
        image[212, 334] = (0, 150, 242)
    assert _unlit_amber_box(image, (323, 210, 336, 228), .5 if case == "strong" else .23) == (case == "foliage")


def support(kind):
    # Simplified 8x10 and 8x15 crops from the two sides of a footbridge.
    image = np.full((480, 640, 3), 22, np.uint8)
    x, y = 296, 196
    height = 10 if kind == "padding" else 15
    paint = (83, 141, 173)
    if kind == "padding":
        image[y:y+7, x-2:x] = paint
    else:
        for row in range(-2, height+2):
            start = x+3+(row+2)//3
            image[y+row, start:start+4] = paint
    return image, Obstacle(None, "traffic light", .29, (x, y, x+8, y+height))


@pytest.mark.parametrize("kind", ["padding", "diagonal"])
@pytest.mark.parametrize("mirror", [False, True])
def test_amber_edge_on_dark_support_does_not_create_a_candidate(kind, mirror):
    image, box = support(kind)
    if mirror:
        image = image[:, ::-1].copy()
        x, y, right, bottom = box.box
        box.box = (640-right, y, 640-x, bottom)
    assert classify_lamp(image, box.box)[:2] == ("yellow", "unknown")
    cfg = {"obstacles": {"traffic_lights": {"color_backend": "autoware_hsv_fallback"}}}
    reader = TrafficLightRecognizer(cfg, 640, 480)
    for i in range(5):
        signal = reader.update(image, [box], .15*i)
        assert signal.raw_state == signal.state == "none"
        assert signal.lamps[0].relevant and signal.lamps[0].color == "off"


@pytest.mark.parametrize("kind", ["padding", "diagonal"])
@pytest.mark.parametrize("offset,bgr", [
    (0, (0, 97, 135)), (0, (225, 225, 225)), (2, (0, 97, 135)), (-2, (40, 182, 225)),
    (2, (75, 112, 134)),
])
def test_small_lens_beside_the_same_edge_still_votes_on_first_sighting(kind, offset, bgr):
    image, box = support(kind)
    left, top, right, bottom = box.box
    x, y = (left+right)//2+offset, (top+bottom)//2
    image[y:y+2, x-1:x+1] = bgr
    reader = TrafficLightRecognizer({}, 640, 480)
    signals = [reader.update(image, [box], .15*i) for i in range(4)]
    assert all(s.raw_state == "yellow" for s in signals)
    assert [s.state for s in signals] == ["none"]*3 + ["yellow"]
