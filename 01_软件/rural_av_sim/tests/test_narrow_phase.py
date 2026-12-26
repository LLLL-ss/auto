"""Paired lower slots require two real current samples per housing."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import _narrow_phase_change, _red_faces
from ruralav.perception.lamp_surface import separated_yellow_rims, side_paint_without_red
from ruralav.types import TrafficLamp


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("horizontal", [False, True])
@pytest.mark.parametrize("fault", ["clear", "weak_red", "no_history", "missing", "opposite", "amber",
                                   "wrong_row", "drift", "glare", "no_separator", "old_green"])
def test_only_measured_dark_to_bright_changes(mirror, horizontal, fault):
    old = np.full((480, 640, 3), 48, np.uint8)
    previous = [(310., 201.5), (334.5, 201.)]
    for x in (310, 334):
        old[202:205:2, x-1:x+1] = (5, 210, 245)
    now = old.copy()
    old[201, 309:311] = old[200:202, 334] = (85, 169, 255)
    now[205:207, 310] = (170, 255, 213)
    cores = [(310.5, 206.)]
    if horizontal:
        now[205, 334:336] = (175, 255, 216)
        cores.append((335., 205.5))
    else:
        now[205:207, 334] = (175, 255, 216)
        cores.append((334.5, 206.))
    if fault == "weak_red":
        old[201, 309] = 55
    elif fault == "old_green":
        old[205, 310] = (175, 255, 216)
    elif fault == "missing":
        now[205, 334] = 48
    elif fault == "opposite":
        now[201, 310] = (22, 44, 252)
    elif fault == "amber":
        now[203, 334] = (5, 205, 245)
    elif fault == "wrong_row":
        cores[0] = (310.5, 208.)
    elif fault == "glare":
        now[203, 310] = 231
    elif fault == "no_separator":
        now[202, 334] = 48
    elif fault == "drift":
        now = np.roll(now, 2, axis=1)
    if mirror:
        old, now = old[:, ::-1].copy(), now[:, ::-1].copy()
        previous, cores = ([(640-x, y) for x, y in group] for group in (previous, cores))
    faces = () if fault == "no_history" else _red_faces(old, previous)
    assert _narrow_phase_change(now, faces, cores) == (fault == "clear")


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("fault", ["clear", "core", "dim", "padding", "point", "disc", "central", "gap"])
def test_side_strip_cannot_hide_a_signal(mirror, fault):
    img = np.full((480, 640, 3), 105, np.uint8)
    left = 390 if not mirror else 235
    img[193:203, left+2] = (7, 198, 235)
    box = (left, 193, left+5, 203)
    lamp = TrafficLamp(box, .36, "red", "unknown", True, 1.)
    pair = [(307., 202.), (332., 202.)]
    if fault == "central":
        pair = [(279., 202.), (304., 202.)] if mirror else [(335., 202.), (360., 202.)]
    elif fault == "core":
        img[195, left+1] = (12, 25, 255)
    elif fault == "dim":
        img[195, left+1] = (19, 22, 106)
    elif fault == "padding":
        img[192, left-1] = (0, 0, 244)
    elif fault == "point":
        img[195, left+1] = 255
    elif fault == "disc":
        lamp.shape = "round"
    elif fault == "gap":
        img[198, left+2] = 105
    assert bool(side_paint_without_red(img, lamp, pair)) == (fault == "clear")


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("fault", ["clear", "red", "yellow", "white", "green", "round", "strong",
                                   "single", "merged", "wide", "tilted", "edge"])
def test_disconnected_rims_are_not_a_lamp_diameter(mirror, fault):
    image = np.full((480, 640, 3), 62, np.uint8)
    lamp = TrafficLamp((300, 200, 304, 207), .21, "yellow", "unknown", True, 6.)
    image[[201, 202, 204, 205], 301] = (21, 212, 243)
    image[[201, 204], 302] = (92, 209, 235)
    if fault in ("red", "yellow", "white", "green"):
        image[203, 301] = {"red": (23, 42, 241), "yellow": (4, 191, 246),
                           "white": (248,)*3, "green": (121, 246, 143)}[fault]
    elif fault == "round":
        lamp.shape = "round"
    elif fault == "strong":
        lamp.score = .42
    elif fault == "single":
        image[204:206] = 60
    elif fault == "merged":
        image[203, 302] = (13, 206, 237)
    elif fault == "wide":
        image[201, 300:304] = (5, 209, 239)
    elif fault == "tilted":
        image[204:] = np.roll(image[204:], 2, axis=1)
    elif fault == "edge":
        lamp.box = (0, 20, 4, 27)
    if mirror:
        image = image[:, ::-1].copy()
        x, y, u, v = lamp.box
        lamp.box = 640-u, y, 640-x, v
    assert separated_yellow_rims(image, lamp) == (fault == "clear")


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("step", [4, 5])
@pytest.mark.parametrize("fault", ["ok", "off", "single", "missing_red", "previous_lower",
                                   "turn", "glare", "red", "amber", "drift", "base", "unpaired"])
def test_two_lower_apertures_after_braking(mirror, step, fault):
    from ruralav.perception.traffic_light import _staggered_apertures

    old = np.full((480, 640, 3), 60, np.uint8)
    now = old.copy()
    faces = [(305.5, 202.), (332., 202.)]
    y = 202+step
    cores = [(305.5, y), (333., y)]
    paint, red, green = (7, 210, 240), (84, 166, 253), (171, 255, 205)
    old[201:203, 305] = old[201, 331] = old[202, 332] = red
    old[203:206:2, 305] = old[203:206:2, 331:333] = paint
    for col in (305, 332):
        now[y-4, col-1] = now[y-2, col] = now[y+1, col] = paint
        now[y-1:y+1, col] = green
    now[y-1:y+1, 333] = green
    if fault == "off":
        now[y, 305] = 47
    elif fault == "single":
        now[y, 333] = 70
    elif fault == "missing_red":
        old[201, 331] = 70
    elif fault == "previous_lower":
        old[206, 332] = green
    elif fault == "turn":
        cores[1] = (333., y+1)
    elif fault == "glare":
        now[y-5, 332] = 240
    elif fault == "red":
        now[y-5, 306] = (40, 51, 197)
    elif fault == "amber":
        now[y-3, 333] = (10, 207, 248)
    elif fault == "drift":
        now = np.roll(now, 2, axis=1)
    elif fault == "base":
        now[y+1, 332] = 55
    elif fault == "unpaired":
        cores.pop()
    if mirror:
        old, now = old[:, ::-1].copy(), now[:, ::-1].copy()
        faces, cores = ([(640-x, y) for x, y in group] for group in (faces, cores))
    assert bool(_staggered_apertures(now, _red_faces(old, faces), cores)) == (fault == "ok")


@pytest.mark.parametrize("case", ["stroke", "light", "warm", "red", "isolated",
                                   "broad", "extra", "center", "unverified"])
def test_diagonal_pigment_requires_surrounding_ink(case):
    from ruralav.perception.lamp_surface import _dim_aperture

    hue, sat, value = (
        np.full((33, 13), level, np.uint8) for level in (10, 100, 181))
    rows, cols = [16, 17, 18], [6, 7, 7]
    sat[rows, cols], value[rows, cols] = 218, 175
    if case == "light":
        value[rows, cols] = 240
    elif case == "warm":
        hue[rows, cols] = 22
    elif case == "red":
        hue[rows, cols] = 1
    elif case == "isolated":
        value[14:20, 4:9] = 45
        value[rows, cols] = 175
    elif case == "broad":
        sat[16, 7] = 220
    elif case == "extra":
        value[13, 5] = 230
    elif case == "center":
        sat[17, 6], sat[16, 6] = 218, 100
        sat[19, 7] = 218
    assert bool(_dim_aperture(hue, sat, value, mixed=case != "unverified")) == (case != "stroke")


@pytest.mark.parametrize("fault", ["ok", "old", "weak", "lost", "glint", "shift",
                                   "amber", "green", "middle", "unpaired"])
@pytest.mark.parametrize("mirror", [False, True])
def test_shaded_housing_needs_both_upper_lenses_now(mirror, fault):
    from ruralav.perception.traffic_light import _red_cores_persist

    img = np.full((480, 640, 3), 52, np.uint8)
    img[201, 306:308] = img[201:203, 330] = (96, 170, 252)
    img[201:207, 329] = (0, 207, 242)
    previous = img.copy()
    heads = [(307., 201.5), (330.5, 202.)]
    if fault == 'old':
        previous[201, 307] = 50
    elif fault == 'weak':
        img[201, 307] = (98, 180, 230)
    elif fault == 'lost':
        img[202, 330] = 52
    elif fault == 'glint':
        img[201, 306] = (3, 170, 252)
    elif fault == 'shift':
        img = np.roll(img, 1, axis=0)
    elif fault == 'amber':
        img[203, 330] = (20, 215, 250)
    elif fault == 'green':
        img[205, 330] = (148, 253, 200)
    elif fault == 'middle':
        img[203, 306:308] = 155
    if mirror:
        img = img[:, ::-1].copy()
        previous = previous[:, ::-1].copy()
        heads = [(640-x, y) for x, y in heads]
    faces = _red_faces(previous, heads)
    assert _red_cores_persist(img, faces, heads[:1] if fault == 'unpaired' else heads) == (fault == 'ok')


@pytest.mark.parametrize("mirror", [True, False])
@pytest.mark.parametrize("fault", ["ok", "green_missing", "upper", "middle", "extra", "red", "arrow",
                                   "round", "dim", "separate", "unseen", "moved", "stale", "previous_red",
                                   "interrupted", "weak", "no_border", "no_right"])
def test_enclosing_detection_needs_one_lens_and_two_current_heads(mirror, fault):
    from ruralav.perception.traffic_light import _associate_enclosing_box

    img = np.full((480, 640, 3), 60, np.uint8)
    paint = (12, 208, 245)
    img[201:208, 330] = img[202:205, 332] = paint
    img[205:208:2, 331:333] = paint
    img[206, 331:333] = (159, 255, 211)
    loose = TrafficLamp((329, 199, 335, 214), .21, "yellow", "unknown", True, 19.)
    left = TrafficLamp((304, 199, 308, 208), .33, "green", "round", True, 2.)
    right = TrafficLamp((330, 200, 334, 209), 0., "green", "round", True, 2.)
    paired = [(306., 206.5), (332., 206.5)]
    if fault == "green_missing":
        img[206, 331] = 60
    elif fault == "upper":
        img[201, 331] = (60, 118, 238)
    elif fault == "middle":
        img[203, 331] = (0, 191, 244)
    elif fault == "extra":
        img[211, 332] = (12, 207, 240)
    elif fault == "red":
        loose.color = "red"
    elif fault in ("arrow", "round"):
        loose.shape = fault
    elif fault == "dim":
        img[203, 331] = (5, 94, 139)
    elif fault == "separate":
        loose.box = (322, 199, 328, 214)
    elif fault == "weak":
        left.score = 0.
    elif fault == "no_border":
        img[204, 330] = 60
    elif fault == "no_right":
        right.score = .45
    lit = [loose, left, right]
    if mirror:
        img = img[:, ::-1].copy()
        paired = [(640-x, y) for x, y in paired]
        for l in lit:
            x, y, u, v = l.box
            l.box = (640-u, y, 640-x, v)
    old = [(x+3 if fault == "moved" else x, y) for x, y in paired]
    votes = [] if fault == "unseen" else [(1., "red" if fault == "previous_red" else "green", old)]
    _associate_enclosing_box(img, lit, paired, votes, 1.1 if fault == "interrupted" else 1.,
                             1.5 if fault == "stale" else 1.2)
    assert loose.relevant == (fault != "ok")
    assert left.relevant and right.relevant
    assert len(lit) == (2 if fault == "ok" else 3)
