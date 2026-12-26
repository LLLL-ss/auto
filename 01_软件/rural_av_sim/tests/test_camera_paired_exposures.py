"""Compact signal and moving debris evidence without simulator metadata."""
import cv2
import numpy as np
import pytest

from ruralav.perception.traffic_light import (
    _faded_upper_column, _red_faces, _uneven_lower_rims, TrafficLightRecognizer,
)
from test_camera_stop_stability import PROFILES, profile
from test_hazard_detector import _detector
from test_traffic_light import light


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("case", ["clear", "dim", "cap", "middle", "lit", "wrong", "missing"])
def test_faded_opposite_top_lens_needs_current_support(mirror, case):
    img = np.full((480, 640, 3), 48, np.uint8)
    img[201, 306:308] = (92, 172, 254)
    img[202:205:2, 306:308] = (80, 208, 236)
    img[200, 329] = (136, 214, 243)
    img[201, 329] = (151, 203, 244)
    img[204, 329] = (112, 225, 251)
    img[205, 329] = (142, 161, 174)
    pair = [(307., 201.5), (329.5, 201.5)]
    if case == "dim":
        img[201, 329, 2] = 205
    elif case == "cap":
        img[200, 329] = 48
    elif case == "middle":
        img[203, 306] = (0, 166, 249)
    elif case == "lit":
        img[206, 329] = (164, 250, 204)
    elif case == "wrong":
        pair[1] = (331.5, 201.5)
    elif case == "missing":
        img[201, 306] = 48
    if mirror:
        img = img[:, ::-1].copy()
        pair = [(640-x, y) for x, y in pair]
    assert bool(_faded_upper_column(img, pair)) == (case == "clear")


def _lamps(go=False):
    img = np.full((480, 640, 3), 51, np.uint8)
    img[204, 306:308] = (60, 206, 239)
    img[200:206, 330] = (81, 201, 240)
    img[206, 329] = (78, 202, 236)
    if go:
        img[205, [306, 307, 329]] = (170, 251, 207)
    else:
        img[200:202, [307, 329]] = (88, 172, 252)
    return img


@pytest.mark.parametrize("case", ["clear", "conflict", "single", "moved", "middle", "white", "rim",
                                  "dark", "no_red", "changed", "misaligned"])
def test_stationary_housings_require_both_switches(case):
    old, img = _lamps(), _lamps(True)
    if case == "conflict":
        img[201, 329] = (40, 87, 255)
    if case == "single":
        img[205, 307] = 51
    if case == "moved":
        img = np.roll(img, 1, axis=1)
    if case == "middle":
        img[203, 307] = (10, 202, 255)
    if case == "white":
        img[203, 329] = 253
    if case == "rim":
        img[204, 306] = old[204, 306] = 50
    if case == "dark":
        img[205, 329] = 51
    if case == "no_red":
        old[200, 307] = 51
    if case == "changed":
        img[202, 306] = 150
    faces = _red_faces(old, [(307.5, 201.), (329.5, 201.)])
    cores = [(307., 205.5), (330.5 if case == "misaligned" else 329.5, 205.5)]
    assert len(faces) == 2
    assert _uneven_lower_rims(img, faces, cores) == (case == "clear")


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("case", ["clear", "stale", "turn", "duplicate", "red"])
def test_pair_needs_four_fresh_green_exposures(path, case):
    reader = TrafficLightRecognizer(profile(path), 640, 480)
    for i in range(11):
        go = i >= 5
        img = _lamps(go)
        boxes = [] if go else [light((305, 199, 310, 207), .8), light((328, 199, 332, 207), .7)]
        # The rim must be stationary across the colour transition.
        img[202, 306] = (60, 207, 241)
        if go and case == "red":
            img[199:202, 318:321] = (31, 45, 253)
            boxes.append(light((317, 198, 322, 207), .9))
        stamp = .18*i
        if go and case == "stale":
            stamp += 3.
        if go and case == "duplicate":
            stamp = .9
        sig = reader.update(img, boxes, stamp, 27. if go and case == "turn" else 0.)
        if i == 4:
            assert sig.state == "red"
        assert (sig.state == "green") == (case == "clear" and i >= 8)


@pytest.mark.parametrize("case", ["clear", "weak", "offset", "two", "changed"])
def test_two_class_votes_must_describe_the_same_footprint(case):
    detector = _detector()
    texture = np.random.default_rng(11).integers(0, 255, (6, 15), dtype=np.uint8)
    for i in range(3):
        x, y, w, h = 301+2*i, 303+7*i, 15+2*i, 6+i
        img = np.full((480, 640, 3), 110, np.uint8)
        img[y:y+h, x:x+w] = cv2.resize(255-texture if i==2 and case=="changed" else texture,
                                        (w, h))[:, :, None]
        detector.model.rows = [[x, y, x+w, y+h, .23, 2 if i == 2 else 0]]
        if i == 2:
            shift = 3 if case == "offset" else 0
            detector.model.rows.append([x+shift, y, x+w+shift, y+h, .11 if case == "weak" else .2, 0])
            if case == "two":
                detector.model.rows.append([x, y, x+w, y+h, .19, 0])
        found = detector.detect(img, i*.2)
        if i == 2 and case in ("clear", "two"):
            item, = found
            assert item.cls == "object" and item.score == pytest.approx(.23)
        else:
            assert found == []


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("case", ["clear", "white", "old_green", "no_rim", "moved", "red", "amber",
                                  "dim", "lost", "different", "partial"])
def test_different_lower_heights_need_two_complete_transitions(case, mirror):
    from ruralav.perception.traffic_light import _unequal_disc_change
    old = np.full((480, 640, 3), 47, np.uint8)
    for x in (300, 330):
        face = old[190:198, x-1:x+1]
        face[:2] = (80, 176, 253)
        face[[2, 4, 7]] = (75, 204, 241)
    old[195, 329] = (10, 213, 240)
    img = old.copy()
    for x in (300, 330):
        img[190:192, x-1:x+1] = 58
        img[196, x-1:x+1] = (172, 251, 209)
    img[195, 330] = (172, 251, 209)
    if case == "red":
        img[191, 299] = (60, 130, 250)
    if case == "amber":
        old[193, 300] = img[193, 300] = (8, 154, 229)
    if case == "white":
        img[191, 330] = 255
    if case == "old_green":
        old[196, 330] = img[196, 330]
    if case == "no_rim":
        old[195, 329] = img[195, 329] = 40
    if case == "moved":
        img = np.roll(img, -1, axis=1)
    if case == "dim":
        img[196, 330, 1] = 211
    if case == "lost":
        img[196, 299:301] = 47
    if case == "partial":
        img[196, 329] = 47
    if case == "different":
        img[195, 298] = 234
    upper, lower = [(300., 191.), (330., 191.)], [(300., 196.5), (330., 196.)]
    if mirror:
        img, old = img[:, ::-1].copy(), old[:, ::-1].copy()
        upper, lower = ([(640-x, y) for x, y in points] for points in (upper, lower))
    assert _unequal_disc_change(img, _red_faces(old, upper), lower) == (case == "clear")
