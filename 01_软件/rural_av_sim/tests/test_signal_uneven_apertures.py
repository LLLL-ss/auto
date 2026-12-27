"""A change of phase must be visible in both previously observed housings."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from test_camera_stop_stability import PROFILES, profile
from test_traffic_light import light, ok_road


def phase(green=False, mirror=False, fault=None):
    image = np.full((480, 640, 3), 54, np.uint8)
    for x, w in [(301, 2), (333, 3)]:
        face = image[198:209, x-1:x+w+1]
        face[:, 0] = face[:, -1] = (10, 211, 245)
        face[[1, 4, 7, 10], 1:-1] = (20, 211, 244)
        if green:
            face[8, 1+(w-2)] = (167, 255, 206)
            face[9, 1:-1] = (174, 253, 214)
        else:
            face[2, 1+(w-2)] = (87, 170, 253)
            face[3, 1:-1] = (88, 171, 255)
    if green:
        if fault == 'red':
            image[201, 333] = (66, 132, 250)
        elif fault == 'middle':
            image[204, 334] = (0, 110, 170)
        elif fault == 'white':
            image[204, 334] = 250
        elif fault == 'partial':
            image[207, 301] = 54
        elif fault == 'lost':
            image[206:208, 333:336] = 54
        elif fault == 'glare':
            image[206:208, 333:336] = 251
        elif fault == 'motion':
            image = np.roll(image, 2, axis=1)
        elif fault == 'divider':
            image[202, 301:303] = 55
    x = 640-302 if mirror else 302
    if mirror:
        image = image[:, ::-1].copy()
    return image, [] if green else [light((x-2, 198, x+2, 210), .52)]


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("mirror", [True, False])
def test_previous_red_and_four_current_green_pairs_allow_release(path, mirror):
    cfg = profile(path)
    reader = TrafficLightRecognizer(cfg, 640, 480)
    fsm = AdvisoryFSM(cfg)
    for i in range(12):
        image, lamps = phase(i >= 5, mirror)
        signal = reader.update(image, lamps, i*.18)
        advice = fsm.update(ok_road(), [], i*.18, True, signal, 0., corridor_verified=True)
        if i == 4:
            assert signal.state == "red"
        if 4 <= i < 8:
            assert advice.state == "WAIT"
        if i >= 8:
            assert signal.state == signal.raw_state == "green"
            assert signal.observation_age_s == 0.
            assert advice.state == "CRUISE"


@pytest.mark.parametrize("fault", ["red", "middle", "partial", "lost", "white", "glare",
                                    "motion", "divider", "conflict", "duplicate", "stale", "turn"])
def test_incomplete_switch_never_releases_the_red(fault):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(12):
        green = i >= 5
        image, lamps = phase(green, False, fault)
        if green and fault == "conflict":
            image[199:203, 316:319] = (5, 22, 255)
            lamps.append(light((314, 197, 321, 212), .87))
        t = .18*i
        if green and fault == "duplicate":
            t = .9
        if green and fault == "stale":
            t += 3.
        signal = reader.update(image, lamps, t, 23. if green and fault == "turn" else 0.)
        if i == 4:
            assert signal.state == "red"
        assert signal.state != "green"


def three_rows(green, fault=None, mirrored=False):
    """Below a fully lit top disc a round lamp may project onto 1/2/1 pixels."""
    image = np.full((480, 640, 3), 54, np.uint8)
    for x, column in [(295, 0), (330, 1)]:
        face = image[198:211, x-1:x+3]
        face[:, 0] = face[:, -1] = (5, 211, 244)
        face[[1, 4, 11], 1:-1] = (12, 210, 244)
        face[7, 2-column] = (10, 208, 242)
        face[10, 2-column] = (105, 219, 249)
        if green:
            face[3, 2] = (108, 129, 148)
            face[8:11, 1+column] = (171, 253, 207)
            face[9, 2-column] = (160, 253, 213)
        else:
            face[2:4, 1:3] = (85, 170, 254)
            if fault == 'already_green':
                face[8:11, 1+column] = (171, 253, 207)
    if green:
        if fault == 'single':
            image[206:209, 330:332] = 54
        elif fault == 'red':
            image[201, 331] = (47, 102, 251)
        elif fault == 'amber':
            image[204, 331] = (8, 169, 231)
        elif fault == 'dark_red':
            image[201, 331] = (14, 27, 149)
        elif fault == 'glare':
            image[207, 330] = 255
        elif fault == 'motion':
            image = np.roll(image, 1, axis=1)
        elif fault == 'divider':
            image[202, 330:332] = 66
        elif fault == 'broken_column':
            image[208, 330:332] = [(172, 251, 210), (54,)*3]
    if mirrored:
        image = image[:, ::-1].copy()
    x = 640-296 if mirrored else 296
    return image, [] if green else [light((x-2, 198, x+2, 211), .55)]


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("fault", [None, "single", "red", "amber", "motion", "divider", "broken_column",
                                   "already_green", "wrong_rim", "glare"])
def test_wider_lower_disc_requires_the_same_two_upper_lenses(mirror, fault):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(10):
        green = i >= 5
        image, boxes = three_rows(green, fault)
        # A highlight adds a third green column only on the middle row.
        image[207, 332] = (170, 253, 207) if green else (75, 88, 93)
        if green and fault == "wrong_rim":
            image[207, 332] = 54
            image[206, 332] = (170, 253, 207)
        if mirror:
            image = image[:, ::-1].copy()
            boxes = [] if green else [light((342, 198, 346, 211), .55)]
        signal = reader.update(image, boxes, i*.17)
        if i == 4:
            assert signal.state == "red"
        assert (signal.state == "green") == (i >= 8 and fault is None)


@pytest.mark.parametrize("case", ["clear", "single", "moved", "dim", "middle", "green", "lost_old"])
def test_one_row_red_pair_needs_both_prior_and_current_apertures(case):
    from ruralav.perception.traffic_light import _aligned_red_row, _red_faces

    before = np.full((480, 640, 3), 52, np.uint8)
    image = before.copy()
    for x in (311, 334):
        before[207:209, x] = (94, 174, 252)
        image[208, x] = (110, 176, 251)
        image[209, x] = (49, 207, 241)
    image[208, 311] = (171, 205, 251)
    image[208, 333] = (100, 172, 252)
    if case == "single":
        image[208, 311] = 50
    elif case == "dim":
        image[208, 334] = (125, 176, 202)
    elif case == "middle":
        image[210, 311] = (0, 192, 255)
    elif case == "green":
        image[212, 334] = (158, 250, 203)
    elif case == "lost_old":
        before[207, 311] = 50
    faces = _red_faces(before, [(311.5, 208.), (334.5, 208.)])
    cores = [(312.5 if case == "moved" else 311.5, 208.5, 1), (334., 208.5, 2)]
    assert _aligned_red_row(image, faces, cores) == (case == "clear")


@pytest.mark.parametrize('case', ['clear', 'old_green', 'dark_base', 'red', 'amber', 'motion',
                                  'one_core', 'one_column', 'glare', 'outside'])
def test_vertical_green_requires_two_complete_switches_in_the_same_columns(case):
    from ruralav.perception.traffic_light import _red_faces, _stationary_change

    before = np.full((480, 640, 3), 55, np.uint8)
    after = before.copy()
    for x in (315, 338):
        before[214:216, x] = (98, 175, 253)
        before[220, x] = after[220, x] = (88, 184, 219)
        after[218:220, x] = (170, 251, 212)
    if case == 'old_green':
        before[218:220, 315] = after[218:220, 315]
    if case == 'dark_base':
        before[220, 315] = after[220, 315] = 50
    if case == 'red':
        after[215, 338] = before[215, 338]
    if case == 'amber':
        after[217, 315] = (25, 191, 251)
    if case == 'motion':
        after = np.roll(after, 1, axis=1)
    if case == 'one_core':
        after[218, 315] = 55
    if case == 'glare':
        after[218:220, 315] = 250
    if case == 'outside':
        after[218, 314] = (20, 150, 250)
    faces = _red_faces(before, [(315.5, 215.), (338.5, 215.)])
    centers = [(315.5, 219.), (338.5, 219.)]
    assert _stationary_change(after, faces, centers[:1] if case == 'one_column' else centers) == (case == 'clear')


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('fault', ['clear', 'red', 'partial', 'missing', 'shift', 'amber',
                                   'rim', 'divider', 'already_green', 'cold', 'stale'])
def test_compact_mixed_width_lenses_require_both_full_switches(mirror, fault):
    from ruralav.perception.traffic_light import _matched_apertures, _red_faces

    old = np.full((480, 640, 3), 55, np.uint8)
    old[210:217, 315] = old[212:215:2, 342:344] = (6, 208, 246)
    old[212, 316] = (140, 190, 235)
    old[214, 316] = 25
    new = old.copy()
    old[210:212, 316] = old[210:212, 342:344] = (86, 168, 253)
    new[215:217, 316] = new[215:217, 342:344] = (168, 251, 209)
    if fault == 'red':
        new[211, 343] = old[211, 343]
    if fault == 'partial':
        new[215, 342] = 55
    if fault == 'missing':
        new[215:217, 316] = 55
    if fault == 'shift':
        new = np.roll(new, 1, axis=0)
    if fault == 'amber':
        new[213, 316] = old[213, 316] = (28, 202, 245)
    if fault == 'rim':
        new[213, 315] = old[213, 315] = 55
    if fault == 'divider':
        new[214, 343] = old[214, 343] = 55
    if fault == 'already_green':
        old[216, 316] = new[216, 316]
    if fault == 'cold':
        old[211, 316] = 55
    if fault == 'stale':
        new[213, 344] = 205
    heads = [(316.5, 211.), (343., 211.)]
    if mirror:
        old, new = old[:, ::-1].copy(), new[:, ::-1].copy()
        heads = [(640-x, y) for x, y in heads]
    faces = _red_faces(old, heads)
    assert _matched_apertures(new, faces, [(x, y+5) for x, y in heads]) == (fault == 'clear')


@pytest.mark.parametrize('case', ['clear', 'displaced', 'missing_base', 'missing_divider',
                                  'yellow', 'bright_upper', 'bright_lower', 'single', 'partial_red'])
def test_longer_vertical_pair_requires_a_divider_and_dark_inactive_sockets(case):
    from ruralav.perception.traffic_light import _red_faces, _stationary_change

    before = np.full((480, 640, 3), 55, np.uint8)
    for x in (305, 333):
        before[[210, 215], x] = (5, 209, 245)
        before[211:213, x] = (100, 114, 127)
    after = before.copy()
    for x in (305, 333):
        before[208:210, x] = (81, 172, 250)
        after[213:215, x] = (168, 253, 209)
    if case == 'displaced':
        after = np.roll(after, 1, axis=1)
    if case == 'missing_base':
        before[215, 333] = after[215, 333] = 55
    if case == 'missing_divider':
        before[210, 333] = after[210, 333] = 55
    if case == 'yellow':
        before[211, 333] = after[211, 333] = (18, 180, 243)
    if case == 'bright_upper':
        after[209, 305] = 126
    if case == 'bright_lower':
        before[213, 305] = 126
    if case == 'single':
        after[213:215, 333] = 55
    if case == 'partial_red':
        before[208, 305] = 55
    faces = _red_faces(before, [(305.5, 209.), (333.5, 209.)])
    assert _stationary_change(after, faces, [(305.5, 214.), (333.5, 214.)]) == (case == 'clear')


@pytest.mark.parametrize("path", PROFILES)
@pytest.mark.parametrize("mirrored", [False, True])
def test_complete_three_row_change_requires_four_consecutive_votes(path, mirrored):
    reader = TrafficLightRecognizer(profile(path), 640, 480)
    for i in range(12):
        image, boxes = three_rows(i >= 5, mirrored=mirrored)
        sig = reader.update(image, boxes, i*.17)
        if i == 4:
            assert sig.state == "red"
        if i < 8:
            assert sig.state != 'green'
        else:
            assert sig.state == sig.raw_state == 'green'
            assert sig.observation_age_s == 0.


@pytest.mark.parametrize("fault", ["red", "dark_red", "amber", "single", "glare", "motion",
                                    "divider", "broken_column", "already_green", "duplicate", "stale"])
def test_invalid_three_row_change_cannot_restart(fault):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(12):
        image, boxes = three_rows(i >= 5, fault)
        t = i*.17
        if i >= 5 and fault == "duplicate":
            t = .85
        if i >= 5 and fault == "stale":
            t += 3.
        sig = reader.update(image, boxes, t)
        assert sig.state != 'green'


def changed_rim(green, fault=None):
    image, boxes = three_rows(green)
    for x, column in [(295, 0), (330, 1)]:
        face = image[200:209, x-1:x+3]
        if not green:
            face[0, 1] = (94, 170, 244)
            face[5, 1:3] = 27
        else:
            face[3, 0] = (156, 171, 201)
            face[5, 1+column] = 36
        if fault == 'more_red' and not green:
            face[0, 2] = (98, 185, 244)
        if fault == 'old_green' and not green:
            face[6, 2] = (172, 252, 210)
        if fault == 'red' and green:
            face[0, 2] = (50, 103, 209)
        if fault == 'warm_edge' and green:
            face[1, 0] = (3, 77, 243)
        if fault == 'glare' and green:
            face[3, 1] = 220
        if fault == 'divider' and green:
            face[2, 1] = 85
        if fault == 'single' and green and x == 295:
            face[6:9, 1:3] = 36
        if fault == 'lower' and green:
            face[5, 1:3] = 29
        if fault == 'middle' and green:
            face[4, 1] = (30, 161, 191)
    return image, boxes


@pytest.mark.parametrize("fault", [None, "more_red", "red", "glare", "warm_edge",
                                    "divider", "old_green", "single", "lower", "middle", "gap"])
def test_resampling_may_change_the_rim_but_not_the_lens_columns(fault):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(10):
        image, boxes = changed_rim(i >= 5, fault)
        sig = reader.update(image, boxes, i*.17 + (2.5 if i >= 5 and fault == "gap" else 0.))
        if i == 4 and fault is None:
            assert sig.state == 'red'
        assert (sig.state == 'green') == (i >= 8 and fault is None)


@pytest.mark.parametrize("fault", [None, "offset", "cut", "glare", "partial_red", "lower",
                                   "amber", "base", "moved", "old_green", "expired", "shift_one"])
def test_foreshortened_same_columns_still_need_the_base_and_both_dividers(fault):
    reader = TrafficLightRecognizer(profile(None), 640, 480)
    for i in range(12):
        image = np.full((480, 640, 3), 48, np.uint8)
        green = i >= 5
        for x in (303, 336):
            face = image[197:206, x-1:x+1]
            face[[2, 5, 8]] = (0, 209, 241)
            face[4, 1] = (102, 110, 136)
            if not green:
                face[:2] = (78, 166, 253)
                if x == 336:
                    face[0, 1] = 48
                if fault == 'old_green':
                    face[6, 0] = (171, 255, 209)
                if fault == 'partial_red':
                    face[0] = 48
            else:
                face[6:8] = (167, 251, 213)
                if x == 336:
                    face[6, 1] = 48
                if fault == 'offset':
                    face[6:8] = 48
                    face[5:7] = (167, 251, 213)
                elif fault == 'cut':
                    face[7, 1] = 48
                elif fault == 'glare':
                    face[3, 0] = 249
                elif fault == 'amber':
                    face[4, 1] = (15, 143, 208)
                elif fault == 'lower':
                    face[5] = 48
                elif fault == 'base':
                    face[8] = 48
                elif fault == 'shift_one' and x == 336:
                    image[:, x-1:x+1] = np.roll(image[:, x-1:x+1], -1, axis=0)
        if green and fault == 'moved':
            image = np.roll(image, 1, axis=1)
        lamps = [] if green else [light((301, 196, 305, 207), .6)]
        signal = reader.update(image, lamps, .18*i+(2.1 if green and fault == 'expired' else 0.))
        if i == 4 and fault is None:
            assert signal.state == 'red'
        assert (signal.state == "green") == (fault is None and i >= 8)
