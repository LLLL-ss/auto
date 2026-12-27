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


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("case", ["ink", "dim", "red", "bright", "white", "rim", "strong",
                                  "off", "short", "slot", "central", "small", "monochrome"])
def test_side_print_excludes_only_dull_full_height_pigment(mirror, case):
    import cv2
    from ruralav.perception.lamp_surface import diffuse_side_print

    hsv = np.full((480, 640, 3), (0, 0, 120), np.uint8)
    x = 305 if case == "central" else 98
    lamp = TrafficLamp((x, 195, x+8, 212), .4, "red", "round", True, 21.)
    hsv[195:212, x:x+8] = (9, 106, 175)
    if case != "monochrome":
        hsv[195:212, x+4:x+8] = (15, 90, 170)
    if case in ("dim", "red", "white", "bright", "slot"):
        hsv[199, x+3] = {"dim": (0, 250, 110), "red": (0, 205, 244),
                         "white": (0, 0, 240), "bright": (12, 130, 225), "slot": (1, 0, 25)}[case]
    elif case == "rim":
        hsv[194, x+2] = (2, 238, 150)
    elif case == "strong":
        lamp.score = .81
    elif case == "off":
        lamp.color = "off"
    elif case == "short":
        lamp.box = (x, 195, x+8, 204)
    elif case == "small":
        lamp.size_px = 4.
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if mirror:
        image = image[:, ::-1].copy()
        left, top, right, bottom = lamp.box
        lamp.box = 640-right, top, 640-left, bottom
    assert diffuse_side_print(image, lamp) == (case == "ink")


@pytest.mark.parametrize("case", ["print", "dark", "light", "spot", "other", "bright",
                                  "strong", "single_band", "round", "forward"])
def test_cool_print_requires_both_warm_bands(case):
    import cv2
    from ruralav.perception.lamp_surface import diffuse_side_print

    hsv = np.full((480, 640, 3), (0, 0, 105), np.uint8)
    x = 319 if case == "forward" else 198
    lamp = TrafficLamp((x, 198, x+7, 219), .21, "yellow", "arrow_up", True, 15.)
    hsv[198:219, x:x+7] = (18, 105, 185)
    hsv[205:212, x:x+7] = (106, 31, 152)
    if case == "single_band":
        hsv[212:219] = (0, 0, 100)
    elif case == "strong":
        lamp.score = .54
    elif case == "round":
        lamp.shape = "round"
    elif case == "other":
        lamp.color = "green"
    elif case != "print" and case != "forward":
        hsv[209, x+3] = {"dark": (90, 0, 62), "light": (0, 0, 231),
                         "spot": (16, 190, 158), "bright": (18, 114, 244)}[case]
    assert diffuse_side_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp) == (case == "print")


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['print', 'no_neighbour', 'different_height', 'dim_lens',
                                  'bright_lens', 'round', 'high_confidence', 'other_lit'])
def test_paired_printed_amber_preserves_lamp_evidence(mirror, case):
    import cv2
    from ruralav.perception.lamp_surface import paired_printed_amber

    hsv = np.full((480, 640, 3), (0, 0, 110), np.uint8)
    x, y, w, h = 328, 180, 13, 32
    hsv[y:y+h, x:x+7] = (8, 138, 185)
    hsv[y:y+h, x+7:x+w] = (21, 105, 175)
    side_y = y+5 if case == 'different_height' else y
    other = TrafficLamp((x+18, side_y, x+29, side_y+h), .4, 'off', 'unknown', True, 0.)
    hsv[side_y:side_y+h, x+18:x+29] = (23, 130, 190)
    lamp = TrafficLamp((x, y, x+w, y+h), .42, 'yellow', 'unknown', True, 0.)
    if case == 'dim_lens':
        hsv[y+14:y+16, x+5:x+8] = (23, 235, 164)
    elif case == 'bright_lens':
        hsv[y+14:y+16, x+5:x+8] = (23, 170, 254)
    elif case == 'round':
        lamp.shape = 'round'
    elif case == 'high_confidence':
        lamp.score = .7
    elif case == 'other_lit':
        other.color = 'red'
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if mirror:
        img = img[:, ::-1].copy()
        for light in (lamp, other):
            a, b, c, d = light.box
            light.box = (640-c, b, 640-a, d)
    assert paired_printed_amber(img, lamp, [lamp] if case == 'no_neighbour' else [lamp, other]) == (case == 'print')


@pytest.mark.parametrize('case', ['print', 'border', 'spot', 'dark', 'white', 'compact',
                                  'break', 'round', 'green', 'strong', 'edge'])
def test_diffuse_turn_arrow_must_cover_a_pale_panel(case):
    import cv2
    from ruralav.perception.lamp_surface import red_vertical_print

    hsv = np.full((480, 640, 3), (0, 0, 120), np.uint8)
    lamp = TrafficLamp((301, 200, 307, 218), .285, 'red', 'arrow_left', True, 22.)
    hsv[200:217, 301:307] = (9, 107, 184)
    hsv[217, 301:307] = 0
    if case == 'border':
        hsv[205, 300] = (2, 192, 191)
    elif case == 'spot':
        hsv[202, 303] = (5, 220, 127)
    elif case == 'dark':
        hsv[212, 303] = (8, 95, 44)
    elif case == 'white':
        hsv[202, 304] = (0, 0, 250)
    elif case == 'break':
        hsv[209, 301:307] = (0, 0, 155)
    elif case == 'compact':
        lamp.size_px = 5.
    elif case == 'round':
        lamp.shape = 'round'
    elif case == 'green':
        lamp.color = 'green'
    elif case == 'strong':
        lamp.score = .6
    elif case == 'edge':
        lamp.box = (1, 200, 7, 218)
    assert red_vertical_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2) == (case == 'print')


@pytest.mark.parametrize("case", ["print", "single", "off_axis", "lit", "strong", "other_dark",
                                  "lamp", "border", "slot", "white", "short", "round", "missing"])
def test_turn_vote_and_bright_adjacent_print_require_two_intact_surfaces(case):
    import cv2
    from ruralav.perception.lamp_surface import red_vertical_print

    hsv = np.full((96, 128, 3), (12, 32, 140), np.uint8)
    lamp = TrafficLamp((45, 28, 52, 46), .26, "red", "arrow_right", True, 22.)
    other = TrafficLamp((54, 28, 60, 46), .48, "off", "unknown", True, 0.)
    hsv[28:45, 45:52] = (10, 108, 182)
    hsv[28:45, 45:48] = (17, 102, 185)
    hsv[29, 46] = (6, 136, 189)
    hsv[40, 46] = (10, 190, 187)
    hsv[28:46, 54:60] = (18, 113, 192)
    if case == "off_axis":
        other.box = (54, 32, 60, 50)
    elif case == "lit":
        other.color = "green"
    elif case == "strong":
        lamp.score = .5
    elif case == "other_dark":
        hsv[28:46, 54:60] = (10, 40, 48)
    elif case == "border":
        hsv[29, 44] = (1, 158, 143)
    elif case == "round":
        lamp.shape = "round"
    elif case == "short":
        lamp.size_px = 6.
    elif case == "missing":
        hsv[34, 45:52] = (1, 0, 170)
    elif case not in ("print", "single"):
        hsv[31, 48] = dict(lamp=(1, 163, 159), slot=(5, 48, 64), white=(0, 0, 248))[case]
    lamps = [lamp] if case == "single" else [lamp, other]
    assert red_vertical_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2, lamps) == (case == "print")


@pytest.mark.parametrize('shape', ['arrow_left', 'unknown'])
@pytest.mark.parametrize('case', ['print', 'lens', 'dark_slot', 'yellow', 'margin', 'cool',
                                  'hot', 'glare', 'single_ink', 'break', 'compact', 'strong', 'center'])
def test_two_ink_panel_requires_full_height_and_no_point_source(shape, case):
    import cv2
    from ruralav.perception.lamp_surface import red_vertical_print

    hsv = np.full((240, 320, 3), (0, 0, 88), np.uint8)
    lamp = TrafficLamp((151, 86, 158, 104), .38, 'red', shape, True, 21.)
    hsv[86:103, 151:158] = (10, 105, 183)
    hsv[86:103, 151:154] = (16, 80, 191)
    hsv[86, 155, 2] = 110
    hsv[97, 152] = (10, 192, 190)
    if case == 'single_ink':
        hsv[86:103, 151:154, 0] = 10
    elif case == 'break':
        hsv[95, 151:158] = (0, 0, 185)
    elif case == 'compact':
        lamp.size_px = 4.
    elif case == 'strong':
        lamp.score = .72
    elif case == 'margin':
        hsv[87, 150] = (0, 165, 188)
    elif case != 'print':
        hsv[95, 154] = dict(lens=(0, 220, 233), dark_slot=(10, 85, 65),
                            yellow=(27, 174, 192), cool=(79, 150, 185),
                            hot=(11, 150, 223), glare=(0, 0, 255), center=(10, 190, 179))[case]
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert red_vertical_print(image, lamp, 2) == (case == 'print')


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['print', 'compact', 'round', 'strong', 'no_top', 'uniform',
                                  'broken', 'peak', 'white', 'red', 'green', 'dim', 'side', 'cut'])
def test_extended_amber_print_requires_unbroken_illumination_beyond_box(mirror, case):
    import cv2
    from ruralav.perception.lamp_surface import extended_amber_print

    hsv = np.full((128, 160, 3), (0, 0, 105), np.uint8)
    hsv[29:64, 73:84] = (22, 168, 208)
    hsv[42:57, 81:83] = (20, 115, 67)
    hsv[50, 75] = (22, 217, 211)
    lamp = TrafficLamp((73, 40, 84, 64), .51, 'yellow', 'arrow', True, 28.)
    if case == 'compact':
        lamp.size_px = 8.
    elif case == 'round':
        lamp.shape = 'round'
    elif case == 'strong':
        lamp.score = .72
    elif case == 'no_top':
        hsv[29:40, 73:84] = (0, 0, 112)
    elif case == 'uniform':
        hsv[42:57, 81:83] = (22, 168, 208)
    elif case == 'broken':
        hsv[54, 73:84] = (20, 116, 120)
    elif case == 'side':
        hsv[51, 81] = (22, 219, 176)
    elif case == 'cut':
        lamp.box = (73, 5, 84, 29)
    elif case != 'print':
        hsv[52, 78] = dict(peak=(23, 176, 229), white=(0, 0, 222), red=(0, 201, 202),
                            green=(74, 215, 152), dim=(22, 221, 180))[case]
    if mirror:
        hsv = hsv[:, ::-1].copy()
        x, y, u, v = lamp.box
        lamp.box = (160-u, y, 160-x, v)
    assert extended_amber_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2) == (case == 'print')


@pytest.mark.parametrize('mirror', [False, True])
@pytest.mark.parametrize('case', ['print', 'no_top', 'no_base', 'broken', 'uniform', 'compact', 'strong',
                                  'round', 'peak', 'dim', 'white', 'red', 'green'])
def test_partial_arrow_box_needs_both_ends_of_the_graphic(mirror, case):
    import cv2
    from ruralav.perception.lamp_surface import extended_amber_print

    hsv = np.full((96, 112, 3), (0, 0, 105), np.uint8)
    hsv[22:30, 40:54] = hsv[32:54, 40:54] = (22, 185, 183)
    hsv[34:43, 40:43] = hsv[43:51, 50:54] = (18, 75, 55)
    lamp = TrafficLamp((40, 32, 54, 55), .22, 'yellow', 'arrow', True, 24.)
    if case == 'no_top':
        hsv[:32] = (0, 0, 108)
    elif case == 'no_base':
        hsv[51:54, 40:44] = (0, 0, 108)
    elif case == 'broken':
        hsv[41] = (0, 0, 108)
    elif case == 'uniform':
        hsv[32:54, 40:54] = (22, 185, 183)
    elif case == 'compact':
        lamp.size_px = 9.
    elif case == 'strong':
        lamp.score = .5
    elif case == 'round':
        lamp.shape = 'round'
    elif case != 'print':
        hsv[42:44, 46:48] = dict(peak=(23, 191, 211), dim=(22, 221, 180), white=(0, 0, 226),
                                  red=(0, 203, 185), green=(74, 215, 152))[case]
    if mirror:
        hsv = hsv[:, ::-1].copy()
        lamp.box = (58, 32, 72, 55)
    assert extended_amber_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2) == (case == 'print')


@pytest.mark.parametrize("case", ["graphic", "peak", "core", "dim", "green", "red", "dark",
                                  "uniform", "partial", "resolved", "strong"])
def test_amber_arrow_full_face_uses_both_ends_and_preserves_local_lenses(case):
    import cv2
    from ruralav.perception.lamp_surface import extended_amber_print

    hsv = np.full((80, 120, 3), (8, 30, 55), np.uint8)
    hsv[29:48, 51:58] = (17, 155, 188)
    hsv[29:32, 52:57] = (21, 144, 218)
    hsv[36:42, 52:57] = (19, 170, 207)
    if case != "uniform":
        hsv[33:40, 51:53] = (22, 140, 79)
        hsv[42:46, 56:58] = (19, 151, 82)
    lamp = TrafficLamp((50, 29, 59, 49), .26, "yellow", "arrow", True, 22.)
    if case == "strong":
        lamp.score = .65
    elif case == "resolved":
        lamp.size_px = 5.
    elif case == "partial":
        lamp.box = (50, 0, 59, 20)
    elif case == "dark":
        hsv[42:49, 51:58] = (14, 55, 65)
    elif case not in ("graphic", "uniform"):
        hsv[37:40, 53:56] = dict(peak=(21, 155, 232), core=(20, 25, 218),
                                  dim=(18, 215, 125), green=(80, 144, 166), red=(0, 167, 175))[case]
    assert extended_amber_print(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2) == (case == "graphic")


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("case", ["print", "single", "strong", "short", "round", "dark", "cap",
                                  "point", "amber", "red", "green", "lit", "gap", "neighbour_lens"])
def test_tiny_adjacent_prints_preserve_a_possible_aperture(mirror, case):
    import cv2
    from ruralav.perception.lamp_surface import adjacent_ink_strips

    hsv = np.full((100, 160, 3), (15, 25, 147), np.uint8)
    hsv[40:42, 42:45] = (139, 50, 98)
    hsv[43:51, 42:45] = (17, 115, 142)
    hsv[40:52, 47:50] = (20, 165, 182)
    lamp = TrafficLamp((41, 40, 46, 52), .28, "yellow", "unknown", True, 14.)
    other = TrafficLamp((46, 40, 51, 52), .25, "off", "unknown", True, 0.)
    if case == "strong":
        lamp.score = .6
    elif case == "short":
        lamp.size_px = 5.
    elif case == "round":
        lamp.shape = "round"
    elif case == "lit":
        other.color = "red"
    elif case == "gap":
        other.box = (48, 40, 53, 52)
    elif case == "cap":
        hsv[40:42, 42:45] = (10, 6, 55)
    elif case == "neighbour_lens":
        hsv[46, 48] = (21, 209, 236)
    elif case == "dark":
        hsv[45, 42:45] = (21, 17, 42)
    elif case not in ("print", "single"):
        hsv[45, 43] = dict(point=(0, 0, 224), amber=(20, 210, 140),
                           red=(0, 150, 161), green=(72, 143, 116))[case]
    if mirror:
        hsv = hsv[:, ::-1].copy()
        for ob in (lamp, other):
            a, b, c, d = ob.box
            ob.box = (160-c, b, 160-a, d)
    lamps = [lamp] if case == "single" else [lamp, other]
    assert adjacent_ink_strips(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, lamps) == (case == "print")


@pytest.mark.parametrize('case', ['print', 'single', 'slot', 'lens', 'point', 'strong', 'resolved',
                                  'cool', 'no_rust', 'different_height', 'other_lit'])
def test_small_fallback_panel_needs_matching_neighbour_and_pale_face(case):
    import cv2
    from ruralav.perception.lamp_surface import paired_printed_amber

    hsv = np.full((128, 160, 3), (0, 0, 105), np.uint8)
    hsv[40:57, 73:80] = (9, 95, 174)
    hsv[40:57, 73:75] = (16, 95, 167)
    hsv[40:57, 83:90] = (22, 105, 172)
    lamp = TrafficLamp((73, 40, 80, 57), .28, 'yellow', 'unknown', True, 0.)
    other = TrafficLamp((83, 40, 90, 57), .39, 'off', 'unknown', True, 0.)
    if case == 'strong':
        lamp.score = .45
    elif case == 'resolved':
        lamp.size_px = 4.
    elif case == 'different_height':
        other.box = (83, 46, 90, 63)
    elif case == 'other_lit':
        other.color = 'yellow'
    elif case == 'no_rust':
        hsv[40:57, 73:80] = (24, 157, 159)
    elif case not in ('print', 'single'):
        hsv[47, 76] = dict(slot=(8, 75, 60), lens=(20, 186, 146),
                            point=(0, 0, 233), cool=(81, 168, 183))[case]
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    lamps = [lamp] if case == 'single' else [lamp, other]
    assert paired_printed_amber(image, lamp, lamps) == (case == 'print')


@pytest.mark.parametrize('case', ['border', 'broken', 'small', 'high_score', 'bright', 'slot',
                                  'spot', 'colour', 'cut', 'compact', 'red', 'no_extension'])
def test_full_height_amber_border_requires_colour_support_beyond_box(case):
    import cv2
    from ruralav.perception.lamp_surface import unresolved_amber_border

    hsv = np.full((96, 120, 3), (17, 40, 157), np.uint8)
    hsv[45:66, 57] = (20, 140, 224)
    hsv[61:66, 57:67] = (18, 115, 210)
    lamp = TrafficLamp((57, 45, 67, 61), .21, 'yellow', 'round', True, 20.)
    if case == 'broken':
        hsv[52, 57] = (0, 0, 165)
    elif case == 'small':
        lamp.box = (57, 45, 64, 61)
    elif case == 'high_score':
        lamp.score = .4
    elif case == 'cut':
        hsv = hsv[:65]
    elif case == 'compact':
        lamp.size_px = 7.
    elif case == 'red':
        lamp.color = 'red'
    elif case == 'no_extension':
        hsv[61:] = (18, 35, 162)
    elif case != 'border':
        hsv[53, 62] = dict(bright=(20, 110, 231), slot=(0, 0, 45),
                            spot=(20, 155, 162), colour=(77, 133, 173))[case]
    assert unresolved_amber_border(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), lamp, 2) == (case == 'border')


@pytest.mark.parametrize('interval', [.1, .32])
@pytest.mark.parametrize('case', ['clear', 'repeat', 'blocked', 'red', 'missing_frame'])
def test_border_still_stops_and_needs_independent_clear_frames(monkeypatch, case, interval):
    import cv2
    from ruralav.perception import traffic_light
    from ruralav.planning.advisory import AmberRecheck, pending_start_signal
    from ruralav.types import Obstacle

    hsv = np.full((480, 640, 3), (17, 40, 157), np.uint8)
    hsv[170:191, 337] = (20, 140, 224)
    hsv[186:191, 337:347] = (18, 115, 210)
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    monkeypatch.setattr(traffic_light, 'classify_lamp', lambda *args: ('yellow', 'round', 20.))
    lamp = Obstacle(1, 'traffic light', .21, (337, 170, 347, 186))
    reader = traffic_light.TrafficLightRecognizer({'obstacles': {'traffic_lights': {}}}, 640, 480)
    signal = reader.update(image, [lamp], 0.)
    assert signal.raw_state == 'yellow' and signal.unresolved_amber
    assert signal.lamps[0].size_px == 20. and signal.lamps[0].shape == 'unknown'
    assert pending_start_signal(signal, False, stopped=True)
    check = AmberRecheck(3)
    for i in range(9):
        if i:
            signal = reader.update(image, [lamp] if case == 'repeat' else [], i*interval)
            if case == 'repeat' and i <= 3:
                assert signal.state == ('yellow' if i == 3 else 'none')
                assert not signal.unresolved_amber
            if case == 'red' and i == 4:
                signal.raw_state = 'red'
        release = check.observe(signal, i*interval, first=i == 0, stationary=True, allowed=True,
                                fresh=case != 'missing_frame' or i != 4, clear=case != 'blocked' or i != 4)
        assert release == (i == 8 and case == 'clear')
    if case == 'repeat':
        assert signal.state == 'yellow'
