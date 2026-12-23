"""Confirmation of a compact crossing signal on slow or interrupted camera feeds."""
import numpy as np
import pytest

from ruralav.perception.traffic_light import TrafficLightRecognizer
from ruralav.planning.advisory import AdvisoryFSM
from test_clipped_queue import dim_pair
from test_compact_signal_pair import camera_profiles
from test_traffic_light import light, ok_road


def red_then_interrupted_green(cfg, interval):
    reader = TrafficLightRecognizer(cfg, 640, 480)
    fsm = AdvisoryFSM(cfg)
    anchor = light((286., 207., 290., 217.), .84)
    for i, color in enumerate(["red"]*5 + ["green", "green", "off"]):
        t = i*interval
        signal = reader.update(dim_pair(color), [anchor] if color == "red" else [], t)
        if i == 4:
            assert signal.state == "red"
        assert fsm.update(ok_road(), [], t, True, signal, 0.).state == "WAIT"
    return reader, fsm


@pytest.mark.parametrize("interval", [.32, .37])
def test_four_new_matching_greens_finish_a_vote_started_while_red_was_still_located(interval):
    # At 320 ms per exposure, the first and fourth fresh pairs arrive
    # 1.28 and 2.24 s after the last red. The interruption cancels the
    # two earlier green votes, not the identity of both visible heads.
    for cfg in camera_profiles():
        reader, fsm = red_then_interrupted_green(cfg, interval)
        for i in range(8, 14):
            t = i*interval
            signal = reader.update(dim_pair("green"), [], t)
            advice = fsm.update(ok_road(), [], t, True, signal, 0.)
            assert advice.state == ("WAIT" if i < 11 else "CRUISE")
            if i >= 11:
                assert signal.state == signal.raw_state == "green"
                assert signal.observation_age_s == 0.


@pytest.mark.parametrize("defect", ["expired", "one", "shift", "amber", "red", "turn", "gap"])
def test_late_or_discontinuous_pairs_cannot_revive_expired_positions(defect):
    reader, fsm = red_then_interrupted_green(next(camera_profiles()), .32)
    for i in range(8, 18):
        image = dim_pair("green")
        if defect == "expired" and i < 11:
            image = dim_pair("off")
        if i == 11:
            if defect == "one":
                image[213:215, 316:319] = 30
            if defect == "shift":
                image = np.roll(image, 7, axis=1)
            if defect == "amber":
                image[210:212, 286:290] = (48, 230, 251)
            if defect == "red":
                image[208, 286:290] = (70, 170, 253)
        t = i*.32 + (.1 if defect == "gap" and i >= 11 else 0.)
        signal = reader.update(image, [], t, 18. if defect == "turn" and i == 11 else 0.)
        assert signal.state != "green"
        assert fsm.update(ok_road(), [], t, True, signal, 0.).state == "WAIT"


@pytest.mark.parametrize("side,background", [(288, 24), (317, 115)])
@pytest.mark.parametrize("defect", [None, "muted", "partial", "one", "red", "amber", "dim_amber",
                                    "divider", "separator", "offset", "other_stop"])
def test_a_full_lower_lens_in_shadow_requires_two_dark_slots_and_both_dividers(side, background, defect):
    reader = TrafficLightRecognizer(next(camera_profiles()), 640, 480)
    anchor = light((286., 207., 290., 217.), .84)
    for i in range(5):
        signal = reader.update(dim_pair("red"), [anchor], i*.2)
    assert signal.state == "red"

    # The bottom rim disappears against a pole. The two dividers and the
    # upper and middle apertures are separate, above a complete 2x2 lens.
    image = dim_pair("green")
    image[206:217, side-2:side+2] = background
    image[207:212, side-1:side+1] = 24
    image[209, side] = (5, 120, 152)
    image[212, side-1:side+1] = (6, 116, 149)
    image[213:215, side-1:side+1] = (160, 254, 207)
    lights = []
    if defect == "muted":
        image[209, side] = (0, 123, 137)
    if defect == "partial":
        image[214, side-1] = 25
    if defect == "one":
        other = 317 if side == 288 else 288
        image[213:215, other-1:other+1] = 25
    if defect == "red":
        image[208, side-1] = (15, 20, 241)
    if defect in ("amber", "dim_amber"):
        image[211, side] = (0, 97, 135) if defect == "dim_amber" else (15, 225, 250)
    if defect in ("divider", "separator"):
        image[209 if defect == "divider" else 212, side-1:side+1] = 25
    if defect == "offset":
        image = np.roll(image, 7, axis=1)
    if defect == "other_stop":
        image[210:213, 302:305] = (0, 180, 230)
        lights = [light((301, 207, 306, 216), .84)]
    for i in range(5, 11):
        signal = reader.update(image, lights, i*.2)
        go = defect in (None, "muted") and i >= 8
        assert (signal.state == signal.raw_state == "green" and signal.observation_age_s == 0.) == go


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("lens", [None, (0, 97, 135), (35, 185, 230), (225,)*3])
def test_a_thin_ochre_edge_reaching_the_top_of_a_crop_is_not_a_middle_lens(mirror, lens):
    image = np.full((480, 640, 3), 110, np.uint8)
    chip = image[220:227, 286:290]
    chip[3:, :2] = 25
    chip[:5, 2] = (7, 123, 155)
    chip[5, 2] = (61, 100, 128)
    chip[6, 2] = (187, 194, 209)
    if lens is not None:
        chip[3, 1] = lens
    if mirror:
        chip[:] = chip[:, ::-1].copy()
    reader = TrafficLightRecognizer(next(camera_profiles()), 640, 480)
    box = light((286, 220, 290, 227), .24)
    for i in range(4):
        signal = reader.update(image, [box], i*.15)
        assert signal.raw_state == ("yellow" if lens else "none")


@pytest.mark.parametrize("score,height", [(.424, 19), (.223, 18), (.26, 18)])
@pytest.mark.parametrize("col,lens", [(6, None), (6, (0, 97, 135)), (6, (43, 173, 229)), (6, (225,)*3),
                                      (0, (225,)*3), (0, (75, 112, 134))])
def test_amber_cladding_below_a_dark_box_cannot_latch_a_queue_stop(score, height, col, lens):
    # Fragments of warm wall below a hanging sign land in the two rows
    # of classifier padding or clip its outermost column.
    image = np.full((480, 640, 3), 110, np.uint8)
    x, y = 154, 185
    chip = image[y:y+height, x:x+13]
    chip[:] = 30
    chip[:, 0] = 113
    chip[:, -2] = 120
    chip[:, -1] = (96, 110, 125)
    image[y+height:y+height+2, x-2:x+1] = (98, 126, 146)
    image[y+height:y+height+2, x+4:x+6] = (105, 139, 159)
    if score == .26:
        chip[[0, 13, 16], 0] = (98, 126, 146)
        chip[-1, 0] = 204
    if lens:
        chip[9, col] = lens
    box = light((x, y, x+13, y+height), score)
    cfg = next(camera_profiles())
    reader, fsm = TrafficLightRecognizer(cfg, 640, 480), AdvisoryFSM(cfg)
    for i in range(5):
        t = i*.2
        signal = reader.update(image, [box] if i in (0, 2) else [], t)
        assert signal.raw_state == ("yellow" if lens and i in (0, 2) else "none")
        assert fsm.update(ok_road(), [], t, True, signal, 0.).state == ("WAIT" if lens else "CRUISE")


@pytest.mark.parametrize("edge", ["cropped", "reflection", "muted"])
@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("lens", [None, (0, 97, 135), (35, 185, 230), (225,)*3])
def test_paint_below_the_pair_neither_sets_its_diameter_nor_hides_a_lens(edge, mirror, lens):
    reader = TrafficLightRecognizer(next(camera_profiles()), 640, 480)
    anchor = light((286., 207., 290., 217.), .84)
    if edge == "cropped":
        chip = np.full((8, 3, 3), 25, np.uint8)
        chip[:5, 1] = (49, 114, 144)
        chip[1:5, 2] = (0, 125, 155)
        chip[5, 1] = (126, 176, 198)
        chip[6:, 2] = 160
    else:
        chip = np.full((8, 4, 3), 25, np.uint8)
        chip[:5, 1] = (120, 185, 221)
        chip[:5, 2] = (5, 125, 156)
        chip[1] = 35
        if edge == "muted":
            chip[3, 2] = (95, 105, 152)
    if lens:
        chip[3, 1 if edge == "cropped" else 2] = lens
    width = chip.shape[1]
    side = light((277, 216, 277+width, 224), .21 if edge == "cropped" else .43)
    for i in range(10):
        image = dim_pair("red" if i < 5 else "green")
        image[216:224, 277:277+width] = chip[:, ::-1] if mirror else chip
        signal = reader.update(image, [anchor, side], i*.17, fx=268.)
        if i == 4:
            assert signal.state == "red"
            assert signal.light_distance_m < 20. if lens else signal.light_distance_m > 30.
        if i >= 5:
            assert (signal.state == "green") == (lens is None and i >= 8)


@pytest.mark.parametrize("lens", [None, (0, 15, 130), (0, 30, 238), (245,)*3])
def test_red_padding_below_an_achromatic_facade_does_not_conflict_with_an_actual_green(lens):
    image = np.full((480, 640, 3), 100, np.uint8)
    chip = image[171:200, 262:267]
    chip[:] = 85
    chip[4:9] = chip[15:19] = chip[-4:] = 15
    chip[8:12, -1] = chip[18:22, -1] = 220
    image[200:202, 263:267] = (130, 166, 231)
    if lens:
        chip[5, 2] = lens
    image[180:198, 305:323] = (0, 230, 0)
    reader = TrafficLightRecognizer(next(camera_profiles()), 640, 480)
    lamps = [light((262, 171, 267, 200), .22), light((300, 174, 328, 204), .84)]
    for i in range(5):
        signal = reader.update(image, lamps, i*.16)
    assert signal.state == ("unknown" if lens else "green")


def bright_faces(color):
    image = np.full((480, 640, 3), 55, np.uint8)
    for x in (297, 324):
        image[209:216, x-2] = (4, 207, 245)
        image[210:212, x] = (4, 207, 245)
        image[213, x-1:x+1] = (4, 207, 245)
        if color == "red":
            image[209, x-1:x+1] = image[210, x-1] = (75, 170, 253)
        else:
            image[214, x-1:x+1] = image[215, x-1] = (169, 255, 209)
    return image


@pytest.mark.parametrize("defect", [None, "lit_top", "middle", "dim_middle", "glint", "partial", "shift",
                                    "single", "new_edge", "separate", "gap", "turn"])
def test_brilliant_casing_needs_a_measured_change_on_both_stationary_heads(defect):
    reader = TrafficLightRecognizer(next(camera_profiles()), 640, 480)
    anchor = light((295, 208, 299, 217), .5)
    for i in range(6):
        signal = reader.update(bright_faces("red"), [anchor], i*.2)
    assert signal.state == "red"
    image = bright_faces("green")
    lights = [anchor]
    if defect in ("lit_top", "middle", "dim_middle", "glint"):
        image[209 if defect == "lit_top" else 212, 323] = {
            "lit_top": (75, 170, 253), "middle": (20, 170, 230), "dim_middle": (0, 97, 135),
            "glint": (225,)*3}[defect]
    if defect == "partial":
        image[215, 323] = 55
    if defect == "single":
        image[214:216, 323:325] = 55
    if defect == "shift":
        image = np.roll(image, 1, axis=1)
    if defect == "new_edge":
        image[211, 323] = (25, 212, 251)
    if defect == "separate":
        image[211:214, 305:308] = (25, 190, 221)
        lights.append(light((304, 207, 309, 217), .7))
    for i in range(6, 16):
        t = i*.2 + (.5 if defect == "gap" else 0.)
        signal = reader.update(image, lights, t, 20. if defect == "turn" else 0.)
        assert (signal.state == signal.raw_state == "green" and signal.observation_age_s == 0.) == (
            defect is None and i >= 9)
