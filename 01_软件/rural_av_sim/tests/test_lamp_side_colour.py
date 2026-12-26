"""A side reflection beside a verified green pair must have no independent lens."""
import numpy as np
import pytest

from ruralav.perception.lamp_surface import is_amber_surface, side_amber_reflection
from ruralav.perception.traffic_light import frame_state
from ruralav.types import TrafficLamp


def exposure(mirror=False):
    image = np.full((360, 640, 3), 55, np.uint8)
    # Pale printed panel with a saturated upright edge and a lighter
    # reflection beside it. A single dark band crosses the whole panel.
    face = image[140:156, 240:247]
    face[:] = (157, 176, 201)
    face[7:15, 5] = (5, 211, 243)
    face[8:14, 4] = (120, 210, 240)
    face[9] = (130, 144, 160)
    if mirror:
        face[:] = face[:, ::-1].copy()
    lamp = TrafficLamp((240, 140, 247, 156), .25, "yellow", "arrow", True, 17.)
    pair = ((288., 153.), (314., 154.))
    return image, lamp, pair


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("core", [None, (0, 4, 68), (0, 49, 73), (0, 97, 135),
                                  (26, 40, 222), (40, 180, 225), (245,)*3])
def test_only_the_unlit_edge_can_be_separated_from_a_verified_pair(mirror, core):
    image, lamp, pair = exposure(mirror)
    if core:
        image[147, 243] = core
    heads = [TrafficLamp((x-2, y-8, x+2, y+2), .6, "green", "round", True, 2.)
             for x, y in pair]
    assert frame_state(heads + [lamp])[0] == "unknown"
    if not side_amber_reflection(image, lamp, pair):
        heads.append(lamp)
    assert frame_state(heads)[0] == ("unknown" if core else "green")


@pytest.mark.parametrize("shape", ["round", "arrow_left", "arrow_right", "arrow_up"])
def test_preserve_resolved_lamp_shapes(shape):
    image, lamp, pair = exposure()
    lamp.shape = shape
    assert not side_amber_reflection(image, lamp, pair)


@pytest.mark.parametrize("fault", ["red", "compact", "strong", "central", "single", "no_glint",
                                   "gap", "dim_in_glint", "red_on_strip", "partial", "panel"])
def test_uncertain_side_colour_keeps_the_conflict(fault):
    image, lamp, pair = exposure()
    if fault == "red":
        lamp.color = "red"
    elif fault == "compact":
        lamp.size_px = 4.
    elif fault == "strong":
        lamp.score = .68
    elif fault == "central":
        pair = ((232., 153.), (258., 154.))
    elif fault == "single":
        pair = pair[:1]
    elif fault == "no_glint":
        image[148:154, 244] = 170
    elif fault == "gap":
        image[149, 242] = 220
    elif fault == "dim_in_glint":
        image[151, 244] = (0, 75, 110)
    elif fault == "red_on_strip":
        image[151, 245] = (0, 3, 121)
    elif fault == "partial":
        lamp.box = (-1, 140, 6, 156)
    elif fault == "panel":
        image[140:156, 240:247] = (0, 210, 240)
    assert not side_amber_reflection(image, lamp, pair)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("core", [None, (235,)*3, (0, 90, 120)])
def test_tapered_reflection_at_the_end_of_a_strip(mirror, core):
    image, lamp, pair = exposure(mirror)
    col = 242 if mirror else 244
    image[154, col] = (182, 199, 225)
    image[154, col + (-1 if mirror else 1)] = (48, 177, 210)
    if core:
        image[154, col] = core
    assert bool(side_amber_reflection(image, lamp, pair)) == (core is None)


@pytest.mark.parametrize("color", [(0, 1, 24), (0, 18, 24), (47, 48, 90), (50, 87, 96),
                                   (66, 73, 152), (70, 125, 151), (30, 118, 46)])
def test_distinct_faint_sample_inside_the_panel_still_vetoes_exclusion(color):
    image, lamp, pair = exposure()
    image[148, 243] = color
    assert not side_amber_reflection(image, lamp, pair)


@pytest.mark.parametrize("row", [0, 6, 14, 15])
def test_isolated_hot_core_at_an_end_must_not_be_ignored(row):
    image, lamp, pair = exposure()
    image[140+row, 243] = (255,)*3
    assert not side_amber_reflection(image, lamp, pair)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("defect", ["ok", "dim", "green", "white", "hot"])
def test_dark_background_on_the_outer_column_and_pale_reflected_light(mirror, defect):
    image, lamp, pair = exposure()
    face = image[140:156, 240:247]
    face[8, 0] = (13, 21, 34)
    face[11, 4] = (113, 211, 245)
    if defect != "ok":
        face[7, 3] = {"dim": (13, 21, 34), "green": (103, 245, 112),
                      "white": (239,)*3, "hot": (113, 211, 245)}[defect]
    if mirror:
        face[:] = face[:, ::-1].copy()
    assert bool(side_amber_reflection(image, lamp, pair)) == (defect == "ok")


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("defect", ["none", "faint_amber", "red", "white", "bright", "high_score",
                                    "resolved", "no_cool_print", "no_bottom_band"])
def test_muted_blue_print_between_two_orange_bands(mirror, defect):
    image = np.full((360, 640, 3), 70, np.uint8)
    panel = image[180:212, 280:292]
    panel[:] = (165, 153, 145)
    panel[:7] = (110, 139, 212)
    panel[-9:] = (95, 170, 214)
    if defect == "no_cool_print":
        panel[7:-9] = 150
    elif defect == "no_bottom_band":
        panel[-9:] = (165, 153, 145)
    elif defect in ("faint_amber", "red", "white", "bright"):
        panel[16, 6] = {"faint_amber": (0, 62, 88), "red": (8, 15, 85),
                        "white": (225,)*3, "bright": (28, 185, 223)}[defect]
    if mirror:
        panel[:] = panel[:, ::-1].copy()
    reject = is_amber_surface(image, (280, 180, 292, 212), fallback=defect != "resolved",
                              score=.7 if defect == "high_score" else .25)
    assert bool(reject) == (defect == "none")


@pytest.mark.parametrize("core", [None, (111, 123, 165), (101, 144, 169), (165, 190, 214)])
def test_shorter_upper_band_cannot_hide_a_weak_warm_spot(core):
    image = np.full((360, 640, 3), 70, np.uint8)
    panel = image[180:212, 280:292]
    panel[:] = (165, 153, 145)
    panel[:4] = (110, 139, 212)
    panel[-9:] = (95, 170, 214)
    if core:
        panel[15, 6] = core
    reject = is_amber_surface(image, (280, 180, 292, 212), fallback=True, score=.21)
    assert bool(reject) == (core is None)


@pytest.mark.parametrize("defect", ["faded_edge", "isolated", "peak", "red", "dim"])
def test_warm_ink_fading_into_the_cool_center(defect):
    image = np.full((360, 640, 3), 70, np.uint8)
    panel = image[180:212, 280:292]
    panel[:] = (165, 153, 145)
    panel[:4] = (110, 139, 212)
    panel[-9:] = (95, 170, 214)
    panel[20:23, 1:4] = (120, 138, 184)
    panel[19, 3] = (130, 136, 168)
    if defect == "isolated":
        panel[20:23, 1:4] = (165, 153, 145)
    elif defect == "peak":
        panel[19, 3] = (155, 164, 208)
    elif defect == "red":
        panel[3, 6] = (6, 15, 135)
    elif defect == "dim":
        panel[6, 6] = (0, 60, 91)
    assert bool(is_amber_surface(image, (280, 180, 292, 212), fallback=True, score=.21)) == (defect == "faded_edge")


@pytest.mark.parametrize("condition", ["both", "missing", "white", "arrow", "red"])
def test_side_panel_only_separated_after_matching_a_current_pair(condition):
    from ruralav.perception.traffic_light import _simulator_heads
    image, side, pair = exposure()
    lamps = [side]
    for index, (cx, cy) in enumerate(pair):
        x, y = int(cx), int(cy)
        image[y-7:y-5, x-1:x+1] = (30, 199, 235)
        if index == 0 or condition != "missing":
            image[y-1:y+1, x-1:x+1] = (169, 255, 207)
        lamps.append(TrafficLamp((x-2, y-7, x+2, y+2), .6, "green", "unknown", True, 2.))
    if condition == "white":
        image[147, 243] = 255
    if condition == "arrow":
        side.shape = "arrow_up"
    if condition == "red":
        side.color = "red"
    match = _simulator_heads(image, lamps)
    assert bool(match) == (condition != "missing")
    assert bool(side.relevant) == (condition != "both")
