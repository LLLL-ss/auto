"""v0.33.0 走廊显示标签保持：只改 display_source / display_unverified，不改逐帧来源与几何。"""
import numpy as np
import pytest

from ruralav.planning.corridor_display import CorridorDisplayFilter, display_group, group_text, validate
from ruralav.types import RoadGuidanceOutput

DT = 1. / 16.


def g(source="visible_road_guidance", unverified=False, valid=True):
    return RoadGuidanceOutput(valid=valid, source=source, pavement_unverified=unverified,
                              center_ground=np.array([[2., 0.], [10., .1]]))


def test_short_excursion_does_not_change_shown_label():
    f = CorridorDisplayFilter({})
    seq = [g()] * 5 + [g("pavement_supported_motion_preview", True)] * 2 + [g()] * 5
    out = [f.update(x, i * DT) for i, x in enumerate(seq)]
    assert {o.shown_source for o in out} == {"visible_road_guidance"}
    assert not any(o.shown_unverified for o in out)
    # per-frame truth untouched
    assert out[5].source == "pavement_supported_motion_preview" and out[5].pavement_unverified
    assert out[5].center_ground is seq[5].center_ground


def test_lasting_change_is_shown_after_confirm():
    f = CorridorDisplayFilter({})
    seq = [g()] * 4 + [g("motion_trend_guidance", True)] * 8
    out = [f.update(x, i * DT) for i, x in enumerate(seq)]
    assert out[4].shown_source == "visible_road_guidance"
    assert out[8].shown_source == "motion_trend_guidance" and out[8].shown_unverified


def test_invalid_resets_and_unset_falls_back():
    f = CorridorDisplayFilter({})
    f.update(g(), 0.)
    assert f.update(g(valid=False), DT).display_source == ""
    first = f.update(g("motion_trend_guidance"), 2 * DT)
    assert first.shown_source == "motion_trend_guidance"     # first frame after a reset is shown at once
    assert g("wiper_road_guidance").shown_source == "wiper_road_guidance"


def test_label_group_ignores_alternation_inside_the_pavement_group():
    # visible road and pavement-supported preview alternate every 3-6 frames: the source label would follow
    # the longer runs, the group label stays on 路面确认走廊 throughout.
    f = CorridorDisplayFilter({})
    seq = ([g()] * 6 + [g("pavement_supported_motion_preview")] * 6) * 3
    out = [f.update(x, i * DT) for i, x in enumerate(seq)]
    assert {o.shown_group for o in out} == {"pavement"}
    assert {o.shown_source for o in out} == {"visible_road_guidance", "pavement_supported_motion_preview"}
    assert group_text(out[-1].shown_group) == "路面确认走廊"


def test_weaker_groups_are_shown_after_confirm():
    f = CorridorDisplayFilter({})
    seq = [g()] * 4 + [g("motion_trend_guidance")] * 3 + [g()] * 4 + [g("wiper_road_guidance")] * 5
    out = [f.update(x, i * DT) for i, x in enumerate(seq)]
    assert out[6].shown_group == "pavement"            # 3 frames of motion trend: not shown
    assert out[-1].shown_group == "wiper"              # 5 frames of wiper bridging: shown
    assert group_text("motion") == "实测运动趋势指引" and display_group("low_speed_curvature_preview") == ""
    assert g("motion_trend_guidance").shown_group == "motion"   # unset: this frame's group


def test_validate():
    with pytest.raises(ValueError):
        validate({"confirm_s": 5})
