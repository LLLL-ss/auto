"""v0.33.0 转向提示分级的迟滞行为。"""
import math

import pytest

from ruralav.planning.turn_wording import TurnWording, grade_text, validate

DT = 1. / 16.


def run(angles, **options):
    w = TurnWording(options)
    return [w.update(a, i * DT) for i, a in enumerate(angles)]


def test_small_angle_is_straight_not_turn():
    assert set(run([3.] * 20)) == {"straight"}
    assert grade_text("slight", 8.) == "向左微调"
    assert grade_text("gentle", -20.) == "向右缓转"


def test_borderline_upgrade_waits_clear_upgrade_is_immediate():
    out = run([0.] * 4 + [6.] * 10)
    assert out[4] == "straight"                 # 刚过 5° 门限，先不升级
    assert out[4 + 5] == "slight"               # 持续 0.3 秒后升级
    out = run([0.] * 4 + [30.] * 2)
    assert out[4] == "gentle"                   # 明显超过门限立即升级


def test_flicker_around_threshold_does_not_change_text():
    angles = [0.] * 4 + [5.5, 4.5] * 20
    assert set(run(angles)) == {"straight"}


def test_downgrade_needs_hold():
    out = run([30.] * 10 + [2.] * 20)
    assert out[10] == "gentle"
    assert out[-1] == "straight"
    first_straight = out.index("straight")
    assert (first_straight - 10) * DT >= .5 - 1e-9


def test_invalid_and_gap_reset():
    w = TurnWording({})
    assert w.update(math.nan, 0.) == ""
    assert w.update(30., 0.1) == "gentle"
    assert w.update(2., 5.0) == "straight"     # 跳转后从本帧开始


def test_validate_rejects_bad_options():
    with pytest.raises(ValueError):
        validate({"thresholds_deg": [5, 4, 45, 120]})
    with pytest.raises(ValueError):
        validate({"up_hold_s": 2.})
    with pytest.raises(ValueError):
        validate({"up_margin": .5})
