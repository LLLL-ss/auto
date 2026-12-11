"""v0.33.0 一句话行驶提示：只生成文字，不改状态机状态。"""
import math

import pytest

from ruralav.planning.driving_tip import DrivingTip, first_clause, validate
from ruralav.types import Advisory, VehicleTurn

DT = 1. / 16.


def turn(angle, grade, speed=10.):
    return VehicleTurn(True, angle, "left" if angle > 0 else "right", .9, "", speed_mps=speed,
                       steering_ratio=15., wheelbase_m=2.7, grade=grade)


def test_cruise_follows_grade():
    tip = DrivingTip({})
    assert tip.update(Advisory("CRUISE"), turn(2., "straight"), 0.).headline == "保持直行"
    assert tip.update(Advisory("CRUISE"), turn(-20., "gentle", 3.), DT).headline == "右侧缓弯"


def test_bend_fast_needs_persistence_and_releases():
    tip = DrivingTip({})
    # 10 m/s, 60 deg wheel / 15 = 4 deg front: a = 100*tan(4deg)/2.7 = 2.6 m/s2
    out = [tip.update(Advisory("CRUISE"), turn(60., "turn"), i * DT) for i in range(10)]
    assert out[0].headline == "左弯，控制车速"
    assert out[-1].headline == "左弯偏快，请减速" and out[-1].level == "caution"
    out = [tip.update(Advisory("CRUISE"), turn(10., "slight"), (10 + i) * DT) for i in range(20)]
    assert out[3].headline.endswith("请减速")          # held until 1 s below the release level
    assert out[-1].headline == "保持车道"


def test_other_states_keep_state_meaning():
    tip = DrivingTip({})
    t = tip.update(Advisory("WAIT", "红灯：在停止线前停车等待；右转不受限（等待解除 2/8）"), turn(0., "straight"), 0.)
    assert t.headline == "停车等待" and t.level == "stop"
    assert t.detail == "红灯：在停止线前停车等待"
    assert first_clause("x" * 80).endswith("…")


def test_missing_data_is_not_fast():
    tip = DrivingTip({})
    bad = VehicleTurn(True, 90., "left", .9, "", grade="turn")
    assert math.isnan(tip.lateral_mps2(bad))
    assert not tip.update(Advisory("CRUISE"), bad, 0.).headline.endswith("请减速")


def test_validate():
    with pytest.raises(ValueError):
        validate({"enter_mps2": 1., "release_mps2": 2.})
