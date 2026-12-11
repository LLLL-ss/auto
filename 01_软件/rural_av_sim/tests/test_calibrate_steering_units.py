"""tools/calibrate_steering_units.py (v0.34.0) on synthetic measurements with a known answer. No real vehicle data
exists; these only check the arithmetic and that thin data is refused."""
import math

import numpy as np
import pytest

from tools import calibrate_steering_units as cal


def test_static_fit_recovers_slope_offset_ratio_and_asymmetry():
    rng = np.random.default_rng(1)
    units = np.array([v for v in range(-15, 16) if v])
    k_left, k_right, offset = 1.6, 1.4, .3
    front = np.where(units > 0, k_left * units, k_right * units) + offset + rng.normal(0, .05, len(units))
    wheel = 17. * front
    r = cal.fit_units(units, front, wheel)
    assert r["deg_per_unit_left"] == pytest.approx(k_left, abs=.02)
    assert r["deg_per_unit_right"] == pytest.approx(k_right, abs=.02)
    assert r["units_per_front_wheel_deg"] == pytest.approx(1. / r["deg_per_unit"])
    assert r["steering_ratio"] == pytest.approx(17., abs=.05)
    assert r["asymmetry"] == pytest.approx(.2 / 1.5, abs=.02)
    assert "左右相差超过 10%" in cal.report(r)


def test_circle_fit_uses_only_held_steady_samples():
    k, wheelbase = 1.25, 2.6
    t, units, speed, yaw = [], [], [], []
    now = 0.
    for value in (3, -3, 6, -6, 9, -9):
        for i in range(60):                          # 6 s at 10 Hz per value
            front = math.radians(k * value)
            v = 3.
            r = math.degrees(v * math.tan(front) / wheelbase)
            if i < 5:
                r *= i / 5.                           # the first half second: the car still turning in
            t.append(now); units.append(value); speed.append(v); yaw.append(r)
            now += .1
    result = cal.fit_circle(t, units, speed, yaw, wheelbase=wheelbase)
    assert result["deg_per_unit"] == pytest.approx(k, rel=.01)
    assert result["zero_offset_deg"] == pytest.approx(0., abs=.05)


@pytest.mark.parametrize("units, front, message", [
    ([1, 2, -1, -2, -3], [1, 2, -1, -2, -3], "左（TL）只有 2 个"),
    ([1, 2, 3, -1, -2, -3], [-1, -2, -3, 1, 2, 3], "不为正"),
    ([1.5, 2, 3, -1, -2, -3], [1, 2, 3, -1, -2, -3], "整数"),
    ([1, 2, 3, -1, -2, -3], [1, 2, math.nan, -1, -2, -3], "空值"),
])
def test_thin_or_wrong_data_is_refused(units, front, message):
    with pytest.raises(cal.CalibrationError, match=message):
        cal.fit_units(units, front)


def test_the_command_line_writes_nothing_but_its_own_output(tmp_path, capsys):
    path = tmp_path / "m.csv"
    path.write_text("units,front_wheel_deg\n1,1.1\n2,2.2\n3,3.3\n-1,-1.1\n-2,-2.2\n-3,-3.3\n", "utf-8")
    assert cal.main(["static", str(path), "--json", str(tmp_path / "r.json")]) == 0
    out = capsys.readouterr().out
    assert "units_per_front_wheel_deg ≈ 0.909" in out and "不修改配置" in out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.csv", "r.json"]
    bad = tmp_path / "bad.csv"
    bad.write_text("units,front_wheel_deg\n1,1\n", "utf-8")
    assert cal.main(["static", str(bad)]) == 2
