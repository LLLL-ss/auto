"""Pure Pursuit 前轮转角（标定模式）、未标定时不输出前轮转角、左右判别的迟滞、行为建议状态机。"""
import math

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.geometry.calibration import nominal_intrinsics
from ruralav.geometry.camera import CameraModel
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.planning.steering import SteeringEstimator
from ruralav.types import Obstacle, RoadGeometry


def cam(calibrated):
    fx, fy, cx, cy = nominal_intrinsics(1280, 720, 100.0)
    return CameraModel(1280, 720, fx, fy, cx, cy, math.radians(6.0), 0.0, 1.5 if calibrated else 1.0, calibrated)


def road(c0, c1, c2):
    c = np.array([c0, c1, c2])
    return RoadGeometry(status="ok", confidence=0.9, coef=c, ref_coef=c.copy(), x_near=1.0, x_far=40.0)


VEH = {"wheelbase_m": 3.0, "rear_axle_to_camera_m": 1.5, "max_steer_deg": 35, "steering_ratio": 18, "missing": []}


def test_pure_pursuit_matches_formula():
    st = SteeringEstimator(load_config(), cam(True), VEH)
    for _ in range(3):
        out = st.update(road(1.0, 0.0, 0.0), 6.0)             # 三帧预热，参考路径在左侧 1 m
    ld = float(np.clip(6.0, 3.0, 12.0))
    xr = math.sqrt(ld ** 2 - 1.0) - 1.5                       # 后轴前方 ld 处的路径点（相机坐标）
    alpha = math.atan2(1.0, xr + 1.5)
    expect = math.degrees(math.atan(2 * 3.0 * math.sin(alpha) / ld))
    assert out.front_wheel_deg > 0 and abs(out.front_wheel_deg - expect) < 0.2
    assert abs(out.steering_wheel_deg - 18 * out.front_wheel_deg) < 1e-6


def test_pure_pursuit_limits_and_right_sign():
    st = SteeringEstimator(load_config(), cam(True), VEH)
    for _ in range(3):
        out = st.update(road(-6.0, 0.0, 0.0), 2.0)
    assert out.front_wheel_deg < 0 and out.front_wheel_deg >= -35.0 - 1e-9


def test_uncalibrated_outputs_no_front_wheel_angle():
    st = SteeringEstimator(load_config(), cam(False), None)
    out = st.update(road(0.5, 0.0, 0.01), 10.0)
    assert out.mode == "reference" and math.isnan(out.front_wheel_deg)
    assert out.road_heading_deg > 0


def test_missing_vehicle_params_reported():
    st = SteeringEstimator(load_config(), cam(True), {"missing": ["wheelbase_m"]})
    out = st.update(road(0.5, 0.0, 0.0), 5.0)
    assert math.isnan(out.front_wheel_deg) and "wheelbase_m" in out.note


def test_pure_pursuit_reference_is_rate_limited_and_converges():
    st = SteeringEstimator(load_config(), cam(True), VEH)
    for k in range(3):
        st._smooth_command(0.0, (k-3) / 10)
    values = [st._smooth_command(0.0, 0.0)]
    for k in range(1, 21):
        values.append(st._smooth_command(20.0, k / 10))
    max_step = st.command_rate_limit / 10
    assert all(b >= a for a, b in zip(values, values[1:]))
    assert max(b - a for a, b in zip(values, values[1:])) <= max_step + 1e-9
    assert values[-1] > 19.0


def test_single_frame_path_spike_is_removed_from_command_reference():
    st = SteeringEstimator(load_config(), cam(True), VEH)
    for k in range(3):
        st._smooth_command(3.0, (k-2) / 10)
    spike = st._smooth_command(30.0, 0.1)
    recovered = st._smooth_command(3.0, 0.2)
    assert spike == pytest.approx(3.0)
    assert recovered == pytest.approx(3.0)


def test_low_confidence_path_does_not_emit_or_hold_a_front_wheel_reference():
    st = SteeringEstimator(load_config(), cam(True), VEH)
    uncertain = road(0.5, 0.0, 0.0)
    uncertain.status, uncertain.confidence = "low", 0.9
    out = st.update(uncertain, 5.0, 0.0)
    assert math.isnan(out.front_wheel_deg)
    assert "置信度不足" in out.note
    assert st.command_angle is None


def test_direction_hysteresis_and_debounce():
    cfg = load_config()
    st = SteeringEstimator(cfg, cam(False), None)
    xp = cfg["steering"]["preview_distance_h"]
    k = lambda deg: math.tan(math.radians(deg)) / (2 * xp)   # noqa: E731  使 ψ(xp)=deg 的 c2
    labels = [st.update(road(0, 0, k(d)), 10).direction for d in [5, 5, 8, 8, 8, 5, 5, 3, 3, 3]]
    assert labels[:4] == ["straight"] * 4                    # 5° < 进入阈值 6°；8° 需连续 3 帧
    assert labels[4] == "left" and labels[5] == "left" and labels[6] == "left"   # 5° > 退出阈值 4°，保持
    assert labels[-1] == "straight"


def test_preview_does_not_extrapolate_into_invisible_near_road():
    st = SteeringEstimator(load_config(), cam(False), None)
    g = road(0, 0, .01)
    g.x_near, g.x_far = 15., 20.
    out = st.update(g, 10.)
    assert out.preview_x == 15.
    assert abs(out.road_heading_deg - math.degrees(math.atan(.3))) < 1e-8


def test_lost_road_does_not_preserve_old_turn_label():
    st = SteeringEstimator(load_config(), cam(False), None)
    for _ in range(4):
        out = st.update(road(0, .5, 0), 10.)
    assert out.direction == "left"
    assert st.update(RoadGeometry(status="fail"), 10.).direction == "unknown"
    assert st.update(road(0, 0, 0), 10.).direction == "straight"


def test_advisory_escalates_and_releases():
    cfg = load_config()
    fsm = AdvisoryFSM(cfg)
    ok = road(0, 0, 0)
    near = Obstacle(3, "person", 0.9, (600, 400, 660, 650), in_corridor=True, zone="near")
    assert fsm.update(ok, [], 0.0, False).state == "CRUISE"
    assert fsm.update(ok, [near], 0.1, False).state == "SLOW"
    close = Obstacle(3, "person", 0.9, (600, 400, 660, 719), in_corridor=True, zone="truncated")
    a = fsm.update(ok, [close], 0.2, False)
    assert a.state == "STOP" and "行人#3" in a.reason
    states = [fsm.update(ok, [], 0.3 + i * 0.06, False).state for i in range(cfg["advisory"]["release_frames"])]
    assert states[:-1] == ["STOP"] * (len(states) - 1) and states[-1] == "CRUISE"


def test_advisory_lost_after_timeout():
    fsm = AdvisoryFSM(load_config())
    bad = RoadGeometry(status="fail", reason="画面下方未检测到路面")
    assert fsm.update(bad, [], 0.0, False).state == "CRUISE"
    assert fsm.update(bad, [], 0.6, False).state == "LOST"
