"""转向建议的五项改动（清晰路况下“转向置信度低”频繁出现、未到弯道先显示转向）：

- 显示角的置信度取近一段时间各帧证据分的中位数（显示角本身就是由这几帧的目标滤波得到的）；
- 转向目标取在所画行驶走廊的同一条融合线上：近处按实测行驶圆弧，远处按道路几何；
- 起步、跳转进度或观测中断之后，道路目标也要连续三帧同向才显示转向；
- 路宽敏感度只计建议角中来自道路几何的那一部分；
- 显示角还在从旧方向回落、而前方道路已转向另一侧时，不显示这个滞后的角度（与取融合线之前一致）。
"""
import copy
import math

import pytest

from ruralav.config import load_config
from ruralav.perception.verge_fit import transition_bounds
from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.planning.verge_confidence import assess
from ruralav.types import RoadGuidanceOutput
from test_bend_steering import guidance as bend_guidance, measured_angle, motion
from test_corridor_steering import prediction
from test_verge_target_fit import guidance as verge_guidance, straight_edge

ROAD = "visible_road_guidance"


def estimator(**control):
    return CorridorSteeringEstimator({"steering_wheel": {"wheelbase_m": 2.7, "steering_ratio": 15.,
                                                         "corridor_control": control}})


def road(angle, confidence=.9, source=ROAD, x=12.):
    """Road guidance whose pure-pursuit target at x metres gives this steering-wheel angle."""
    curvature = math.tan(math.radians(angle/15.))/2.7
    y = 0. if abs(curvature) < 1e-12 else curvature*x*x/(1.+math.sqrt(1.-(curvature*x)**2))
    return RoadGuidanceOutput(valid=True, source=source, confidence=confidence, speed_mps=10.,
                              target_x_m=x, target_y_m=y)


def full_config(**control):
    cfg = copy.deepcopy(load_config())
    cfg["steering_wheel"]["corridor_control"].update(control)
    return cfg


# ---------------------------------------------------------------- confidence of the displayed angle

def test_one_weak_frame_does_not_lower_the_confidence_and_one_good_frame_does_not_raise_it():
    e = estimator(confidence_window_s=1.)
    assert [e._confidence(score, k/16.) for k, score in enumerate([.9]*6+[.2]+[.9]*3)] == [.9]*10
    e = estimator(confidence_window_s=1.)
    assert [e._confidence(score, k/16.) for k, score in enumerate([.2]*6+[.9]+[.2]*3)] == [.2]*10


def test_a_lasting_change_of_evidence_shows_after_half_the_window():
    e = estimator(confidence_window_s=1.)
    values = [e._confidence(.9 if k < 16 else .2, k/16.) for k in range(40)]
    assert values[:24] == [.9]*24 and values[24:] == [.2]*16          # 8 frames = 0.5 s after the change


def test_confidence_history_ends_at_an_interruption_and_is_not_kept_without_a_window():
    e = estimator(confidence_window_s=1.)
    for k in range(8):
        e._confidence(.9, k/16.)
    assert e._confidence(.2, 2.) == .2 and len(e.scores) == 1          # more than max_gap_s later
    legacy = estimator()
    assert legacy._confidence(.3, 0.) == .3 and not legacy.scores


def test_the_reported_confidence_is_that_median_and_the_frame_score_is_kept_beside_it():
    e = estimator(confidence_window_s=1., straight_zero_enabled=False)
    for k in range(8):
        strong = e.update(None, k/16., road(20., confidence=.9))
    weak = e.update(None, 8/16., road(20., confidence=.3))
    assert strong.evidence_score == strong.confidence
    assert weak.evidence_score < strong.evidence_score and weak.confidence == strong.confidence
    legacy = estimator(straight_zero_enabled=False)
    for k in range(8):
        legacy.update(None, k/16., road(20., confidence=.9))
    weak = legacy.update(None, 8/16., road(20., confidence=.3))
    assert weak.confidence == weak.evidence_score < strong.confidence


# ---------------------------------------------------------------- the line of the drawn corridor

def test_target_angle_is_taken_on_the_line_the_drawn_corridor_follows():
    e = CorridorSteeringEstimator(load_config())
    assert (e.line_weight, e.line_full, e.line_zero) == (1., 12., 30.)      # road_guidance.vehicle_anchor.motion_*
    measured = (4., None)
    assert e._line(10., 8., ROAD, measured) == (4., 0.)                     # near: the arc the vehicle drives
    assert e._line(10., 21., ROAD, measured) == (pytest.approx(7.), pytest.approx(.5))
    assert e._line(10., 40., ROAD, measured) == (10., 1.)                   # far: the road geometry
    assert e._line(10., 8., "wiper_road_guidance", measured) == (4., 0.)
    # A motion-derived source already is that arc; without a measurement or a distance nothing is blended.
    assert e._line(10., 8., "constant_speed_yaw", measured) == (10., 1.)
    assert e._line(10., 8., ROAD, None) == (10., 1.)
    assert e._line(10., math.nan, ROAD, measured) == (10., 1.)


def test_corridor_line_needs_its_switch_and_uses_the_corridor_weight():
    legacy = estimator()
    assert legacy.line_weight == 0. and legacy._line(10., 8., ROAD, (4., None)) == (10., 1.)
    assert CorridorSteeringEstimator(full_config(corridor_line={"enabled": False})).line_weight == 0.
    cfg = full_config()
    cfg["road_guidance"]["vehicle_anchor"]["motion_weight"] = .5
    assert CorridorSteeringEstimator(cfg)._line(10., 8., ROAD, (4., None)) == (pytest.approx(7.), pytest.approx(.5))


def test_a_near_road_target_follows_the_measured_turn_and_a_far_one_the_road():
    # The vehicle is measured to turn gently (3 deg/s) while the road target of this frame asks for 14 degrees.
    near = CorridorSteeringEstimator(full_config(start_confirm=False)).update(motion(-3.), 0., bend_guidance(-14., lookahead=10.))
    far = CorridorSteeringEstimator(full_config(start_confirm=False)).update(motion(-3.), 0., bend_guidance(-14., lookahead=32.))
    assert near.raw_angle_deg == pytest.approx(measured_angle(-3.), abs=.01)
    assert far.raw_angle_deg == pytest.approx(-14., abs=.01)
    off = CorridorSteeringEstimator(full_config(start_confirm=False, corridor_line={"enabled": False}))
    assert off.update(motion(-3.), 0., bend_guidance(-14., lookahead=10.)).raw_angle_deg == pytest.approx(-14., abs=.01)


# ---------------------------------------------------------------- confirmation after a start

def test_after_a_start_a_road_target_shows_no_turn_until_three_frames_agree():
    e = estimator(start_confirm=True)
    rows = [e.update(None, k/16., road(35.)) for k in range(4)]
    assert [row.valid for row in rows] == [False, False, True, True]
    assert math.isnan(rows[0].angle_deg) and "正在确认连续同向观测" in rows[0].note
    assert rows[2].angle_deg == pytest.approx(35.)
    # Without the switch the first frame is taken at its word (the old behaviour).
    assert estimator().update(None, 0., road(35.)).angle_deg == pytest.approx(35.)


def test_three_frames_must_also_span_the_confirmation_time():
    e = estimator(start_confirm=True)
    rows = [e.update(None, k/60., road(35.)) for k in range(10)]
    assert [row.valid for row in rows].index(True) == 8                   # 8/60 s is the first time >= 0.12 s


def test_a_small_first_angle_is_straight_at_once_and_a_change_of_side_starts_over():
    e = estimator(start_confirm=True)
    assert [(row.valid, row.angle_deg) for row in (e.update(None, k/16., road(6.)) for k in range(3))] == [(True, 0.)]*3
    e = estimator(start_confirm=True)
    rows = [e.update(None, k/16., road(angle)) for k, angle in enumerate([35., -35., -35., -35.])]
    assert [row.valid for row in rows] == [False, False, False, True]
    assert rows[-1].angle_deg == pytest.approx(-35.)


def test_confirmation_starts_again_after_an_interruption():
    e = estimator(start_confirm=True)
    for k in range(4):
        assert e.update(None, k/16., road(35.)).valid == (k >= 2)
    late = [e.update(None, 2.+k/16., road(35.)) for k in range(3)]
    assert [row.valid for row in late] == [False, False, True]


def test_a_motion_prediction_keeps_the_first_observation_rule():
    row = CorridorSteeringEstimator({"steering_wheel": {
        "wheelbase_m": 2.7, "steering_ratio": 15., "parameters_estimated": False,
        "corridor_control": {"start_confirm": True}}}, "clip.mp4").update(prediction(60.), 0.)
    assert row.valid and row.angle_deg == pytest.approx(60., abs=.001)


def test_marked_lane_to_visible_road_switch_keeps_an_established_bend():
    """Equivalent current-road sources must not restart bend confirmation."""
    e = estimator(start_confirm=True)
    rows = [e.update(None, k / 16., road(35., source=source))
            for k, source in enumerate(("painted_lane", "painted_lane",
                                        "painted_lane", "visible_road_guidance",
                                        "motion_trend_guidance"))]
    assert all(row.valid for row in rows)
    assert rows[3].angle_deg == pytest.approx(35.)
    assert rows[4].angle_deg == pytest.approx(35.)


# ---------------------------------------------------------------- pause after a change of direction

def shown_angles(phases, **control):
    """Shown angle per frame (None = no suggestion) and the notes, for (frames, yaw deg/s, road angle) at 6 m/s."""
    e = CorridorSteeringEstimator(full_config(start_confirm=False, **control))
    inputs = [(yaw, angle) for frames, yaw, angle in phases for _ in range(frames)]
    turns = [e.update(motion(yaw, speed=6.), k/16., bend_guidance(angle, lookahead=10., speed=6.))
             for k, (yaw, angle) in enumerate(inputs)]
    return [turn.angle_deg if turn.valid else None for turn in turns], [turn.note for turn in turns]


HAIRPIN = (64, 30., 199.)           # 30 deg/s at 6 m/s: 199 degrees at the wheel


def test_an_angle_still_unwinding_is_not_shown_once_the_road_ahead_turns_the_other_way():
    # After the hairpin the vehicle straightens (2 deg/s) and the road ahead bends the other way. On the corridor
    # line the target stays on the side still being driven while the wheel comes down at its limited rate.
    shown, notes = shown_angles([HAIRPIN, (40, 2., -20.)])
    assert shown[63] == pytest.approx(measured_angle(30., 6.), abs=.1)
    hidden = [k for k, angle in enumerate(shown) if angle is None]
    # 0.3 s target median (v0.33.0, was 0.5 s): the pause starts one frame earlier (67, was 68) and ends as before.
    assert hidden == list(range(67, 92)) and all("已换向" in notes[k] for k in hidden)
    # Shown again within straight_enter (10 deg) of its target, which is the turn still being driven.
    target = measured_angle(2., 6.)
    assert target < shown[92] < target+10. and shown[-1] == pytest.approx(target, abs=1.)
    # Without the corridor line the target itself is on the other side: the pause of before, unchanged.
    legacy, _ = shown_angles([HAIRPIN, (40, 2., -20.)], corridor_line={"enabled": False})
    assert [k for k, angle in enumerate(legacy) if angle is None] == list(range(66, 94))


def test_unwinding_towards_a_straight_road_and_a_turn_still_being_driven_stay_shown():
    straight, _ = shown_angles([HAIRPIN, (40, 2., 0.)])
    assert None not in straight and straight[75] == pytest.approx(135., abs=1.)     # coming down, shown
    driven, _ = shown_angles([HAIRPIN, (24, 30., -20.)])        # the road ahead turns back, the vehicle not yet
    assert all(angle == pytest.approx(measured_angle(30., 6.), abs=.1) for angle in driven[64:])


def test_road_only_history_spans_the_target_window_and_exists_only_with_the_corridor_line():
    e = CorridorSteeringEstimator(full_config())
    values = [e._road_only(value, k/16.) for k, value in enumerate([10., 10., -20., -20., -20.])]
    assert values == [10., 10., 10., -5., -20.]
    assert e._road_only(4., 2.) == 4. and len(e.road_targets) == 1          # later than max_gap_s: a new sequence
    for k in range(1, 12):
        e._road_only(float(k), 2.+k/16.)
    assert [value for _, value in e.road_targets] == [7., 8., 9., 10., 11.]     # 0.3 s window (target_median_window_s, v0.33.0)
    e.reset()
    assert not e.road_targets
    legacy = CorridorSteeringEstimator(full_config(corridor_line={"enabled": False}))
    assert legacy._road_only(10., 0.) is None and not legacy.road_targets


# ---------------------------------------------------------------- width sensitivity

def test_width_sensitivity_counts_only_the_road_geometry_share_of_the_angle():
    g = verge_guidance(transition_bounds(*straight_edge(1, 1280, shift=.02)), x=8.)
    full, half, none = (assess(g, 2.7, 15., 1., share) for share in (1., .5, 0.))
    assert assess(g, 2.7, 15., 1.) == full
    assert full[1] == "对参考路宽的敏感度" and none[1] != "对参考路宽的敏感度"
    assert full[0] < half[0] < none[0]
    assert "路宽±25%角度敏感量 18.1°，" in full[2]
    assert "路宽±25%角度敏感量 9.1°（建议角中道路几何占 50%）" in half[2]
