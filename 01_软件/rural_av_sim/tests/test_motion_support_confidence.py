"""转向建议的置信度计入车辆实测转向对显示角的印证（“置信度较低”提示在弯道里长时间出现，而显示角就是正在行驶的角度）：

- 每帧证据分取道路证据分与实测转向印证分中较高者；道路证据分及其限制项照旧保留；
- 印证分按显示角与近 0.3 秒实测转向中值的相差分级，尺度随角度增大，测量噪声计入相差，不超过运动观测自身的置信度；
- 只认各帧自己的运动观测，至少三个，不沿用；雨刷经过及其恢复期内测到的运动也算，但封顶 0.60；
- 显示角与实测转向不一致、没有运动观测、或非道路引导模式时，置信度与原先相同；
- 不改变建议角本身，开关关闭即恢复原行为。
"""
import csv
import math
from dataclasses import replace

import numpy as np
import pytest

from ruralav.config import ConfigError, load_config
from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.types import motion_evidence_warning
from test_bend_steering import HALF_VIEW, estimator as bend_estimator, guidance, measured_angle, motion as bend_motion
from test_corridor_steering import prediction

TREND = "motion_trend_guidance"


def estimator(**control):
    return bend_estimator(**{"motion_support": {"enabled": True}, **control})


def motion(yaw, speed=8.6, std=.05, **changes):
    return bend_motion(yaw, speed, yaw_rate_std_deg_s=std, **changes)


def bend(yaw=-19., confidence=.45, source=TREND):
    """A corridor drawn from the measured motion: its own confidence is capped below the warning line."""
    return replace(guidance(measured_angle(yaw), source=source), confidence=confidence)


def support_of(e, angle, yaw=0., count=3, **changes):
    """Support of a displayed angle after ``count`` consecutive observations of the same yaw rate."""
    for k in range(count):
        e._observe(motion(yaw, **changes), k/16.)
    return e._motion_support(angle, motion(yaw, **changes), (count-1)/16.)


# ---------------------------------------------------------------- the reported symptom

def test_an_angle_that_is_the_measured_turn_is_supported_although_the_road_was_not_confirmed():
    e, legacy = estimator(), estimator(motion_support={"enabled": False})
    rows = [e.update(motion(-19.), k/16., bend()) for k in range(6)]
    old = [legacy.update(motion(-19.), k/16., bend()) for k in range(6)]
    assert [row.evidence_score for row in old] == [.45]*6 and all(math.isnan(row.motion_support_score) for row in old)
    # Two observations are not enough; from the third on the measured turn confirms the displayed angle.
    assert [row.evidence_score for row in rows] == [.45, .45, .75, .75, .75, .75]
    assert math.isnan(rows[1].motion_support_score) and rows[2].motion_support_score == .75
    assert all(row.road_evidence_score == .45 for row in rows)
    assert "实测转向印证分 0.75（非概率，道路证据分 0.45）" in rows[2].note and "印证分" not in rows[1].note
    assert not motion_evidence_warning(type("R", (), dict(vehicle_turn=rows[2], road_guidance=bend()))())
    assert "未独立确认" in motion_evidence_warning(type("R", (), dict(vehicle_turn=old[2], road_guidance=bend()))())


def test_the_suggestion_itself_is_the_same_with_and_without_the_support():
    def run(**control):
        e = estimator(**control)
        yaws = [-2.]*10+[-19.]*30+[-4.]*20
        return [e.update(motion(yaw) if k % 9 else motion(yaw, wiper_guard_active=True), k/16.,
                         bend(yaw) if k % 7 else guidance(-12., lookahead=14.)) for k, yaw in enumerate(yaws)]
    new, old = run(), run(motion_support={"enabled": False})
    for a, b in zip(new, old):
        assert (a.valid, a.angle_deg, a.direction, a.status, a.raw_angle_deg) == (b.valid, b.angle_deg, b.direction, b.status, b.raw_angle_deg)
        assert a.road_evidence_score == b.evidence_score and a.evidence_score >= b.evidence_score
    assert any(a.evidence_score > b.evidence_score for a, b in zip(new, old))


def test_the_reported_confidence_is_still_the_median_of_the_last_second():
    e = estimator(confidence_window_s=1.)
    rows = [e.update(motion(-19.), k/16., bend()) for k in range(8)]
    assert [row.confidence for row in rows[:5]] == [.45, .45, .45, pytest.approx(.6), .75] and rows[-1].confidence == .75


# ---------------------------------------------------------------- the scale

def test_agreement_is_graded_on_the_scale_of_the_road_evidence():
    def score(angle):
        return support_of(estimator(motion_support={"enabled": True, "noise_sigmas": 0.}), angle)[0]
    assert score(0.) == score(3.) == .75                       # within 3 degrees
    assert score(8.) == pytest.approx(.50)                     # the warning line: 8 degrees apart
    assert score(12.) == pytest.approx(.30) and score(40.) == pytest.approx(.30)
    assert .30 < score(10.) < .50 < score(6.) < .75


def test_the_tolerance_grows_with_the_angle():
    def score(offset, yaw=-21.33):                             # about 100 degrees at the wheel
        e = estimator(motion_support={"enabled": True, "noise_sigmas": 0.})
        return support_of(e, measured_angle(yaw)+offset, yaw)[0]
    assert measured_angle(-21.33) == pytest.approx(-100., abs=.1)
    assert score(-9.5) == .75 and score(9.5) == .75            # within 10% of the angle
    assert .30 < score(-45.) < .50 < score(-20.) < .75         # the warning line: about 27% of the larger of both
    assert score(60.) == pytest.approx(.30)                    # 40% of the larger of both and beyond


def test_noise_of_the_measurement_counts_as_disagreement():
    quiet, noisy, wild = (support_of(estimator(), 0., std=std) for std in (.05, .8, 2.))
    assert quiet[0] == .75 and quiet[2] == pytest.approx(15.*2.7/8.6*.05)
    assert noisy[2] == pytest.approx(15.*2.7/8.6*.8) and .30 < noisy[0] < .75
    assert wild[0] == pytest.approx(.30)
    # In a turn the half km/h of the speed readout is part of it.
    turning = support_of(estimator(), measured_angle(-19.), -19., std=0.)
    z = 2.7*math.radians(19.)/8.6
    assert turning[2] == pytest.approx(15.*math.degrees(z/8.6/(1.+z*z))*.14) and turning[2] > 1.4
    assert support_of(estimator(), 0., std=math.nan) is None and support_of(estimator(), 0., std=-1.) is None


def test_the_support_never_exceeds_the_confidence_of_the_motion_observation():
    assert support_of(estimator(), 0., confidence=.55)[0] == .55
    assert support_of(estimator(), 0., confidence=.40) is None          # below min_confidence: not an observation


# ---------------------------------------------------------------- what counts as an observation

@pytest.mark.parametrize("change", [dict(motion_observation_status="missing"), dict(motion_observation_status="occlusion_rejected"),
                                    dict(source="wiper_short_motion_prediction"), dict(valid=False), dict(speed=1.5)])
def test_a_bridge_or_a_missing_observation_builds_no_support(change):
    e = estimator()
    rows = [e.update(motion(-19., **change), k/16., bend()) for k in range(8)]
    assert all(math.isnan(row.motion_support_score) and row.evidence_score == .45 for row in rows)


def test_nothing_is_held_through_frames_without_an_observation():
    e = estimator()
    for k in range(4):
        assert e.update(motion(-19.), k/16., bend()).evidence_score == (.75 if k >= 2 else .45)
    gone = [e.update(motion(-19., source="wiper_short_motion_prediction"), k/16., bend()) for k in range(4, 6)]
    assert all(math.isnan(row.motion_support_score) and row.evidence_score == .45 for row in gone)
    back = [e.update(motion(-19.), k/16., bend()) for k in range(6, 9)]
    # The window reaches back 0.3 s: the observations before the two missing frames still count.
    assert [row.motion_support_score for row in back] == [.75]*3


def test_three_observations_are_needed_again_after_an_interruption():
    e = estimator()
    for k in range(4):
        e.update(motion(-19.), k/16., bend())
    late = [e.update(motion(-19.), 2.+k/16., bend()) for k in range(4)]
    assert [math.isnan(row.motion_support_score) for row in late] == [True, True, False, False]


def test_one_deviating_observation_does_not_move_the_median_of_the_window():
    e = estimator()
    yaws = [-19., -19., -19., 0., -19., -19.]                  # one frame of a struggling yaw estimate
    rows = [e.update(motion(yaw), k/16., bend()) for k, yaw in enumerate(yaws)]
    assert [row.motion_support_score for row in rows[2:]] == [.75]*4


def test_motion_observed_inside_the_wiper_guard_counts_with_a_limited_score():
    e = estimator()
    clear = [e.update(motion(-19.), k/16., bend()) for k in range(3)]
    guarded = [e.update(motion(-19., wiper_guard_active=True), k/16., bend()) for k in range(3, 9)]
    after = [e.update(motion(-19.), k/16., bend()) for k in range(9, 15)]
    assert clear[-1].motion_support_score == .75
    assert [row.motion_support_score for row in guarded] == [.60]*6 and guarded[0].evidence_score == .60
    assert "含雨刷经过或恢复期内的观测，上限 0.60" in guarded[0].note and "上限" not in clear[-1].note
    # Limited while a guarded observation is still inside the 0.3 s window (4 frames back at 16 fps).
    assert [row.motion_support_score for row in after] == [.60]*4+[.75]*2
    only_guarded = estimator()
    rows = [only_guarded.update(motion(-19., wiper_guard_active=True), k/16., bend()) for k in range(4)]
    assert [row.motion_support_score for row in rows[2:]] == [.60]*2


def test_the_angle_is_not_built_from_a_guarded_observation_that_supports_it():
    # A road target of -20 degrees in a bend the vehicle drives at -19 deg/s (about -89 degrees at the wheel).
    def run(**changes):
        e = estimator()
        return [e.update(motion(-19., **changes), k/16., replace(guidance(-20.), confidence=.45)) for k in range(4)]
    clear, guarded = run(), run(wiper_guard_active=True)
    assert clear[-1].raw_angle_deg == pytest.approx(measured_angle(-19.), abs=.01)       # the measured turn takes over
    assert guarded[-1].raw_angle_deg == pytest.approx(-20., abs=.01)                     # guarded: the road target stays
    # ... and the guarded observation then contradicts the displayed angle instead of confirming it.
    assert guarded[-1].motion_support_score == pytest.approx(.30) and guarded[-1].evidence_score == .45
    assert clear[-1].motion_support_score == .75


def test_guarded_observations_can_be_left_out():
    e = estimator(motion_support={"enabled": True, "guarded_max": 0.})
    for k in range(3):
        e.update(motion(-19.), k/16., bend())
    guarded = [e.update(motion(-19., wiper_guard_active=True), k/16., bend()) for k in range(3, 6)]
    assert all(math.isnan(row.motion_support_score) and row.evidence_score == .45 for row in guarded)
    back = [e.update(motion(-19.), k/16., bend()) for k in range(6, 9)]
    assert [math.isnan(row.motion_support_score) for row in back] == [True, True, False]


# ---------------------------------------------------------------- where nothing changes

def test_an_angle_the_vehicle_is_not_driving_keeps_the_road_evidence():
    # The road target asks for 40 degrees with weak evidence while the vehicle drives straight.
    e = estimator()
    rows = [e.update(motion(0.), k/16., replace(guidance(40., lookahead=14.), confidence=.45)) for k in range(6)]
    assert rows[-1].angle_deg == pytest.approx(40., abs=.5)
    assert rows[-1].motion_support_score == pytest.approx(.30) and rows[-1].evidence_score == .45
    assert "印证分" not in rows[-1].note


def test_a_well_observed_road_target_keeps_its_higher_score():
    e = estimator()
    rows = [e.update(motion(-3.), k/16., replace(guidance(measured_angle(-3.), lookahead=14.), confidence=.9)) for k in range(4)]
    assert rows[-1].motion_support_score == .75 and rows[-1].evidence_score == rows[-1].road_evidence_score == .9
    assert "印证分" not in rows[-1].note


def test_a_motion_prediction_input_is_not_compared_with_itself():
    e = CorridorSteeringEstimator({"steering_wheel": {"wheelbase_m": 2.7, "steering_ratio": 15., "parameters_estimated": False,
                                                      "corridor_control": {"motion_support": {"enabled": True}}}}, "clip.mp4")
    rows = [e.update(prediction(60.), k/16.) for k in range(4)]
    assert all(row.valid and math.isnan(row.motion_support_score) for row in rows)
    assert rows[-1].evidence_score == rows[-1].road_evidence_score == rows[-1].confidence


# ---------------------------------------------------------------- configuration and displays

def test_default_configuration_switches_it_on_and_a_bare_configuration_does_not():
    e = CorridorSteeringEstimator(load_config())
    assert e.support_enabled and (e.support_window, e.support_guarded_max) == (.3, .6)
    assert (e.support_agree, e.support_disagree, e.support_sigmas) == ((3., .1), (12., .4), 2.)
    assert not bend_estimator().support_enabled
    off = load_config(overrides={"steering_wheel": {"corridor_control": {"motion_support": {"enabled": False}}}})
    assert not CorridorSteeringEstimator(off).support_enabled


@pytest.mark.parametrize("options", [[], {"enabled": "yes"}, {"window_s": 0.}, {"agree_deg": 12.}, {"agree_share": .5},
                                     {"noise_sigmas": math.nan}, {"guarded_max": 1.5}, {"disagree_deg": 0.}])
def test_invalid_support_configuration_is_rejected(options):
    with pytest.raises(ConfigError):
        load_config(overrides={"steering_wheel": {"corridor_control": {"motion_support": options}}})


def full_run(**support):
    """Default configuration, a steady bend driven on a corridor from the measured motion (road unconfirmed)."""
    cfg = load_config(overrides={"steering_wheel": {"corridor_control": {"motion_support": support}}} if support else None)
    e = CorridorSteeringEstimator(cfg)
    e.view_half_angle = HALF_VIEW
    return [e.update(motion(-19.), k/16., bend()) for k in range(40)]


def test_default_configuration_shows_no_warning_in_a_bend_driven_on_the_measured_turn():
    new, old = full_run(), full_run(enabled=False)
    assert [row.angle_deg for row in new] == [row.angle_deg for row in old]
    assert all(row.valid and row.confidence == .45 for row in old)
    assert new[-1].angle_deg == pytest.approx(measured_angle(-19.), abs=.5)
    assert new[-1].confidence == .75 and all(row.confidence >= .5 for row in new[16:])


@pytest.mark.parametrize("supported", [True, False])
def test_the_same_confidence_reaches_panel_video_and_export(tmp_path, supported):
    from test_road_guidance_export import guided_result, InfoPanel, QApplication, QImage, Renderer, SteeringCSV

    turn = (full_run() if supported else full_run(enabled=False))[-1]
    r = guided_result()
    r.road_guidance = replace(bend(), enabled=True, reason="按当前实测运动趋势指引", distance_m=12.)
    r.steering_wheel_turn = turn
    app = QApplication.instance() or QApplication([])
    panel = InfoPanel()
    try:
        panel.update_result({"result": r, "bev": QImage(10, 10, QImage.Format_RGB32), "proc_ms": 40., "fps": 16.})
        assert panel.banner.isHidden() == supported
        assert panel.conf.value() == (75 if supported else 45)
        assert ("低置信度" in panel.vals["status"].text()) == (not supported)
        if not supported:
            assert panel.banner.text() == "按运动估算转角，前方路线未独立确认"
        labels = []
        renderer = Renderer(load_config())
        renderer.tp.panel = lambda img, rect, items, **kwargs: labels.extend(item[2] for item in items)
        renderer._banner(np.zeros((720, 1280, 3), np.uint8), r)
        assert labels == ([] if supported else ["按运动估算转角，前方路线未独立确认"])
        filename = tmp_path/"wheel.csv"
        writer = SteeringCSV(filename)
        try:
            writer.write(r)
        finally:
            writer.close()
        with filename.open(encoding="utf-8-sig") as stream:
            exported = next(csv.DictReader(stream))
        assert float(exported["confidence"]) == pytest.approx(turn.confidence, abs=.0005)
        assert ("实测转向印证分" in exported["note"]) == supported
    finally:
        panel.close()
        app.processEvents()
