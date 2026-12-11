"""Bend steering: measured turn takes over where the bend exceeds the view; the target is not chased frame by frame."""
import math

import numpy as np
import pytest

from ruralav.config import ConfigError, validate_steering_wheel
from ruralav.planning.corridor_steering import CorridorSteeringEstimator
from ruralav.types import PredictionOutput, RoadGuidanceOutput

HALF_VIEW = math.atan(640./2260.)          # the development cameras: about 15.8 degrees


def estimator(**control):
    cfg = {"steering_wheel": {"wheelbase_m": 2.7, "steering_ratio": 15.,
                              "corridor_control": {"straight_zero_enabled": False, **control}}}
    e = CorridorSteeringEstimator(cfg, None, {})
    e.view_half_angle = HALF_VIEW
    return e


def guidance(angle_deg, lookahead=17., source="visible_road_guidance", speed=8.6):
    """Road guidance whose pure-pursuit target gives ``angle_deg`` at the steering wheel."""
    curvature = math.tan(math.radians(angle_deg/15.))/2.7
    bearing = math.asin(curvature*lookahead/2.)
    return RoadGuidanceOutput(valid=True, source=source, confidence=.6, speed_mps=speed,
                              target_x_m=lookahead*math.cos(bearing), target_y_m=lookahead*math.sin(bearing),
                              lookahead_m=lookahead)


def motion(yaw_deg_s, speed=8.6, **changes):
    values = dict(valid=True, source="constant_speed_yaw", confidence=.9, speed_mps=speed, raw_speed_mps=speed,
                  yaw_rate_deg_s=yaw_deg_s, motion_observation_status="observed")
    values.update(changes)
    return PredictionOutput(**values)


def measured_angle(yaw_deg_s, speed=8.6):
    return 15.*math.degrees(math.atan(2.7*math.radians(yaw_deg_s)/speed))


def test_bend_beyond_the_view_uses_the_measured_turn_not_the_flattened_road_preview():
    e = estimator()
    # The vehicle turns 19 deg/s at 8.6 m/s (radius 26 m); at 17 m that arc is outside a 15.8 deg half view,
    # so the visible road reference only yields about -20 deg.
    turn = e.update(motion(-19.), 0., guidance(-20.))
    assert turn.valid and turn.road_preview_weight == pytest.approx(0.)
    assert turn.raw_angle_deg == pytest.approx(measured_angle(-19.), abs=.01)
    assert "实测转向曲率" in turn.note


def test_gentle_bend_inside_the_view_keeps_the_road_preview():
    e = estimator()
    turn = e.update(motion(-3.), 0., guidance(-14.))
    assert turn.road_preview_weight == pytest.approx(1.)
    assert turn.raw_angle_deg == pytest.approx(-14., abs=.01)


def test_weight_changes_gradually_and_motion_sources_are_untouched():
    e = estimator()
    weights = [e._fuse(-20., 17., "visible_road_guidance", (measured_angle(y), math.radians(y)/8.6))[1]
               for y in np.linspace(-2., -20., 40)]
    assert weights[0] == 1. and weights[-1] == 0. and np.all(np.diff(weights) <= 1e-12)
    assert np.max(np.abs(np.diff(weights))) < .2
    assert e._fuse(-20., 17., "motion_trend_guidance", (measured_angle(-19.), math.radians(-19.)/8.6)) == (-20., 1.)


def test_unobserved_motion_is_not_used_and_a_short_dropout_keeps_the_last_measurement():
    e = estimator()
    for bad in (motion(-19., motion_observation_status="missing"), motion(-19., wiper_guard_active=True),
                motion(-19., source="wiper_short_motion_prediction"), motion(-19., speed=1.5), None):
        assert estimator().update(bad, 0., guidance(-20.)).road_preview_weight == pytest.approx(1.)
    e.update(motion(-19.), 0., guidance(-20.))
    held = e.update(motion(math.nan, valid=False), 1/16., guidance(-20.))
    assert held.road_preview_weight == pytest.approx(0.)
    late = [e.update(motion(math.nan, valid=False), k/16., guidance(-20.)) for k in range(2, 10)][-1]
    assert late.road_preview_weight == pytest.approx(1.)          # hold expired: back to the road preview


def test_preview_far_below_the_turn_in_progress_is_raised_but_anticipation_and_reversal_are_kept():
    e = estimator(bend_fusion={"turn_floor": .8})
    # Radius 60 m at 8.6 m/s (8.2 deg/s): inside the view, yet the road reference collapsed to -5 deg.
    low = e.update(motion(-8.2), 0., guidance(-5., lookahead=10.))
    assert low.raw_angle_deg == pytest.approx(.8*measured_angle(-8.2), abs=.01) and low.road_preview_weight < .3
    more = estimator(bend_fusion={"turn_floor": .8}).update(motion(-8.2), 0., guidance(-45., lookahead=10.))
    assert more.raw_angle_deg == pytest.approx(-45., abs=.01)                 # anticipating a tighter bend
    opposite = estimator(bend_fusion={"turn_floor": .8}).update(motion(-8.2), 0., guidance(12., lookahead=10.))
    assert opposite.raw_angle_deg == pytest.approx(12., abs=.01)              # S-bend: road already turns back
    straight = estimator(bend_fusion={"turn_floor": .8}).update(motion(-1.5), 0., guidance(-1., lookahead=10.))
    assert straight.raw_angle_deg == pytest.approx(-1., abs=.01)              # not turning: no floor


def test_measured_turn_uses_the_median_of_recent_observations():
    e = estimator(bend_fusion={"motion_median_window_s": 1.})
    yaws = [-19., -19., -6., -19., -19., -30., -19.]
    turns = [e.update(motion(y), k/16., guidance(-20.)) for k, y in enumerate(yaws)]
    assert all(t.raw_angle_deg == pytest.approx(measured_angle(-19.), abs=.01) for t in turns[2:])


def test_fusion_can_be_disabled():
    e = estimator(bend_fusion={"enabled": False})
    assert e.update(motion(-19.), 0., guidance(-20.)).raw_angle_deg == pytest.approx(-20., abs=.01)


def test_alternating_sources_do_not_swing_the_wheel():
    """Two frames in every six fall to -22 deg while the bend needs -60, as in the reported bend."""
    def run(**control):
        e = estimator(**control)
        angles = []
        for k in range(64):
            source, angle = (("visible_road_guidance", -22.) if k % 6 < 2 else ("motion_trend_guidance", -60.))
            angles.append(e.update(motion(-3.), k/16., guidance(angle, source=source)).angle_deg)
        return np.asarray(angles[24:])
    chased = run(bend_fusion={"enabled": False})
    calm = run(bend_fusion={"enabled": False}, target_median_window_s=.5, tracking_tau_s=.3, return_tau_s=.3)
    assert np.ptp(chased) > 8.
    assert np.ptp(calm) < .4*np.ptp(chased)
    assert np.sum(np.abs(np.diff(calm))) < .35*np.sum(np.abs(np.diff(chased)))


def test_sustained_turn_is_still_followed_to_its_full_angle():
    e = estimator(target_median_window_s=.5, tracking_tau_s=.3, return_tau_s=.3)
    angles = [e.update(motion(-3.), k/16., guidance(0. if k < 8 else -40.)).angle_deg for k in range(80)]
    assert angles[-1] == pytest.approx(-40., abs=1.)
    assert np.all(np.diff(angles[8:]) <= 1e-6)                   # no overshoot, no reversal
    assert np.max(np.abs(np.diff(angles))) <= 45./16.+1e-6       # rate limit kept


def test_configuration_is_validated():
    validate_steering_wheel({"steering_wheel": {"corridor_control": {
        "target_median_window_s": .5, "bend_fusion": {"enabled": True, "band_deg": 4.}}}})
    for bad in ({"target_median_window_s": 5.}, {"bend_fusion": {"enabled": 1}}, {"bend_fusion": {"band_deg": 0.}},
                {"bend_fusion": []}):
        with pytest.raises(ConfigError):
            validate_steering_wheel({"steering_wheel": {"corridor_control": bad}})


def test_wheel_unwinds_promptly_when_the_measured_turn_falls_but_not_on_a_dip_inside_the_bend():
    settings = dict(target_median_window_s=.5, tracking_tau_s=.3, return_tau_s=.06, return_median_window_s=.2,
                    return_requires_release=True, return_rate_limit_deg_s=120., return_acceleration_limit_deg_s2=960.,
                    bend_fusion={"motion_median_window_s": 1., "release_window_s": .25, "release_ratio": .85, "turn_floor": .8})

    def run(yaw_after, target_after, frames=40, **control):
        e = estimator(**{**settings, **control})
        angles = []
        for k in range(32+frames):
            inside = k < 32
            turn = e.update(motion(-10. if inside else yaw_after), k/16.,
                            guidance(-45. if inside else target_after, lookahead=10.))
            angles.append(turn.angle_deg)
        return np.asarray(angles)

    # Bend exit: the vehicle straightens and the road ahead is straight.
    quick = run(0., 0.)
    slow = run(0., 0., return_tau_s=.3, return_median_window_s=0., return_rate_limit_deg_s=45.,
               return_acceleration_limit_deg_s2=360., bend_fusion={"motion_median_window_s": 1., "turn_floor": .8})
    below = lambda a: next(k for k in range(32, len(a)) if abs(a[k]) < 10.)-32
    assert below(quick) <= 10 and below(quick) <= below(slow)-6          # at least 0.4 s earlier, within 0.6 s
    assert np.max(np.abs(np.diff(quick))) <= 120./16.+1e-6               # still rate limited
    # Still turning: the road reference collapses to zero for a while (as in the reported bends).
    held = run(-10., 0., frames=12)
    assert abs(held[-1]) > .7*abs(held[31])                              # the wheel stays in the bend


def test_without_a_measured_turn_a_falling_target_is_followed_quickly():
    e = estimator(tracking_tau_s=.3, return_tau_s=.06, return_requires_release=True,
                  return_rate_limit_deg_s=120., return_acceleration_limit_deg_s2=960.)
    for k in range(16):
        e.update(None, k/16., guidance(-40., lookahead=10.))
    angles = [e.update(None, (16+k)/16., guidance(0., lookahead=10.)).angle_deg for k in range(12)]
    assert abs(angles[-1]) < 6.


def test_a_dropout_of_the_yaw_estimate_inside_a_bend_is_not_taken_for_leaving_it():
    """云E29729_1 frame 9144: the yaw estimate reads 0 for a few frames while the road still bends."""
    e = estimator(target_median_window_s=.5, tracking_tau_s=.3, return_tau_s=.06, return_median_window_s=.2,
                  return_requires_release=True, return_rate_limit_deg_s=120., return_acceleration_limit_deg_s2=960.,
                  bend_fusion={"motion_median_window_s": 1., "release_window_s": .25, "release_ratio": .85, "turn_floor": .8})
    angles = []
    for k in range(48):
        yaw = 0. if 32 <= k < 38 else -10.                              # six frames of dropout
        angles.append(e.update(motion(yaw), k/16., guidance(-45., lookahead=10.)).angle_deg)
    assert min(abs(a) for a in angles[32:]) > .85*abs(angles[31])


ENTRY = dict(straight_zero_enabled=True, target_median_window_s=.5, tracking_tau_s=.30,
             bend_fusion={"enabled": True, "motion_median_window_s": 1., "turn_floor": .8,
                          "release_window_s": .25},
             entry={"enabled": True, "window_s": .2, "guard_s": .1})


def _drive(e, frames, start=0):
    """frames: (yaw deg/s or None for an unobserved frame, road angle deg). Returns suggestion per frame."""
    out = []
    for i, (yaw, road) in enumerate(frames, start):
        p = motion(math.nan, valid=False, motion_observation_status="missing") if yaw is None else motion(yaw)
        turn = e.update(p, i/16., guidance(road))
        out.append(turn.angle_deg if turn.valid else math.nan)
    return out


def test_measured_turn_building_up_starts_the_suggestion_while_the_road_preview_is_still_shallow():
    # 云E29415_1 frame 18704-18716: the vehicle already turns (about 12 deg at the wheel), the visible
    # road reference still asks for 5-9 deg, below the straight-zero threshold.
    frames = [(.3, 2.)]*16+[(3.4, 6.)]*8
    without = _drive(estimator(**{**ENTRY, "entry": {"enabled": False}}), frames)
    fast = _drive(estimator(**ENTRY), frames)
    assert max(abs(v) for v in without) < 1.
    assert fast[-1] > 7. and np.all(np.diff(fast) > -1e-9)
    assert np.max(np.abs(np.diff(fast))) <= 75./16.+1e-6


def test_entry_needs_three_consistent_observations_and_the_road_pointing_the_same_way():
    straight = [(.3, 2.)]*16
    # one or two deviating motion frames on a straight road
    assert max(abs(v) for v in _drive(estimator(**ENTRY), straight+[(3.4, 6.), (3.4, 6.), (.3, 2.)]*3)) < 1e-9
    # alternating sign
    assert max(abs(v) for v in _drive(estimator(**ENTRY), straight+[(3.4, 6.), (-3.4, 6.)]*6)) < 1e-9
    # the road reference points the other way: no entry on the measured turn alone
    assert max(abs(v) for v in _drive(estimator(**ENTRY), straight+[(3.4, -6.)]*8)) < 1e-9
    # a missing observation next to the rise (motion estimate struggling)
    assert max(abs(v) for v in _drive(estimator(**ENTRY), straight+[(3.4, 6.), (None, 6.)]*5)) < 1e-9


def test_entry_ends_once_the_suggestion_has_caught_up_and_does_not_overshoot():
    frames = [(.3, 2.)]*16+[(6., 30.)]*40      # the road asks for a little more than the measured 28 deg
    e = estimator(**ENTRY)
    values = _drive(e, frames)
    assert e.entering is None
    assert values[-1] == pytest.approx(30., abs=1.)
    assert max(values) <= 30.+1.


def test_rate_from_a_quick_return_is_braked_before_the_target_instead_of_swinging_past_it():
    # 云E29415_2 frame 14601-14612: a quick return at up to 120 deg/s followed by the normal profile
    # (180 deg/s2) used to carry the wheel 20 deg past the target.
    e = estimator(**ENTRY)
    e.update(motion(-12.), 0., guidance(-50.))
    e.trajectory.angle, e.trajectory.rate, e.trajectory.acceleration_limit = -42., 100., 960.
    e.filtered_target = -36.
    values = [e.update(motion(-9.5), i/16., guidance(-37.)).angle_deg for i in range(1, 12)]
    assert max(values) < -30.


def test_entry_options_are_validated():
    base = {"wheelbase_m": 2.7, "steering_ratio": 15.}
    validate_steering_wheel({"steering_wheel": {**base, "corridor_control": {"entry": {"enabled": True, "floor": .8}}}})
    with pytest.raises(ConfigError):
        validate_steering_wheel({"steering_wheel": {**base, "corridor_control": {"entry": {"enabled": True, "floor": 3.}}}})
