import math

import numpy as np
import pytest

from ruralav.planning.shadow_mpc import LateralMPC
from tools.replay_carla_shadow import capture_time, lane_points, light_summary


def curve(sign=1.):
    x = np.arange(5., 10.01, .25)
    return np.column_stack((x, sign*.01*x*x))


def test_bicycle_tracks_constant_curvature_and_respects_control_limits():
    model = LateralMPC(wheelbase_m=2.86, max_angle_deg=12., max_rate_deg_s=40.)
    # In the small-angle bicycle y(x)=delta*x^2/(2*wheelbase).
    turn = math.degrees(.02*2.86)
    assert model.suggest(curve(0.), 2.5, 0., .2) == pytest.approx(0., abs=1e-6)
    assert model.suggest(curve(), 2.5, turn, .2) == pytest.approx(turn, abs=.08)
    assert model.suggest(curve(-1.), 2.5, -turn, .2) == pytest.approx(-turn, abs=.08)
    assert 0 < model.suggest(curve(4.), 2.5, 0., .05) <= 2.00001
    assert 10 < model.suggest(curve(5.), 2.5, 11., .2) <= 12.00001


@pytest.mark.parametrize("speed,angle,dt", [(0., 0., .2), (2., None, .2), (2., 0., .6),
                                             (2., 0., 0.), (float("nan"), 0., .2), (2., 40., .2)])
def test_inadequate_feedback_gives_no_suggestion(speed, angle, dt):
    assert LateralMPC(2.86).suggest(curve(), speed, angle, dt) is None


def test_invalid_path_has_no_suggestion():
    controller = LateralMPC(2.86)
    assert controller.suggest(curve()[::-1], 2., 0., .2) is None
    invalid = curve()
    invalid[0, 1] = np.nan
    assert controller.suggest(invalid, 2., 0., .2) is None
    assert controller.suggest([], 2., 0., .2) is None


def test_lane_right_positive_camera_coordinates_are_converted_to_left_positive_rear_axle():
    lane = dict(valid=True, offset_m=.2, slope=.1, quadratic=0., extent_m=9.)
    frame = dict(lane=lane, guidance_valid=True, guidance_target_x_m=7., guidance_target_y_m=-.9,
                 steering_corridor_source="painted_lane", steering_valid=True, state="CRUISE",
                 engaged=True, playing=True, guidance_age_s=0., guidance_anchored=True,
                 guidance_pavement_unverified=False)
    path = lane_points(frame, 3.)
    np.testing.assert_allclose(path[[0, -1]], [[5.25, -.425], [10., -.9]])
    for key, value in (("state", "WAIT"), ("guidance_age_s", .3), ("steering_valid", False),
                       ("guidance_target_y_m", .9), ("guidance_pavement_unverified", True),
                       ("steering_corridor_source", "motion_trend_guidance")):
        assert lane_points(dict(frame, **{key: value}), 3.) is None
    for key in ("offset_m", "slope", "quadratic", "extent_m"):
        assert lane_points(dict(frame, lane=dict(lane, **{key: None})), 3.) is None
    assert lane_points({"lane": lane}, 3.) is None


def test_missing_camera_observation_interrupts_both_readers(tmp_path, monkeypatch):
    import io
    from tools import replay_carla_shadow as replay
    readers = []

    class Reader:
        def __init__(self, *_):
            self.resets = 0
            readers.append(self)

        def reset(self):
            self.resets += 1

    monkeypatch.setattr(replay, "TrafficLightRecognizer", Reader)
    row = dict(wall=1., received_age_ms=0, gui_ms=0, signal=None)
    observations, skipped, _ = replay.replay_lights([row], tmp_path, [dict(wall_time=1., frame=1)], io.StringIO())
    assert skipped == 1 and observations == [[], []]
    assert [r.resets for r in readers] == [1, 1]


def test_score_only_lamp_truth_treats_initial_green_and_red_separately():
    truth = [dict(wall=t, state=s) for t, s in [(0, "Green"), (1, "Red"), (5, "Green"), (8, "Green")]]
    scores = light_summary([(0., "green"), (2., "green"), (5.7, "red"), (6.2, "green"),
                            (7., "yellow"), (9., "green")], truth)
    assert scores["red_as_green"] == 1
    assert scores["first_green_s"] == pytest.approx(1.2)
    assert scores["after_1s"] == {"green": 1, "yellow": 1}
    assert light_summary([(1., "red")], truth[:2])["first_green_s"] is None
    assert capture_time(dict(wall=10., received_age_ms=230., gui_ms=20., latency_ms=225.)) == 9.75
