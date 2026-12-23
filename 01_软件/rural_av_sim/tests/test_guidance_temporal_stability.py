"""Causal road smoothing and measured, age-bounded wiper transport."""
from dataclasses import replace

import cv2
import numpy as np
import pytest

from ruralav.planning.road_guidance import VisibleRoadGuidance
from test_road_guidance import scene, warm, assert_supported_polygon


def obscured(road, camera, transform=None, extra_hole=False):
    mask = road.support_mask.copy()
    if transform is not None:
        mask = cv2.warpPerspective(mask, transform, (camera.width, camera.height), flags=cv2.INTER_NEAREST)
    wiper = np.zeros_like(mask)
    # A foreground wiper crossing the whole road must not be misinterpreted
    # as a newly observed road gap. No current road is claimed underneath it.
    wiper[440:451] = 1
    mask[wiper > 0] = 0
    if extra_hole:
        mask[420:426] = 0
    return replace(road, status="fail", support_mask=mask), wiper


@pytest.mark.parametrize("sign", [-1., 0., 1.])
def test_fresh_straight_and_bends_keep_current_supported_geometry(sign):
    cfg, camera, road = scene(sign)
    result = warm(VisibleRoadGuidance(cfg, camera), road)
    assert result.valid and result.observation_age_s == 0.
    assert result.source == "visible_road_guidance"
    assert_supported_polygon(result, road.support_mask)
    if sign:
        assert result.target_y_m*sign > 0.
    else:
        assert result.target_y_m == 0.


def test_small_framewise_fit_jitter_is_smoothed_inside_current_pavement():
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["max_lateral_adjustment_m"] = 0.
    filtered = VisibleRoadGuidance(cfg, camera)
    raw_cfg = {"road_guidance": {**cfg["road_guidance"], "geometry_tau_s": 0.}}
    raw = VisibleRoadGuidance(raw_cfg, camera)
    actual, baseline, smoothed = [], [], []
    for index in range(32):
        points = road.ref_ground.copy()
        points[:, 1] += .2 if index % 2 else -.2
        current = replace(road, ref_ground=points)
        result = filtered.update(current, index/16., 8.)
        unfiltered = raw.update(current, index/16., 8.)
        if result.valid and index >= 8:
            actual.append(result.target_y_m)
            baseline.append(unfiltered.target_y_m)
            smoothed.append(result.temporally_smoothed)
            assert_supported_polygon(result, current.support_mask)
    assert all(smoothed)
    assert np.std(actual) < .4*np.std(baseline)


def test_smoothing_cannot_drag_a_new_bend_in_the_old_direction():
    cfg, camera, old = scene(1.)
    _, _, new = scene(-1.)
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, old).valid
    result = estimator.update(new, 3./16., 8.)
    assert result.target_y_m < 0.
    assert not result.temporally_smoothed
    if result.valid:
        assert_supported_polygon(result, new.support_mask)


@pytest.mark.parametrize("sign", [-1., 0., 1.])
def test_wiper_transport_has_fixed_observation_age_and_expires(sign):
    cfg, camera, road = scene(sign)
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, road).valid
    hidden, wiper = obscured(road, camera)
    first = estimator.update(hidden, 3./16., 8., wiper, np.eye(3))
    second = estimator.update(hidden, 4./16., 8., wiper, np.eye(3))
    expired = estimator.update(hidden, 5./16., 8., wiper, np.eye(3))
    assert first.valid and second.valid
    assert first.source == second.source == "wiper_road_guidance"
    assert first.observation_age_s == pytest.approx(1./16.)
    assert second.observation_age_s == pytest.approx(2./16.)
    assert not expired.valid and expired.polygon_px is None
    # A bridge cannot restart itself after its original observation expired.
    assert not estimator.update(hidden, 6./16., 8., wiper, np.eye(3)).valid


def test_wiper_needs_measured_transport_and_cannot_cover_an_unrelated_gap():
    cfg, camera, road = scene()
    for mode in ("missing_transform", "real_gap", "unrelated_wiper"):
        estimator = VisibleRoadGuidance(cfg, camera)
        assert warm(estimator, road).valid
        hidden, wiper = obscured(road, camera, extra_hole=mode == "real_gap")
        if mode == "unrelated_wiper":
            wiper[:] = 0
            wiper[:20] = 1
        matrix = None if mode == "missing_transform" else np.eye(3)
        result = estimator.update(hidden, 3./16., 8., wiper, matrix)
        assert not result.valid and result.polygon_px is None


def test_confirmed_road_recovers_immediately_after_a_short_wiper_pass():
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, road).valid
    hidden, wiper = obscured(road, camera)
    assert estimator.update(hidden, 3./16., 8., wiper, np.eye(3)).valid
    assert estimator.update(hidden, 4./16., 8., wiper, np.eye(3)).valid
    recovered = estimator.update(road, 5./16., 8., transform=np.eye(3))
    assert recovered.valid and recovered.source == "visible_road_guidance"
    assert recovered.observation_age_s == 0.
    assert_supported_polygon(recovered, road.support_mask)


def test_new_opposite_road_after_wiper_requires_its_own_confirmation():
    cfg, camera, road = scene(1.)
    _, _, opposite = scene(-1.)
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, road).valid
    hidden, wiper = obscured(road, camera)
    assert estimator.update(hidden, 3./16., 8., wiper, np.eye(3)).valid
    result = estimator.update(opposite, 4./16., 8., transform=np.eye(3))
    assert not result.valid
    assert result.target_y_m < 0.


def test_backward_time_or_stop_cannot_reuse_wiper_anchor():
    cfg, camera, road = scene()
    for timestamp, speed in ((.05, 8.), (3./16., 0.)):
        estimator = VisibleRoadGuidance(cfg, camera)
        assert warm(estimator, road).valid
        hidden, wiper = obscured(road, camera)
        result = estimator.update(hidden, timestamp, speed, wiper, np.eye(3))
        assert not result.valid and result.polygon_px is None


def test_wiper_bridge_follows_current_measured_ground_translation():
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    anchor = warm(estimator, road)
    ground = np.array([[5., -2.], [5., 3.], [20., -2.], [20., 3.]])
    before = np.column_stack(camera.ground_to_image(*ground.T))
    shifted = ground + [-.25, 0.]
    after = np.column_stack(camera.ground_to_image(*shifted.T))
    transform = cv2.getPerspectiveTransform(before.astype(np.float32), after.astype(np.float32))
    hidden, wiper = obscured(road, camera, transform)
    result = estimator.update(hidden, 3./16., 8., wiper, transform)
    assert result.valid and result.source == "wiper_road_guidance"
    assert result.center_ground[:, 0] == pytest.approx(anchor.center_ground[:, 0]-.25, abs=1e-4)
    assert result.center_ground[:, 1] == pytest.approx(anchor.center_ground[:, 1], abs=1e-4)


def test_mutating_live_horizon_does_not_rewrite_the_previous_projection():
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    anchor = warm(estimator, road)
    prior_pixels = np.column_stack(camera.ground_to_image(*anchor.center_ground.T))
    camera.pitch += .001
    expected = np.column_stack(camera.image_to_ground(*prior_pixels.T))
    hidden, wiper = obscured(road, camera)
    result = estimator.update(hidden, 3./16., 8., wiper.astype(bool), np.eye(3))
    assert result.valid and result.source == "wiper_road_guidance"
    assert result.center_ground == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("matrix", [np.zeros((3, 3)), np.full((3, 3), np.nan), np.eye(2)])
def test_invalid_ground_transform_does_not_resurrect_old_geometry(matrix):
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, road).valid
    hidden, wiper = obscured(road, camera)
    assert not estimator.update(hidden, 3./16., 8., wiper, matrix).valid
    # A later one-frame transform cannot repair the unmeasured missing step.
    assert not estimator.update(hidden, 4./16., 8., wiper, np.eye(3)).valid


def test_visible_independent_section_survives_without_a_wiper_transform():
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, road).valid
    hidden, wiper = obscured(road, camera)
    current = replace(hidden, status="ok")
    result = estimator.update(current, 3./16., 8., wiper)
    assert result.valid and result.source == "visible_road_guidance"
    assert result.observation_age_s == 0.
    assert_supported_polygon(result, current.support_mask)


def test_an_almost_fully_hidden_band_cannot_be_called_current_road_tracking():
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, road).valid
    wiper = np.zeros_like(road.support_mask)
    wiper[300:451] = 1
    mask = road.support_mask.copy()
    mask[wiper > 0] = 0
    result = estimator.update(replace(road, status="fail", support_mask=mask),
                              3./16., 8., wiper, np.eye(3))
    assert not result.valid and result.polygon_px is None


def test_short_wiper_pass_keeps_band_length_without_refreshing_the_old_anchor():
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    anchor = warm(estimator, road)
    wiper = np.zeros_like(road.support_mask)
    wiper[370:381] = 1
    mask = road.support_mask.copy()
    mask[wiper > 0] = 0
    current = replace(road, support_mask=mask)
    first = estimator.update(current, 3./16., 8., wiper, np.eye(3))
    second = estimator.update(current, 4./16., 8., wiper, np.eye(3))
    expired = estimator.update(current, 5./16., 8., wiper, np.eye(3))
    assert first.valid and first.source == "wiper_road_guidance"
    assert second.valid and second.source == "wiper_road_guidance"
    assert first.distance_m == pytest.approx(anchor.distance_m)
    assert second.observation_age_s == pytest.approx(2./16.)
    assert expired.valid and expired.source == "visible_road_guidance"
    assert expired.distance_m < .8*anchor.distance_m
    assert_supported_polygon(expired, mask)


def ranged_reference(road, near, far):
    xx = np.linspace(near, far, 251)
    points = np.column_stack((xx, np.interp(xx, road.ref_ground[:, 0], road.ref_ground[:, 1])))
    return replace(road, ref_ground=points)


def test_alternating_near_range_expands_gradually_and_contracts_immediately():
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["min_visible_height_ratio"] = .01
    estimator = VisibleRoadGuidance(cfg, camera)
    distant = ranged_reference(road, 14., 25.)
    assert warm(estimator, distant).valid
    starts = []
    for index in range(3, 19):
        current = road if index % 2 else distant
        result = estimator.update(current, index/16., 8.)
        assert result.valid
        starts.append(result.center_ground[0, 0])
        assert result.center_ground[0, 0] >= current.ref_ground[0, 0]-1e-6
        assert result.center_ground[-1, 0] <= current.ref_ground[-1, 0]+1e-6
        assert_supported_polygon(result, current.support_mask)
        if current is distant:
            assert result.center_ground[0, 0] == pytest.approx(14., abs=.02)
        else:
            assert 11.5 < result.center_ground[0, 0] < 14.
    assert np.ptp(starts) < 2.5, "raw 9m near-end alternation must not survive"
    # Sustained new support eventually becomes visible; it is not capped at
    # the formerly distant start forever.
    for index in range(19, 43):
        result = estimator.update(road, index/16., 8.)
    assert result.valid and result.center_ground[0, 0] < 5.1


def test_far_range_loss_is_immediate_but_reexpansion_is_gradual():
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["min_visible_height_ratio"] = .01
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, road).valid
    shorter = ranged_reference(road, 5., 18.)
    lost = estimator.update(shorter, 3./16., 8.)
    assert lost.valid and lost.center_ground[-1, 0] <= 18.+1e-6
    expanded = estimator.update(road, 4./16., 8.)
    assert expanded.valid and 18. < expanded.center_ground[-1, 0] < 20.
    assert_supported_polygon(expanded, road.support_mask)
    lost_again = estimator.update(shorter, 5./16., 8.)
    assert lost_again.valid and lost_again.center_ground[-1, 0] <= 18.+1e-6


def test_nonoverlapping_new_supported_range_is_not_clipped_to_old_fragment():
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["min_visible_height_ratio"] = .01
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, ranged_reference(road, 18., 25.)).valid
    current = ranged_reference(road, 5., 13.)
    result = estimator.update(current, 3./16., 8.)
    assert result.valid
    assert result.center_ground[0, 0] == pytest.approx(5.)
    assert result.center_ground[-1, 0] == pytest.approx(13.)


def test_endpoint_height_failure_falls_back_to_the_current_complete_segment():
    cfg, camera, road = scene(0.)
    cfg["road_guidance"]["min_visible_height_ratio"] = .01
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, ranged_reference(road, 15., 25.)).valid
    # Simulate a current visibility requirement that the clipped far segment
    # cannot meet, while this frame's full near segment clearly can.
    cfg["road_guidance"]["min_visible_height_ratio"] = .08
    result = estimator.update(road, 3./16., 8.)
    assert result.valid and result.center_ground[0, 0] == pytest.approx(5.)
    assert_supported_polygon(result, road.support_mask)


@pytest.mark.parametrize("missing_frames", [1, 2])
def test_short_missing_road_recovers_from_current_evidence_without_rewaiting(missing_frames):
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, road).valid
    for index in range(3, 3+missing_frames):
        absent = estimator.update(replace(road, status="fail"), index/16., 8.)
        assert not absent.valid and absent.polygon_px is None
    result = estimator.update(road, (3+missing_frames)/16., 8.)
    assert result.valid and result.source == "visible_road_guidance"
    assert result.observation_age_s == 0.
    assert_supported_polygon(result, road.support_mask)


def test_recovery_qualification_expires_without_extending_missing_road():
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, road).valid
    for index in range(3, 6):
        absent = estimator.update(replace(road, status="fail"), index/16., 8.)
        assert not absent.valid and absent.polygon_px is None
    assert not estimator.update(road, 6./16., 8.).valid
    assert not estimator.update(road, 7./16., 8.).valid
    assert estimator.update(road, 8./16., 8.).valid


@pytest.mark.parametrize("speed", [0., float("nan")])
def test_stopped_or_bad_speed_clears_short_recovery_qualification(speed):
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, road).valid
    assert not estimator.update(road, 3./16., speed).valid
    assert not estimator.update(road, 4./16., 8.).valid
    assert not estimator.update(road, 5./16., 8.).valid
    assert estimator.update(road, 6./16., 8.).valid


def test_time_reversal_clears_short_recovery_qualification():
    cfg, camera, road = scene()
    estimator = VisibleRoadGuidance(cfg, camera)
    assert warm(estimator, road).valid
    assert not estimator.update(replace(road, status="fail"), .01, 8.).valid
    assert not estimator.update(road, .0725, 8.).valid
    assert not estimator.update(road, .135, 8.).valid
    assert estimator.update(road, .1975, 8.).valid


def test_observed_road_accepts_jitter_but_not_a_real_break_in_slow_analysis():
    cfg, camera, road = scene(0.)
    estimator = VisibleRoadGuidance(cfg, camera)
    samples = [estimator.update(road, stamp, 8.) for stamp in (0., .228, .456, .576, .866, 1.094)]
    assert [bool(x.valid) for x in samples] == [False, False, True, True, True, True]
    assert not estimator.update(road, 1.8, 8.).valid
