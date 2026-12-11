"""Causal moving-target range checks with known synthetic geometry.

Includes source outages, a biased depth spike, genuine closing/receding motion,
and recycled IDs. These are algorithm regressions, not real-world metre truth.
"""
import math
from dataclasses import replace

import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.perception.ranging import ObstacleRanger, _Estimate
from ruralav.types import Obstacle


def camera():
    return CameraModel(1280, 720, 900., 900., 640., 360., 0., 0., 1.5, True)


def ranger(cam, tau=.20, flow_coast=None):
    distance = {"reference_scale": 1., "height_fallback": False, "smoothing_tau_s": tau}
    if flow_coast is not None:
        distance["track_consistency"] = {"flow_coast_s": flow_coast}
    return ObstacleRanger(load_config(overrides={"obstacles": {"distance": distance}}), cam)


def target(cam, distance, jitter=0., track_id=1, lateral=0., cls="truck"):
    u, v = cam.ground_to_image([distance], [lateral])
    h, w = 900. * 2. / distance, 900. * 1.8 / distance
    return Obstacle(track_id, cls, .95,
                    (float(u[0] - w / 2), float(v[0] - h + jitter),
                     float(u[0] + w / 2), float(v[0] + jitter)))


@pytest.mark.parametrize("start,rate", [(45., -15.), (14., 8.), (30., 0.), (65., -4.)])
def test_motion_predictor_reduces_contact_jitter_without_masking_real_motion(start, rate):
    cam = camera()
    filtered, raw = ranger(cam), ranger(cam, 0.)
    truths, smooth, observed = [], [], []
    for i in range(48):
        t = i / 16.
        truth = start + rate * t
        if truth < 7.:
            break
        ob = target(cam, truth, 1.8 * (-1 if i % 2 else 1))
        other = replace(ob)
        filtered.update([ob], t)
        raw.update([other], t)
        truths.append(truth)
        smooth.append(ob.distance_m)
        observed.append(other.distance_m)
    error = np.array(smooth)[4:] - truths[4:]
    raw_error = np.array(observed)[4:] - truths[4:]
    assert np.sqrt(np.mean(error ** 2)) < .60 * np.sqrt(np.mean(raw_error ** 2))
    # A stable display must still track a truly moving vehicle within its
    # configured response interval, rather than freezing its first range.
    assert abs(np.mean(error)) < max(.45, .02 * start, .08 * abs(rate))
    assert abs(smooth[-1] - truths[-1]) < max(.8, .10 * truths[-1])


def test_source_change_does_not_bypass_outlier_suppression():
    cam, t = camera(), 0.
    r = ranger(cam)
    for i in range(8):
        ob = target(cam, 20.)
        r.update([ob], i / 16., np.full((720, 1280), 20., np.float32))
    assert ob.distance_source == "ground_depth_fused"
    # Hide the contact and replace it with a single biased depth observation;
    # its compatible observation target stays the same, while the source flips.
    spike = replace(ob, box=(ob.box[0], ob.box[1] - 60., ob.box[2], 360.))
    # Keep image association plausible without providing a valid contact.
    spike.box = (spike.box[0], 270., spike.box[2], 365.)
    r.update([spike], 8 / 16., np.full((720, 1280), 35., np.float32))
    assert spike.distance_source == "metric3d"
    assert spike.distance_m < 23.
    assert "突变" in spike.distance_note
    assert spike.distance_upper_m >= spike.distance_depth_m
    assert spike.distance_confidence < .45


@pytest.mark.parametrize("change", ["horizontal", "vertical", "size", "class", "gap", "clock"])
def test_recycled_id_or_new_time_segment_never_inherits_the_previous_range(change):
    cam = camera()
    r = ranger(cam)
    initial = target(cam, 25.)
    r.update([initial], 1.)
    new = target(cam, 10.)
    t = 1.0625
    if change == "horizontal":
        new.box = tuple(np.array(initial.box) + [240., 0., 240., 0.])
    elif change == "vertical":
        new.box = tuple(np.array(initial.box) + [0., 140., 0., 140.])
    elif change == "size":
        new = target(cam, 5.)
    elif change == "class":
        new = replace(initial, cls="person")
    elif change == "gap":
        new = replace(initial)
        t = 2.
    else:
        new = replace(initial)
        t = .5
    baseline = replace(new)
    r.update([new], t)
    ranger(cam).update([baseline], t)
    assert new.distance_m == pytest.approx(baseline.distance_m)


def test_vehicle_relabel_and_temporary_depth_outage_keep_contact_range_continuity():
    cam = camera()
    r = ranger(cam)
    for i in range(20):
        ob = target(cam, 24. - .3 * i, .9 * (-1 if i % 2 else 1),
                    cls="car" if i % 2 else "truck")
        depth = None if i % 2 else np.full((720, 1280), 24. - .3 * i, np.float32)
        r.update([ob], i / 16., depth)
        if i:
            assert abs(ob.distance_m - previous) < .85
        previous = ob.distance_m
    assert abs(ob.distance_m - 18.3) < .8


def test_surface_target_change_is_not_smoothed_as_the_old_contact():
    cam = camera()
    r = ranger(cam)
    ob = target(cam, 25.)
    r.update([ob], 0., np.full((720, 1280), 25., np.float32))
    near = Obstacle(1, "truck", .95, (400., 250., 920., 719.))
    depth = np.full((720, 1280), 5., np.float32)
    direct = replace(near)
    r.update([near], .0625, depth)
    ranger(cam).update([direct], .0625, depth)
    assert near.distance_target == "visible_surface"
    assert near.distance_m == pytest.approx(direct.distance_m)


def test_missing_observation_and_untracked_targets_never_get_prediction_only_distances():
    cam = camera()
    r = ranger(cam, flow_coast=0.)       # strict rule; the default bounded flow hold is tested separately
    ob = target(cam, 15.)
    r.update([ob], 0.)
    hidden = replace(ob, detection_source="optical_flow")
    r.update([hidden], .0625)
    assert not hidden.distance_valid and 1 not in r.hist
    unknown = target(cam, 40., track_id=None)
    direct = replace(unknown)
    r.update([unknown], .125)
    ranger(cam, flow_coast=0.).update([direct], .125)
    assert unknown.distance_m == pytest.approx(direct.distance_m)


@pytest.mark.parametrize("flat_box", [False, pytest.param(True, marks=pytest.mark.xfail(strict=True, reason=(
    "v0.22.0 known limitation: a detection box whose size stays fixed while the ground contact moves "
    "pins the track-consistent range to the box scale. Releasing the scale on such disagreement was "
    "tried (track_consistency.scale_bias_gate) and made the four development videos worse, so it is off; "
    "the per-frame filter (track_consistency.enabled: false) passes this case.")))])
def test_closing_then_stopping_and_receding_does_not_keep_extrapolating_closer(flat_box):
    cam = camera()
    r = ranger(cam)
    distances = np.r_[np.linspace(28., 15., 32), np.full(24, 15.), np.linspace(15., 24., 32)]
    values = []
    for i, distance in enumerate(distances):
        ob = target(cam, distance, .15 * (-1 if i % 2 else 1))
        if flat_box:
            # Fixed apparent body dimensions with a genuinely moving contact;
            # box scale alone must not suppress continuous ground observations.
            u, v = cam.ground_to_image([distance], [0.])
            ob.box = (float(u[0] - 35.), float(v[0] - 80.),
                      float(u[0] + 35.), float(v[0]))
        r.update([ob], i / 16.)
        values.append(ob.distance_m)
    assert min(values[36:56]) > 14.
    assert max(abs(np.array(values[40:56]) - 15.)) < .7
    assert abs(values[-1] - distances[-1]) < .8
    assert np.mean(np.diff(values[-16:])) > .15


@pytest.mark.parametrize("spike,spike_std", [(80., 6.4), (2., .3), (80., 80.)])
def test_extreme_single_sample_cannot_rewrite_the_motion_prediction(spike, spike_std):
    r = ranger(camera())
    values = []
    ob = Obstacle(1, "car", .95, (500., 200., 600., 350.))
    for i, raw in enumerate([20.] * 16 + [spike] + [20.] * 8):
        std = spike_std if i == 16 else 1.6
        estimate = _Estimate(np.array([raw, 0.]), std, "metric3d", "synthetic")
        xy = r._filter_current(ob, estimate, i / 16.)
        values.append(float(np.linalg.norm(xy)))
    assert abs(values[16] - 20.) < 1.5
    assert max(abs(np.array(values[17:]) - 20.)) < 1.5
    assert abs(values[-1] - 20.) < .6


def test_out_of_range_spike_keeps_original_history_deadline_without_publishing_it():
    cam = camera()
    r = ranger(cam)
    ob = target(cam, 60.)
    r.update([ob], 0.)
    old_t = r.hist[1].t
    # Current ground measurement is beyond the configured 100 m range.
    spike = target(cam, 125.)
    r.update([spike], .0625)
    assert not spike.distance_valid and spike.distance_status == "beyond_range"
    assert r.hist[1].t == old_t
    current = target(cam, 62.)
    r.update([current], .125)
    assert 60. < current.distance_m < 62.
    assert r.hist[1].samples == 2
    r.update([spike], 1.)
    assert not spike.distance_valid and 1 not in r.hist



def test_fixed_size_box_with_moving_contact_is_followed_by_the_per_frame_filter():
    """The case the track-consistent range cannot follow (see the xfail above) still works when it is disabled."""
    cam = camera()
    r = ObstacleRanger(load_config(overrides={"obstacles": {"distance": {
        "reference_scale": 1., "track_consistency": {"enabled": False}}}}), cam)
    distances = np.r_[np.linspace(28., 15., 32), np.full(24, 15.), np.linspace(15., 24., 32)]
    values = []
    for i, distance in enumerate(distances):
        ob = target(cam, distance, .15 * (-1 if i % 2 else 1))
        u, v = cam.ground_to_image([distance], [0.])
        ob.box = (float(u[0] - 35.), float(v[0] - 80.), float(u[0] + 35.), float(v[0]))
        r.update([ob], i / 16.)
        values.append(ob.distance_m)
    assert min(values[36:56]) > 14. and abs(values[-1] - distances[-1]) < .8
