"""Occlusion recovery must preserve evidence, identity, and bounded lifetime."""
import csv
import math
from types import SimpleNamespace

import torch
import cv2
import numpy as np
import pytest

from ruralav.config import load_config
from ruralav.geometry.camera import CameraModel
from ruralav.perception.obstacles import ObstacleDetector, assign_zones
from ruralav.perception.occlusion import ShortOcclusionTracker
from ruralav.perception.ranging import GroundContactRanger, ObstacleRanger
from ruralav.types import FrameResult, Obstacle, RoadGeometry, SteeringOutput


def fake_detector(monkeypatch, observations):
    from ultralytics.engine.results import Boxes

    class Model:
        names = {0: "bus", 1: "car", 2: "person", 3: "truck"}
        ckpt_path = "test-model"

        def __init__(self, *args):
            self.calls = []

        def predict(self, image, **kwargs):
            self.calls.append(kwargs)
            rows = observations.pop(0)
            boxes = Boxes(torch.tensor(rows, dtype=torch.float32).reshape(-1, 6), image.shape[:2])
            return [SimpleNamespace(boxes=boxes)]

    monkeypatch.setattr("ultralytics.YOLO", Model)
    return ObstacleDetector(load_config(), "cpu")


def test_weak_new_bus_requires_repeated_evidence_and_retains_model_score(monkeypatch):
    row = [20, 20, 100, 80, .22, 0]
    detector = fake_detector(monkeypatch, [[row] for _ in range(5)])
    blank = np.zeros((120, 160, 3), np.uint8)
    results = [detector.detect(blank, i / 16) for i in range(5)]
    assert all(not obs for obs in results[:3])
    bus = results[3][0]
    assert bus.cls == "bus" and bus.score == pytest.approx(.22)
    assert results[4][0].track_id == bus.track_id
    assert all(len(obs) <= 1 for obs in results)
    assert len(detector.model.calls) == 5  # one network pass per frame
    assert detector.model.calls[0].get("quantize", detector.model.calls[0].get("half")) in (32, False)
    assert detector.model.calls[0]["conf"] == .1


def test_low_score_match_keeps_established_id_but_not_ttc(monkeypatch):
    observations = [[[20, 20, 100, 80, score, 0]] for score in (.85, .15, .12, .8)]
    detector = fake_detector(monkeypatch, observations)
    image = np.zeros((120, 160, 3), np.uint8)
    results = [detector.detect(image, i / 16)[0] for i in range(4)]
    assert len({ob.track_id for ob in results}) == 1
    assert results[1].score == pytest.approx(.15)
    assert all(math.isinf(ob.ttc_s) for ob in results)


def test_one_frame_weak_false_alarm_is_never_displayed_and_empty_frames_advance(monkeypatch):
    detector = fake_detector(monkeypatch, [[], [[20, 20, 100, 80, .23, 0]], [], [], []])
    image = np.zeros((120, 160, 3), np.uint8)
    assert all(not detector.detect(image, i / 16) for i in range(5))
    assert detector.tracker.frame_id == 5
    detector.reset()
    assert detector.tracker.frame_id == 0 and not detector.weak.previous
    assert detector.recovery.previous is None and not detector.hist


def test_intermittent_weak_bus_can_be_confirmed_in_a_short_window(monkeypatch):
    scores = [.23, .22, .12, .24, .25, .13]
    detector = fake_detector(monkeypatch, [[[20, 20, 100, 80, score, 0]] for score in scores])
    image = np.zeros((120, 160, 3), np.uint8)
    results = [detector.detect(image, i / 16) for i in range(len(scores))]
    assert not results[0] and not results[1] and not results[2]
    assert len(results[4]) == len(results[5]) == 1
    assert results[4][0].track_id == results[5][0].track_id
    assert results[5][0].score == pytest.approx(.13)


def test_confirmed_weak_track_survives_a_later_window_of_lower_scores(monkeypatch):
    scores = [.23, .22, .24, .23, .12, .13, .14, .15, .2]
    detector = fake_detector(monkeypatch, [[[20, 20, 100, 80, score, 0]] for score in scores])
    image = np.zeros((120, 160, 3), np.uint8)
    results = [detector.detect(image, i / 16) for i in range(len(scores))]
    assert all(len(obs) == 1 for obs in results[3:])
    assert len({obs[0].track_id for obs in results[3:]}) == 1
    assert [obs[0].score for obs in results[3:]] == pytest.approx(scores[3:])


def test_a_visible_fragment_cannot_steal_confirmed_whole_body_history(monkeypatch):
    full = [20, 20, 120, 100, .23, 0]
    fragment = [20, 20, 120, 65, .12, 0]
    short = [20, 20, 120, 70, .22, 0]
    observations = [[full], [full], [full, fragment], [short], [short], [short]]
    detector = fake_detector(monkeypatch, observations)
    image = np.zeros((120, 160, 3), np.uint8)
    results = [detector.detect(image, i / 16) for i in range(6)]
    assert all(len(obs) == 1 for obs in results[3:])
    assert len({obs[0].track_id for obs in results[3:]}) == 1


def test_a_new_fragment_cannot_reset_pending_multi_frame_confirmation(monkeypatch):
    full = [20, 20, 120, 100, .23, 0]
    fragment = [20, 20, 120, 65, .12, 0]
    short = [20, 20, 120, 70, .22, 0]
    detector = fake_detector(monkeypatch, [[full], [full, fragment], [short], [short], [short]])
    image = np.zeros((120, 160, 3), np.uint8)
    results = [detector.detect(image, i / 16) for i in range(5)]
    assert not results[0] and not results[1] and not results[2]
    assert len(results[3]) == len(results[4]) == 1
    assert results[3][0].track_id == results[4][0].track_id


def test_ambiguous_bus_truck_is_only_one_obstacle(monkeypatch):
    detector = fake_detector(monkeypatch, [[[20, 20, 100, 80, .85, 0], [21, 21, 101, 81, .82, 3]]])
    result = detector.detect(np.zeros((120, 160, 3), np.uint8), 0.)
    assert len(result) == 1 and result[0].cls == "bus"


def textured_frame(dx=0):
    base = np.zeros((120, 180, 3), np.uint8)
    texture = np.random.default_rng(152).integers(40, 230, (60, 90, 3), dtype=np.uint8)
    base[25:85, 30 + dx:120 + dx] = texture
    return base


def test_current_optical_flow_moves_box_and_expires_from_last_detection():
    recovery = ShortOcclusionTracker(hold_s=.2, width=180)
    bus = Obstacle(7, "bus", .8, (28., 23., 122., 87.))
    assert recovery.update(textured_frame(), 0., [bus]) == [bus]
    for i in range(1, 4):
        result = recovery.update(textured_frame(3 * i), i / 16, [])
        assert len(result) == 1
        held = result[0]
        assert held.track_id == 7 and held.detection_source == "optical_flow"
        assert held.box[0] == pytest.approx(28 + 3 * i, abs=.7)
        assert held.observation_age_s == pytest.approx(i / 16)
        assert math.isinf(held.ttc_s) and not held.distance_valid
    assert not recovery.update(textured_frame(12), .25, [])


def test_lost_texture_and_seek_do_not_leave_a_ghost_box():
    recovery = ShortOcclusionTracker()
    bus = Obstacle(7, "bus", .8, (28., 23., 122., 87.))
    recovery.update(textured_frame(), 1., [bus])
    assert not recovery.update(np.zeros((120, 180, 3), np.uint8), 1.0625, [])
    recovery.update(textured_frame(), 2., [bus])
    assert not recovery.update(textured_frame(), 0., [])
    assert not recovery.tracks


def test_reacquisition_does_not_duplicate_an_old_flow_track():
    recovery = ShortOcclusionTracker()
    recovery.update(textured_frame(), 0., [Obstacle(7, "bus", .8, (28., 23., 122., 87.))])
    current = Obstacle(9, "truck", .8, (31., 23., 125., 87.))
    result = recovery.update(textured_frame(3), .0625, [current])
    assert result == [current] and set(recovery.tracks) == {9}


@pytest.mark.parametrize("ranger_cls", [GroundContactRanger, ObstacleRanger])
def test_flow_box_cannot_reuse_a_distance_or_create_new_metric_observation(ranger_cls):
    cam = CameraModel(1280, 720, 900., 900., 640., 360., math.radians(8), 0., 1.5, True)
    # flow_coast_s = 0 keeps the strict rule: no detector observation, no distance.
    ranger = ranger_cls(load_config(overrides={"obstacles": {"distance": {
        "track_consistency": {"flow_coast_s": 0.}}}}), cam)
    observed = Obstacle(7, "bus", .8, (500., 280., 650., 550.))
    ranger.update([observed], 0.)
    assert observed.distance_valid
    held = Obstacle(7, "bus", .8, observed.box, detection_source="optical_flow", observation_age_s=.0625)
    depth = np.full((720, 1280), 10., np.float32)
    if ranger_cls is ObstacleRanger:
        ranger.update([held], .0625, depth)
    else:
        ranger.update([held], .0625)
    assert not held.distance_valid and "遮挡补跟" in held.distance_note
    assert held.track_id not in ranger.hist
    assert math.isnan(held.x_m) and math.isnan(held.y_m)


def test_flow_followed_box_keeps_a_labelled_track_distance_for_a_bounded_time():
    """Default: a box followed by optical flow between detections shows the target's own
    continued range, marked as predicted, and loses it once the hold limit has passed."""
    cam = CameraModel(1280, 720, 900., 900., 640., 360., math.radians(8), 0., 1.5, True)
    ranger = ObstacleRanger(load_config(), cam)
    limit = ranger.consistency.flow_coast_s
    assert limit > 0 and ranger.consistency.coast_s == 0.
    observed = Obstacle(7, "bus", .8, (500., 280., 650., 550.))
    for i in range(3):
        ranger.update([observed], i*.0625)
    assert observed.distance_valid
    measured = observed.distance_m
    t = 2*.0625
    last = None
    while t < 2*.0625+limit-.07:
        t += .0625
        held = Obstacle(7, "bus", .8, observed.box, detection_source="optical_flow", observation_age_s=t)
        ranger.update([held], t)
        assert held.distance_valid and held.distance_source == "track_predicted"
        assert held.distance_estimated and held.distance_status == "low"
        assert held.distance_m == pytest.approx(measured, rel=.15)
        last = held
    assert last is not None
    late = Obstacle(7, "bus", .8, observed.box, detection_source="optical_flow")
    ranger.update([late], 2*.0625+limit+.2)
    assert not late.distance_valid


def test_flow_box_does_not_fill_calibrated_planning_coordinates():
    cam = CameraModel(1280, 720, 900., 900., 640., 360., math.radians(8), 0., 1.5, True)
    held = Obstacle(7, "bus", .8, (500., 280., 650., 550.), detection_source="optical_flow")
    assign_zones([held], None, cam.horizon_v(), 720, .3, .55, cam)
    assert math.isnan(held.x_m) and math.isnan(held.y_m)


def test_export_distinguishes_flow_from_detector(tmp_path):
    from ruralav.export import ObstacleCSV

    held = Obstacle(7, "bus", .8, (20., 20., 100., 80.), detection_source="optical_flow",
                    observation_age_s=.125)
    writer = ObstacleCSV(tmp_path / "obstacles.csv")
    writer.write(FrameResult(2, .125, RoadGeometry(), SteeringOutput(), [held]))
    writer.close()
    with (tmp_path / "obstacles.csv").open(encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["detection_source"] == "optical_flow" and float(row["observation_age_s"]) == .125
    assert row["distance_m"] == "" and row["ttc_s"] == ""
