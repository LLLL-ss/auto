"""Weak boxes can locate the upper red pair, never a release colour."""
import cv2
import numpy as np
import pytest

from ruralav.config import PROJECT_ROOT
from ruralav.perception.traffic_light import TrafficLightRecognizer, classify_lamp
from ruralav.types import Obstacle


def stack(green=False):
    image = np.full((480, 640, 3), 100, np.uint8)
    for x in (299, 322):
        image[189, x] = (60, 120, 150)
        image[190:196, x] = 15
        image[196, x] = (38, 102, 125)
        if green:
            image[194:196, x] = (170, 252, 210)
        else:
            image[190:192, x] = (76, 172, 251)
    return image


def weak(score=.134, x=298):
    return Obstacle(None, "traffic light", score, (x, 189., x+3., 197.))


def test_only_red_can_be_seeded_by_a_weak_box_and_recovery_needs_current_pairs():
    reader = TrafficLightRecognizer({}, 640, 480)
    for i in range(4):
        s = reader.update(stack(), [weak()] if i == 0 else [], i*.28)
        assert s.raw_state == "red"
        assert (s.state == "red") == (i == 3)
    assert reader.sim_red_pending
    for i in range(4, 8):
        s = reader.update(stack(True), [], i*.28)
        assert (s.state == "green") == (i == 7)


def test_slow_compact_pair_releases_red_after_four_current_frames():
    image = np.full((480, 640, 3), 110, np.uint8)
    for x in (290, 313):
        image[190:198, x] = (60, 126, 140)
        image[191:195, x] = (18, 25, 25)
        image[195:197, x] = (164, 250, 210)
    reader = TrafficLightRecognizer({}, 640, 480)
    reader.state = "red"
    reader.sim_red_pending = True
    reader.sim_red_heads = (0., ((290.5, 192.), (313.5, 192.)))
    reader.seen_t = reader.last_t = 0.
    states = [reader.update(image, [], i * .355).state for i in range(1, 5)]
    assert states[-1] == "green"
    assert not reader.sim_red_pending


@pytest.mark.parametrize("defect", ["no_anchor", "too_weak", "lateral", "single", "divider",
                                     "missing_cap", "missing_foot", "green", "amber", "turn", "disabled"])
def test_incomplete_or_unrelated_evidence_cannot_start_weak_pair(defect):
    reader = TrafficLightRecognizer({"obstacles": {"traffic_lights": {
        "compact_pair_recheck": defect != "disabled"}}}, 640, 480)
    image = stack(defect == "green")
    boxes = [] if defect == "no_anchor" else [weak(.08) if defect == "too_weak"
                                               else weak(x=291 if defect == "lateral" else 298)]
    if defect == "single":
        image[191, 322] = 0
    if defect == "divider":
        image[192, 322] = 150
    if defect in ("missing_cap", "missing_foot"):
        image[189 if defect == "missing_cap" else 196, 299] = 100
    if defect == "amber":
        image[193, 322] = (39, 210, 255)
    for i in range(6):
        signal = reader.update(image, boxes, i*.2, 18. if defect == "turn" else 0.)
        assert signal.state == "none"
        assert not reader.sim_red_pending


def test_small_lights_under_slow_sampling_with_an_unrelated_housing():
    path = PROJECT_ROOT/"outputs/carla_check/rgb/live-c21b_light9"
    ids = [4200, 4214, 4233, 4251, 4462, 4477, 4498, 4518]
    if not all((path/f"{k:010d}.jpg").is_file() for k in ids):
        pytest.skip("Local capture not installed")
    rx = TrafficLightRecognizer({}, 640, 480)
    side = Obstacle(None, "traffic light", .31, (198.08, 209.62, 201.92, 218.08))
    seed = Obstacle(None, "traffic light", .15, (296.3, 213.5, 299.2, 220.5))
    states = []
    for i, k in enumerate(ids):
        im = cv2.imdecode(np.fromfile(path/f"{k:010d}.jpg", np.uint8), 1)
        states.append(rx.update(im, [side] if i else [side, seed], i*.30).state)
    assert states == ["none"]*3 + ["red"]*4 + ["green"]


def test_repeated_single_tiny_red_box_confirms_a_stop_signal():
    image = np.full((480, 640, 3), 90, np.uint8)
    image[210:218, 301:304] = (0, 0, 210)
    lamp = Obstacle(None, "traffic light", .21, (301., 210., 304., 218.))
    reader = TrafficLightRecognizer({}, 640, 480)
    states = [reader.update(image, [lamp], .2*i).state for i in range(4)]
    assert states[-1] == "red"


@pytest.mark.parametrize("interruption", ["drop", "turn", "other_head", "yellow"])
def test_single_red_needs_consecutive_sightings_of_the_same_head(interruption):
    reader = TrafficLightRecognizer({}, 640, 480)
    image = np.full((480, 640, 3), 90, np.uint8)
    for x in (283, 344):
        image[190:198, x:x+3] = (0, 0, 210)
    lamps = [Obstacle(None, "traffic light", .21, (x, 190., x+3, 198.)) for x in (283, 344)]
    for i in range(2):
        reader.update(image, lamps[:1], i*.2)
    other = image.copy()
    if interruption == "yellow":
        other[190:198, 283:286] = 20
        other[193:196, 283:286] = (40, 182, 225)
    boxes = [] if interruption == "drop" else lamps[1:] if interruption == "other_head" else lamps[:1]
    interrupted = reader.update(other, boxes, .4, 18. if interruption == "turn" else 0.)
    if interruption == "yellow":
        assert interrupted.raw_state == "yellow"
    assert reader.update(image, lamps[:1], .6).state != "red"
    assert not reader.sim_red_pending


@pytest.mark.parametrize("count", [4, 8])
def test_missing_single_red_does_not_reconfirm_a_stale_observation(count):
    reader = TrafficLightRecognizer({}, 640, 480)
    image = np.full((480, 640, 3), 90, np.uint8)
    image[190:198, 283:286] = (0, 0, 210)
    lamp = Obstacle(None, "traffic light", .21, (283., 190., 286., 198.))
    for i in range(count):
        signal = reader.update(image, [lamp], i*.15)
    assert signal.state == "red"
    missed = reader.update(image, [], count*.15)
    assert missed.state == "red" and missed.observation_age_s == pytest.approx(.15)
    assert reader.sim_red_pending
