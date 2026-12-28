"""Paint used for fitting and road checks must belong to one exposure."""
from unittest.mock import Mock

import numpy as np
import pytest

from ruralav import config
from ruralav.perception.local_lane import LaneCamera
from ruralav.planning.marked_lane import MarkedLane
from ruralav.types import Obstacle
from test_local_cruise import road_image
from test_marked_lane import CAM, VEH, observe


def test_one_extraction_for_fit_and_pavement_then_refresh_same_buffer(monkeypatch):
    model = MarkedLane(config.load_config(), CAM, VEH)
    image = road_image()
    for t in (0., .1, .2):
        guide = observe(model, image, t)
    assert guide.valid
    extract = Mock(wraps=model.detector.candidates)
    monkeypatch.setattr(model.detector, "candidates", extract)
    road = np.ones((480, 640), np.float32)
    masked = road.copy()
    masked[226:358, 412:] = 0.
    car = Obstacle(1, "car", .9, (415, 229, 639, 354))
    guide = model.update(image, masked, .3, 2.8, False, road_pixels=road, obstacles=[car])
    assert guide.valid and model.separated == {id(car)}
    assert extract.call_count == 1

    image.fill(45)
    # A standalone verification has no guarantee that the exposure survived.
    assert not model._visible_pavement(image, model.separated_band, masked, road, [car])
    assert extract.call_count == 2
    assert not observe(model, image, .4).valid
    assert model.lane.reason == "no_markings" and not model.separated
    assert extract.call_count == 3
    image[:] = road_image()
    assert [bool(observe(model, image, t).valid) for t in (.5, .6, .7)] == [False, False, True]
    assert extract.call_count == 6


def test_failed_fit_and_interrupted_observation_cannot_retain_paint(monkeypatch):
    model = MarkedLane(config.load_config(), CAM, VEH)
    image = road_image()
    extract = Mock(wraps=model.detector.candidates)
    monkeypatch.setattr(model.detector, "candidates", extract)
    with monkeypatch.context() as patch:
        patch.setattr(model.detector, "_initial_model", Mock(side_effect=RuntimeError("fit failed")))
        with pytest.raises(RuntimeError, match="fit failed"):
            observe(model, image, 0.)
    image.fill(45)
    assert observe(model, image, .1) is None
    assert model.lane.reason == "no_markings" and extract.call_count == 2
    image[:] = road_image()
    assert observe(model, image, .2, wiper=True) is None
    assert observe(model, image[:-1], .3) is None
    assert model.lane.reason == "camera_format" and extract.call_count == 2
    assert not observe(model, image, .4).valid
    assert model.lane.reason == "tracking" and extract.call_count == 3


@pytest.mark.parametrize("curvature, sides", [(0., ()), (.012, (-1, 1)), (-.01, (1,))])
def test_reused_measurements_match_direct_fit_without_writing_them(curvature, sides):
    detector = LaneCamera(CAM)
    image = road_image(curvature, sides)
    previous = detector.estimate(road_image())
    samples = detector.candidates(image)
    for measurement in samples:
        measurement.setflags(write=False)
    expected = detector.estimate(image, previous=previous)
    assert detector.estimate(image, previous=previous, samples=samples) == expected
    assert detector.estimate(image.astype(np.float32), samples=samples).reason == "camera_format"
