from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from ruralav import pipeline
from ruralav.config import load_config
from ruralav.types import Obstacle, PredictionOutput


@pytest.mark.parametrize('navigation, live', [(True, True), (False, True), (True, False), (False, False)])
def test_all_camera_sources_use_the_same_predicted_corridor(monkeypatch, navigation, live):
    cfg = load_config(Path(__file__).resolve().parents[3] / 'CARLA' / 'client_carla.yaml')
    cfg['vehicle']['carla_navigation'] = navigation
    cfg['live']['active'] = live
    cfg['obstacles']['enabled'] = False
    cfg['obstacles']['hazards']['enabled'] = False
    cfg['parallel_motion'] = False
    monkeypatch.setattr(pipeline, 'resolve_device', lambda cfg: 'cpu')
    mask = np.zeros((240, 320), np.float32)
    mask[126:211, 45:275] = 1.
    segmenter = SimpleNamespace(work_size=(320, 240), predict=lambda image: mask.copy())
    monkeypatch.setattr(pipeline, 'build_segmenter', lambda *args: segmenter)
    monkeypatch.setattr(pipeline, 'build_metric_depth', lambda *args: None)
    pipe = pipeline.Pipeline(cfg, 'synthetic', 640, 480)
    predicted = np.array([[260., 440.], [260., 250.], [380., 250.], [380., 440.]])
    monkeypatch.setattr(pipe.predictor, 'predict', lambda *args, **kwargs: (PredictionOutput(), predicted))
    detect = pipe._front_detect

    def detect_cars(img, timestamp):
        wiper, occlusion, _, wiper_ms, detect_ms, candidates = detect(img, timestamp)
        return wiper, occlusion, [Obstacle(1, 'car', .9, (290., 300., 345., 365.)),
                                  Obstacle(2, 'car', .9, (45., 300., 100., 365.))], wiper_ms, detect_ms, candidates

    monkeypatch.setattr(pipe, '_front_detect', detect_cars)
    try:
        result = pipe.process(1, .2, np.zeros((480, 640, 3), np.uint8))
    finally:
        pipe.close()
    np.testing.assert_array_equal(result.corridor_px, predicted)
    assert [bool(ob.in_corridor) for ob in result.obstacles] == [True, False]
    assert pipe.marked_lane is not None
