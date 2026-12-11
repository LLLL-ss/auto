"""落石检测的多帧确认与并入逻辑（不加载网络）。"""
from collections import deque  # noqa: F401
from types import SimpleNamespace

import numpy as np

from ruralav.frontend_process import front_detect
from ruralav.perception.hazards import ID_BASE, HazardDetector, build_hazard_detector
from ruralav.types import Obstacle


class _Model:
    names = {0: "rock", 1: "debris", 2: "object"}

    def __init__(self):
        self.rows = []

    def predict(self, img, **kwargs):
        data = np.asarray(self.rows, np.float32).reshape(-1, 6)
        return [SimpleNamespace(boxes=SimpleNamespace(data=SimpleNamespace(
            cpu=lambda: SimpleNamespace(numpy=lambda: data))))]


def _detector():
    d = HazardDetector.__new__(HazardDetector)
    d.model, d.names, d.class_ids = _Model(), _Model.names, [0, 1, 2]
    d.imgsz, d.conf, d.low_conf, d.instant, d.confirm, d.window = 1280, .25, .10, .50, 3, 5
    d.max_gap, d.min_side, d.device, d.half, d.precision = .40, 8., "cpu", False, {}
    d.tracks, d.next_id, d.last_t = [], ID_BASE, None
    return d


IMG = np.zeros((720, 1280, 3), np.uint8)


def test_weak_rock_needs_three_frames_and_keeps_its_id():
    d = _detector()
    shown = []
    for k in range(4):
        d.model.rows = [[400+3*k, 300+2*k, 430+3*k, 322+2*k, .30, 0]]
        shown.append(d.detect(IMG, k/16))
    assert [len(s) for s in shown] == [0, 0, 1, 1]
    assert shown[2][0].track_id == shown[3][0].track_id >= ID_BASE
    assert shown[2][0].cls == "rock"


def test_confident_rock_is_shown_at_once_and_single_weak_frame_is_not():
    d = _detector()
    d.model.rows = [[400, 300, 460, 350, .80, 0], [900, 400, 920, 415, .26, 0]]
    out = d.detect(IMG, 0.)
    assert [round(o.score, 2) for o in out] == [.80]
    d.model.rows = []
    assert d.detect(IMG, 1/16) == []


def test_box_inside_a_vehicle_and_tiny_boxes_are_dropped():
    d = _detector()
    truck = Obstacle(track_id=1, cls="truck", score=.9, box=(300., 200., 700., 500.))
    d.model.rows = [[400, 300, 460, 350, .90, 0], [800, 300, 805, 304, .90, 0]]
    assert d.detect(IMG, 0., [truck]) == []


def test_time_jump_resets_confirmation():
    d = _detector()
    for k in range(2):
        d.model.rows = [[400, 300, 430, 322, .30, 0]]
        d.detect(IMG, k/16)
    d.model.rows = [[400, 300, 430, 322, .30, 0]]
    assert d.detect(IMG, 10.) == []


def test_front_detect_appends_hazards_and_disabled_config_builds_nothing():
    wiper = SimpleNamespace(update=lambda img, t: SimpleNamespace(active=False, mask=None))
    car = Obstacle(track_id=1, cls="car", score=.9, box=(0., 0., 50., 50.))
    general = SimpleNamespace(detect=lambda img, t, **kw: [car])
    d = _detector()
    d.model.rows = [[400, 300, 460, 350, .80, 0]]
    obstacles = front_detect(wiper, general, IMG, 0., d)[2]
    assert [o.cls for o in obstacles] == ["car", "rock"]
    assert front_detect(wiper, general, IMG, 0.)[2] == [car]
    assert build_hazard_detector({"obstacles": {"enabled": True}}, "cuda") is None
    assert build_hazard_detector({"obstacles": {"enabled": True, "hazards": {"enabled": True}}}, "cpu") is None
