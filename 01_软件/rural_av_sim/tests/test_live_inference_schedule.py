"""Timing contracts for a current exposure, independent of its camera source."""
from types import SimpleNamespace
import threading

import numpy as np
import pytest
import torch

from ruralav import config, live, pipeline
from ruralav.types import Obstacle


@pytest.mark.parametrize("case", ["clear", "wiper", "reset", "stale"])
def test_overlap_selects_identical_corners_only_for_the_matching_unmasked_exposure(monkeypatch, case):
    from ruralav.perception.motion import VisualMotionTracker
    from test_marked_lane import CAM

    image = np.random.default_rng(65).integers(0, 256, (480, 640, 3), np.uint8)
    shifted = np.roll(image, 2, axis=1)
    obstacle = Obstacle(2, "car", .9, (150., 140., 240., 260.))
    trackers = [VisualMotionTracker(config.load_config(), CAM) for _ in range(2)]
    for tracker in trackers:
        tracker.update(image, 0., [obstacle])
    first, second = trackers
    ready = second.prepare_points()
    if case in ("reset", "stale"):
        for tracker in trackers:
            tracker.reset()
            if case == "stale":
                tracker.update(np.roll(image, 1, axis=1), 0.)
    observed = []
    select = second._points
    def points(gray, mask, spatial):
        observed.append(spatial)
        return select(gray, mask, spatial)
    monkeypatch.setattr(second, "_points", points)
    mask = None
    if case == "wiper":
        mask = np.zeros((480, 640), np.uint8)
        mask[255:272] = 255
    expected = first.update(shifted, .2, [obstacle], mask)
    result = second.update(shifted, .2, [obstacle], mask, prepared=ready)
    assert (False in observed) == (case in ("wiper", "stale"))
    assert result.valid == expected.valid
    assert result.n_tracks == expected.n_tracks
    assert result.n_inliers == expected.n_inliers
    assert result.yaw_rate_deg_s == pytest.approx(expected.yaw_rate_deg_s, nan_ok=True)


@pytest.mark.parametrize("runtime_host", [None, "torch_npu", "torch"])
@pytest.mark.parametrize("failure", [False, True])
def test_depth_starts_before_road_fit_and_never_reuses_a_map(monkeypatch, failure, runtime_host):
    offload = runtime_host is not None
    cfg = live.live_config(config.load_config(), {"speed_kmh": 6., "pipelined": False})
    cfg["obstacles"]["hazards"]["enabled"] = False
    cfg["parallel_motion"] = False
    cfg["parallel_npu_depth"] = offload
    events = []
    started, fitted = threading.Event(), threading.Event()
    main = threading.current_thread()
    workers = []

    def submit(image, fx):
        value = int(image[0, 0, 0])
        events.append(("submit", value))
        if offload:
            workers.append(threading.current_thread())
            assert workers[-1] is not main
            started.set()
            assert fitted.wait(2.)
        if failure and value == 2:
            raise RuntimeError("depth unavailable")
        return torch.full((480, 640), float(value))

    mask = np.zeros((240, 320), np.float32)
    mask[125:] = 1.
    if offload:
        import sys
        npu = SimpleNamespace(set_device=lambda index: events.append(("bind", index)))
        extension = SimpleNamespace()
        monkeypatch.setitem(sys.modules, "torch_npu", extension)
        monkeypatch.setattr(torch if runtime_host == "torch" else extension, "npu", npu, raising=False)
    monkeypatch.setattr(pipeline, "resolve_device", lambda *_: "npu:1" if offload else "cpu")
    monkeypatch.setattr(pipeline, "build_refiner", lambda *_: None)
    monkeypatch.setattr(pipeline, "build_metric_depth", lambda *_: SimpleNamespace(submit=submit))
    monkeypatch.setattr(pipeline, "build_segmenter", lambda *_: SimpleNamespace(
        work_size=(320, 240), predict=lambda *_: mask.copy()))
    monkeypatch.setattr(pipeline, "ObstacleDetector", lambda *_: SimpleNamespace(
        detect=lambda img, *a, **kw: ([Obstacle(1, "car", .9, (265, 202, 375, 360))]
                                     if img[0, 0, 0] else [])))
    pipe = pipeline.Pipeline(cfg, "live:fixture", 640, 480)
    extract = pipe.extractor.extract
    update = pipe.ranger.update

    def observe_fit(*args, **kwargs):
        if offload and i:
            assert started.wait(2.)
        events.append("fit")
        fitted.set()
        return extract(*args, **kwargs)

    def observe_range(obs, t, depth):
        events.append(("range", None if depth is None else float(depth[0, 0])))
        return update(obs, t, depth)

    monkeypatch.setattr(pipe.extractor, "extract", observe_fit)
    monkeypatch.setattr(pipe.ranger, "update", observe_range)
    try:
        for idx, i in enumerate((1, 2, 0)):
            events.clear()
            started.clear()
            fitted.clear()
            pipe.process(idx, idx*.15,
                         np.full((480, 640, 3), i, np.uint8))
            expected = None if not i or (i == 2 and failure) else i
            if offload and idx == 0:
                assert events[0] == ("bind", 1)
            assert [e for e in events if e[0] != "bind"] == (
                [("submit", i)] if i else []) + ["fit", ("range", expected)]
    finally:
        pipe.close()
    assert all(not worker.is_alive() for worker in workers)


@pytest.mark.parametrize("failure", [False, True])
def test_warmed_refinement_overlaps_motion_but_joins_before_return(monkeypatch, failure):
    cfg = live.live_config(config.load_config(), {"speed_kmh": 8., "pipelined": False})
    cfg["obstacles"]["hazards"]["enabled"] = False
    cfg["parallel_motion"] = True
    image = np.full((480, 640, 3), 123, np.uint8)
    mask = np.zeros((240, 320), np.float32)
    mask[125:] = 1.
    events = []
    def motion_submit(fn, *args):
        events.append("start")
        def join():
            events.append("join")
            return fn(*args)
        return SimpleNamespace(result=join)
    def submit(current):
        assert current is image
        events.append("refine")
        if failure:
            raise RuntimeError("refiner failed")
        return mask.copy(), None

    monkeypatch.setattr(pipeline, "_MOTION_POOL", SimpleNamespace(submit=motion_submit))
    monkeypatch.setattr(pipeline, "resolve_device", lambda *_: "cpu")
    monkeypatch.setattr(pipeline, "build_metric_depth", lambda *_: None)
    monkeypatch.setattr(pipeline, "build_segmenter", lambda *_: SimpleNamespace(
        work_size=(320, 240), predict=lambda *_: mask.copy()))
    monkeypatch.setattr(pipeline, "build_refiner", lambda *_: SimpleNamespace(
        submit=submit, collect=lambda handle: handle))
    monkeypatch.setattr(pipeline, "ObstacleDetector", lambda *_: SimpleNamespace(
        detect=lambda *args, **kw: []))
    pipe = pipeline.Pipeline(cfg, "live:fixture", 640, 480)
    try:
        pipe._expect_refinement = True
        if failure:
            with pytest.raises(RuntimeError, match="refiner failed"):
                pipe.process(0, 0., image)
        else:
            frame = pipe.process(0, 0., image)
            assert frame.timing_ms["refinement_submitted_early"]
        assert events == ["start", "refine", "join"]
    finally:
        pipe.close()


def test_refiner_enqueues_single_channels_without_a_host_index_transfer(monkeypatch):
    """Constructing an index tensor from a list waits for the preceding CUDA work."""
    import threading
    from ruralav.perception.segmentation import SegFormerRoad
    model = SegFormerRoad.__new__(SegFormerRoad)
    model.half = False
    model.input_size = model.work_size = (6, 4)
    model.idx, model.sidewalk_idx = [0], [1]
    model._submit_lock = threading.Lock()
    model._to_tensor = lambda img, *args: torch.from_numpy(img)[None]
    model.inference = lambda tensor: tensor
    x = np.arange(72, dtype=np.float32).reshape(3, 4, 6) / 36.
    expected = torch.softmax(torch.from_numpy(x), 0).numpy()
    original = torch.Tensor.__getitem__
    def record(tensor, key):
        assert not isinstance(key, list), "host index list in asynchronous submit"
        return original(tensor, key)
    monkeypatch.setattr(torch.Tensor, "__getitem__", record)
    first = model.submit(x)
    second = model.submit(-x)
    road, sidewalk = model.collect(first)
    np.testing.assert_array_equal(road, expected[0])
    np.testing.assert_array_equal(sidewalk, expected[1])
    assert not np.array_equal(model.collect(second)[0], road)


@pytest.mark.parametrize("sidewalk", [True, False])
def test_cuda_review_readback_is_owned_by_the_submitting_exposure(sidewalk):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from ruralav.perception.segmentation import SegFormerRoad, _PendingMaps
    with torch.cuda.stream(torch.cuda.Stream()):
        scratch = torch.zeros((32, 48), device="cuda")
        first = _PendingMaps(scratch, scratch + .25 if sidewalk else None)
        scratch.fill_(1.)
        second = _PendingMaps(scratch, scratch + .5 if sidewalk else None)
        scratch.fill_(2.)
    for ticket, value, curb in ((second, 1., 1.5), (first, 0., .25)):
        road, other = SegFormerRoad.collect(ticket)
        np.testing.assert_array_equal(road, value)
        if sidewalk:
            np.testing.assert_array_equal(other, curb)
        else:
            assert other is None
