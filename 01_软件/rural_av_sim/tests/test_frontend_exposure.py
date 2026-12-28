"""The perception front end may overlap work only within the current exposure."""
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ruralav.frontend_process import front_detect, front_segment
from ruralav.perception.segmentation import SegFormerRoad, _class_sum, _read_maps


@pytest.mark.parametrize('threads', [-1, 0, 1, 4])
def test_camera_worker_honours_opencv_budget_after_detector_import(monkeypatch, threads):
    import cv2
    from ruralav.config import configure_opencv
    changes = []
    monkeypatch.setattr(cv2, 'getNumThreads', lambda: 1)
    monkeypatch.setattr(cv2, 'setNumThreads', changes.append)
    configure_opencv({'opencv_threads': threads})
    assert changes == ([4] if threads == 4 else [])


@pytest.mark.parametrize("person, surface, candidate", [
    (False, False, True), (True, False, True), (True, True, False), (True, True, True)])
def test_segmentation_keeps_channel_resolution_and_frame_identity(person, surface, candidate):
    model = SegFormerRoad.__new__(SegFormerRoad)
    model.half = False
    model.work_size, model.input_size = (17, 11), (5, 3)
    model.idx, model.sidewalk_idx = [0], [1]
    model.human_idx, model.fixture_idx = [5, 6], [2, 4]
    model._to_tensor = lambda x, *args: torch.from_numpy(x)[None]
    calls = []

    def forward(x):
        calls.append(x)
        return x

    model.inference = forward
    image = np.random.default_rng(8).normal(size=(7, 3, 5)).astype(np.float32)
    obstacles = [SimpleNamespace(cls="person" if candidate else "car")]
    road, human, sidewalk, _ = front_segment(model, image, obstacles, person, surface)
    newer, *_ = front_segment(model, -image, [], person, surface)
    assert len(calls) == 2
    assert not np.array_equal(newer, road)
    expected = torch.softmax(torch.from_numpy(image)[None], 1)[0]
    np.testing.assert_array_equal(road, model._to_work(expected[0]))
    if surface:
        np.testing.assert_array_equal(sidewalk, model._to_work(expected[1]))
    else:
        assert sidewalk is None
    if person and candidate:
        np.testing.assert_array_equal(human, torch.stack((expected[5:7].sum(0), expected[[2, 4]].sum(0))).numpy())
    else:
        assert human is None


def test_cuda_map_packing_uses_a_single_transfer_even_for_strided_inputs():
    transfers = []

    class SimulatedDeviceTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda:0")

        def cpu(self):
            transfers.append(self.numel())
            return self.as_subclass(torch.Tensor)

    values = torch.arange(120, dtype=torch.float32).view(5, 4, 6)
    device = values.as_subclass(SimulatedDeviceTensor)
    maps = _read_maps(device[0], device[1:3, ::2, ::3], None, _class_sum(device, [1, 4]))
    assert transfers == [56]
    assert maps[2] is None
    np.testing.assert_array_equal(maps[0], values[0].numpy())
    np.testing.assert_array_equal(maps[1], values[1:3, ::2, ::3].numpy())
    np.testing.assert_array_equal(maps[3], values[[1, 4]].sum(0).numpy())
    maps[0][:] = 0
    assert not np.shares_memory(maps[0], maps[3])


@pytest.mark.parametrize("masked", [True, False])
@pytest.mark.parametrize("failure", [None, "wiper", "tracking", "general", "hazards"])
def test_current_exposure_branches_join_before_hazard_association_or_failure(masked, failure):
    owner = threading.current_thread()
    exposure = np.full((32, 48, 3), 32, np.uint8)
    mask = np.ones(exposure.shape[:2], np.uint8) if masked else None
    general_rows, hazard_rows = object(), object()
    vehicles = [object()]
    debris = object()
    overlaps = [threading.Barrier(2, timeout=3.) for _ in range(2)]
    completed = []

    def finish(stage):
        completed.append(stage)
        if failure == stage:
            raise RuntimeError(stage)

    def wiper(img, t):
        assert img is exposure and t == .125 and threading.current_thread() is not owner
        overlaps[0].wait()
        finish("wiper")
        return SimpleNamespace(active=masked, mask=mask)

    def general(img):
        assert img is exposure and threading.current_thread() is owner
        overlaps[0].wait()
        finish("general")
        return general_rows

    def track(img, t, rows, occlusion):
        assert img is exposure and t == .125 and threading.current_thread() is not owner
        assert rows is general_rows and occlusion is mask
        overlaps[1].wait()
        finish("tracking")
        return vehicles

    def hazards(img):
        assert img is exposure and threading.current_thread() is owner
        overlaps[1].wait()
        finish("hazards")
        return hazard_rows

    def associate(img, t, rows, others, occlusion):
        assert img is exposure and t == .125 and threading.current_thread() is owner
        assert rows is hazard_rows and others is vehicles and occlusion is mask
        finish("association")
        return [debris]

    args = (SimpleNamespace(update=wiper),
            SimpleNamespace(inference=SimpleNamespace(graph=object()), infer_rows=general, track_rows=track),
            exposure, .125,
            SimpleNamespace(inference=SimpleNamespace(graph=object()), infer_rows=hazards, track_rows=associate))
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            front_detect(*args)
    else:
        observation, occlusion, detections, *_ = front_detect(*args)
        assert observation.mask is mask and occlusion is mask
        assert detections == [*vehicles, debris]
    assert sorted(completed[:2]) == ["general", "wiper"]
    if failure in ("general", "wiper"):
        assert len(completed) == 2
    else:
        assert sorted(completed[2:4]) == ["hazards", "tracking"]
        assert completed[4:] == ([] if failure else ["association"])
