"""Regressions for unnecessary full-frame work in the perception pipeline."""
import numpy as np
import pytest

from ruralav.perception.wiper import WiperOcclusion


def test_expired_wiper_reference_needs_no_per_pixel_history_and_rearms():
    image = np.full((480, 640, 3), 175, np.uint8)
    detector = WiperOcclusion({}, 640, 480)
    detector.update(image, 1.)
    blade = image.copy()
    blade[150:180] = 0
    assert detector.update(blade, 1.06).active
    # All pixels, including the frozen bright strip, are older than 200 ms.
    fresh = detector.update(image, 1.27)
    assert not fresh.active and not fresh.mask.any()
    history_bytes = sum(a.nbytes for a in vars(detector).values() if isinstance(a, np.ndarray))
    assert history_bytes <= image.nbytes
    # The current clear image is still a valid reference for the next sweep.
    assert detector.update(blade, 1.32).active


@pytest.mark.parametrize('age,expected', [(.2, True), (.2000000005, True), (.200000002, False)])
def test_wiper_reference_cutoff_uses_the_same_tolerance_for_all_pixels(age, expected):
    image = np.full((180, 320, 3), 160, np.uint8)
    detector = WiperOcclusion({}, 320, 180)
    detector.update(image, 0.)
    image[75:95] = 0
    assert detector.update(image, age).active is expected


@pytest.mark.parametrize('device,vehicle,enable,expected', [
    ('cuda', {'carla_navigation': True}, True, True),
    ('cuda', {'carla_local_lane': True}, True, True),
    ('cuda', {'carla_navigation': True}, False, False),
    ('cuda', {}, True, True),
    ('cuda', None, True, False),
    ('cpu', {'carla_navigation': True}, True, False),
])
def test_hazard_graph_only_for_enabled_cuda_live_camera(monkeypatch, device, vehicle, enable, expected):
    from types import SimpleNamespace
    import ultralytics
    from ruralav.perception.hazards import HazardDetector

    backend = SimpleNamespace(names={0: 'rock'}, ckpt_path=__file__)
    backend.predictor = SimpleNamespace(model=lambda x: x, inference=None)
    backend.predict = lambda *args, **kwargs: [SimpleNamespace(boxes=None)]
    monkeypatch.setattr(ultralytics, 'YOLO', lambda path: backend)
    detector = HazardDetector({'live': {'active': vehicle is not None}, 'vehicle': vehicle or {}, 'obstacles': {
        'cuda_graph': enable, 'hazards': {'weights': __file__}}}, device)
    assert detector.detect(np.zeros((30, 40, 3), np.uint8), 0.) == []
    assert (backend.predictor.inference is not None) is expected


@pytest.mark.parametrize('degree', [2, 3])
def test_only_the_selected_centerline_needs_covariance(monkeypatch, degree):
    from ruralav.config import load_config
    from ruralav.geometry.camera import CameraModel
    from ruralav.perception.centerline import CenterlineTracker
    from ruralav.perception.road_extract import RowScan

    cfg = load_config(overrides={'road': {'fit': {'degree': degree}}})
    camera = CameraModel(640, 480, 280., 280., 320., 240., 0., 0.)
    tracker = CenterlineTracker(cfg, camera)
    x = np.linspace(2., 18., 80)
    y = .2 + .04*x + .015*x*x
    u = 320. - 280.*y/x
    scan = RowScan(True, left_u=u-420./x, right_u=u+420./x, mid_u=u, weight=np.ones_like(x))
    inversions = []
    pinv = np.linalg.pinv

    def measured(matrix):
        inversions.append(matrix.shape)
        return pinv(matrix)

    monkeypatch.setattr(np.linalg, 'pinv', measured)
    coef, covariance, z, _ = tracker._robust_fit(x, y, scan, np.arange(len(x)), 1.)
    assert tracker.fit_degree == 2
    np.testing.assert_allclose(coef[:3], [.2, .04, .015], atol=1e-12)
    np.testing.assert_allclose(z, 0., atol=1e-10)
    assert covariance.shape == (degree + 1, degree + 1)
    assert np.isfinite(covariance).all()
    if degree == 3:
        assert covariance[-1, -1] == tracker.c3_sigma**2
    assert len(inversions) <= 1


@pytest.mark.parametrize('missing,expected', [(0, True), (2, True), (3, False), (8, False)])
def test_refinement_requires_enough_observed_edges_on_its_own_scan(missing, expected):
    from ruralav.perception.quality import refinement_can_win
    from ruralav.perception.road_extract import RowScan

    # Ignore zero-weight rows. A single observed edge is enough to count.
    observed = np.arange(13) >= missing
    scan = RowScan(True, left_ok=observed, right_ok=np.zeros(13, bool),
                   weight=np.r_[np.ones(8), np.zeros(5)])
    assert refinement_can_win(scan) is expected
    scan.ok = False
    assert not refinement_can_win(scan)


def test_unchanged_local_window_and_weights_do_not_repeat_fits(monkeypatch):
    from ruralav.config import load_config
    from ruralav.perception import centerline
    from ruralav.perception.road_extract import RoadExtractor
    from test_centerline import W, H, WW, WH, camera, road_prob

    cfg, cam = load_config(), camera()
    scan = RoadExtractor(cfg, W, H, WW, WH).extract(road_prob(cam, 0., 0., .02), cam.horizon_v())
    base = centerline.CenterlineTracker(cfg, cam)
    base.x_max = base.local_x_max = 100.
    expected = base.update(scan, 0.)
    assert expected.usable and base.fit_degree > 1
    tracker = centerline.CenterlineTracker(cfg, cam)
    tracker.x_max, tracker.local_x_max = 101., 100.
    calls = []
    original = centerline._weighted_fit

    def count(powers, y, weights, *args):
        calls.append((powers.shape, weights.copy()))
        return original(powers, y, weights, *args)

    monkeypatch.setattr(centerline, '_weighted_fit', count)
    got = tracker.update(scan, 0.)
    np.testing.assert_array_equal(got.center_px, expected.center_px)
    np.testing.assert_array_equal(tracker.P, base.P)
    assert got.confidence == expected.confidence
    assert len(calls) < 1 + 4 * tracker.deg
    assert not any(a == b and np.array_equal(wa, wb) for (a, wa), (b, wb) in zip(calls, calls[1:]))
