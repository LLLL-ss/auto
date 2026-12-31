"""Regressions for unnecessary full-frame work in the perception pipeline."""
import numpy as np
import pytest

from ruralav.perception.wiper import WiperOcclusion


@pytest.mark.parametrize('case', ['same', 'one_hole', 'different_camera', 'different_width', 'different_history'])
@pytest.mark.parametrize('topology', [False, True])
def test_shared_road_queries_keep_independent_observations_and_histories(monkeypatch, case, topology):
    from dataclasses import replace
    from ruralav.planning.road_guidance import VisibleRoadGuidance, visible_guidance_pair
    from test_road_guidance import scene

    cfg, camera, road = scene()
    cfg['road_guidance']['topology_reasoning'] = topology
    other = replace(camera, pitch=.13) if case == 'different_camera' else camera
    vehicle = {'width_m': 2.} if case == 'different_width' else {}
    a, b, c, d = [VisibleRoadGuidance(cfg, cam, vehicle=v)
                  for cam, v in ((camera, {}), (other, vehicle))*2]
    if case == 'different_history':
        for tracker in (a, c):
            for t in (0., .1, .2):
                tracker.update(road, t, 2.)
    if case == 'one_hole':
        primary = replace(road, support_mask=np.zeros_like(road.support_mask))
    else:
        primary = road
    calls = []
    original = VisibleRoadGuidance._runs

    def count(self, *args):
        calls.append(self)
        return original(self, *args)

    monkeypatch.setattr(VisibleRoadGuidance, '_runs', count)
    for step in range(5):
        if step == 4:
            # An in-place change to the same mask is still a new exposure.
            road.support_mask[:] = 0
        t = .3+step*.1
        calls.clear()
        got = visible_guidance_pair(a, b, road, primary, t, 2., None, None, None)
        assert len(calls) == (1 if case in ('same', 'different_history') else 2)
        expected = c.update(road, t, 2.), d.update(primary, t, 2.)
        for actual, ref in zip(got, expected):
            assert (actual.valid, actual.reason) == (ref.valid, ref.reason)
            for field in ('center_ground', 'polygon_ground', 'polygon_px'):
                np.testing.assert_array_equal(getattr(actual, field), getattr(ref, field))
        if step == 0 and case == 'different_history':
            assert got[0].valid and not got[1].valid
        if step == 3 and case == 'same':
            assert all(x.valid for x in got)
            for field in ('center_ground', 'polygon_ground', 'polygon_px'):
                assert not np.shares_memory(getattr(got[0], field), getattr(got[1], field))
        if step == 4:
            assert not any(x.valid for x in got)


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


@pytest.mark.parametrize('case', ['stable', 'gap', 'verge', 'weak', 'failure', 'stale', 'rewind',
                                  'duplicate', 'changed_size', 'lost', 'narrow', 'no_trial'])
def test_only_recent_matching_clipped_review_can_avoid_a_second_trial(case):
    from ruralav.perception.quality import clipped_pavement, same_clipped_view
    from ruralav.perception.road_extract import RowScan

    visible = np.arange(20) >= 14
    p = np.ones((160, 200), np.float32)
    scan = RowScan(True, left_ok=visible, right_ok=visible.copy(), weight=np.ones(20),
                   seg_prob=.99, prob_map=p)
    old = clipped_pavement(scan)
    assert old is not None
    if case == 'gap':
        p[96, 50:100] = .1
    elif case == 'narrow':
        p[87:109, 91] = .1
    elif case == 'verge':
        scan.left_ok[:] = True
    elif case == 'weak':
        scan.seg_prob = .7
    elif case == 'failure':
        scan.ok = False
    elif case == 'lost':
        p[-2, :14] = .3
    elif case == 'changed_size':
        scan.prob_map = p[:, :180]
    t = {'stale': 1.61, 'rewind': .9, 'duplicate': 1.}.get(case, 1.21)
    trial = None if case == 'no_trial' else (1., old)
    assert same_clipped_view(trial, t, clipped_pavement(scan)) is (case == 'stable')
    # A skip must not roll the age forward for another frame.
    assert not same_clipped_view(trial, 1.7, clipped_pavement(scan))


@pytest.mark.parametrize('case', ['far', 'one_side', 'gap', 'empty', 'failed', 'boundary'])
def test_full_width_rows_must_be_continuous_from_the_near_end(case):
    from ruralav.perception.quality import clipped_near_rows
    from ruralav.perception.road_extract import RowScan

    valid = np.arange(20) >= 14
    scan = RowScan(True, weight=np.where(valid, 1., .25), left_ok=valid, right_ok=valid.copy())
    if case == 'one_side':
        scan.right_ok[1] = True
    elif case == 'gap':
        scan.weight[1] = 0.
    elif case == 'empty':
        scan = RowScan(True)
    elif case == 'failed':
        scan.ok = False
    elif case == 'boundary':
        scan.left_ok[13] = True
    assert clipped_near_rows(scan) is (case == 'far')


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


@pytest.mark.parametrize('case', ['still', 'moving', 'no_flow', 'yaw', 'invalid', 'transition',
                                  'changed', 'missing', 'old', 'mask', 'global', 'far_edge', 'shape'])
def test_clipped_review_requires_current_flow_across_all_speed_sources(case):
    from ruralav.perception.quality import ClippedReview
    from ruralav.types import VisualMotion

    image = np.full((240, 320, 3), 110, np.uint8)
    pavement = np.ones((120, 160), bool)
    motion = VisualMotion(valid=case != 'no_flow', yaw_rate_deg_s=2. if case == 'yaw' else 0.)
    speed = .2 if case == 'moving' else 0.
    reference = ClippedReview.record(1., pavement.copy(), speed, image)
    if case == 'transition':
        speed = .2
    if case == 'invalid':
        speed = np.nan
    if case == 'changed':
        image[188:192, 14:18, 0] = 0
    if case == 'far_edge':
        image[-4:, -4:] = 0
    if case == 'global':
        image += 6
    if case == 'mask':
        pavement[15, 50:100] = False
    if case == 'shape':
        image = image[:, :-1]
    if case == 'missing':
        pavement = None
    skipped = reference.redundant(1.61 if case == 'old' else 1.5, pavement, speed, image, motion)
    assert skipped == (case in ('still', 'moving'))
    assert not reference.redundant(1.7, pavement, speed, image, motion)
