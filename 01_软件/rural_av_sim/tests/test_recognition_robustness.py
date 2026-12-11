"""Regression scenarios: occlusion, polluted road width, and stale tracking state."""
import copy

import cv2
import numpy as np

from ruralav.config import load_config
from ruralav.perception.centerline import CenterlineTracker
from ruralav.perception.road_extract import RoadExtractor
from ruralav.perception.quality import mask_support, prefer_refinement
from ruralav.types import RoadGeometry
from ruralav.geometry.poly import polyder_val
from test_centerline import W, H, WW, WH, camera, road_prob


def extractor(cfg=None):
    return RoadExtractor(cfg or load_config(), W, H, WW, WH)


def test_road_visible_above_full_width_near_occlusion():
    cam = camera()
    prob = road_prob(cam, 0.0, 0.0, 0.0)
    prob[int(0.82 * WH):] = 0
    scan = extractor().extract(prob, cam.horizon_v())
    assert scan.ok and scan.n_rows >= 8
    assert np.all(scan.rows_v[scan.weight > 0] < 0.83 * H)


def test_vehicle_outline_is_not_an_observed_road_boundary():
    ex = extractor()
    cam = camera()
    prob = road_prob(cam, 0.0, 0.0, 0.0)
    ex.extract(prob, cam.horizon_v(), [(400, 400, 700, 650)])
    assert ex._ignored(250, 250)  # 原图 (500, 500) 在车辆框内
    ex.extract(prob, cam.horizon_v())
    assert not ex._ignored(250, 250)  # 下一帧没有车框，不能保留旧遮挡


def test_repeated_loss_discards_previous_road_model():
    ex = extractor()
    cam = camera()
    assert ex.extract(road_prob(cam, 0, 0, 0), cam.horizon_v()).ok
    assert ex.wmodel is not None
    for _ in range(ex.reset_frames):
        assert not ex.extract(np.zeros((WH, WW), np.float32), cam.horizon_v()).ok
    assert ex.wmodel is None and ex.prev_edges is None and ex.prev_u is None


def test_nonfinite_segmentation_values_do_not_become_road():
    prob = np.full((WH, WW), np.nan, np.float32)
    prob[:20] = -np.inf
    scan = extractor().extract(prob, camera().horizon_v())
    assert not scan.ok and not scan.mask.any()


def test_tracker_reset_clears_width_from_previous_video_segment():
    cfg, cam = load_config(), camera()
    ex, tr = extractor(cfg), CenterlineTracker(cfg, cam)
    tr.update(ex.extract(road_prob(cam, 0, 0, 0), cam.horizon_v()), 0)
    assert tr.width is not None
    tr.reset()
    assert tr.width is None and tr.c is None


def test_abrupt_well_observed_path_realigns_without_freezing():
    cfg, cam = load_config(), camera()
    ex, tr = extractor(cfg), CenterlineTracker(cfg, cam)
    first = ex.extract(road_prob(cam, 0, 0, 0), cam.horizon_v())
    for k in range(5):
        tr.update(first, k / 16)
    changed = copy.deepcopy(first)
    changed.mid_u = changed.mid_u + 0.35 * (changed.right_u - changed.left_u)
    changed.left_u += 0.35 * (first.right_u - first.left_u)
    changed.right_u += 0.35 * (first.right_u - first.left_u)
    changed.prob_map = None  # 单独检查时序对齐；像素支持检查由下面的回归覆盖
    g = tr.update(changed, 5 / 16)
    g = tr.update(changed, 6 / 16)
    assert g.status in ("ok", "low") and g.coef_raw is not None
    assert "重新对齐" in g.reason
    assert np.allclose(g.coef, g.coef_raw)


def test_curve_without_current_road_evidence_is_not_output():
    cfg, cam = load_config(), camera()
    ex, tr = extractor(cfg), CenterlineTracker(cfg, cam)
    scan = ex.extract(road_prob(cam, 0, 0, 0), cam.horizon_v())
    assert tr.update(scan, 0).usable
    scan.prob_map = np.zeros((WH, WW), np.float32)
    g = tr.update(scan, 1 / 16)
    assert g.status == "fail" and g.center_px is None and not g.usable


def test_refinement_cannot_win_with_high_confidence_outside_road():
    pts = np.c_[np.linspace(5, 15, 40), np.linspace(5, 15, 40)]
    base = RoadGeometry(status="fail")
    candidate = RoadGeometry(status="ok", confidence=0.99, center_px=pts)
    prob = np.zeros((20, 20), np.float32)
    assert not prefer_refinement(base, candidate, prob, prob, 20, 20)


def test_refinement_recovers_only_an_observed_supported_candidate():
    pts = np.c_[np.linspace(5, 15, 40), np.linspace(5, 15, 40)]
    base = RoadGeometry(status="fail")
    candidate = RoadGeometry(status="ok", confidence=0.8, center_px=pts)
    prob = np.ones((20, 20), np.float32)
    assert prefer_refinement(base, candidate, prob, prob, 20, 20)
    candidate.status = "hold"
    assert not prefer_refinement(base, candidate, prob, prob, 20, 20)


def test_reference_path_stays_on_current_road_after_old_width_is_wrong():
    cfg, cam = load_config(), camera()
    ex, tr = extractor(cfg), CenterlineTracker(cfg, cam)
    prob = road_prob(cam, 0, 0, 0, width=4.)
    scan = ex.extract(prob, cam.horizon_v())
    tr.update(scan, 0.)
    tr.width = 40.  # 路口变宽后留下的旧近端宽度，不能平移到远端。
    g = tr.update(scan, 1/16)
    assert g.usable and g.ref_px is not None
    assert mask_support(RoadGeometry(center_px=g.ref_px), prob, W, H) >= .95
    # 参考路径仍位于道路右半幅，不能通过全部退回中线掩盖问题。
    assert np.median(g.ref_ground[:, 1] - g.center_ground[:, 1]) < -.5


def test_expired_geometry_discards_width_before_reacquiring_road():
    cfg, cam = load_config(), camera()
    ex, tr = extractor(cfg), CenterlineTracker(cfg, cam)
    tr.update(ex.extract(road_prob(cam, 0, 0, 0), cam.horizon_v()), 0.)
    failed = ex.extract(np.zeros((WH,WW), np.float32), cam.horizon_v())
    assert tr.update(failed, 2.).status == "fail"
    assert tr.width is None and tr.prev_raw is None


def test_reference_offset_shrinks_when_right_side_has_no_current_support():
    cfg, cam = load_config(), camera()
    ex, tr = extractor(cfg), CenterlineTracker(cfg, cam)
    scan = ex.extract(road_prob(cam, 0, 0, 0), cam.horizon_v())
    tr.update(scan, 0.)
    scan.prob_map[:, int(.52*WW):] = 0.
    g = tr._geometry("ok", "", .9, {}, scan, tr.c)
    assert g.status == "low" and "缩小" in g.reason
    assert mask_support(RoadGeometry(center_px=g.ref_px), scan.prob_map, W, H) >= .95


def test_well_observed_s_curve_keeps_its_visible_heading_changes():
    cfg, cam = load_config(), camera()
    truth = np.array([0., .25, -.035, .001])
    xs = np.linspace(.3,60.,600)
    yc = np.polynomial.polynomial.polyval(xs, truth)
    lu, lv = cam.ground_to_image(xs, yc+2.)
    ru, rv = cam.ground_to_image(xs, yc-2.)
    polygon = np.vstack([np.c_[lu,lv],np.c_[ru,rv][::-1]]) * (WW/W)
    polygon = polygon[np.isfinite(polygon).all(1)]
    prob = np.zeros((WH,WW),np.float32)
    cv2.fillPoly(prob,[polygon.astype(np.int32)],1.)
    ex, tr = extractor(cfg), CenterlineTracker(cfg,cam)
    for k in range(8):
        g = tr.update(ex.extract(prob,cam.horizon_v()),k/16)
    assert g.usable
    for x in [5.,10.,18.]:
        assert g.x_near <= x <= g.x_far
        expected = np.degrees(np.arctan(polyder_val(truth,x)))
        actual = np.degrees(np.arctan(polyder_val(g.coef,x)))
        assert abs(actual-expected) < 2.
