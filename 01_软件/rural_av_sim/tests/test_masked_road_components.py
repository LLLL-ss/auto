"""Visible road on both sides of a blade remains current evidence."""
import cv2
import numpy as np

from ruralav.config import load_config
from ruralav.perception.road_extract import RoadExtractor


W, H = 640, 360


def scene():
    probability = np.zeros((H, W), np.float32)
    cv2.fillPoly(probability, [np.array([[230, 180], [410, 180],
                                      [550, 359], [90, 359]])], 1.)
    hidden = np.zeros((H, W), np.uint8)
    hidden[230:280] = 255
    probability[hidden > 0] = 0.
    return probability, hidden


def extract(probability, hidden=None):
    cfg = load_config(overrides={"road": {"ignore_regions": []}})
    return RoadExtractor(cfg, W, H, W, H).extract(
        probability, 160., occlusion_mask=hidden)


def test_blade_does_not_discard_current_road_above_its_band():
    probability, hidden = scene()
    scan = extract(probability, hidden)
    assert scan.ok, scan.reason
    observed = scan.weight > 0
    assert np.count_nonzero(observed & (scan.rows_v < 230)) >= 5
    assert np.count_nonzero(observed & (scan.rows_v >= 280)) >= 5
    covered = (scan.rows_v >= 230) & (scan.rows_v < 280)
    assert not scan.weight[covered].any()
    assert not scan.left_ok[covered].any() and not scan.right_ok[covered].any()
    assert not scan.mask[hidden > 0].any()


def test_unexplained_pavement_gap_is_not_joined():
    probability, _ = scene()
    scan = extract(probability)
    assert scan.ok
    assert not np.any((scan.weight > 0) & (scan.rows_v < 280))


def test_mask_cannot_hide_an_additional_unexplained_gap():
    probability, hidden = scene()
    probability[220:230] = 0.
    scan = extract(probability, hidden)
    assert scan.ok
    assert not np.any((scan.weight > 0) & (scan.rows_v < 220))


def test_blade_cannot_connect_an_unrelated_far_patch():
    probability, hidden = scene()
    probability[:230] = 0.
    probability[180:230, :50] = 1.
    scan = extract(probability, hidden)
    assert scan.ok
    assert not np.any((scan.weight > 0) & (scan.rows_v < 230))


def test_large_hidden_region_cannot_supply_a_road_connection():
    probability, hidden = scene()
    hidden[210:310] = 255
    probability[hidden > 0] = 0.
    scan = extract(probability, hidden)
    assert not np.any((scan.weight > 0) & (scan.rows_v < 210))
