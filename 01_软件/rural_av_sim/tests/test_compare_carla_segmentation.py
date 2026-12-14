from types import SimpleNamespace

import cv2
import numpy as np

from ruralav.config import load_config
from ruralav.perception.road_extract import RoadExtractor
from tools import compare_carla_segmentation as comparison
from tools.compare_carla_segmentation import (
    analyze_probability,
    iter_decoded_frames,
    numbered_images,
    summarize_backend,
)


def test_numbered_jpegs_are_read_in_numeric_order(tmp_path):
    for name in ("10.jpg", "2.jpg", "1.jpeg", "notes.jpg", "3.png"):
        (tmp_path / name).write_bytes(b"not an image")

    assert [path.name for path in numbered_images(tmp_path)] == ["1.jpeg", "2.jpg", "10.jpg"]


def test_corrupt_frame_is_reported_and_later_frames_are_still_decoded(tmp_path):
    valid = np.zeros((24, 32, 3), np.uint8)
    cv2.imwrite(str(tmp_path / "000001.jpg"), valid)
    (tmp_path / "000002.jpg").write_bytes(b"truncated jpeg")
    cv2.imwrite(str(tmp_path / "000003.jpg"), valid)

    frames = list(iter_decoded_frames(numbered_images(tmp_path)))

    assert [frame.number for frame in frames] == [1, 2, 3]
    assert frames[0].image is not None and frames[0].error is None
    assert frames[1].image is None and frames[1].error == "decode_error"
    assert frames[2].image is not None and frames[2].error is None


def test_fixed_road_probabilities_measure_scan_success_and_near_support_continuity():
    width, height = 640, 360
    cfg = load_config(overrides={"road": {"ignore_regions": []}})
    extractor = RoadExtractor(cfg, width, height, width, height)
    probability = np.zeros((height, width), np.float32)
    cv2.fillPoly(
        probability,
        [np.array([[230, 170], [410, 170], [550, 359], [90, 359]])],
        0.95,
    )

    first = analyze_probability(probability, extractor, 150.0, 0.5, 1, "001.jpg", 4.0)
    second = analyze_probability(probability, extractor, 150.0, 0.5, 2, "002.jpg", 4.0)
    summary = summarize_backend([first, second], cfg["road"]["scan_rows"])

    assert first["scan_ok"] and second["scan_ok"]
    assert first["near_support_ratio"] > 0.5
    assert summary["road_extraction_success_rate"] == 1.0
    assert summary["near_support_continuity"] == 1.0
    assert summary["consecutive_supported_pairs"] == 1


def test_summary_excludes_decode_errors_from_scan_denominator_but_counts_them():
    records = [
        {"frame_number": 1, "decode_status": "ok", "scan_ok": True, "n_rows": 8,
         "near_support_ratio": 0.6, "segmentation_ms": 3.0, "extraction_ms": 1.0},
        {"frame_number": 2, "decode_status": "decode_error", "scan_ok": None, "n_rows": 0,
         "near_support_ratio": None, "segmentation_ms": None, "extraction_ms": None},
        {"frame_number": 3, "decode_status": "ok", "scan_ok": False, "n_rows": 0,
         "near_support_ratio": 0.1, "segmentation_ms": 3.0, "extraction_ms": 1.0},
    ]

    summary = summarize_backend(records, scan_rows=48)

    assert summary["frame_count"] == 3
    assert summary["decode_error_count"] == 1
    assert summary["decoded_frame_count"] == 2
    assert summary["road_extraction_success_rate"] == 0.5
    assert summary["road_loss_ratio"] == 0.5


def test_summary_uses_sample_order_when_carla_world_frame_numbers_skip():
    records = [
        {"frame_number": 100, "sample_index": 0, "decode_status": "ok", "scan_ok": True,
         "n_rows": 8, "near_support_ratio": 0.8, "segmentation_ms": 3.0, "extraction_ms": 1.0},
        {"frame_number": 125, "sample_index": 1, "decode_status": "ok", "scan_ok": True,
         "n_rows": 8, "near_support_ratio": 0.8, "segmentation_ms": 3.0, "extraction_ms": 1.0},
    ]

    summary = summarize_backend(records, scan_rows=48)

    assert summary["consecutive_frame_pairs"] == 1
    assert summary["consecutive_supported_pairs"] == 1
    assert summary["near_support_continuity"] == 1.0


def test_corrupt_sample_breaks_near_support_continuity():
    records = [
        {"frame_number": 100, "sample_index": 0, "decode_status": "ok", "scan_ok": True,
         "n_rows": 8, "near_support_ratio": 0.8, "segmentation_ms": 3.0, "extraction_ms": 1.0},
        {"frame_number": 125, "sample_index": 1, "decode_status": "decode_error", "scan_ok": None,
         "n_rows": 0, "near_support_ratio": None, "segmentation_ms": None, "extraction_ms": None},
        {"frame_number": 150, "sample_index": 2, "decode_status": "ok", "scan_ok": True,
         "n_rows": 8, "near_support_ratio": 0.8, "segmentation_ms": 3.0, "extraction_ms": 1.0},
    ]

    summary = summarize_backend(records, scan_rows=48)

    assert summary["consecutive_frame_pairs"] == 0
    assert summary["near_support_continuity"] is None


def test_pipeline_uses_capture_clock_and_retains_world_ids_in_both_reports(monkeypatch, tmp_path):
    import ruralav.pipeline

    image = np.zeros((480, 640, 3), np.uint8)
    for number in (100, 126, 150, 175):
        data = b"broken" if number == 150 else cv2.imencode(".jpg", image)[1].tobytes()
        (tmp_path / f"{number}.jpg").write_bytes(data)
    probability = np.ones((480, 640), np.float32)
    monkeypatch.setattr(comparison, "build_segmenter", lambda *args: SimpleNamespace(predict=lambda img: probability))
    samples = {}

    class CapturePipeline:
        def __init__(self, cfg, *args, **kwargs):
            self.backend = cfg["segmentation"]["backend"]
            self.speed = self
            self.reading = None
            samples[self.backend] = []

        def set_carla_speed(self, speed, frame):
            self.reading = (speed, frame)

        def process(self, idx, t, image):
            samples[self.backend].append((idx, t, self.reading))
            return SimpleNamespace(road=SimpleNamespace(status="ok"))

        def close(self):
            pass

    monkeypatch.setattr(ruralav.pipeline, "Pipeline", CapturePipeline)
    config = load_config()
    config['vehicle']['carla_navigation'] = True
    report = comparison.compare_frames(numbered_images(tmp_path), config, full_pipeline_lost=True)
    _, csv_path = comparison.write_report(tmp_path, report)
    for backend in comparison.BACKENDS:
        assert samples[backend] == [(0, 0.0, (10., 100)), (1, 0.2, (10., 126)), (3, 0.6, (10., 175))]
        assert [record["frame_number"] for record in report["records"][backend]] == [100, 126, 150, 175]
        assert report["summaries"][backend]["consecutive_frame_pairs"] == 1
    assert "sample_index" in csv_path.read_text(encoding="utf-8-sig").splitlines()[0].split(",")
