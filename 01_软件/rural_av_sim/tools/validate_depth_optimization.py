"""Compare original/optimized Metric3D outputs on real frames with fixed weights."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch

from ruralav.config import load_config, resolve_device
from ruralav.perception.inference import FixedShapeInference
from ruralav.perception.metric_depth import MetricDepth, _use_sdpa


def difference(reference, candidate):
    finite = np.isfinite(reference) & np.isfinite(candidate)
    delta = np.abs(reference[finite] - candidate[finite])
    relative = delta / np.maximum(np.abs(reference[finite]), .1)
    return {"valid_mask_change_ratio": float(np.mean(np.isfinite(reference) != np.isfinite(candidate))),
            "absolute_max_m": float(np.max(delta)), "relative_p50": float(np.median(relative)),
            "relative_p99": float(np.percentile(relative, 99))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cfg = load_config()
    device = resolve_device(cfg)
    assert device == "cuda", "This release check requires CUDA"
    opts = {**cfg["obstacles"]["distance"]["metric_depth"],
            "attention": "eager", "depth_only": False, "cuda_graph": False}
    model = MetricDepth(opts, device)
    samples = []
    for video in sorted((root.parents[1] / "02_原始数据/行车录像").glob("*.mp4")):
        cap = cv2.VideoCapture(str(video))
        for idx in (120, 200, 480):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            assert ok, (video, idx)
            samples.append((video.name, idx, frame))
        cap.release()
    original = [model.predict(frame, 1800.) for _, _, frame in samples]
    model.depth_only = True
    depth_only = [model.predict(frame, 1800.) for _, _, frame in samples]
    count = _use_sdpa(model.model.depth_model.encoder)
    assert count == 12
    model.attention, model.sdpa_blocks = "sdpa", count
    model.inference = FixedShapeInference(model._forward, True, "Metric3D validation")
    optimized = [model.predict(frame, 1800.) for _, _, frame in samples]
    report = {"samples": [], "model": model.describe(),
              "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated() / 2 ** 20}
    for (name, idx, _), a, b, c in zip(samples, original, depth_only, optimized):
        exact, fused = difference(a, b), difference(a, c)
        report["samples"].append({"video": name, "frame": idx, "depth_only": exact,
                                  "optimized": fused})
        assert exact["absolute_max_m"] < 1e-4 and exact["valid_mask_change_ratio"] == 0, exact
        assert fused["relative_p99"] < .02 and fused["valid_mask_change_ratio"] < .005, fused
    assert model.inference.graph is not None and not model.inference.error
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"samples": len(samples), "graph": model.inference.describe(),
                      "max_depth_only_delta_m": max(row["depth_only"]["absolute_max_m"] for row in report["samples"]),
                      "max_relative_p99": max(row["optimized"]["relative_p99"] for row in report["samples"])},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
