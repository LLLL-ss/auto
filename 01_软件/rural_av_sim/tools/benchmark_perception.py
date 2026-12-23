"""Offline batch-one comparison for a fixed set of CARLA frames and weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def read_images(paths):
    images, digests = [], []
    for path in paths:
        data = path.read_bytes()
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
        if image is None or image.shape != (480, 640, 3):
            raise ValueError(f"Expected CARLA 640x480 BGR image: {path}")
        images.append(image)
        digests.append(hashlib.sha256(data).hexdigest())
    if not images:
        raise ValueError("No input images")
    return images, np.asarray(digests)


def _match(a, b):
    """Class-aware one-to-one greedy assignment at IoU >= .5."""
    size_a = np.maximum(a[:, 2:4] - a[:, :2], 0.).prod(axis=1)
    size_b = np.maximum(b[:, 2:4] - b[:, :2], 0.).prod(axis=1)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    intersection = np.maximum(hi-lo, 0.).prod(axis=2)
    iou = intersection / np.maximum(size_a[:, None]+size_b-intersection, 1.e-8)
    pairs = np.argwhere((iou >= .5) & (a[:, None, 5] == b[None, :, 5]))
    used_a, used_b = set(), set()
    for i, j in sorted(pairs, key=lambda p: -iou[tuple(p)]):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            yield float(iou[i, j]), abs(float(a[i, 4])-float(b[j, 4]))


def compare(reference, current):
    if (set(reference) != set(current) or not np.array_equal(reference["inputs"], current["inputs"])
            or reference["road"].shape != current["road"].shape):
        raise ValueError("Mismatched inputs, shapes or model outputs")
    if "models" in current and not np.array_equal(reference["models"], current["models"]):
        raise ValueError("Model files differ")
    a, b = reference["road"] >= .5, current["road"] >= .5
    union = int((a | b).sum())
    result = {"road_mask_iou": int((a & b).sum())/union if union else None}
    if "depth" in current:
        a, b = reference["depth"], current["depth"]
        if a.shape != b.shape:
            raise ValueError("Depth output shapes differ")
        valid = np.isfinite(a) & np.isfinite(b)
        result.update(depth_common_pixels=int(valid.sum()),
                      depth_validity_changes=int((np.isfinite(a) ^ np.isfinite(b)).sum()),
                      depth_mae_m=float(np.mean(np.abs(a[valid]-b[valid]))) if valid.any() else None)
    matches = []
    n, m = 0, 0
    for key in current:
        if key.startswith(("detection_", "hazard_")):
            a, b = reference[key], current[key]
            matches.extend(_match(a, b))
            n += len(a)
            m += len(b)
    result.update(matched_boxes=len(matches), missing_boxes=n-len(matches), extra_boxes=m-len(matches),
                  mean_box_iou=float(np.mean([p[0] for p in matches])) if matches else None,
                  mean_score_delta=float(np.mean([p[1] for p in matches])) if matches else None)
    return result


def benchmark_options(cfg, device, cuda_mixed):
    if cuda_mixed and device != "cuda":
        raise ValueError("Mixed precision trial requires CUDA")
    # Keep tensor sizes fixed, skip graph capture and measure all four models.
    seg = cfg["segmentation"]["segformer"]
    seg.update(cpu_model_dir=seg["model_dir"], cpu_input_size=seg["input_size"],
               fp16=cuda_mixed, cuda_graph=False)
    opts = cfg["obstacles"]
    opts.update(fp16=cuda_mixed, cuda_graph=False)
    opts["hazards"].update(fp16=cuda_mixed, cuda_only=False)
    opts["distance"]["metric_depth"].update(half=cuda_mixed, cuda_only=False, cuda_graph=False,
                                              attention="sdpa" if cuda_mixed else "eager", depth_only=True)


def benchmark(cfg, images, digests, repeats, *, cuda_mixed=False):
    import torch
    from ruralav.config import resolve_device, resolve_path
    from ruralav.perception.inference import detection_rows
    from ruralav.perception.segmentation import build_segmenter
    from ruralav.perception.metric_depth import build_metric_depth
    from ruralav.perception.obstacles import ObstacleDetector
    from ruralav.perception.hazards import build_hazard_detector

    device = resolve_device(cfg)
    benchmark_options(cfg, device, cuda_mixed)
    seg = cfg["segmentation"]["segformer"]
    opts = cfg["obstacles"]
    segmenter = build_segmenter(cfg, device, 640, 480)
    detector = ObstacleDetector(cfg, device)
    hazard = build_hazard_detector(cfg, device)
    depth = build_metric_depth(cfg, device)
    if depth is None or hazard is None:
        raise RuntimeError("Four-model comparison requires both hazard and depth weights")

    def boxes(model, image, ids, limit):
        return detection_rows(model.model, None, image, device=model.device, conf=model.low_conf,
                              imgsz=model.imgsz, classes=ids, max_det=limit, verbose=False, **model.precision)

    stages = {"road": segmenter.predict, "detection": lambda im: boxes(detector, im, detector.predict_ids, 100),
              "hazard": lambda im: boxes(hazard, im, hazard.class_ids, 50),
              "depth": lambda im: depth.predict(im, 268.511)}
    weights = [resolve_path(opts["weights"]), resolve_path(opts["hazards"]["weights"]), depth.weights]
    folder = resolve_path(seg["model_dir"])
    weights.extend(sorted(f for f in folder.iterdir() if f.suffix in (".bin", ".safetensors", ".json")))
    model_hashes = []
    for path in weights:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024*1024), b""):
                digest.update(block)
        model_hashes.append(digest.hexdigest())
    values = {"inputs": digests, "models": np.asarray(model_hashes)}
    samples = {key: [] for key in (*stages, "serial_total")}
    for epoch in range(-1, repeats):
        for i, frame in enumerate(images[:1] if epoch == -1 else images):
            start = perf_counter()
            for name, stage in stages.items():
                before = perf_counter()
                out = stage(frame)  # all four stages return host arrays, including readback
                elapsed = (perf_counter() - before)*1e3
                if not (np.isfinite(out).any() if name == "depth" else np.isfinite(out).all()):
                    raise RuntimeError(f"Invalid {name} output at frame {i}")
                if epoch >= 0:
                    samples[name].append(elapsed)
                if epoch == 0:
                    if name in ("road", "depth"):
                        values.setdefault(name, []).append(out.copy())
                    else:
                        values[f"{name}_{i}"] = out.copy()
            if epoch >= 0:
                samples["serial_total"].append((perf_counter()-start)*1e3)
    for key in ("road", "depth"):
        values[key] = np.stack(values[key])
    stats = {k: dict(p50_ms=round(float(np.median(v)), 3),
                     p95_ms=round(float(np.percentile(v, 95)), 3)) for k, v in samples.items()}
    return values, dict(device=device, torch=str(torch.__version__),
                        precision="mixed_fp16_sdpa" if cuda_mixed else "fp32", batch=1,
                        images=len(images), repeats=repeats, warmup=1, timings=stats)


def main():
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from ruralav.config import load_config
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--config", default="configs/carla_cuda.yaml")
    parser.add_argument("--device", help="cpu, cuda or npu:N. Default uses the selected profile")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cuda-mixed", action="store_true", help="Test CUDA FP16 and SDPA against FP32")
    parser.add_argument("--out", required=True, type=Path, help="Output prefix, no extension")
    parser.add_argument("--reference", type=Path, help="Previous .npz from identical image files, in order")
    args = parser.parse_args()
    if args.repeats < 1 or args.out.suffix:
        parser.error("Choose repeats >= 1 and a prefix without an extension")
    if args.reference and args.reference.resolve() == args.out.with_suffix(".npz").resolve():
        parser.error("Choose a different output prefix from the reference")
    images, digests = read_images(args.images)
    cfg = load_config(args.config, overrides={"device": args.device} if args.device else None)
    values, summary = benchmark(cfg, images, digests, args.repeats, cuda_mixed=args.cuda_mixed)
    if args.reference:
        with np.load(args.reference, allow_pickle=False) as reference:
            summary["comparison"] = compare(dict(reference), values)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out.with_suffix(".npz"), **values)
    report = json.dumps(summary, indent=2, allow_nan=False)
    args.out.with_suffix(".json").write_text(report+"\n", encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
