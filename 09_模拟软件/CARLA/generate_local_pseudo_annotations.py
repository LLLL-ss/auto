"""Generate isolated pseudo annotations for the sealed CARLA training pool.

This fallback deliberately does not touch ``test`` and does not change the
training manifest's human-review or ``training_ready`` fields.  It combines
the project's local Cityscapes SegFormer and YOLO checkpoints only to make a
reviewable candidate set while the requested Magpie image provider is
unavailable.  The output is marked ``local_pseudo`` everywhere.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

# Keep Transformers from importing the incompatible optional TensorFlow stack
# that is installed in the shared runtime.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_FLAX", "0")
import numpy as np
import torch
from PIL import Image
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
from ultralytics import YOLO


TRAIN_MAPS = {
    "Town01", "Town01_Opt", "Town02", "Town02_Opt",
    "Town03", "Town03_Opt", "Town04", "Town04_Opt",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=Path("datasets/carla_map_split_v1"))
    p.add_argument("--model-root", type=Path, default=Path("01_软件/rural_av_sim/models"))
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = args.dataset.resolve()
    manifest_path = root / "train" / "manifest_train_pool.csv"
    out = root / "train" / "auto_annotations"
    masks_dir, labels_dir = out / "masks", out / "labels"
    masks_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows = [r for r in rows if r.get("partition") == "train" and r.get("map") in TRAIN_MAPS]
    if args.limit:
        rows = rows[: args.limit]
    if any(Path(r["dataset_image_path"]).resolve().is_relative_to(root / "test") for r in rows):
        raise RuntimeError("test 图像混入训练伪标注队列")

    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = args.model_root / "segformer-b0-finetuned-cityscapes-1024-1024"
    processor = SegformerImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
    segmenter = SegformerForSemanticSegmentation.from_pretrained(str(model_dir), local_files_only=True)
    segmenter.to(device).eval()
    detector = YOLO(str(args.model_root / "yolo" / "yolo26s.pt"))
    hazard_detector = YOLO(str(args.model_root / "yolo" / "hazard_yolo26s_terrabig3ft_20261117.pt"))

    manifest_rows = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        paths = [Path(r["dataset_image_path"]) for r in batch]
        images = [Image.open(p).convert("RGB") for p in paths]
        with torch.inference_mode():
            encoded = processor(images=images, return_tensors="pt")
            logits = segmenter(pixel_values=encoded["pixel_values"].to(device)).logits
            masks = logits.argmax(1).detach().cpu().numpy() == 0
        detections = detector.predict(source=[str(p) for p in paths], imgsz=640, conf=args.conf,
                                      device=0 if device.type == "cuda" else "cpu", verbose=False)
        hazards = hazard_detector.predict(source=[str(p) for p in paths], imgsz=640, conf=args.conf,
                                          device=0 if device.type == "cuda" else "cpu", verbose=False)
        for row, image, road, result, hazard in zip(batch, images, masks, detections, hazards):
            sid = row["sample_id"]
            mask_path = masks_dir / f"{sid}.png"
            Image.fromarray(road.astype(np.uint8), mode="L").resize(image.size, Image.Resampling.NEAREST).save(mask_path)
            objects = []
            for source, names in ((result, detector.names), (hazard, hazard_detector.names)):
                if source.boxes is None:
                    continue
                for box in source.boxes:
                    xyxy = [float(v) for v in box.xyxy[0].detach().cpu().tolist()]
                    cls = int(box.cls[0].detach().cpu().item())
                    conf = float(box.conf[0].detach().cpu().item())
                    objects.append({"class": str(names.get(cls, cls)), "bbox_xyxy": xyxy,
                                    "confidence": round(conf, 6), "source": "local_checkpoint"})
            speed = float(row.get("speed_kmh") or 0.0)
            brake = float(row.get("brake") or 0.0)
            steer = float(row.get("steer") or 0.0)
            failure = row.get("failure_type", "")
            action = "stop" if brake >= 0.7 or failure else ("slow" if speed < 5 else "keep_lane")
            label = {"schema_version": "carla_auto_annotation_v1", "sample_id": sid,
                     "image_width": image.width, "image_height": image.height,
                     "road_mask": str(mask_path), "road_mask_source": "local_segformer_pseudo",
                     "obstacles": objects, "driving": {"speed_kmh": speed, "brake": brake,
                     "steer": steer, "recommended_action": action, "source": "telemetry_heuristic"},
                     "annotation_status": "local_pseudo_pending_review",
                     "provider_requested": "super-ai/gpt-6.1-terra",
                     "provider_image_result": "unavailable_503"}
            label_path = labels_dir / f"{sid}.json"
            label_path.write_text(json.dumps(label, ensure_ascii=False, indent=2), encoding="utf-8")
            manifest_rows.append({"sample_id": sid, "map": row["map"], "partition": "train",
                                  "image": row["dataset_image_path"], "mask": str(mask_path),
                                  "label": str(label_path), "annotation_status": "local_pseudo_pending_review",
                                  "training_ready": "false", "provider": "super-ai/gpt-6.1-terra",
                                  "provider_result": "503_service_unavailable"})
        for image in images:
            image.close()
        if (start // args.batch_size) % 20 == 0:
            print(f"processed={min(start + len(batch), len(rows))}/{len(rows)}", flush=True)

    manifest_out = out / "manifest_auto.csv"
    fields = list(manifest_rows[0]) if manifest_rows else ["sample_id"]
    with manifest_out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(manifest_rows)
    report = {"created_at": datetime.now(timezone.utc).isoformat(), "count": len(manifest_rows),
              "source_manifest": str(manifest_path), "source_manifest_sha256": sha256(manifest_path),
              "maps": sorted({r["map"] for r in manifest_rows}), "test_touched": False,
              "status": "local_pseudo_pending_review", "training_ready": False,
              "requested_provider": "super-ai/gpt-6.1-terra", "provider_result": "503_service_unavailable",
              "models": {"road": str(model_dir), "objects": "yolo26s.pt",
                         "hazards": "hazard_yolo26s_terrabig3ft_20261117.pt"}}
    (out / "run_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
