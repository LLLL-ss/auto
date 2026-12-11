"""End-to-end check with the software's own export (the project code as it is on disk).

    python e2e_export.py --out e2e [--video 29415_1] [--start 180.0] [--end 187.5] [--frames 2907 2930 2964]

Runs ruralav.export.export_session on a short stretch with the centre-line layer switched on, prints the
exported values at the given frames and saves those frames of annotated.mp4 as PNG next to the export.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
APP = PROJECT / "01_软件" / "rural_av_sim"
VIDEOS = PROJECT / "02_原始数据" / "行车录像"
FRAME_COLUMNS = ["status", "confidence", "advisory", "advisory_reason", "vehicle_turn_direction",
                 "vehicle_turn_angle_deg", "vehicle_turn_valid", "vehicle_turn_confidence", "corridor_available",
                 "t_total_ms"]


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--video", default="29415_1")
    a.add_argument("--start", type=float, default=180.0)
    a.add_argument("--end", type=float, default=187.5)
    a.add_argument("--frames", type=int, nargs="*", default=[2907, 2930, 2964])
    a.add_argument("--app", type=Path, default=APP)
    args = a.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    video = next(p for p in sorted(VIDEOS.rglob("*.mp4")) if args.video in p.stem)
    app = args.app.resolve()
    other = app != APP.resolve()
    if other:
        # another source tree (--app): its code and its configs\default.yaml; models and calibration from the project
        os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(app))
    os.chdir(app)

    import cv2
    import ruralav
    from ruralav.config import load_config
    from ruralav.export import export_session
    from ruralav.viz.render import DEFAULT_LAYERS, LAYERS

    layers = {**DEFAULT_LAYERS, "centerline": True}
    print(f"version {ruralav.__version__} | {video.name} | {args.start}-{args.end} s" + (f" | source tree {app}" if other else ""))
    print("layers: " + ", ".join(f"{LAYERS[k]}={'on' if layers.get(k) else 'off'}" for k in LAYERS))
    cfg = load_config(str(app / "configs" / "default.yaml") if other else None)
    folder, summary = export_session(cfg, str(video), str(out), args.start, args.end, True, layers)
    print(f"folder {folder.name} | frames {summary['frames']} | {summary['throughput_fps']} fps (with video writing)")
    print("files: " + ", ".join(sorted(p.name for p in folder.iterdir())))

    with open(folder / "frames.csv", encoding="utf-8-sig", newline="") as f:
        rows = {int(r["frame"]): r for r in csv.DictReader(f)}
    with open(folder / "steering.csv", encoding="utf-8-sig", newline="") as f:
        steering = list(csv.DictReader(f))
    key = next((k for k in (steering[0] if steering else {}) if k in ("frame", "frame_index")), None)
    steering = {int(r[key]): r for r in steering} if key else {}
    for frame in args.frames:
        row = rows.get(frame)
        if row is None:
            print(f"frame {frame}: not exported")
            continue
        print(f"frame {frame}: " + " | ".join(f"{k}={row[k]}" for k in FRAME_COLUMNS if k in row))
        extra = {k: v for k, v in steering.get(frame, {}).items()
                 if any(word in k for word in ("note", "source", "corridor", "guidance_distance")) and v != ""}
        if extra:
            print("    steering.csv: " + json.dumps(extra, ensure_ascii=False)[:600])
    states = {}
    for row in rows.values():
        states[row["advisory"]] = states.get(row["advisory"], 0)+1
    print(f"advice over the {len(rows)} frames: {states}")
    low = sum("道路几何置信度低" in row["advisory_reason"] for row in rows.values())
    print(f"frames whose advice reason is the low road geometry confidence: {low}")

    first = min(rows)
    capture = cv2.VideoCapture(str(folder / "annotated.mp4"))
    for frame in args.frames:
        if frame not in rows:
            continue
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame-first)
        ok, image = capture.read()
        if ok:
            target = out / f"frame_{frame}.png"
            cv2.imencode(".png", image)[1].tofile(str(target))
            print(f"saved {target.name} {image.shape[1]} x {image.shape[0]}")
    capture.release()


if __name__ == "__main__":
    main()
