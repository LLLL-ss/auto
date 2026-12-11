"""End-to-end check with the software's own export: the whole pipeline (models included) on a stretch of a recording.

  python e2e_export.py --out e2e_after --video 29415_1 --start 133 --end 150 [--frames 2200 2300] [--app tree\\base\\...]

Runs ruralav.export.export_session with the default layers, then reads the exported steering.csv: frames with a
suggestion, frames whose confidence is below 0.50 (the low-confidence banner), and saves the given frames of
annotated.mp4 as PNG. With --app another source tree is used (its code and its configs\\default.yaml; models and
calibration from the project).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
APP = PROJECT / "01_软件" / "rural_av_sim"
VIDEOS = PROJECT / "02_原始数据" / "行车录像"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--video", default="29415_1")
    a.add_argument("--start", type=float, required=True)
    a.add_argument("--end", type=float, required=True)
    a.add_argument("--frames", type=int, nargs="*", default=[])
    a.add_argument("--app", type=Path, default=APP)
    args = a.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    video = next(p for p in sorted(VIDEOS.rglob("*.mp4")) if args.video in p.stem)
    app = args.app.resolve()
    other = app != APP.resolve()
    if other:
        os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(app))
    os.chdir(app)

    import cv2
    import ruralav
    from ruralav.config import load_config
    from ruralav.export import export_session
    from ruralav.planning import corridor_steering

    print(f"version {ruralav.__version__} | {video.name} | {args.start}-{args.end} s | steering code {corridor_steering.__file__}")
    cfg = load_config(str(app / "configs" / "default.yaml") if other else None)
    print("motion_support in the configuration used:", cfg["steering_wheel"]["corridor_control"].get("motion_support"),
          "| estimator reads it:", hasattr(corridor_steering.CorridorSteeringEstimator(cfg), "support_enabled"))
    folder, summary = export_session(cfg, str(video), str(out), args.start, args.end, True)
    print(f"folder {folder.name} | frames {summary['frames']} | {summary['throughput_fps']} fps (with video writing)")

    with open(folder / "steering.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    key = next(k for k in rows[0] if k in ("frame", "frame_index"))
    valid = [r for r in rows if r["valid"] == "1"]
    low = [r for r in valid if float(r["confidence"]) < .5]
    runs, previous = 0, None
    for r in low:
        frame = int(r[key])
        runs += previous is None or frame != previous + 1
        previous = frame
    print(f"steering.csv: {len(rows)} frames, {len(valid)} with a suggestion, confidence below 0.50 in {len(low)} "
          f"({100. * len(low) / max(1, len(valid)):.1f}%), in {runs} runs; frames with the support note: "
          f"{sum('实测转向印证分' in r['note'] for r in valid)}")
    by_frame = {int(r[key]): r for r in rows}
    for frame in args.frames:
        r = by_frame.get(frame)
        if r is None:
            print(f"frame {frame}: not exported")
            continue
        print(f"frame {frame}: valid={r['valid']} direction={r['direction']} angle={r['vehicle_turn_angle_deg']} "
              f"confidence={r['confidence']} source={r.get('steering_corridor_source', '')}")
        print("    note: " + r["note"][:400])
    first = min(by_frame)
    capture = cv2.VideoCapture(str(folder / "annotated.mp4"))
    for frame in args.frames:
        if frame not in by_frame:
            continue
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame - first)
        ok, image = capture.read()
        if ok:
            target = out / f"frame_{frame}.png"
            cv2.imencode(".png", image)[1].tofile(str(target))
            print(f"saved {target.name} {image.shape[1]} x {image.shape[0]}")
    capture.release()


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
