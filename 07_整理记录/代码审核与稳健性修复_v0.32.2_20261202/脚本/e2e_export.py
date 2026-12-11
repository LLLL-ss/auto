"""End to end with the software's own export (models included) on a stretch of a recording, from a given source tree.

  python e2e_export.py --out <folder> [--app <another source tree>] [--video 29415_1] [--start 133] [--end 143]

With --app another source tree is used (its code; models, configs and calibration from the project). Two such
exports are compared with export_diff.py.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
APP = PROJECT / "01_软件" / "rural_av_sim"
VIDEOS = PROJECT / "02_原始数据" / "行车录像"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--video", default="29415_1")
    a.add_argument("--start", type=float, default=133.)
    a.add_argument("--end", type=float, default=143.)
    args = a.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    app = args.app.resolve()
    if app != APP.resolve():
        os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(app))
    os.chdir(app)

    import ruralav
    from ruralav import export, pipeline
    from ruralav.config import load_config

    video = next(p for p in sorted(VIDEOS.rglob("*.mp4")) if args.video in p.stem)
    print(f"version {ruralav.__version__} | export code {export.__file__} | pipeline code {pipeline.__file__}")
    print(f"{video.name} | {args.start}-{args.end} s")
    folder, summary = export.export_session(load_config(), str(video), str(out), args.start, args.end, True)
    size = (folder / "annotated.mp4").stat().st_size
    print(f"folder {folder.name} | frames {summary['frames']} | {summary['throughput_fps']} fps (with video writing) | "
          f"annotated.mp4 {size} bytes | files {sorted(p.name for p in folder.iterdir())}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
