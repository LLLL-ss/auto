"""End to end, with the real models: the front-end process is killed while it is idle between two frames
(the state it is in while playback is paused or stepped). Does processing continue in one process?

  python e2e_front_end_death.py [--app <another source tree>] [--video 29415_1] [--start 133] [--frames 20] [--kill 8]

With --app another source tree is used (its code; models, configs and calibration from the project).
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
APP = PROJECT / "01_软件" / "rural_av_sim"
VIDEOS = PROJECT / "02_原始数据" / "行车录像"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--video", default="29415_1")
    a.add_argument("--start", type=float, default=133.)
    a.add_argument("--frames", type=int, default=20)
    a.add_argument("--kill", type=int, default=8, help="kill the front-end process before this frame of the run")
    args = a.parse_args()
    app = args.app.resolve()
    if app != APP.resolve():
        os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(app))
    os.chdir(app)
    logging.basicConfig(level=logging.WARNING, format="    log %(levelname)s %(name)s: %(message)s")

    import ruralav
    from ruralav.config import load_config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource

    video = next(p for p in sorted(VIDEOS.rglob("*.mp4")) if args.video in p.stem)
    print(f"version {ruralav.__version__} | code {Path(ruralav.__file__).parent} | {video.name} from {args.start} s")
    src = VideoSource(video)
    pipe = Pipeline(load_config(), video, src.width, src.height, front_process=True)
    print("front-end process started:", pipe._remote is not None)
    src.seek(int(round(args.start * src.fps)))
    done = 0
    try:
        for k in range(args.frames):
            idx, image = src.read()
            if k == args.kill and pipe._remote is not None:
                process = pipe._remote.process
                process.kill()
                process.join(10)
                print(f"-- front-end process killed before frame {idx} (alive: {process.is_alive()})")
            started = time.perf_counter()
            try:
                result = pipe.process(idx, src.time_of(idx), image)
            except Exception as exc:                # noqa: BLE001
                print(f"frame {idx}: {type(exc).__name__}: {exc}  -> processing stops here")
                break
            done += 1
            turn = result.vehicle_turn
            print(f"frame {idx}: front-end process in use: {pipe._remote is not None} | road {result.road.status} | "
                  f"advice {result.advisory.state} | turn valid {turn.valid} | obstacles {len(result.obstacles)} | "
                  f"{(time.perf_counter() - started) * 1e3:.0f} ms")
    finally:
        pipe.close()
        src.close()
    print(f"processed {done} of {args.frames} frames")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
