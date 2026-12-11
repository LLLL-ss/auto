"""The real main window (off-screen) playing a recording: when does the vehicle side get each frame result?

  python gui_timing.py --out ..\\复现输出\\gui_after.txt [--app tree\\base\\01_软件\\rural_av_sim] [--video 29415_1]
                       [--start 133] [--frames 160]

Wraps, before the window is built, MainWindow._on_frame (where the playback worker's results arrive in the window),
then the vehicle panel's on_frame and the three drawing calls (picture, right-hand panel, plot). For every displayed
frame: from entering the slot to the vehicle panel getting the result, and the time the drawing calls took. v0.32.4
drew the frame before handing the result to the vehicle panel; v0.32.5 hands it over first. The vehicle link stays
disconnected: this is when the result reaches the vehicle side, where the link takes the clock and plans.
Jumps to --start seconds as the keyboard seek does, then plays; the frames after the jump are counted.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
APP = PROJECT / "01_软件" / "rural_av_sim"
VIDEOS = PROJECT / "02_原始数据" / "行车录像"


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--video", default="29415_1")
    a.add_argument("--start", type=float, default=133.)
    a.add_argument("--frames", type=int, default=160)
    args = a.parse_args()
    out = args.out.resolve()
    app_dir = args.app.resolve()
    if app_dir != APP.resolve():
        os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(app_dir))
    os.chdir(app_dir)

    import numpy as np
    import ruralav
    from ruralav import pipeline  # noqa: F401  (torch before Qt on Windows)
    from PyQt5.QtWidgets import QApplication
    from ruralav.gui.main_window import MainWindow

    rows, current = [], {}
    slot = MainWindow._on_frame

    def timed_slot(self, d):
        current.clear()
        current["entered"] = time.perf_counter()
        try:
            slot(self, d)
        finally:
            if "vehicle" in current:        # shown; obsolete seek or drag frames return before that
                rows.append((d["result"].frame_idx, current["vehicle"], current.get("drawing", 0.)))

    MainWindow._on_frame = timed_slot
    video = next(p for p in sorted(VIDEOS.rglob("*.mp4")) if args.video in p.stem)
    qt = QApplication(sys.argv[:1])
    win = MainWindow()
    win.resize(1500, 900)
    win.show()

    def wrap(owner, name, record):
        call = getattr(owner, name)

        def wrapped(*args, **kwargs):
            started = time.perf_counter()
            try:
                return call(*args, **kwargs)
            finally:
                record(started)
        setattr(owner, name, wrapped)

    def vehicle(started):
        if "entered" in current:
            current["vehicle"] = (started - current["entered"]) * 1e3

    def drawing(started):
        if "entered" in current:
            current["drawing"] = current.get("drawing", 0.) + (time.perf_counter() - started) * 1e3

    wrap(win.vehicle, "on_frame", vehicle)
    for owner, name in ((win.view, "set_image"), (win.panel, "update_result"), (win.plot, "add")):
        wrap(owner, name, drawing)

    def spin(until, timeout=300.):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            qt.processEvents()
            if until():
                return True
            time.sleep(.005)
        return False

    win.open_video(str(video))
    assert spin(lambda: win.meta is not None and not win._loading), "the first frame did not arrive"
    frame = int(round(args.start * win.meta["fps"]))
    win.slider.setValue(frame)
    win._seek_keyboard(frame)
    assert spin(lambda: win._seek_target is None and not win.user_seeking), "the jump did not finish"
    first = len(rows)
    win._send("play")
    assert spin(lambda: len(rows) - first >= args.frames, timeout=600.), "playback did not deliver the frames"
    win._send("pause")
    spin(lambda: False, timeout=1.)
    played = rows[first:first + args.frames]
    to_vehicle = np.array([row[1] for row in played])
    drawn = np.array([row[2] for row in played])

    def stats(values):
        return (f"median {np.median(values):.2f} ms, 90th percentile {np.percentile(values, 90):.2f} ms, "
                f"max {values.max():.2f} ms")

    lines = [f"version {ruralav.__version__} | code {Path(ruralav.__file__).parent} | {video.name} | from "
             f"{args.start:g} s: frames {played[0][0]}..{played[-1][0]} ({len(played)} displayed)",
             f"result arrives in the window -> the vehicle panel gets it: {stats(to_vehicle)}",
             f"drawing (picture + right-hand panel + plot):            {stats(drawn)}"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", "utf-8")
    print("\n".join(lines), flush=True)
    win.close()
    spin(lambda: not win.isVisible(), timeout=30.)
    return 0


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
