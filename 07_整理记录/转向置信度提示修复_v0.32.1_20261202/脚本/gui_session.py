"""The real main window (off-screen), playback worker and pipeline on a bend: is the notice at the top shown?

  python gui_session.py --out gui_after [--app tree\\base\\01_软件\\rural_av_sim] [--video 29415_1] [--start 139.5]
                        [--frames 96] [--shots 2260 2300]

Opens the recording, jumps to --start seconds as the keyboard seek does, plays --frames frames and records for
every displayed frame what the right-hand panel shows: the notice at its top (hidden or its text), the confidence
bar, the angle. Saves a picture of the whole window at the --shots frames. The vehicle link stays disconnected.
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
    a.add_argument("--start", type=float, default=139.5)
    a.add_argument("--frames", type=int, default=96)
    a.add_argument("--shots", type=int, nargs="*", default=[2260, 2300])
    args = a.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    app_dir = args.app.resolve()
    if app_dir != APP.resolve():
        os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(app_dir))
    os.chdir(app_dir)

    import ruralav
    from ruralav import pipeline  # noqa: F401  (torch before Qt on Windows)
    from PyQt5.QtWidgets import QApplication
    from ruralav.gui.main_window import MainWindow

    video = next(p for p in sorted(VIDEOS.rglob("*.mp4")) if args.video in p.stem)
    qt = QApplication(sys.argv[:1])
    win = MainWindow()
    win.resize(1500, 900)
    win.show()
    rows, shots = [], set(args.shots)
    update = win.panel.update_result

    def recorded(d):
        update(d)
        r = d["result"]
        turn = r.vehicle_turn
        rows.append((r.frame_idx, not win.panel.banner.isHidden(), win.panel.banner.text() if not win.panel.banner.isHidden() else "",
                     win.panel.conf.value(), win.panel.vals["turn"].text(), turn.corridor_source))
        if r.frame_idx in shots:
            qt.processEvents()
            win.grab().save(str(out / f"window_{r.frame_idx}.png"))
    win.panel.update_result = recorded

    def spin(until, timeout=300.):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            qt.processEvents()
            if until():
                return True
            time.sleep(.01)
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
    played = rows[first:]
    shown = [row for row in played if row[1]]
    print(f"version {ruralav.__version__} | code {Path(ruralav.__file__).parent} | {video.name} | jumped to frame {frame}, "
          f"played frames {played[0][0]}..{played[-1][0]} ({len(played)} displayed)")
    print(f"notice at the top of the panel shown in {len(shown)} of {len(played)} displayed frames ({100. * len(shown) / len(played):.1f}%)")
    texts = {}
    for row in shown:
        texts[row[2]] = texts.get(row[2], 0) + 1
    for text, count in sorted(texts.items(), key=lambda item: -item[1]):
        print(f"   {count:4d} x {text}")
    with (out / "panel_frames.csv").open("w", encoding="utf-8-sig") as stream:
        stream.write("frame,notice_shown,notice_text,confidence_percent,angle_text,corridor_source\n")
        for row in played:
            stream.write(f"{row[0]},{int(row[1])},{row[2]},{row[3]},{row[4]},{row[5]}\n")
    for row in played[::12]:
        print(f"   frame {row[0]}: angle {row[4]:>9s}  confidence {row[3]:3d}%  notice: {row[2] if row[1] else '(hidden)'}")
    win.close()
    spin(lambda: not win.isVisible(), timeout=30.)
    return 0


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
