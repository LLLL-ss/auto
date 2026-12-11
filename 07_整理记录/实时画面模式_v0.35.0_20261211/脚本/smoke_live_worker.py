"""端到端冒烟：把一段录像按原帧率“当摄像头”实时出帧，跑真实的 PlaybackWorker（实时模式）。

用法：python smoke_live_worker.py <录像> [运行秒数]
"""
import dataclasses
import math
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "01_软件" / "rural_av_sim"
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import ruralav  # noqa: E402,F401
import ruralav.pipeline  # noqa: E402,F401  先于 PyQt5 加载 torch 的 DLL（同 gui/app.py）
from ruralav import live  # noqa: E402
from ruralav.config import load_config  # noqa: E402

VIDEO = sys.argv[1] if len(sys.argv) > 1 else ""
RUN_S = float(sys.argv[2]) if len(sys.argv) > 2 else 25.
RealCapture = cv2.VideoCapture


class PacedCamera:
    """按录像帧率出帧的“摄像头”：处理跟不上时，中间的帧照样过去（和真实相机一样）。"""
    def __init__(self, source, api=None):
        self.cap = RealCapture(VIDEO)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.
        self.t0 = None
        self.n = 0

    def isOpened(self):
        return self.cap.isOpened()

    def set(self, *a):
        return True

    def get(self, prop):
        return self.fps if prop == cv2.CAP_PROP_FPS else self.cap.get(prop)

    def read(self):
        if self.t0 is None:
            self.t0 = time.perf_counter()
        due = self.t0 + self.n / self.fps
        delay = due - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        self.n += 1
        return self.cap.read()

    def release(self):
        self.cap.release()


def main():
    global frames
    live.cv2.VideoCapture = PacedCamera

    from PyQt5.QtCore import QCoreApplication, QTimer  # noqa: E402
    from ruralav.gui.worker import PlaybackWorker  # noqa: E402

    app = QCoreApplication(sys.argv)
    cfg = load_config()
    worker = PlaybackWorker(cfg, "live:0", live_options={"name": "云E29729", "speed_kmh": 25., "record": True,
                                                          "record_dir": "outputs/live_records_smoke"})
    frames, meta, statuses, errors = [], {}, [], []
    worker.opened.connect(lambda m: (meta.update(m), worker.send("play")))
    worker.frame_ready.connect(frames.append)
    worker.status.connect(statuses.append)
    worker.failed.connect(errors.append)
    started = time.perf_counter()


    def tick():
        if errors or not worker.isRunning() and frames:
            app.quit()
            return
        if meta and frames and time.perf_counter() - started > RUN_S + 60:
            app.quit()


    play_start = {}


    def on_first(d):
        if "t" not in play_start and d.get("playing"):
            play_start["t"] = time.perf_counter()
            QTimer.singleShot(int(RUN_S * 1000), lambda: worker.send("live_speed", 0.))
            QTimer.singleShot(int((RUN_S + 3) * 1000), lambda: (worker.stop(), None))


    worker.frame_ready.connect(on_first)
    worker.finished.connect(app.quit)
    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(200)
    worker.start()
    app.exec_()
    worker.wait(10000)

    if errors:
        print("FAILED\n", errors[-1])
        sys.exit(1)
    playing = [d for d in frames if d.get("playing")]
    print("meta:", {k: meta.get(k) for k in ("live", "source", "size", "fps", "record_path", "record_error")})
    print("profile:", meta.get("info", {}).get("profile"), "| speed source:", meta.get("info", {}).get("speed_source"))
    print("frames emitted:", len(frames), "while playing:", len(playing))
    if len(playing) > 2:
        span = playing[-1]["result"].t_s - playing[0]["result"].t_s
        print(f"processed fps: {(len(playing) - 1) / span:.2f}  (camera {playing[-1].get('live_capture_fps', 0):.1f})")
        lat = [d["live_latency_ms"] for d in playing if math.isfinite(d.get("live_latency_ms", math.nan))]
        print(f"latency ms median {statistics.median(lat):.0f}  p90 {sorted(lat)[int(.9 * len(lat))]:.0f}")
        print("dropped:", playing[-1]["live_dropped"], "grabbed:", playing[-1]["live_grabbed"],
              "recorded:", playing[-1]["live_recorded"])
        ts = [d["result"].t_s for d in playing]
        print("t monotonic:", all(b > a for a, b in zip(ts, ts[1:])))
        r = playing[-1]["result"]
        names = [f.name for f in dataclasses.fields(r)]
        print("result fields:", [n for n in names if any(k in n for k in ("steer", "advis", "predict", "corridor"))])
        from ruralav.vehicle.mapping import recorded_speed_kmh
        speeds = [(round(recorded_speed_kmh(d["result"]), 1), d["result"].prediction.speed_source) for d in playing]
        print("speed (first, last):", speeds[0], speeds[-1])
        from collections import Counter
        from ruralav.vehicle.mapping import target_from_result
        ratio = float(cfg["steering_wheel"].get("steering_ratio") or 15.)
        for label, part in (("25 km/h", [d for d in playing if d["result"].prediction.raw_speed_mps > 1]),
                            ("0 km/h", [d for d in playing if not d["result"].prediction.raw_speed_mps > 1])):
            turns = [d["result"].steering_wheel_turn for d in part]
            ok = [t for t in turns if t.valid]
            print(f"[{label}] frames {len(part)}  steering valid {len(ok)}  kinds {Counter(t.measurement_kind for t in turns).most_common(3)}")
            if ok:
                angles = [t.angle_deg for t in ok]
                print(f"   angle range {min(angles):.1f} .. {max(angles):.1f} deg")
            print("   notes:", [n for n, _ in Counter(t.note for t in turns if not t.valid).most_common(2)])
            modes = Counter(target_from_result(d["result"], cfg["vehicle"], ratio).mode for d in part)
            print("   vehicle drive modes:", modes.most_common())
        print("advisory last:", getattr(getattr(r, "advisory", None), "state", None))
    print("last statuses:", statuses[-4:])


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
