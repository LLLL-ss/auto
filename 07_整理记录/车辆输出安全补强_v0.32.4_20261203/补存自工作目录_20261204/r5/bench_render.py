"""What drawing costs per frame in playback, next to the recognition itself (read-only for the project).

The pipeline processes real frames once; the results are kept and then drawn repeatedly exactly as the
playback thread does (gui.worker.PlaybackWorker._emit): Renderer.draw with the window's default layers,
Renderer.draw_bev at 300x300, and the two conversions to QImage. Drawing is timed alone, so the figures do
not depend on the graphics card being busy.

    python bench_render.py [output.json]         uses the project tree in the working copy
"""
from __future__ import annotations

import cProfile
import io
import json
import os
import pstats
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
APP = Path(os.environ.get("RURALAV_TREE", r"d:\codex_paper\自动驾驶项目\01_软件\rural_av_sim"))
VIDEOS = Path(r"d:\codex_paper\自动驾驶项目\02_原始数据\行车录像")
sys.path.insert(0, str(APP))

from ruralav.config import load_config  # noqa: E402
from ruralav.pipeline import Pipeline  # noqa: E402
from ruralav.video import VideoSource  # noqa: E402
from ruralav.gui.worker import to_qimage  # noqa: E402
from ruralav.viz.render import DEFAULT_LAYERS, Renderer  # noqa: E402

WINDOWS = (("云E29415_1", 2127, 64), ("云E29729_1", 1160, 64), ("云E29729_1", 9950, 64))
LAYERS = {**DEFAULT_LAYERS, "bev": False}       # as PlaybackWorker starts with


def collect():
    kept = []
    for name, start, count in WINDOWS:
        video = VIDEOS / f"{name}.mp4"
        cfg = load_config(None)
        src = VideoSource(video)
        pipe = Pipeline(cfg, video, src.width, src.height)
        try:
            renderer = Renderer(pipe.cfg, pipe.cam)
            src.seek(start)
            for i in range(count + 8):
                idx, image = src.read()
                if image is None:
                    break
                t0 = time.perf_counter()
                result = pipe.process(idx, src.time_of(idx), image)
                if i >= 8:
                    kept.append((renderer, image, result, (time.perf_counter() - t0) * 1e3))
        finally:
            pipe.close()
            src.close()
    return kept


def timed(fn, repeat=5):
    values = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        values.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(values), out


def main() -> None:
    kept = collect()
    rows = []
    for renderer, image, result, proc_ms in kept:
        draw_ms, vis = timed(lambda: renderer.draw(image, result, LAYERS, proc_ms))
        bev_ms, bev = timed(lambda: renderer.draw_bev(result, (300, 300)))
        convert_ms, _ = timed(lambda: (to_qimage(vis), to_qimage(bev)))
        rows.append({"frame": result.frame_idx, "process_ms": proc_ms, "draw_ms": draw_ms, "bev_ms": bev_ms,
                     "to_qimage_ms": convert_ms, "objects": len(result.obstacles)})
    mean = lambda key: round(statistics.fmean(r[key] for r in rows), 2)  # noqa: E731
    summary = {"frames": len(rows), "process_ms_single_process_mean": mean("process_ms"), "draw_ms_mean": mean("draw_ms"),
               "bev_ms_mean": mean("bev_ms"), "to_qimage_ms_mean": mean("to_qimage_ms"),
               "drawing_total_ms_mean": round(mean("draw_ms") + mean("bev_ms") + mean("to_qimage_ms"), 2),
               "draw_ms_p90": round(sorted(r["draw_ms"] for r in rows)[int(.9 * len(rows))], 2)}
    print(json.dumps(summary, ensure_ascii=False))
    profile = cProfile.Profile()
    profile.enable()
    for renderer, image, result, proc_ms in kept:
        renderer.draw(image, result, LAYERS, proc_ms)
        renderer.draw_bev(result, (300, 300))
    profile.disable()
    stream = io.StringIO()
    pstats.Stats(profile, stream=stream).sort_stats("cumulative").print_stats(28)
    text = stream.getvalue().replace(str(APP) + "\\", "").replace("E:\\Python\\lib\\site-packages\\", "")
    print(f"profile of draw + draw_bev over {len(kept)} frames (profiler overhead included):")
    print("\n".join(line for line in text.splitlines() if line.strip())[:6000])
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps({"summary": summary, "frames": rows}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")


if __name__ == "__main__":
    main()
