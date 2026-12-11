"""Headless copy of the GUI playback loop at unlimited speed: real frames per second of a source tree.

  python gui_bench.py --video 29415_1 --start 2800 --frames 300 [--app TREE] [--out x.json] [--warm 24]
                      [--single] [--no-render] [--worker] [--set key=value ...]
  python gui_bench.py --compare a.json b.json

Per frame, as PlaybackWorker._advance/_emit do: take the decoded frame, decode the following one and hand it to
the pipeline as look-ahead (front-end process), process, draw the overlay and the steering sketch, convert both
to QImage. The cycle time is what limits the displayed frame rate. A digest of every FrameResult is stored so
that two source trees can be compared frame by frame (the networks run for real here).
--single: no front-end process.  --no-render: leave the drawing out.
--worker: drive the tree's own PlaybackWorker methods instead of the copy of its loop (for trees that change it).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
APP = PROJECT / "01_软件" / "rural_av_sim"
VIDEOS = PROJECT / "02_原始数据" / "行车录像"


def compare(a_path, b_path):
    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a_path, b_path))
    da, db = dict((f, p) for f, p in a["digests"]), dict((f, p) for f, p in b["digests"])
    common = sorted(set(da) & set(db))
    different = {f: [k for k in da[f] if da[f][k] != db[f].get(k)] for f in common}
    different = {f: v for f, v in different.items() if v}
    print(f"frames compared {len(common)}, different {len(different)}")
    fields = {}
    for f, names in different.items():
        for name in names:
            fields.setdefault(name, []).append(f)
    for name, frames in sorted(fields.items(), key=lambda item: -len(item[1])):
        print(f"   {name}: {len(frames)} frames, first {frames[:6]}")
    for key in ("cycle", "process", "render"):
        x, y = a["timing"][key], b["timing"][key]
        print(f"  {key:8s} mean {x['mean']:7.2f} -> {y['mean']:7.2f} ms   median {x['median']:7.2f} -> {y['median']:7.2f}")
    print(f"  frames per second {a['fps']:.2f} -> {b['fps']:.2f}  ({100.*(b['fps']/a['fps']-1.):+.1f}%)")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--video")
    a.add_argument("--start", type=int, default=2800)
    a.add_argument("--frames", type=int, default=300)
    a.add_argument("--warm", type=int, default=24)
    a.add_argument("--app", default=None)
    a.add_argument("--out", default=None)
    a.add_argument("--single", action="store_true")
    a.add_argument("--no-render", action="store_true")
    a.add_argument("--worker", action="store_true")
    a.add_argument("--set", action="append", default=[], help="config override, e.g. frontend_motion=false or segmentation.refinement.lookahead_frames=0")
    a.add_argument("--compare", nargs=2)
    args = a.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    here = Path(__file__).resolve().parent
    out = Path(args.out).resolve() if args.out else None
    app = Path(args.app).resolve() if args.app else APP
    video = VIDEOS / ("云E" + args.video + ".mp4")
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(here))
    sys.path.insert(0, str(app))
    os.chdir(app)
    import torch
    from ruralav import config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    from ruralav.viz.render import DEFAULT_LAYERS, Renderer
    from ruralav.gui.worker import to_qimage
    import backend_bench as bench
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = config.load_config(str(app / "configs" / "default.yaml") if app != APP else None)
    for item in args.set:
        key, _, text = item.partition("=")
        try:
            value = json.loads(text)
        except ValueError:
            value = text
        node = cfg
        *path, last = key.split(".")
        for name in path:
            node = node.setdefault(name, {})
        node[last] = value
        print("config", key, "=", repr(value), flush=True)
    source = VideoSource(video)
    pipe = Pipeline(cfg, video, source.width, source.height, front_process=not args.single)
    print("front-end process:", getattr(pipe, "_remote", None) is not None, flush=True)
    renderer = Renderer(pipe.cfg, pipe.cam)
    layers = {**DEFAULT_LAYERS, "bev": False}
    first = max(0, args.start - args.warm)
    source.seek(first)
    rows, digests, stages = [], [], {}
    worker = None
    if args.worker:
        from ruralav.gui.worker import PlaybackWorker
        worker = PlaybackWorker.__new__(PlaybackWorker)
        worker.cfg, worker.src, worker.pipe, worker.rend = cfg, source, pipe, renderer
        worker.playing, worker.speed, worker._quit, worker.layers = True, 0., False, layers
        worker.last, worker.cur, worker._ahead = None, -1, None
        from collections import deque
        worker.emit_times = deque(maxlen=20)
        sent = []
        worker.frame_ready = type("Signal", (), {"emit": staticmethod(lambda payload: sent.append(payload))})()
        if hasattr(worker, "_bench_setup"):
            worker._bench_setup()
    ahead = None
    total = args.warm + args.frames if first == args.start - args.warm else args.frames + args.start - first
    started_all = None
    for k in range(total):
        t0 = time.perf_counter()
        if worker is not None:
            if not worker._advance():
                break
            t2 = time.perf_counter()
            payload = sent[-1] if sent else None
            sent.clear()
            result = payload["result"] if payload else worker.last[1]
            idx = result.frame_idx
            t1 = t0 + (payload["proc_ms"] if payload else 0.)/1e3
        else:
            idx, img = ahead if ahead is not None else source.read()
            if img is None:
                break
            following = source.read()
            ahead = following if following[1] is not None else None
            if ahead is not None:
                result = pipe.process(idx, source.time_of(idx), img, (following[0], source.time_of(following[0]), following[1]))
            else:
                result = pipe.process(idx, source.time_of(idx), img)
            t1 = time.perf_counter()
            if not args.no_render:
                picture = renderer.draw(img, result, layers, (t1-t0)*1e3)
                sketch = renderer.draw_bev(result, (300, 300))
                to_qimage(picture), to_qimage(sketch)
            t2 = time.perf_counter()
        if idx < args.start:
            continue
        if started_all is None:
            started_all = t0
        rows.append(((t2-t0)*1e3, (t1-t0)*1e3, (t2-t1)*1e3))
        digests.append((idx, bench.parts(result)))
        for key, value in (result.timing_ms or {}).items():
            if isinstance(value, (int, float)):
                stages.setdefault(key, []).append(float(value))
    finished = time.perf_counter()
    if worker is not None and hasattr(worker, "_bench_finish"):
        worker._bench_finish()
        finished = time.perf_counter()
    source.close()
    pipe.close()
    data = np.asarray(rows)
    fps = len(rows)/(finished-started_all)
    timing = {name: dict(mean=float(data[:, i].mean()), median=float(np.median(data[:, i])), p90=float(np.percentile(data[:, i], 90)))
              for i, name in enumerate(("cycle", "process", "render"))}
    print(f"{len(rows)} frames from {args.start}: {fps:.2f} frames per second")
    for name, v in timing.items():
        print(f"  {name:8s} mean {v['mean']:7.2f} ms  median {v['median']:7.2f}  p90 {v['p90']:7.2f}")
    means = {k: float(np.mean(v)) for k, v in stages.items()}
    print("  stages (mean ms):", " ".join(f"{k}={v:.1f}" for k, v in sorted(means.items(), key=lambda kv: -kv[1]) if v >= .5))
    whole = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    print("  result digest", whole[:20])
    if out:
        out.write_text(json.dumps(dict(video=args.video, start=args.start, fps=fps, timing=timing, stages=means,
                                       digests=digests, total=whole)), encoding="utf-8")


if __name__ == "__main__":
    main()
