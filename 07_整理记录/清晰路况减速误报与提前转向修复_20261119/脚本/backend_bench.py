"""Record the neural-network outputs of a window once, then replay the rest of the pipeline on them.

The replay runs no network: every later stage receives exactly the recorded arrays, so two source trees can be
compared frame by frame (digest of the complete FrameResult) and timed without the GPU.

  python backend_bench.py record --video 29415_1 --start 2800 --frames 300 --dir rec_29415_1_2800
  python backend_bench.py replay --dir rec_29415_1_2800 [--app TREE] [--out replay_base.json] [--repeat 2]
  python backend_bench.py compare a.json b.json
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
APP = PROJECT / "01_软件" / "rural_av_sim"
VIDEOS = PROJECT / "02_原始数据" / "行车录像"
SKIP = {"timing_ms"}


def feed(h, value, depth=0, seen=None):
    """Order-stable digest of nested results; timings are left out."""
    if depth > 12:
        h.update(b"<deep>")
        return
    if value is None or isinstance(value, (bool, int, str, bytes)):
        h.update(repr(value).encode("utf-8"))
    elif isinstance(value, float):
        h.update(np.float64(value).tobytes())
    elif isinstance(value, np.generic):
        h.update(str(value.dtype).encode() + np.asarray(value).tobytes())
    elif isinstance(value, np.ndarray):
        h.update(f"{value.dtype}{value.shape}".encode())
        h.update(np.ascontiguousarray(value).tobytes() if value.dtype != object else repr(value.tolist()).encode("utf-8"))
    elif isinstance(value, dict):
        for key in sorted(value, key=repr):
            if key in SKIP:
                continue
            h.update(repr(key).encode("utf-8"))
            feed(h, value[key], depth + 1)
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else value
        h.update(f"[{len(items)}".encode())
        for item in items:
            feed(h, item, depth + 1)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        h.update(type(value).__name__.encode())
        for field in dataclasses.fields(value):
            if field.name in SKIP:
                continue
            h.update(field.name.encode())
            feed(h, getattr(value, field.name), depth + 1)
    elif callable(value):
        h.update(getattr(value, "__qualname__", type(value).__name__).encode())
    elif hasattr(value, "__dict__"):
        h.update(type(value).__name__.encode())
        feed(h, {k: v for k, v in vars(value).items() if not k.startswith("_")}, depth + 1)
    elif hasattr(value, "__iter__"):
        feed(h, list(value), depth + 1)
    else:
        text = repr(value)
        h.update((type(value).__name__ if " at 0x" in text else text).encode("utf-8"))


def parts(result):
    """Digest per part of the frame result, so a difference can be located."""
    out = {}
    for field in dataclasses.fields(result):
        if field.name in SKIP:
            continue
        h = hashlib.sha256()
        feed(h, getattr(result, field.name))
        out[field.name] = h.hexdigest()[:16]
    return out


class Tape:
    """Per-frame store of the network outputs, in call order within the frame."""

    def __init__(self, folder: Path, record: bool):
        self.folder, self.record = folder, record
        self.calls, self.cursor = [], 0

    def begin(self, frame):
        self.frame, self.cursor = frame, 0
        if self.record:
            self.calls = []
        else:
            with (self.folder / f"f{frame:06d}.pkl").open("rb") as stream:
                self.calls = pickle.load(stream)

    def end(self):
        if self.record:
            with (self.folder / f"f{self.frame:06d}.pkl").open("wb") as stream:
                pickle.dump(self.calls, stream, protocol=pickle.HIGHEST_PROTOCOL)
        elif self.cursor != len(self.calls):
            raise RuntimeError(f"frame {self.frame}: {len(self.calls) - self.cursor} recorded network calls were not requested "
                               f"(next: {self.calls[self.cursor][0]})")

    def put(self, name, value):
        """Store a private copy (later stages mutate what they receive) and pass the original on."""
        self.calls.append((name, pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)))
        return value

    def get(self, name):
        if self.cursor >= len(self.calls) or self.calls[self.cursor][0] != name:
            have = self.calls[self.cursor][0] if self.cursor < len(self.calls) else "nothing"
            raise RuntimeError(f"frame {self.frame}: replay asked for {name} but the recording has {have}: "
                               "the code under test requests the networks differently")
        value = pickle.loads(self.calls[self.cursor][1])
        self.cursor += 1
        return value


class DepthHandle:
    def __init__(self, array):
        self.array = array

    def cpu(self):
        return self

    def numpy(self):
        return self.array


def install(pipe, tape):
    """Route every network call through the tape."""
    record = tape.record
    detect, segment = pipe._front_detect, pipe._front_segment
    pipe._front_detect = (lambda img, t: tape.put("detect", detect(img, t))) if record else (lambda img, t: tape.get("detect"))
    pipe._front_segment = ((lambda img, obstacles: tape.put("segment", segment(img, obstacles))) if record
                           else (lambda img, obstacles: tape.get("segment")))
    refiner = pipe.refiner
    if refiner is not None:
        collect = refiner.collect
        if record:
            refiner.collect = lambda handle: tape.put("refine", collect(handle))
        else:
            refiner.submit = lambda img: None
            refiner.collect = lambda handle: tape.get("refine")
    specialist = getattr(pipe, "turn_specialist", None)
    if specialist is not None:
        predict, context = specialist.predict, specialist.surface_context
        if record:
            specialist.predict = lambda img: tape.put("specialist", predict(img))
            specialist.surface_context = lambda: tape.put("specialist_surface", context())
        else:
            specialist.predict = lambda img: tape.get("specialist")
            specialist.surface_context = lambda: tape.get("specialist_surface")
    depth = getattr(pipe, "metric_depth", None)
    if depth is not None:
        depth_submit = depth.submit
        if record:
            depth.submit = lambda img, fx: DepthHandle(tape.put("depth", depth_submit(img, fx).cpu().numpy()))
        else:
            depth.submit = lambda img, fx: DepthHandle(tape.get("depth"))


def build(app: Path, video: Path):
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(app))
    os.chdir(app)
    import torch
    from ruralav import config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    torch.manual_seed(0)
    np.random.seed(0)
    source = VideoSource(video)
    cfg = config.load_config(str(app / "configs" / "default.yaml") if app != APP else None)
    cfg["parallel_motion"] = False          # same arithmetic; keeps the timed work on one thread
    pipe = Pipeline(cfg, video, source.width, source.height)
    return pipe, source


def run(args, record):
    folder = Path(args.dir).resolve()
    if record:
        folder.mkdir(parents=True, exist_ok=True)
        meta = dict(video=args.video, start=args.start, frames=args.frames)
        (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    else:
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    out_path = Path(args.out).resolve() if getattr(args, "out", None) else None
    video = VIDEOS / ("云E" + meta["video"] + ".mp4")
    pipe, source = build(Path(args.app).resolve() if getattr(args, "app", None) else APP, video)
    if getattr(pipe, "_remote", None) is not None:
        raise RuntimeError("front-end process must be off")
    tape = Tape(folder, record)
    install(pipe, tape)
    repeats = 1 if record else max(1, args.repeat)
    best = None
    for attempt in range(repeats):
        pipe.reset()
        source.seek(meta["start"])
        digests, times, stages = [], [], {}
        for _ in range(meta["frames"]):
            frame, pixels = source.read()
            if pixels is None:
                break
            tape.begin(frame)
            started = time.perf_counter()
            result = pipe.process(frame, source.time_of(frame), pixels)
            times.append((time.perf_counter() - started) * 1e3)
            tape.end()
            digests.append((frame, parts(result)))
            for key, value in (result.timing_ms or {}).items():
                if isinstance(value, (int, float)):
                    stages.setdefault(key, []).append(float(value))
            if record and len(digests) % 50 == 0:
                print(f"recorded {len(digests)}/{meta['frames']}", flush=True)
        summary = dict(frames=len(times), mean_ms=float(np.mean(times)), median_ms=float(np.median(times)),
                       p90_ms=float(np.percentile(times, 90)),
                       stages={k: float(np.mean(v)) for k, v in stages.items()})
        print(f"run {attempt + 1}: {summary['frames']} frames mean {summary['mean_ms']:.2f} ms median {summary['median_ms']:.2f} p90 {summary['p90_ms']:.2f}", flush=True)
        if best is None or summary["median_ms"] < best["median_ms"]:
            best = summary
    source.close()
    if hasattr(pipe, "close"):
        pipe.close()
    total = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    payload = dict(meta=meta, total=total, digests=digests, timing=best)
    target = out_path or (folder / ("record.json" if record else "replay.json"))
    target.write_text(json.dumps(payload), encoding="utf-8")
    print("total digest", total[:20], "->", target.name, flush=True)
    print("stages:", " ".join(f"{k}={v:.1f}" for k, v in sorted(best["stages"].items(), key=lambda kv: -kv[1]) if v >= .5), flush=True)


def compare(args):
    a, b = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (args.a, args.b))
    da, db = dict((f, p) for f, p in a["digests"]), dict((f, p) for f, p in b["digests"])
    different = {}
    for frame in sorted(set(da) & set(db)):
        fields = [k for k in da[frame] if da[frame][k] != db[frame].get(k)]
        if fields:
            different[frame] = fields
    print(f"frames compared {len(set(da) & set(db))}, different {len(different)}")
    for frame, fields in list(different.items())[:12]:
        print("  ", frame, fields)
    ta, tb = a["timing"], b["timing"]
    print(f"mean ms {ta['mean_ms']:.2f} -> {tb['mean_ms']:.2f}   median {ta['median_ms']:.2f} -> {tb['median_ms']:.2f}")
    keys = sorted(set(ta["stages"]) | set(tb["stages"]), key=lambda k: -max(ta["stages"].get(k, 0), tb["stages"].get(k, 0)))
    for key in keys:
        x, y = ta["stages"].get(key, math.nan), tb["stages"].get(key, math.nan)
        if max(x, y) >= 1.:
            print(f"  {key:28s} {x:8.2f} -> {y:8.2f}")


def main():
    a = argparse.ArgumentParser(description=__doc__)
    sub = a.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("record")
    r.add_argument("--video", required=True)
    r.add_argument("--start", type=int, required=True)
    r.add_argument("--frames", type=int, default=300)
    r.add_argument("--dir", required=True)
    p = sub.add_parser("replay")
    p.add_argument("--dir", required=True)
    p.add_argument("--app", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--repeat", type=int, default=1)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    args = a.parse_args()
    if args.mode == "compare":
        compare(args)
    else:
        run(args, args.mode == "record")


if __name__ == "__main__":
    main()
