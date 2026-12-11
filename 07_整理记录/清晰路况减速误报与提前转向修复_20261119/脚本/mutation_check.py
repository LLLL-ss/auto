"""Does processing frame N+1 change anything inside the result returned for frame N?

  python mutation_check.py --dir rec_29415_1_2800 [--app TREE]            (recorded networks, no GPU)
  python mutation_check.py --video 29729_1 --start 1500 --frames 150 [--app TREE]   (real networks)

A result that stays untouched can be drawn on another thread while the next frame is processed. Every part of
the result is digested when it is returned and again after the following frame; parts that differ are listed.
The decoded image is checked the same way.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

import backend_bench as bench


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dir")
    a.add_argument("--video")
    a.add_argument("--start", type=int, default=0)
    a.add_argument("--frames", type=int, default=150)
    a.add_argument("--app", default=None)
    args = a.parse_args()
    app = Path(args.app).resolve() if args.app else bench.APP
    tape = None
    if args.dir:
        folder = Path(args.dir).resolve()
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        video = bench.VIDEOS / ("云E" + meta["video"] + ".mp4")
        pipe, source = bench.build(app, video)
        tape = bench.Tape(folder, False)
        bench.install(pipe, tape)
        start, frames = meta["start"], meta["frames"]
    else:
        video = bench.VIDEOS / ("云E" + args.video + ".mp4")
        pipe, source = bench.build(app, video)
        start, frames = args.start, args.frames
    pipe.reset()
    source.seek(start)
    previous = None
    changed = {}
    image_changed = 0
    count = 0
    for _ in range(frames):
        frame, pixels = source.read()
        if pixels is None:
            break
        if tape is not None:
            tape.begin(frame)
        result = pipe.process(frame, source.time_of(frame), pixels)
        if tape is not None:
            tape.end()
        if previous is not None:
            old_frame, old_result, old_parts, old_pixels, old_image = previous
            now = bench.parts(old_result)
            for key in old_parts:
                if old_parts[key] != now[key]:
                    changed.setdefault(key, []).append(old_frame)
            if hashlib.sha256(old_pixels.tobytes()).hexdigest() != old_image:
                image_changed += 1
        previous = (frame, result, bench.parts(result), pixels, hashlib.sha256(pixels.tobytes()).hexdigest())
        count += 1
    source.close()
    if hasattr(pipe, "close"):
        pipe.close()
    print(f"{count} frames checked from {start}")
    print(f"decoded images changed after the next frame: {image_changed}")
    if not changed:
        print("no part of a returned result was changed by the next frame")
    for key, where in sorted(changed.items(), key=lambda item: -len(item[1])):
        print(f"  {key}: changed in {len(where)} frames, first {where[:8]}")


if __name__ == "__main__":
    main()
