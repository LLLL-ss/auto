"""Time what the GUI does with a finished frame (overlay, steering sketch, QImage copies) on replayed results.

  python render_bench.py --dir rec_29415_1_2800 [--app TREE] [--out render_base.json] [--layers centerline=1,bev=1]

The pipeline is replayed from the recorded network outputs (see backend_bench.py), so no GPU is used. For every
frame the drawn overlay and sketch are digested: two source trees draw the same pictures when the digests agree.
  python render_bench.py --compare a.json b.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import backend_bench as bench


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dir")
    a.add_argument("--app", default=None)
    a.add_argument("--out", default=None)
    a.add_argument("--layers", default="")
    a.add_argument("--compare", nargs=2)
    args = a.parse_args()
    if args.compare:
        x, y = (json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare)
        dx, dy = dict(x["digests"]), dict(y["digests"])
        common = sorted(set(dx) & set(dy))
        different = [f for f in common if dx[f] != dy[f]]
        print(f"frames compared {len(common)}, pictures that differ {len(different)} {different[:10]}")
        for key in x["timing"]:
            print(f"  {key:10s} mean {x['timing'][key]['mean']:7.2f} -> {y['timing'].get(key, {}).get('mean', float('nan')):7.2f} ms"
                  f"   median {x['timing'][key]['median']:7.2f} -> {y['timing'].get(key, {}).get('median', float('nan')):7.2f}")
        return
    folder = Path(args.dir).resolve()
    out = Path(args.out).resolve() if args.out else None
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    video = bench.VIDEOS / ("云E" + meta["video"] + ".mp4")
    pipe, source = bench.build(Path(args.app).resolve() if args.app else bench.APP, video)
    from ruralav.viz.render import DEFAULT_LAYERS, Renderer
    from ruralav.gui.worker import to_qimage
    tape = bench.Tape(folder, False)
    bench.install(pipe, tape)
    renderer = Renderer(pipe.cfg, pipe.cam)
    layers = {**DEFAULT_LAYERS, "bev": False}
    for item in filter(None, args.layers.split(",")):
        key, value = item.split("=")
        layers[key] = bool(int(value))
    print("layers:", layers, flush=True)
    pipe.reset()
    source.seek(meta["start"])
    times = {"process": [], "draw": [], "sketch": [], "qimage": []}
    digests = []
    for _ in range(meta["frames"]):
        frame, pixels = source.read()
        if pixels is None:
            break
        tape.begin(frame)
        t0 = time.perf_counter()
        result = pipe.process(frame, source.time_of(frame), pixels)
        t1 = time.perf_counter()
        tape.end()
        # The drawn time is a constant here so that the pictures can be compared.
        t2 = time.perf_counter()
        picture = renderer.draw(pixels, result, layers, 50.)
        t3 = time.perf_counter()
        sketch = renderer.draw_bev(result, (300, 300))
        t4 = time.perf_counter()
        to_qimage(picture), to_qimage(sketch)
        t5 = time.perf_counter()
        for key, value in (("process", t1-t0), ("draw", t3-t2), ("sketch", t4-t3), ("qimage", t5-t4)):
            times[key].append(value*1e3)
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(picture).tobytes())
        h.update(np.ascontiguousarray(sketch).tobytes())
        digests.append((frame, h.hexdigest()[:16]))
    source.close()
    if hasattr(pipe, "close"):
        pipe.close()
    timing = {key: dict(mean=float(np.mean(v)), median=float(np.median(v)), p90=float(np.percentile(v, 90)))
              for key, v in times.items()}
    for key, v in timing.items():
        print(f"{key:10s} mean {v['mean']:7.2f} ms  median {v['median']:7.2f}  p90 {v['p90']:7.2f}")
    total = hashlib.sha256(json.dumps(digests).encode()).hexdigest()
    print("picture digest", total[:20])
    if out:
        out.write_text(json.dumps(dict(meta=meta, layers=layers, digests=digests, timing=timing, total=total)), encoding="utf-8")


if __name__ == "__main__":
    main()
