"""Precompute the monocular prior (Metric3D v2 Small) for stereo training / evaluation.

Uses the project's runtime adapter ruralav.perception.metric_depth.MetricDepth with the
options from configs/default.yaml (obstacles.distance.metric_depth: same weights, input
size, fp16, SDPA, CUDA graph), so the prior equals the monocular branch's output.
Stores float16 depth in metres (optical axis) at half resolution (INTER_AREA; NaN =
invalid) as <prior_root>/<sample name>.npy. Existing files are skipped (resumable).

python tools/stereo/precompute_prior.py --data D:/codex_paper/自动驾驶项目/datasets --datasets kitti2015 kitti2012 vkitti2
"""
import argparse
import os
import queue
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import stereo_data as sd  # noqa: E402
from ruralav.config import load_config  # noqa: E402
from ruralav.perception.metric_depth import MetricDepth  # noqa: E402

INDEX = {"kitti2015": lambda r: sd.kitti2015(r, "all"), "kitti2012": sd.kitti2012,
         "vkitti2": sd.vkitti2, "sceneflow_driving": sd.sceneflow_driving}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="D:/codex_paper/自动驾驶项目/datasets")
    ap.add_argument("--prior-root", default=None)
    ap.add_argument("--datasets", nargs="+", default=list(INDEX))
    ap.add_argument("--input-size", type=int, nargs=2, default=None,
                    help="override metric_depth.input_size (diagnostics only; default = runtime config)")
    a = ap.parse_args()
    prior_root = a.prior_root or os.path.join(a.data, "priors")
    opts = dict(load_config()["obstacles"]["distance"]["metric_depth"])
    if a.input_size:
        opts["input_size"] = list(a.input_size)
    model = MetricDepth(opts, "cuda")
    print("Metric3D options:", {k: opts[k] for k in sorted(opts)}, flush=True)

    for name in a.datasets:
        samples = INDEX[name](a.data)
        todo = [s for s in samples if not os.path.exists(sd.prior_path(prior_root, s))]
        print(f"{name}: {len(samples)} samples, {len(todo)} to compute", flush=True)
        if not todo:
            continue
        q = queue.Queue(maxsize=16)

        def reader():
            for s in todo:
                q.put((s, cv2.imread(s["left"], cv2.IMREAD_COLOR)))
            q.put(None)

        threading.Thread(target=reader, daemon=True).start()
        t0, n = time.time(), 0
        while True:
            item = q.get()
            if item is None:
                break
            s, bgr = item
            if bgr is None:
                raise IOError(s["left"])
            depth = model.predict(bgr, s["fx"]).astype(np.float32)  # (H,W) m, NaN invalid
            h, w = depth.shape
            half = cv2.resize(depth, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            out = sd.prior_path(prior_root, s)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            np.save(out, half.astype(np.float16))
            n += 1
            if n % 500 == 0:
                print(f"  {name} {n}/{len(todo)}  {n / (time.time() - t0):.1f} img/s", flush=True)
        print(f"  {name} done: {n} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
