"""Sanity checks for the stereo datasets before training.

For random samples of each dataset:
  * photometric warp test: |L(x) - R(x - d_gt)| on GT pixels, compared with zero
    disparity and with the opposite sign. A correct left/right + sign convention gives
    a much smaller error for +d than for 0 or -d.
  * disparity range of the GT;
  * if priors exist: mono prior vs GT on GT pixels (median ratio, AbsRel of disparity),
    i.e. how far Metric3D's metric scale is off on that dataset.

python tools/stereo/check_data.py --datasets kitti2015 kitti2012 vkitti2 --n 20
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import stereo_data as sd  # noqa: E402

INDEX = {"kitti2015": lambda r: sd.kitti2015(r, "all"), "kitti2012": sd.kitti2012,
         "vkitti2": sd.vkitti2, "sceneflow_driving": sd.sceneflow_driving}


def warp_err(left, right, disp, sign):
    h, w = disp.shape
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx = (xs - sign * disp).astype(np.float32)
    warped = cv2.remap(right, mx, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    m = (disp > 0) & (mx >= 0) & (mx <= w - 1)
    e = np.abs(left - warped).mean(axis=2)[m]
    return float(np.nanmean(e)) if e.size else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="D:/codex_paper/自动驾驶项目/datasets")
    ap.add_argument("--datasets", nargs="+", default=list(INDEX))
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    prior_root = os.path.join(a.data, "priors")
    rng = np.random.default_rng(0)
    for name in a.datasets:
        samples = INDEX[name](a.data)
        if not samples:
            print(f"{name}: NO SAMPLES FOUND")
            continue
        idx = rng.choice(len(samples), size=min(a.n, len(samples)), replace=False)
        rows = []
        for i in idx:
            s = samples[i]
            left, right = sd.read_rgb(s["left"]), sd.read_rgb(s["right"])
            d = sd.load_gt_disp(s)
            r = dict(pos=warp_err(left, right, d, +1), zero=warp_err(left, right, d * 0 + (d > 0) * 1e-6, +1),
                     neg=warp_err(left, right, d, -1), dmax=float(d.max()), dmed=float(np.median(d[d > 0])),
                     cover=float((d > 0).mean()))
            pp = sd.prior_path(prior_root, s)
            if os.path.exists(pp):
                z = sd.load_prior_depth(prior_root, s, left.shape[:2])
                p = sd.prior_disparity(s, z, d if s["baseline"] is None else None)
                m = (d > 0) & (p > 0)
                r["prior_ratio"] = float(np.median(p[m] / d[m]))
                r["prior_absrel"] = float(np.mean(np.abs(p[m] - d[m]) / d[m]))
                r["prior_cover"] = float(m.sum() / max((d > 0).sum(), 1))
            rows.append(r)
        keys = rows[0].keys()
        agg = {k: np.nanmedian([r.get(k, np.nan) for r in rows]) for k in keys}
        print(f"{name} ({len(samples)} samples, {len(rows)} checked, shape {left.shape[:2]}, "
              f"fx {s['fx']:.2f}, B {s['baseline']}):")
        print("   median  " + "  ".join(f"{k}={v:.3f}" for k, v in agg.items()))
        ok = agg["pos"] < 0.6 * min(agg["zero"], agg["neg"])
        print("   warp test:", "PASS (+d fits best)" if ok else "FAIL - check left/right or sign")


if __name__ == "__main__":
    main()
