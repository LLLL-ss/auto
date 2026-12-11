"""Evaluation of the unified mono/stereo depth model on datasets with GT.

Per image (KITTI convention: metrics computed per image, then averaged over images):
  disparity: EPE (px), D1 (% px with error > 3 px and > 5 %), >1px (%)
  depth on GT pixels with 1 m <= Z_gt <= 80 m (needs metric fx, B):
             AbsRel, RMSE (m), delta1 (% with max(Zp/Zg, Zg/Zp) < 1.25);
             predicted depth clamped to [1e-3, 80] m (KITTI/Eigen convention), otherwise a
             near-zero predicted disparity (Z -> 1e5 m) dominates RMSE/AbsRel
Modes:
  mono         : the Metric3D prior alone (prior disparity = fx*B/Z_mono), evaluated on
                 GT pixels where the mono depth is valid (coverage reported)
  stereo       : stereo network without prior (prior = None)
  stereo+prior : stereo network initialised and conditioned on the mono prior

python tools/stereo/stereo_eval.py --ckpt outputs/stereo_train/<run>/last.pth --set kitti2015_val --iters 4 8 12
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import stereo_data as sd  # noqa: E402

EVAL_SETS = {
    "kitti2015_all": lambda r: sd.kitti2015(r, "all"),
    "kitti2015_val": lambda r: sd.kitti2015(r, "val"),
    "kitti2015_train": lambda r: sd.kitti2015(r, "train"),
    "kitti2012_all": sd.kitti2012,
}


def pad32(x, mode):
    h, w = x.shape[-2:]
    ph, pw = (-h) % 32, (-w) % 32
    if mode == "constant":
        return F.pad(x, (0, pw, 0, ph), mode="constant", value=0.0)
    return F.pad(x, (0, pw, 0, ph), mode=mode)


def image_metrics(pred_disp, gt_disp, sample, extra_mask=None):
    m = gt_disp > 0
    if extra_mask is not None:
        m &= extra_mask
    out = {}
    if m.sum() == 0:
        return None
    err = np.abs(pred_disp[m] - gt_disp[m])
    out["epe"] = float(err.mean())
    out["d1"] = float(((err > 3) & (err > 0.05 * gt_disp[m])).mean() * 100)
    out["bad1"] = float((err > 1).mean() * 100)
    if sample["baseline"] is not None:
        fb = sample["fx"] * sample["baseline"]
        zg = fb / gt_disp[m]
        zp = np.clip(fb / np.maximum(pred_disp[m], 1e-3), 1e-3, 80.0)
        r = (zg >= 1) & (zg <= 80)
        if r.sum() > 0:
            zg, zp = zg[r], zp[r]
            out["absrel"] = float(np.mean(np.abs(zp - zg) / zg))
            out["rmse"] = float(np.sqrt(np.mean((zp - zg) ** 2)))
            out["delta1"] = float(np.mean(np.maximum(zp / zg, zg / zp) < 1.25) * 100)
    return out


def _mean(rows):
    keys = sorted({k for r in rows for k in r})
    return {k: float(np.mean([r[k] for r in rows if k in r])) for k in keys}


@torch.no_grad()
def evaluate(model, samples, prior_root, iters_list=(8,), device="cuda", modes=("mono", "stereo", "stereo+prior"),
             max_images=None):
    ds = sd.StereoDataset(samples, prior_root, augment=None)
    n = len(ds) if max_images is None else min(max_images, len(ds))
    rows = {}
    cover = []
    t_net = []
    was_training = model.training if model is not None else False
    if model is not None:
        model.eval()
    for i in range(n):
        s, left, right, disp, prior, z = ds.load(i)
        if "mono" in modes:
            mvalid = prior > 0
            cover.append(float((mvalid & (disp > 0)).sum() / max((disp > 0).sum(), 1)))
            r = image_metrics(prior, disp, s, mvalid)
            if r:
                rows.setdefault("mono", []).append(r)
        if model is None:
            continue
        h, w = disp.shape
        L = pad32(torch.from_numpy(left.transpose(2, 0, 1).copy())[None].to(device), "replicate")
        R = pad32(torch.from_numpy(right.transpose(2, 0, 1).copy())[None].to(device), "replicate")
        P = pad32(torch.from_numpy(prior)[None, None].to(device), "constant")
        for mode in modes:
            if mode == "mono":
                continue
            for iters in iters_list:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _, up = model(L, R, prior=P if mode == "stereo+prior" else None, iters=iters, test_mode=True)
                torch.cuda.synchronize()
                t_net.append(time.perf_counter() - t0)
                pred = up[0, 0, :h, :w].float().cpu().numpy()
                r = image_metrics(pred, disp, s)
                if r:
                    rows.setdefault(f"{mode}@{iters}", []).append(r)
    if model is not None and was_training:
        model.train()
        model.freeze_bn()
    result = {k: _mean(v) for k, v in rows.items()}
    result["_images"] = n
    if cover:
        result["_mono_coverage"] = float(np.mean(cover))
    if t_net:
        result["_net_ms_mean"] = 1000 * float(np.mean(t_net[2:] if len(t_net) > 4 else t_net))
    return result


def load_model(ckpt_path, device="cuda"):
    from ruralav.perception.stereo_net import MonoPriorStereo, default_args
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = MonoPriorStereo(default_args(**ck["model_args"]))
    model.load_state_dict(ck["model"], strict=True)
    return model.to(device).eval(), ck


def format_table(result):
    lines = [f"{'mode':<18}{'EPE px':>8}{'D1 %':>8}{'>1px %':>8}{'AbsRel':>8}{'RMSE m':>8}{'d1 %':>8}"]
    for k in sorted(x for x in result if not x.startswith("_")):
        r = result[k]
        lines.append(f"{k:<18}{r.get('epe', float('nan')):>8.3f}{r.get('d1', float('nan')):>8.2f}"
                     f"{r.get('bad1', float('nan')):>8.2f}{r.get('absrel', float('nan')):>8.4f}"
                     f"{r.get('rmse', float('nan')):>8.3f}{r.get('delta1', float('nan')):>8.2f}")
    extra = {k: v for k, v in result.items() if k.startswith("_")}
    lines.append("  " + json.dumps(extra))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="omit to evaluate the mono prior only")
    ap.add_argument("--data", default="D:/codex_paper/自动驾驶项目/datasets")
    ap.add_argument("--set", nargs="+", default=["kitti2015_val"], choices=list(EVAL_SETS))
    ap.add_argument("--iters", type=int, nargs="+", default=[8])
    ap.add_argument("--out", default=None, help="write JSON results here")
    ap.add_argument("--prior-root", default=None)
    a = ap.parse_args()
    prior_root = a.prior_root or os.path.join(a.data, "priors")
    model = None
    info = {}
    if a.ckpt:
        model, ck = load_model(a.ckpt)
        info = {"ckpt": a.ckpt, "step": ck.get("step"), "stage": ck.get("args", {}).get("stage")}
    all_res = {"info": info}
    for name in a.set:
        res = evaluate(model, EVAL_SETS[name](a.data), prior_root, a.iters,
                       modes=("mono", "stereo", "stereo+prior") if model else ("mono",))
        all_res[name] = res
        print(f"== {name}\n{format_table(res)}", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(all_res, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
