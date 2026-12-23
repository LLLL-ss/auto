"""道路方向角 ψ 与“车辆之后行驶 D 米的偏航变化”比较，偏航来自光流自运动（比 OCR 的 GPS 噪声小得多）。

  python tools/eval_psi_egomotion.py --frames 输出/frames.csv --video 视频名 --selfcal 自标定结果.json [--out 结果.json]

ψ 是前方 x_p = 10h 处道路切线方向；车辆沿道路行驶 D = x_p 后，车头方向的变化应等于 ψ。
自运动与 ψ 用同一组相机参数（--selfcal），所以这是“道路几何 vs 车辆运动”的一致性检验；
焦距本身对 GPS 的检验见 self_calibrate.py 的留出检验。D 按自标定相机高度换算成米，预先取 10h，另列 0.5–2 倍。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from ruralav.config import load_config, resolve_path  # noqa: E402
from ruralav.selfcalib.egomotion import egomotion, integrate_heading  # noqa: E402
from ruralav.selfcalib.fit import robust_slope  # noqa: E402
from ruralav.selfcalib.tracks import load_tracks  # noqa: E402


def compare(fr: pd.DataFrame, tv, yaw, speed, D: float, min_deg: float = 5.0) -> dict:
    use = fr.status.isin(["ok", "low"]).values & (speed > 4) & fr.road_heading_deg.notna().values
    t0 = fr.t_s.values
    t1 = t0 + D / np.maximum(speed, 0.1)
    use &= t1 < tv[-1]
    dyaw = np.degrees(np.interp(t1, tv, yaw) - np.interp(t0, tv, yaw))[use]
    psi = fr.road_heading_deg.values[use]
    big, bp = np.abs(dyaw) >= min_deg, np.abs(psi) >= min_deg
    return {"D_m": round(D, 2), "n": int(use.sum()), "spearman": round(float(spearmanr(dyaw, psi)[0]), 3),
            "slope_psi_on_dyaw": round(robust_slope(dyaw[big], psi[big]), 3),
            "slope_dyaw_on_psi": round(robust_slope(psi[bp], dyaw[bp]), 3),
            "median_ratio": round(float(np.median(psi[big] / dyaw[big])), 3),
            "sign_agree": round(float((np.sign(dyaw) == np.sign(psi))[big & (np.abs(psi) >= 2)].mean()), 3),
            "n_turn": int(big.sum())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--video", required=True, help="视频文件名或主名（用于找光流缓存和 OSD）")
    ap.add_argument("--selfcal", required=True)
    ap.add_argument("--osd-dir", default=str(ROOT.parent.parent / "测试&运行缓存" / "运行数据" / "osd"))
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = load_config(None)
    stem = Path(a.video).stem
    sc = json.loads(Path(a.selfcal).read_text(encoding="utf-8"))
    tr = load_tracks(resolve_path(cfg["selfcalib"]["cache_dir"]) / f"{stem}_tracks.npz")
    W, H = tr["width"], tr["height"]
    em = egomotion(tr, sc["f_px"], W / 2, H / 2, sc["foe_u"], sc["foe_v"])
    tv, yaw, _ = integrate_heading(em, tr["fps"], tr["start_frame"], tr["end_frame"])
    fr = pd.read_csv(a.frames, usecols=["t_s", "status", "road_heading_deg"])
    meta = json.loads((Path(a.frames).parent / "meta.json").read_text(encoding="utf-8"))
    xp = float(meta["pipeline"]["preview_distance_h"])
    osd = pd.read_csv(Path(a.osd_dir) / f"{stem}_osd.csv")
    osd = osd[osd.speed_kmh.notna()]
    speed = np.interp(fr.t_s, osd.t_s, osd.speed_kmh / 3.6)
    D0 = float(sc["cam_height_m"]) * xp
    res = {"video": stem, "selfcal": a.selfcal, "cam_height_m": sc["cam_height_m"], "preview_distance_h": xp,
           "prereg": compare(fr, tv, yaw, speed, D0),
           "D_scan": {f"{m:g}x": compare(fr, tv, yaw, speed, m * D0) for m in (0.5, 0.75, 1.5, 2.0)}}
    out = Path(a.out) if a.out else Path(a.frames).parent / "psi_vs_egomotion.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res["prereg"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
