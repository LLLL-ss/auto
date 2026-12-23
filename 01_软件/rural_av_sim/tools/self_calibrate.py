"""相机自标定：从视频光流和 OSD GPS 航向估计等效焦距与行驶方向消失点（FOE）。

  python tools/self_calibrate.py 视频... [--osd-dir ../../测试&运行缓存/运行数据/osd] [--jobs 4] [--no-profile] [--force-tracks]

需要先运行 tools/extract_osd.py 得到 <视频名>_osd.csv。每段视频结果写入 calib/selfcal/videos/<视频名>.json，
同一车辆档案的结果合并写入 calib/selfcal/<档案名>.json（程序打开该车辆视频时自动使用）。
交叉验证：把配置 camera.selfcal_file 指向另一段视频的逐段结果文件。
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from ruralav.config import apply_camera_profile, deep_merge, load_config, resolve_path  # noqa: E402
from ruralav.geometry.calibration import pick_focal, pick_vanishing_point  # noqa: E402
from ruralav.geometry.horizon import cache_path  # noqa: E402
from ruralav.gps import load_gps  # noqa: E402
from ruralav.selfcalib import store  # noqa: E402
from ruralav.selfcalib.fit import calibrate  # noqa: E402
from ruralav.selfcalib.tracks import load_tracks, save_tracks, track_video  # noqa: E402

log = logging.getLogger("self_calibrate")


def initial_guess(cfg0: dict, video: str):
    cfg, profile = apply_camera_profile(cfg0, video)
    cfg = deep_merge(cfg, {"camera": {"focal_px": None}})
    cap = cv2.VideoCapture(video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    vp, p = None, cache_path(cfg, video)
    if p.exists():
        import json
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        vp = None if d.get("failed") else d
    vu, vv, src = pick_vanishing_point(deep_merge(cfg, {"camera": {"use_selfcal_foe": False}}), W, H, vp, None)
    f0, _ = pick_focal(cfg, W, None)
    return cfg, profile, W, H, vu, vv, src, f0


def tracks_for(args) -> str:
    cfg_path, video, force = args
    cv2.setNumThreads(2)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg, _, _, _, _, vv, _, _ = initial_guess(load_config(cfg_path), video)
    out = resolve_path(cfg["selfcalib"]["cache_dir"]) / f"{Path(video).stem}_tracks.npz"
    if force or not out.exists():
        tr = track_video(video, cfg["selfcalib"], vv,
                         progress=lambda i, n: log.info("%s 光流 %d/%d", Path(video).name, i, n) if i % 4000 == 0 else None)
        save_tracks(tr, out)
    return str(out)


def calibrate_video(cfg0: dict, video: str, osd_dir: Path, tracks_npz: str) -> dict:
    cfg, profile, W, H, vu, vv, src, f0 = initial_guess(cfg0, video)
    stem = Path(video).stem
    osd = osd_dir / f"{stem}_osd.csv"
    if not osd.exists():
        raise FileNotFoundError(f"缺少 OSD 文件 {osd}，请先运行 tools/extract_osd.py")
    tr = load_tracks(Path(tracks_npz))
    res, diag = calibrate(tr, load_gps(osd), f0, W / 2, H / 2, (vu, vv))
    res.update(video=Path(video).name, profile=profile, image_size=[W, H], note=store.NOTE, verified=False,
               init_vp=[round(vu, 1), round(vv, 1)], init_vp_source=src, n_flow=int(len(tr["u"])),
               roi_rows=[round(float(x), 1) for x in tr["roi_rows"]], masked_ratio=round(tr["masked_ratio"], 4))
    p = store.video_path_for(cfg, video)
    store.write_json(res, p)
    _plot(diag, res, p.with_suffix(".png"))
    log.info("%s：f = %.1f px（95%% %s，名义 %.1f），HFOV %.1f°，FOE (%.1f, %.1f)，窗口 %d（%s），r = %.3f，"
             "accepted 焦距 %s / FOE %s", stem, res["f_px"], res["f_ci95"], f0, res["hfov_deg"], res["foe_u"],
             res["foe_v"], res["n_windows"], res["window_mode"], res["pearson_r"], res["accepted_focal"],
             res["accepted_foe"])
    return res


def _plot(diag: dict, res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    t, hg, hv, hn, ok = diag["t"], diag["gps_heading"], diag["vis_heading"], diag["vis_heading_nominal"], diag["ok"]
    w = 10
    d = lambda h: np.degrees(h[w:] - h[:-w])  # noqa: E731
    okw = ok[w:] & ok[:-w]
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [3, 1]})
    ax[0].plot(t[:-w], np.where(okw, d(hg), np.nan), color="k", lw=1, label="GPS（OSD OCR）")
    ax[0].plot(t[:-w], np.where(okw, d(hn), np.nan), color="tab:red", lw=0.8, alpha=0.7,
               label=f"视觉，名义焦距 {res['f_nominal_px']:.0f} px")
    ax[0].plot(t[:-w], np.where(okw, d(hv), np.nan), color="tab:blue", lw=0.9, label=f"视觉，自标定 {res['f_px']:.0f} px")
    ax[0].set_xlabel("视频时间（s）")
    ax[0].set_ylabel(f"{w} s 内航向变化（°，左转为正）")
    ax[0].legend(loc="upper right")
    ax[0].set_title(f"{res['video']}：车辆航向变化，视觉光流 vs GPS")
    s = diag["sel"]
    ax[1].scatter(np.degrees(s.dg), np.degrees(s.dv), s=6, alpha=0.5)
    lim = float(np.degrees(np.abs(s.dg).max())) * 1.1 if len(s) else 90
    ax[1].plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
    ax[1].set_xlabel("GPS 航向变化（°）")
    ax[1].set_ylabel("视觉航向变化（°）")
    ax[1].set_title(f"标定窗口（{res['window_mode']}，n={len(s)}）")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close("all")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--config")
    ap.add_argument("--osd-dir", default="../../测试&运行缓存/运行数据/osd")
    ap.add_argument("--jobs", type=int, default=4, help="并行计算光流的进程数")
    ap.add_argument("--no-profile", action="store_true", help="只写逐段结果，不合并车辆档案")
    ap.add_argument("--force-tracks", action="store_true", help="忽略光流缓存重新计算")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg0 = load_config(a.config)
    jobs = [(a.config, v, a.force_tracks) for v in a.videos]
    with ProcessPoolExecutor(max_workers=max(1, min(a.jobs, len(jobs)))) as ex:
        npz = list(ex.map(tracks_for, jobs))
    results, failed = [], []
    for v, z in zip(a.videos, npz):
        try:
            results.append(calibrate_video(cfg0, v, resolve_path(a.osd_dir), z))
        except (ValueError, FileNotFoundError) as e:
            log.error("%s：自标定失败：%s", Path(v).name, e)
            failed.append(v)
    if not a.no_profile:
        for prof in sorted({r["profile"] for r in results}):
            comb = store.combine(prof, [r for r in results if r["profile"] == prof])
            p = store.profile_path(cfg0, prof)
            store.write_json(comb, p)
            log.info("车辆档案 %s → %s：f = %s px，FOE (%s, %s)，焦距一致性 p = %s", prof, p, comb.get("f_px"),
                     comb.get("foe_u"), comb.get("foe_v"), comb.get("f_consistency_p"))
    if len(results) > 1:
        crosscheck(cfg0, results, dict(zip([Path(v).name for v in a.videos], npz)), resolve_path(a.osd_dir))
    return 1 if failed else 0


def crosscheck(cfg0: dict, results: list[dict], npz: dict, osd_dir: Path) -> None:
    """同一车辆两段视频互为留出：用 A 的 (f, FOE) 处理 B，看 B 上视觉/GPS 航向变化斜率是否接近 1。"""
    from ruralav.selfcalib.fit import evaluate

    rows = []
    for b in results:
        tr = load_tracks(Path(npz[b["video"]]))
        gps = load_gps(osd_dir / f"{Path(b['video']).stem}_osd.csv")
        W, H = b["image_size"]
        nominal = evaluate(tr, gps, b["f_nominal_px"], W / 2, H / 2, tuple(b["init_vp"]))
        rows.append({"eval_video": b["video"], "params_from": "名义视场角 + 初始消失点", **nominal})
        for a_ in results:
            if a_["profile"] == b["profile"] and a_["video"] != b["video"]:
                r = evaluate(tr, gps, a_["f_px"], W / 2, H / 2, (a_["foe_u"], a_["foe_v"]))
                rows.append({"eval_video": b["video"], "params_from": a_["video"], **r})
        log.info("留出检验 %s：%s", b["video"], "；".join(f"{r['params_from']} 斜率 {r['slope']} {r['slope_ci95']}"
                                                   for r in rows if r["eval_video"] == b["video"]))
    store.write_json({"note": "斜率 = 视觉航向变化 / GPS 航向变化；1 表示角度大小一致", "rows": rows},
                     resolve_path(cfg0["selfcalib"]["dir"]) / "crosscheck.json")


if __name__ == "__main__":
    sys.exit(main())
