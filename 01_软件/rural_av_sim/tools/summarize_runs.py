"""汇总 outputs/ 下每段视频最近一次整段处理的结果（summary.json + frames.csv），并运行 GPS 弱参考检验。

  python tools/summarize_runs.py [--outputs outputs] [--osd ../../测试&运行缓存/运行数据/osd] [--out docs/validation_tables.md]
输出 Markdown 表格；数值全部读自处理结果，不做任何人工修改。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def latest_full_runs(outputs: Path) -> dict[str, Path]:
    runs: dict[str, Path] = {}
    for d in sorted(outputs.iterdir(), key=lambda p: p.stat().st_mtime):
        if not d.is_dir() or not (d / "summary.json").exists() or not d.name.split("_")[-1].startswith("0-"):
            continue
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if meta["frame_range"][1] - meta["frame_range"][0] < 0.95 * meta["video_frames"]:
            continue
        runs[Path(meta["video"]).stem] = d
    return runs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default=str(ROOT / "outputs"))
    ap.add_argument("--osd", default=str(ROOT.parent.parent / "测试&运行缓存" / "运行数据" / "osd"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "validation_tables.md"))
    a = ap.parse_args()
    runs = latest_full_runs(Path(a.outputs))
    if not runs:
        print("没有找到整段处理结果")
        return 1
    rows, gps_rows, mag_rows, reasons = [], [], [], {}
    for stem, d in sorted(runs.items()):
        s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        sr, dr, tm = s["status_ratio"], s["direction_ratio"], s["timing_ms"]
        rows.append({"视频": stem, "帧数": s["frames"], "正常": sr.get("ok", 0), "低置信度": sr.get("low", 0),
                     "短时保持": sr.get("hold", 0), "失败": sr.get("fail", 0), "平均置信度": s["confidence_mean"],
                     "卡尔曼拒绝率": s["kf_reject_ratio"],
                     "ψ逐帧变化中位数°": s["road_heading_frame_to_frame_abs_change_deg"]["median"],
                     "左转": dr.get("left", 0), "直行": dr.get("straight", 0), "右转": dr.get("right", 0),
                     "分割ms": tm["segment"]["p50"], "检测ms": tm["detect"]["p50"], "中线ms": tm["road"]["p50"],
                     "总ms P50/P95": f"{tm['total']['p50']}/{tm['total']['p95']}", "帧/秒": s["throughput_fps"],
                     "地平线行px（结束时）": m["pipeline"]["horizon_v_px"], "焦距px": m["pipeline"].get("focal_px"),
                     "相机说明": m["pipeline"]["camera_note"]})
        fr = pd.read_csv(d / "frames.csv", usecols=["status", "reason"])
        reasons[stem] = fr[fr.status != "ok"].reason.fillna("置信度偏低").value_counts().head(5).to_dict()
        osd = Path(a.osd) / f"{stem}_osd.csv"
        if osd.exists():
            ev = d / "gps_eval"
            cmd = [sys.executable, str(ROOT / "tools" / "eval_gps_heading.py"), "--frames", str(d / "frames.csv"),
                   "--osd", str(osd), "--out", str(ev)]
            sc_path = ((m["pipeline"].get("selfcal") or {}).get("_path"))
            per_video = ROOT / "calib" / "selfcal" / "videos" / f"{stem}.json"
            if sc_path:
                cmd += ["--selfcal", sc_path]
                if per_video.exists():                                  # 时延是本段录像的属性
                    cmd += ["--lag", str(json.loads(per_video.read_text(encoding="utf-8")).get("lag_s", 0.0))]
            subprocess.run(cmd, check=True, capture_output=True)
            if sc_path and not (d / "psi_vs_egomotion.json").exists():
                subprocess.run([sys.executable, str(ROOT / "tools" / "eval_psi_egomotion.py"), "--frames",
                                str(d / "frames.csv"), "--video", stem, "--selfcal", sc_path], check=True, capture_output=True)
            r = json.loads((ev / "gps_heading_eval.json").read_text(encoding="utf-8"))
            mg = r.get("usable_magnitude")
            if mg:
                mm, mt = mg["matched"], mg["matched_metrics"]
                mag_rows.append({"视频": stem, "相机高度 m": mg["cam_height_m"], "D = 预瞄×高度 m": mg["D_m"],
                                 "时延 s": mg["lag_s"], "秒数(|GPS|≥10°)": mm.get("n"), "斜率(稳健)": mm.get("slope_robust"),
                                 "斜率(过原点)": mm.get("slope_origin"), "比值中位数": mm.get("median_ratio"),
                                 "Pearson r": mm.get("pearson_r"), "Spearman ρ(全部秒)": mt.get("spearman_rho"),
                                 "转弯时符号一致率": mt.get("sign_agreement_when_turning"),
                                 "斜率随 D(0.5/0.75/1/1.5/2 倍)": " / ".join(str(x) for x in mg["matched_D_scan"].values())})
            for key, lab in (("usable_prereg_D14m", "D=14 m（预设）"), ("usable_best_D_exploratory", "最优 D（探索性）")):
                v = r[key]
                gps_rows.append({"视频": stem, "比较": lab + (f" {v.get('D_m')} m" if "最优" in lab else ""), "秒数": v.get("n"),
                                 "Spearman ρ": v.get("spearman_rho"), "Pearson r": v.get("pearson_r"),
                                 "转弯时符号一致率": v.get("sign_agreement_when_turning"), "转弯秒数": v.get("n_turning"),
                                 "转弯方向召回": v.get("turn_direction_recall"), "斜率(视觉/GPS)": v.get("slope_vision_vs_gps")})
    md = ["## 逐段统计（整段视频，GPU）", "", pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3g"), "",
          "## 非正常帧的主要原因（帧数）", ""]
    for stem, rs in reasons.items():
        md.append(f"- {stem}：" + "；".join(f"{k} {v}" for k, v in rs.items()))
    if gps_rows:
        md += ["", "## GPS 弱参考检验（视觉 ψ 每秒中位数 vs GPS 前方行驶 D 米的航向变化）", "",
               pd.DataFrame(gps_rows).to_markdown(index=False, floatfmt=".3g")]
    if mag_rows:
        md += ["", "## 角度大小检验（自标定相机高度把预瞄距离换成米；视觉 ψ 按 GPS 时延对齐并做相同平滑）", "",
               "斜率 = 视觉 ψ / GPS 航向变化（GPS 为自变量，GPS 噪声使斜率偏小）；1 表示大小一致。", "",
               pd.DataFrame(mag_rows).to_markdown(index=False, floatfmt=".3g")]
    md += selfcal_tables()
    md += holdout_tables(Path(a.outputs), runs)
    Path(a.out).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


def _row(stem: str, label: str, s: dict, e: dict | None, pe: dict | None = None) -> dict:
    p = (e or {}).get("usable_prereg_D14m") or {}
    mg = ((e or {}).get("usable_magnitude") or {}).get("matched") or {}
    q = (pe or {}).get("prereg") or {}
    return {"视频": stem, "版本": label, "正常": s["status_ratio"].get("ok", 0), "平均置信度": s["confidence_mean"],
            "卡尔曼拒绝率": s["kf_reject_ratio"], "ψ逐帧变化中位数°": s["road_heading_frame_to_frame_abs_change_deg"]["median"],
            "直行占比": s["direction_ratio"].get("straight", 0), "D=14m Spearman": p.get("spearman_rho"),
            "D=14m 符号一致": p.get("sign_agreement_when_turning"), "ψ/GPS 斜率": mg.get("slope_robust"),
            "ψ/自运动偏航 斜率": q.get("slope_psi_on_dyaw"), "ψ/自运动偏航 比值中位数": q.get("median_ratio"),
            "ψ vs 自运动 Spearman": q.get("spearman")}


def _json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def holdout_tables(outputs: Path, runs: dict) -> list[str]:
    md, rows = [], []
    arch = outputs / "archive_v0.1.0"
    old = latest_full_runs(arch) if arch.exists() else {}
    for stem, d in sorted(runs.items()):
        if stem in old:
            o = old[stem]
            rows.append(_row(stem, "首版（名义 100°，偏航符号错误）", json.loads((o / "summary.json").read_text(encoding="utf-8")),
                             _json(o / "gps_eval" / "gps_heading_eval.json")))
        rows.append(_row(stem, "当前（本车辆合并自标定）", json.loads((d / "summary.json").read_text(encoding="utf-8")),
                         _json(d / "gps_eval" / "gps_heading_eval.json"), _json(d / "psi_vs_egomotion.json")))
    hs = outputs / "holdout" / "holdout_summary.json"
    if hs.exists():
        for h in json.loads(hs.read_text(encoding="utf-8")):
            rd = Path(h["run_dir"])
            rows.append(_row(h["video"], f"留出（参数来自 {h['params_from']}）", h["summary"],
                             _json(rd / "gps_eval" / "gps_heading_eval.json"), _json(rd / "psi_vs_egomotion.json")))
    if rows:
        md += ["", "## 自标定前后对比（整段视频）", "",
               "ψ/GPS 斜率：视觉 ψ 对 GPS 前方 D 米航向变化（D = 10h × 自标定高度，对齐时延、相同平滑；GPS 噪声使斜率偏小）。"
               "ψ/自运动偏航：ψ 对“车辆之后行驶 D 米的偏航变化”（光流自运动，噪声小）。1 = 大小一致。", "",
               pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3g")]
    return md


def selfcal_tables() -> list[str]:
    d = ROOT / "calib" / "selfcal"
    vids = sorted((d / "videos").glob("*.json")) if (d / "videos").exists() else []
    if not vids:
        return []
    rows = []
    for p in vids:
        r = json.loads(p.read_text(encoding="utf-8"))
        rows.append({"视频": p.stem, "焦距 px": r["f_px"], "95% 区间": r["f_ci95"], "等效 HFOV°": r["hfov_deg"],
                     "名义焦距下角度放大倍数": r["angle_scale_nominal"], "FOE (u, v)": f"({r['foe_u']}, {r['foe_v']})",
                     "俯仰°": r["pitch_deg"], "偏航°": r["yaw_deg"], "相机高度 m": r.get("cam_height_m"),
                     "窗口": f"{r['n_windows']}（{r['window_mode']}）", "60 s 块": r["n_blocks"], "r": r["pearson_r"],
                     "残差 RMS°": r["resid_rms_deg"], "时延 s": r["lag_s"],
                     "采用": f"焦距 {'是' if r['accepted_focal'] else '否'} / FOE {'是' if r['accepted_foe'] else '否'}"})
    md = ["", "## 相机自标定（光流偏航角速度 vs OSD GPS 航向，calib/selfcal/videos）", "",
          pd.DataFrame(rows).to_markdown(index=False, floatfmt=".4g")]
    sens = pd.DataFrame({p.stem: json.loads(p.read_text(encoding="utf-8"))["sensitivity"] for p in vids}).T
    md += ["", "### 焦距敏感性（各变体下使斜率为 1 的焦距，px）", "", sens.to_markdown(floatfmt=".4g")]
    cc = d / "crosscheck.json"
    if cc.exists():
        cr = pd.DataFrame(json.loads(cc.read_text(encoding="utf-8"))["rows"])
        cr = cr[["eval_video", "params_from", "f_px", "foe", "slope", "slope_ci95", "n_windows", "window_mode", "pearson_r"]]
        md += ["", "### 留出检验：用另一段视频的 (焦距, FOE) 处理本段，视觉/GPS 航向变化斜率（1 = 一致）", "",
               cr.to_markdown(index=False, floatfmt=".4g")]
    return md


if __name__ == "__main__":
    sys.exit(main())
