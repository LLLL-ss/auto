"""留出检验：每段视频用同一车辆另一段视频的自标定结果（焦距、FOE、相机高度）整段处理，再做 GPS 角度大小检验。

  python tools/run_holdout.py 视频... [--out ../../测试&运行缓存/测试结果/holdout]

需要先运行 tools/self_calibrate.py（逐段结果 calib/selfcal/videos/*.json）。时延（lag_s）取本段自己的估计：
它只是视觉与 GPS 的时间对齐，与角度大小无关。结果汇总到 <out>/holdout_summary.json。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from ruralav.config import apply_camera_profile, load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", default=str(ROOT.parent.parent / "测试&运行缓存" / "测试结果" / "holdout"))
    ap.add_argument("--osd-dir", default=str(ROOT.parent.parent / "测试&运行缓存" / "运行数据" / "osd"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(None)
    sc_dir = ROOT / cfg["selfcalib"]["dir"] / "videos"
    prof = {v: apply_camera_profile(cfg, v)[1] for v in a.videos}
    rows = []
    for vb in a.videos:
        stem_b = Path(vb).stem
        others = [v for v in a.videos if v != vb and prof[v] == prof[vb] and (sc_dir / f"{Path(v).stem}.json").exists()]
        if not others:
            print(f"{stem_b}：同一车辆没有其他视频的自标定结果，跳过")
            continue
        stem_a = Path(others[0]).stem
        sc_a = sc_dir / f"{stem_a}.json"
        own = json.loads((sc_dir / f"{stem_b}.json").read_text(encoding="utf-8"))
        cfg_p = out / f"cfg_{stem_b}.yaml"
        cfg_p.write_text(yaml.safe_dump({"camera": {"selfcal_file": str(sc_a)}}, allow_unicode=True), encoding="utf-8")
        before = {p.name for p in out.iterdir()}
        r = subprocess.run([sys.executable, str(ROOT / "main.py"), "process", vb, "--video", "off", "--out", str(out),
                            "--config", str(cfg_p)])
        if r.returncode:
            return r.returncode
        run = max((p for p in out.iterdir() if p.is_dir() and p.name not in before and p.name.startswith(stem_b)),
                  key=lambda p: p.stat().st_mtime)
        ev = run / "gps_eval"
        subprocess.run([sys.executable, str(ROOT / "tools" / "eval_gps_heading.py"), "--frames", str(run / "frames.csv"),
                        "--osd", str(Path(a.osd_dir) / f"{stem_b}_osd.csv"), "--out", str(ev), "--selfcal", str(sc_a),
                        "--lag", str(own.get("lag_s", 0.0))], check=True, capture_output=True)
        e = json.loads((ev / "gps_heading_eval.json").read_text(encoding="utf-8"))
        subprocess.run([sys.executable, str(ROOT / "tools" / "eval_psi_egomotion.py"), "--frames", str(run / "frames.csv"),
                        "--video", stem_b, "--selfcal", str(sc_a)], check=True, capture_output=True)
        s = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        rows.append({"video": stem_b, "params_from": stem_a, "run_dir": str(run), "summary": s,
                     "magnitude": e.get("usable_magnitude"), "prereg_D14m": e.get("usable_prereg_D14m")})
        print(f"{stem_b}（参数来自 {stem_a}）：", json.dumps(e.get("usable_magnitude", {}).get("matched"), ensure_ascii=False))
    (out / "holdout_summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
