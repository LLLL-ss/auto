"""从视频估计道路消失点（未标定时用于俯仰角和偏航角），结果写入 calib/auto/<视频名>.<指纹>.json。

  python tools/estimate_horizon.py 视频... [--force] [--config 配置]

打开视频时程序会自动做这一步（camera.auto_horizon: true）；本工具用于批量预先计算或强制重算。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from ruralav.config import apply_camera_profile, load_config, resolve_device  # noqa: E402
from ruralav.geometry.horizon import cache_path, load_or_estimate  # noqa: E402
from ruralav.perception.road_extract import RoadExtractor  # noqa: E402
from ruralav.perception.segmentation import build_segmenter  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--config")
    ap.add_argument("--force", action="store_true", help="删除缓存后重新估计")
    a = ap.parse_args()
    base = load_config(a.config)
    seg = None
    last_key = None
    for v in a.videos:
        cfg, prof = apply_camera_profile(base, v)
        cap = cv2.VideoCapture(v)
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        key = (W, H, json.dumps(cfg["segmentation"], sort_keys=True), cfg.get("device"))
        if key != last_key:
            last_key = key
            seg = build_segmenter(cfg, resolve_device(cfg), W, H)
        if a.force and cache_path(cfg, v).exists():
            cache_path(cfg, v).unlink()
        res = load_or_estimate(cfg, v, seg, RoadExtractor(cfg, W, H, *seg.work_size),
                               progress=lambda i, n: print(f"\r{Path(v).name}: {i}/{n}", end=""))
        print(f"\n{Path(v).name}（档案 {prof}）：", json.dumps(res, ensure_ascii=False) if res else "估计失败，将使用配置值")


if __name__ == "__main__":
    main()
