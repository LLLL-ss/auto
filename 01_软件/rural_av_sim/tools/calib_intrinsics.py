"""相机内参标定（棋盘格）。

  python tools/calib_intrinsics.py 照片目录 --cols 9 --rows 6 --square 0.025 --out calib/intrinsics.yaml

cols/rows 为棋盘格内角点数，square 为方格边长（米）。建议 20–30 张、覆盖画面各处和不同倾角，
分辨率必须与行车视频一致（也可从行车记录仪录一段对着棋盘格的视频再抽帧）。验收：重投影误差 < 0.5 像素。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--cols", type=int, required=True)
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--square", type=float, required=True)
    ap.add_argument("--out", default="calib/intrinsics.yaml")
    a = ap.parse_args()
    obj = np.zeros((a.rows * a.cols, 3), np.float32)
    obj[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square
    objs, imgs, size = [], [], None
    files = sorted(p for p in Path(a.folder).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    for p in files:
        g = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        if size is None:
            size = g.shape[::-1]
        elif g.shape[::-1] != size:
            print(f"跳过分辨率不一致的照片：{p.name}")
            continue
        ok, c = cv2.findChessboardCorners(g, (a.cols, a.rows))
        if ok:
            objs.append(obj)
            imgs.append(cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit))
    print(f"检出棋盘格：{len(imgs)}/{len(files)} 张")
    if len(imgs) < 8:
        print("可用照片少于 8 张，无法可靠标定")
        return 1
    rms, K, dist, _, _ = cv2.calibrateCamera(objs, imgs, size, None, None)
    print(f"重投影误差 RMS = {rms:.3f} 像素（目标 < 0.5）")
    out = {"image_size": list(size), "intrinsics": {"fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]),
           "cy": float(K[1, 2]), "dist": [float(v) for v in dist.ravel()]}, "reprojection_rms_px": float(rms),
           "n_images": len(imgs), "hfov_deg": float(np.degrees(2 * np.arctan(size[0] / (2 * K[0, 0]))))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        yaml.safe_dump(out, f, allow_unicode=True, sort_keys=False)
    print(f"已写入 {a.out}；水平视场角 {out['hfov_deg']:.1f}°。请把 intrinsics 合并到标定文件")
    return 0


if __name__ == "__main__":
    sys.exit(main())
