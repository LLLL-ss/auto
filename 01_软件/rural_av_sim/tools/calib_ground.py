"""地面单应标定：由“像素 ↔ 车辆坐标”点对求像素 → 地面的单应矩阵，并做留一法误差分析。

输入 CSV（UTF-8）：u,v,x_m,y_m
  u, v：标记点在图像中的像素坐标（与行车视频同分辨率，同一相机、同一安装位置）
  x_m, y_m：标记点在车辆坐标系中的位置（米）。原点为车头前沿中点在地面的投影，x 向前，y 向左。
建议：车停平地，在车前 3–20 m 布 10–14 个点（近处 3/5/8 m，远处 12/15/20 m，左右分散），卷尺测量。

  python tools/calib_ground.py points.csv --image 标定照片.jpg --size 1280 720 --out calib/ground.yaml
输出：单应矩阵（写入标定文件的 ground_homography 字段）、留一法误差表（0–10/10–15/15–20 m 分段）、验证图。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

BINS = [(0, 10), (10, 15), (15, 20), (20, 1e9)]


def fit_h(uv: np.ndarray, xy: np.ndarray) -> np.ndarray:
    H, _ = cv2.findHomography(uv.astype(np.float64), xy.astype(np.float64), 0)
    if H is None:
        raise ValueError("单应矩阵求解失败：点数不足或点共线")
    return H / H[2, 2]


def apply_h(H: np.ndarray, uv: np.ndarray) -> np.ndarray:
    p = np.c_[uv, np.ones(len(uv))] @ H.T
    return p[:, :2] / p[:, 2:3]


def loo_errors(uv: np.ndarray, xy: np.ndarray) -> np.ndarray:
    err = np.zeros(len(uv))
    for i in range(len(uv)):
        m = np.arange(len(uv)) != i
        err[i] = np.linalg.norm(apply_h(fit_h(uv[m], xy[m]), uv[i:i + 1])[0] - xy[i])
    return err


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("points")
    ap.add_argument("--size", nargs=2, type=int, required=True, metavar=("W", "H"), help="图像分辨率")
    ap.add_argument("--image", help="标定照片，用于生成验证图")
    ap.add_argument("--out", default="calib/ground.yaml")
    a = ap.parse_args()
    d = np.genfromtxt(a.points, delimiter=",", names=True, encoding="utf-8-sig")
    uv, xy = np.c_[d["u"], d["v"]], np.c_[d["x_m"], d["y_m"]]
    if len(uv) < 6:
        print("至少需要 6 个点（建议 10–14 个）")
        return 1
    H = fit_h(uv, xy)
    err = loo_errors(uv, xy)
    dist = np.hypot(xy[:, 0], xy[:, 1])
    print("留一法误差（m）：")
    table = []
    for lo, hi in BINS:
        m = (dist >= lo) & (dist < hi)
        if m.any():
            row = {"range_m": f"{lo}-{hi if hi < 1e8 else '∞'}", "n": int(m.sum()), "mean_err_m": round(float(err[m].mean()), 3),
                   "max_err_m": round(float(err[m].max()), 3), "mean_rel_err": round(float((err[m] / dist[m]).mean()), 4)}
            table.append(row)
            print(" ", row)
    out = {"image_size": list(a.size), "ground_homography": [[float(v) for v in r] for r in H],
           "ground_homography_frame": "像素 → 车辆坐标（米），原点车头前沿中点，x 前 y 左",
           "loo_error_table": table, "n_points": int(len(uv))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        yaml.safe_dump(out, f, allow_unicode=True, sort_keys=False)
    print(f"已写入 {a.out}；请把 ground_homography 和 image_size 合并到标定文件（见 configs/calibration_example.yaml）")
    if a.image:
        img = cv2.imdecode(np.fromfile(a.image, np.uint8), cv2.IMREAD_COLOR)
        Hinv = np.linalg.inv(H)
        for x in np.arange(3, 21, 1.0):
            pts = apply_h(Hinv, np.c_[np.full(41, x), np.linspace(-4, 4, 41)]).astype(int)
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, (0, 255, 255) if x % 5 == 0 else (0, 160, 160), 1)
        for (u, v), e in zip(uv.astype(int), err):
            cv2.circle(img, (u, v), 6, (0, 0, 255), 2)
            cv2.putText(img, f"{e:.2f}m", (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        p = Path(a.out).with_suffix(".check.jpg")
        cv2.imencode(".jpg", img)[1].tofile(str(p))
        print(f"验证图：{p}（黄线为 3–20 m 每米一条的等距线，红圈为留一法误差）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
