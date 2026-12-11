"""相机模型：图像点 ↔ 地面点（平地假设）。

两种工作方式
1. 针孔 + 俯仰角 + 偏航角 + 安装高度。未标定时焦距由名义视场角给出，俯仰/偏航由地平线和
   道路消失点给出，高度取 1（地面单位为 h）。此时地面坐标的尺度未知，但角度（方位角、切线方向）
   与高度无关，可作参考。
2. 标定文件给出的地面单应矩阵 H（像素 → 车辆坐标，米，原点为车头前沿中点），内部换算到
   “相机地面投影点”为原点。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CameraModel:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    pitch: float              # 弧度，向下为正
    yaw: float                # 弧度，相机光轴相对车头方向向左为正
    height_m: float = 1.0     # 地面单位换算：未标定 = 1（单位 h）
    calibrated: bool = False
    dist: np.ndarray | None = None
    H: np.ndarray | None = None          # 像素 → 地面（米，相机投影点为原点）
    note: str = ""

    @property
    def unit(self) -> str:
        return "m" if self.calibrated else "h"

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def horizon_v(self) -> float:
        if self.H is not None:
            # 单应的第三行为 0 的点在无穷远：取图像中线上该行
            a, b, c = self.H[2]
            return float(-(a * self.cx + c) / b) if abs(b) > 1e-12 else 0.0
        return self.cy - self.fy * math.tan(self.pitch)

    def _undistort(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.dist is None:
            return u, v
        pts = np.stack([u, v], -1).reshape(-1, 1, 2).astype(np.float64)
        und = cv2.undistortPoints(pts, self.K, self.dist, P=self.K).reshape(-1, 2)
        return und[:, 0], und[:, 1]

    def image_to_ground(self, u, v) -> tuple[np.ndarray, np.ndarray]:
        """像素 → 地面 (x 前, y 左)。地平线及以上的点返回 nan。"""
        u = np.asarray(u, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        u, v = self._undistort(u.ravel(), v.ravel())
        if self.H is not None:
            p = self.H @ np.stack([u, v, np.ones_like(u)])
            w = p[2]
            # H and -H describe exactly the same mapping. Its arbitrary scale
            # must not invalidate otherwise visible ground points.
            bad = ~np.isfinite(w) | (np.abs(w) <= 1e-9)
            x, y = p[0] / np.where(bad, 1, w), p[1] / np.where(bad, 1, w)
            bad |= x <= 0
            x[bad] = np.nan
            y[bad] = np.nan
            return x, y
        a = (u - self.cx) / self.fx
        b = (v - self.cy) / self.fy
        st, ct = math.sin(self.pitch), math.cos(self.pitch)
        down = b * ct + st                     # 射线在水平参考系中的向下分量
        fwd = ct - b * st
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where(down > 1e-9, self.height_m / down, np.nan)
        X, Z = a * s, fwd * s                  # 水平参考系：X 向右，Z 沿相机水平朝向
        sy, cyw = math.sin(self.yaw), math.cos(self.yaw)
        x = cyw * Z + sy * X
        y = sy * Z - cyw * X
        return x, y

    def ground_to_image(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """地面 (x 前, y 左) → 像素。相机后方的点返回 nan。"""
        x = np.asarray(x, dtype=np.float64).ravel()
        y = np.asarray(y, dtype=np.float64).ravel()
        if self.H is not None:
            p = np.linalg.inv(self.H) @ np.stack([x, y, np.ones_like(x)])
            w = np.where(np.abs(p[2]) < 1e-12, np.nan, p[2])
            u, v = p[0] / w, p[1] / w
        else:
            sy, cyw = math.sin(self.yaw), math.cos(self.yaw)
            Z = cyw * x + sy * y
            X = sy * x - cyw * y
            Y = self.height_m
            st, ct = math.sin(self.pitch), math.cos(self.pitch)
            zc = Z * ct + Y * st
            yc = Y * ct - Z * st
            with np.errstate(divide="ignore", invalid="ignore"):
                zc = np.where(zc > 1e-6, zc, np.nan)
                u = self.cx + self.fx * X / zc
                v = self.cy + self.fy * yc / zc
        if self.dist is not None:
            ok = np.isfinite(u) & np.isfinite(v)
            if ok.any():
                n = np.stack([(u[ok] - self.cx) / self.fx, (v[ok] - self.cy) / self.fy, np.ones(ok.sum())], -1)
                d, _ = cv2.projectPoints(n, np.zeros(3), np.zeros(3), self.K, self.dist)
                u, v = u.copy(), v.copy()
                u[ok], v[ok] = d[:, 0, 0], d[:, 0, 1]
        return u, v
