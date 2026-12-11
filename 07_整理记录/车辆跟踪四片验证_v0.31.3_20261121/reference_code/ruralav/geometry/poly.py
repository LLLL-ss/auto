"""中线多项式 y = Σ c_k x^k（升幂）的公共计算。"""
from __future__ import annotations

import numpy as np


def polyval(c, x):
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    for k in range(len(c) - 1, -1, -1):
        out = out * x + c[k]
    return out


def polyder_val(c, x):
    """dy/dx。"""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    for k in range(len(c) - 1, 0, -1):
        out = out * x + k * c[k]
    return out


def unit_scale(n: int, hs: float) -> np.ndarray:
    """h 单位系数 → 输出单位（乘以相机高度 hs）的换算：c_k' = c_k · hs^(1−k)。"""
    return np.array([hs ** (1 - k) for k in range(n)])
