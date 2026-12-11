"""视频叠加文字（OSD）中 OCR 得到的 GPS：转为局部平面坐标、1 Hz 平滑后求航向和车速。

GPS 由 OCR 读取（约 1 Hz、5 位小数分），只能作为弱参考：短时（几秒内）的航向变化噪声较大，
跨整段弯道（6 s 以上）的航向变化较可靠。航向为 ENU 坐标下的方位角，逆时针（左转）为正。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import medfilt, savgol_filter

R_EARTH = 6371000.0


def load_gps(osd_csv: Path | str, t_min: float = -np.inf, t_max: float = np.inf) -> pd.DataFrame:
    """返回逐秒的 t、e、n（m）、speed（m/s）、heading（rad，已展开，左转为正）、
    heading_rate（rad/s）、gap（与相邻 GPS 刷新的间隔，s）、s（累计里程，m）。"""
    df = pd.read_csv(osd_csv)
    g = df[(df.gps_ok == 1) & df.lat.notna()].copy()
    g = g[(g.lat.diff().abs() > 0) | (g.lon.diff().abs() > 0)]          # 只保留位置刷新的时刻
    if len(g) < 10:
        raise ValueError(f"{Path(osd_csv).name}：可用 GPS 点过少（{len(g)}）")
    lat0, lon0 = np.radians(g.lat.iloc[0]), np.radians(g.lon.iloc[0])
    g["e"] = R_EARTH * (np.radians(g.lon) - lon0) * np.cos(lat0)
    g["n"] = R_EARTH * (np.radians(g.lat) - lat0)
    t = np.arange(np.ceil(max(t_min, g.t_s.min())), np.floor(min(t_max, g.t_s.max())) + 1, 1.0)
    e = medfilt(np.interp(t, g.t_s, g.e), 3)
    n = medfilt(np.interp(t, g.t_s, g.n), 3)
    gap = np.interp(t, g.t_s.values[1:], np.diff(g.t_s.values), left=9, right=9)
    e, n = savgol_filter(e, 5, 2), savgol_filter(n, 5, 2)
    ve, vn = np.gradient(e), np.gradient(n)
    heading = np.unwrap(np.arctan2(vn, ve))
    out = pd.DataFrame({"t": t, "e": e, "n": n, "speed": np.hypot(ve, vn),
                        "heading": heading, "heading_rate": np.gradient(heading), "gap": gap})
    out["s"] = np.concatenate([[0], np.cumsum(np.hypot(np.diff(e), np.diff(n)))])
    return out


def heading_change_ahead(g: pd.DataFrame, D: float) -> np.ndarray:
    """行驶 D 米后的航向变化（度，左转为正）。"""
    s, h = g.s.values, g.heading.values
    h_ahead = np.interp(s + D, s, h, right=np.nan)
    return np.degrees(h_ahead - h)
