"""逐帧稀疏光流：每帧重新检测角点，用金字塔 LK 跟踪到下一帧，前后向一致性检验。

排除区域：视频叠加文字（OSD，配置给出）+ 自动检测的静止像素（多帧灰度标准差很小）。
静止像素会给出零光流，若不排除会把偏航角速度拉向 0。
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


def exclusion_mask(w: int, h: int, regions) -> np.ndarray:
    """True = 不取角点。regions 为 [x0, y0, x1, y1] 比例框。"""
    m = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in regions or []:
        m[int(y0 * h):int(np.ceil(y1 * h)), int(x0 * w):int(np.ceil(x1 * w))] = True
    return m


def static_pixels(path: str | Path, work_wh: tuple[int, int], n: int = 60, std_thr: float = 6.0) -> np.ndarray:
    """多帧（均匀抽取）灰度标准差小于阈值的像素：叠加文字、遮挡物、车身。"""
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stack = []
    for fi in np.linspace(0, max(0, total - 2), n).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, img = cap.read()
        if ok:
            stack.append(cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), work_wh, interpolation=cv2.INTER_AREA))
    cap.release()
    if len(stack) < 10:
        return np.zeros(work_wh[::-1], bool)
    sd = np.asarray(stack, np.float32).std(axis=0)
    st = (sd < std_thr).astype(np.uint8)
    return cv2.dilate(st, np.ones((5, 5), np.uint8)) > 0


def track_video(path: str | Path, sc: dict, horizon_v: float, start_frame: int = 0, end_frame: int | None = None,
                progress=None) -> dict:
    """返回 frame（转移 k→k+1 记为 k）、u、v（转移中点，原图像素）、du、dv（原图像素/帧）。"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"无法打开视频：{path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    end = total if end_frame is None else min(total, int(end_frame))
    s = float(sc.get("work_scale", 0.5))
    ww, wh = int(round(W * s)), int(round(H * s))
    excl = exclusion_mask(ww, wh, sc.get("exclude_regions"))
    stat = static_pixels(path, (ww, wh), int(sc.get("static_frames", 60)), float(sc.get("static_std", 6.0)))
    r0 = int(np.clip(horizon_v - float(sc.get("rows_above_horizon_ratio", 0.25)) * H,
                     float(sc.get("row_min_ratio", 0.09)) * H, 0.6 * H) * s)
    r1 = int(float(sc.get("row_max_ratio", 0.86)) * wh)
    mask = np.zeros((wh, ww), np.uint8)
    mask[r0:r1] = 255
    mask[excl | stat] = 0
    max_n, qual, mind = int(sc.get("max_features", 200)), float(sc.get("quality", 0.01)), int(sc.get("min_distance", 7))
    lk = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    fb_thr = float(sc.get("fb_max_px", 0.5))
    for _ in range(start_frame):
        cap.grab()
    out = {k: [] for k in ("frame", "u", "v", "du", "dv")}
    ok, img = cap.read()
    prev = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (ww, wh), interpolation=cv2.INTER_AREA) if ok else None
    i = start_frame
    while prev is not None and i + 1 < end:
        ok, img = cap.read()
        if not ok:
            break
        cur = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (ww, wh), interpolation=cv2.INTER_AREA)
        p0 = cv2.goodFeaturesToTrack(prev, max_n, qual, mind, mask=mask, blockSize=5)
        if p0 is not None and len(p0) >= 8:
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, **lk)
            pb, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, None, **lk)
            good = (st1[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm((pb - p0)[:, 0], axis=1) < fb_thr)
            a, b = p0[good, 0], p1[good, 0]
            inside = (b[:, 0] >= 0) & (b[:, 0] < ww) & (b[:, 1] >= 0) & (b[:, 1] < wh)
            a, b = a[inside], b[inside]
            mid = (a + b) / 2
            out["frame"].append(np.full(len(a), i, np.int32))
            out["u"].append(((mid[:, 0] + 0.5) / s - 0.5).astype(np.float32))
            out["v"].append(((mid[:, 1] + 0.5) / s - 0.5).astype(np.float32))
            out["du"].append(((b[:, 0] - a[:, 0]) / s).astype(np.float32))
            out["dv"].append(((b[:, 1] - a[:, 1]) / s).astype(np.float32))
        prev = cur
        i += 1
        if progress and i % 500 == 0:
            progress(i, end)
    cap.release()
    res = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}
    res.update(fps=fps, n_frames=total, width=W, height=H, start_frame=start_frame, end_frame=i,
               roi_rows=(r0 / s, r1 / s), masked_ratio=float(((excl | stat) & (mask == 0)).mean()))
    log.info("%s：%d 帧，%d 条光流（平均每帧 %.0f）", Path(path).name, i - start_frame, len(res["u"]),
             len(res["u"]) / max(1, i - start_frame))
    return res


def save_tracks(tr: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in tr.items()})


def load_tracks(path: Path) -> dict:
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    for k in ("fps", "masked_ratio"):
        d[k] = float(d[k])
    for k in ("n_frames", "width", "height", "start_frame", "end_frame"):
        d[k] = int(d[k])
    return d
