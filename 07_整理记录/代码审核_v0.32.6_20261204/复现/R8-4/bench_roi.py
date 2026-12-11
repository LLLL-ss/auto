"""R8-4 微基准：整帧半透明叠加 vs 外接矩形 ROI，检查耗时与逐像素一致性（合成输入，不加载模型）。"""
import sys, time
import numpy as np
import cv2

H, W = 720, 1280
rng = np.random.default_rng(0)


def full(out, poly, color, a, boxes):
    ov = out.copy()
    cv2.fillPoly(ov, [poly], color)
    view = cv2.addWeighted(ov, a, out, 1 - a, 0)
    vis = np.full((H, W), 255, np.uint8)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(vis, (x1, y1), (x2, y2), 0, -1)
    cv2.copyTo(view, vis, out)
    return out


def roi(out, poly, color, a, boxes):
    x, y, w, h = cv2.boundingRect(poly.reshape(-1, 1, 2))
    x0, y0 = max(x, 0), max(y, 0)
    x1_, y1_ = min(x + w, W), min(y + h, H)
    if x1_ <= x0 or y1_ <= y0:
        return out
    sub = out[y0:y1_, x0:x1_]
    ov = sub.copy()
    cv2.fillPoly(ov, [poly - np.array([x0, y0], np.int32)], color)
    view = cv2.addWeighted(ov, a, sub, 1 - a, 0)
    vis = np.full(sub.shape[:2], 255, np.uint8)
    for bx1, by1, bx2, by2 in boxes:
        cv2.rectangle(vis, (bx1 - x0, by1 - y0), (bx2 - x0, by2 - y0), 0, -1)
    cv2.copyTo(view, vis, sub)
    return out


def case(poly, boxes, color=(255, 160, 60), a=0.14, n=200):
    img = rng.integers(0, 256, (H, W, 3), np.uint8)
    A = full(img.copy(), poly, color, a, boxes)
    B = roi(img.copy(), poly, color, a, boxes)
    eq = np.array_equal(A, B)
    ts = []
    for f in (full, roi):
        base = img.copy()
        t = time.perf_counter()
        for _ in range(n):
            f(base.copy(), poly, color, a, boxes)
        ts.append((time.perf_counter() - t) / n * 1e3)
    tc = time.perf_counter()
    for _ in range(n):
        img.copy()
    cp = (time.perf_counter() - tc) / n * 1e3
    return eq, ts[0] - cp, ts[1] - cp, cp


corr = np.array([[560, 719], [720, 719], [660, 420], [620, 420]], np.int32)
wide = np.array([[0, 719], [1279, 719], [700, 380], [580, 380]], np.int32)
off = np.array([[-900, 719], [2200, 719], [700, 300], [600, 300]], np.int32)  # 越界，bypass 带可被 clip 到 ±4W
concave = np.array([[300, 719], [980, 719], [700, 450], [640, 600], [600, 450]], np.int32)
boxes = [(600, 500, 680, 600), (-20, 300, 100, 719), (1200, 0, 1400, 200)]
for name, p in [("窄走廊", corr), ("宽走廊", wide), ("越界多边形", off), ("凹多边形", concave)]:
    for b in ([], boxes):
        eq, tf, tr, cp = case(p, b)
        print(f"{name} 障碍框{len(b)}: 逐像素相同={eq}  整帧={tf:.2f}ms  ROI={tr:.2f}ms  (已扣除外层copy {cp:.2f}ms)")
print("cv2", cv2.__version__, "threads", cv2.getNumThreads())
