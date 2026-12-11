"""R8-4 复核：整帧半透明叠加 vs ROI 叠加的耗时与逐像素一致性（合成输入，不加载模型）。"""
import sys, time
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
import cv2, numpy as np

H, W = 720, 1280
rng = np.random.default_rng(0)

# 1) 多边形外的像素：addWeighted(out,a,out,1-a) 是否逐值等于 out
v = np.arange(256, dtype=np.uint8).reshape(16, 16, 1).repeat(3, 2)
for a in (0.14, 0.22, 0.25):
    s = cv2.addWeighted(v, a, v, 1 - a, 0)
    print(f"alpha={a}: identity outside polygon ->", np.array_equal(s, v))

def boxes():
    return [(500, 380, 620, 470), (900, 300, 1000, 420)]

def full(out, poly, color, a, outline=True):
    out = out.copy()
    ov = out.copy()
    cv2.fillPoly(ov, [poly.astype(np.int32)], color)
    view = cv2.addWeighted(ov, a, out, 1 - a, 0)
    if outline:
        o = np.rint(poly).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(view, [o], True, (35, 35, 35), 3, cv2.LINE_AA)
        cv2.polylines(view, [o], True, color, 1, cv2.LINE_AA)
    vis = np.full((H, W), 255, np.uint8)
    for x1, y1, x2, y2 in boxes():
        cv2.rectangle(vis, (x1, y1), (x2, y2), 0, -1)
    cv2.copyTo(view, vis, out)
    return out

def roi(out, poly, color, a, outline=True, pad=None):
    out = out.copy()
    p = poly.astype(np.int32)
    pad = (4 if outline else 0) if pad is None else pad
    x, y, w, h = cv2.boundingRect(p)
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, W), min(y + h + pad, H)
    if x1 <= x0 or y1 <= y0:
        return out
    sub = out[y0:y1, x0:x1]
    ov = sub.copy()
    off = np.array([x0, y0], np.int32)
    cv2.fillPoly(ov, [p - off], color)
    view = cv2.addWeighted(ov, a, sub, 1 - a, 0)
    if outline:
        o = (np.rint(poly).astype(np.int32) - off).reshape(-1, 1, 2)
        cv2.polylines(view, [o], True, (35, 35, 35), 3, cv2.LINE_AA)
        cv2.polylines(view, [o], True, color, 1, cv2.LINE_AA)
    vis = np.full(sub.shape[:2], 255, np.uint8)
    for bx1, by1, bx2, by2 in boxes():
        cv2.rectangle(vis, (bx1 - x0, by1 - y0), (bx2 - x0, by2 - y0), 0, -1)
    cv2.copyTo(view, vis, sub)
    return out

img = rng.integers(0, 256, (H, W, 3), np.uint8)
cases = {
  "corridor_typical": np.array([[560, 719], [720, 719], [660, 420], [620, 420]], float),
  "corridor_wide": np.array([[200, 719], [1100, 719], [700, 380], [580, 380]], float),
  "partly_outside": np.array([[-300, 760], [900, 760], [650, 400], [600, 400]], float),
  "bypass_clipped4W": np.clip(np.array([[-9000, 719], [400, 719], [600, 420], [-9000, 420]], float), -4*W, 4*W),
  "subpixel_float": np.array([[560.6, 719.4], [720.5, 719.5], [660.49, 420.51], [620.5, 420.5]], float),
}
for name, poly in cases.items():
    for outline in (True, False):
        A = full(img, poly, (255, 160, 60), 0.14, outline)
        B = roi(img, poly, (255, 160, 60), 0.14, outline)
        B0 = roi(img, poly, (255, 160, 60), 0.14, outline, pad=0)
        print(f"{name:18s} outline={outline!s:5s} equal(pad)={np.array_equal(A,B)}  equal(pad=0)={np.array_equal(A,B0)}  diffpx(pad=0)={int((A!=B0).any(2).sum())}")

def bench(f, poly, outline, n=200):
    for _ in range(10): f(img, poly, (255, 160, 60), 0.14, outline)
    t = time.perf_counter()
    for _ in range(n): f(img, poly, (255, 160, 60), 0.14, outline)
    return (time.perf_counter() - t) / n * 1e3

t_copy = time.perf_counter()
for _ in range(200): img.copy()
t_copy = (time.perf_counter() - t_copy) / 200 * 1e3
print(f"img.copy() {t_copy:.3f} ms (两种函数里都含一次 out.copy()，下面已扣除)")
for name in ("corridor_typical", "corridor_wide", "bypass_clipped4W"):
    a = bench(full, cases[name], True) - t_copy
    b = bench(roi, cases[name], True) - t_copy
    print(f"{name:18s} full {a:.3f} ms  roi {b:.3f} ms  save {a-b:.3f} ms")
