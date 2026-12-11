"""R11-2 复核：_strip 末尾 np.indices 掩码网格的耗时与缓存版逐位一致性（合成输入，不加载模型）。"""
import time
import numpy as np


def original(h, w, slope, lo, hi, margin):
    yy, xx = np.indices((h, w), np.float32)
    flattened_y = yy-slope*(xx-(w-1)/2.)
    return np.uint8((flattened_y >= lo-margin) & (flattened_y <= hi+margin))*255


def make_cache(h, w):
    yy, xx = np.indices((h, w), np.float32)
    return yy, xx-(w-1)/2.


def cached(cache, slope, lo, hi, margin):
    yy, xc = cache
    flattened_y = yy-slope*xc
    return np.uint8((flattened_y >= lo-margin) & (flattened_y <= hi+margin))*255


def bench(fn, n=300):
    best = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        best.append((time.perf_counter()-t0)/n*1e3)
    return min(best), float(np.median(best))


for (w, h) in [(640, 360), (320, 180)]:
    cache = make_cache(h, w)
    slopes = [0.]+[v for s in np.arange(.05, .5+.001, .05) for v in (s, -s)]
    ok = all(np.array_equal(original(h, w, sl, lo, hi, 5), cached(cache, sl, lo, hi, 5))
             for sl in slopes for lo, hi in [(40, 60), (100, 140), (int(.85*h), h)])
    tail = lambda: None
    o = bench(lambda: original(h, w, .15, 100, 140, 5))
    c = bench(lambda: cached(cache, .15, 100, 140, 5))
    g = bench(lambda: np.indices((h, w), np.float32))
    print(f"{w}x{h}: bit_equal={ok} original_ms(min,med)={o[0]:.3f},{o[1]:.3f} "
          f"cached_ms={c[0]:.3f},{c[1]:.3f} indices_only_ms={g[0]:.3f} saving_ms={o[0]-c[0]:.3f}")
