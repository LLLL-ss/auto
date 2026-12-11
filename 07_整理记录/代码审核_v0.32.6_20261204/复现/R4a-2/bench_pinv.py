"""R4a-2 复核：weighted_polyfit 中 pinv 的开销，以及只在最后一轮算协方差是否逐位相同。
用法: E:/Python/python.exe bench_pinv.py <rural_av_sim 根目录>"""
import sys, timeit
import numpy as np
sys.path.insert(0, sys.argv[1])
from ruralav.perception.centerline import weighted_polyfit


def polyfit_nocov(x, y, w, deg, ridge_c3=0.0, want_cov=True):
    A = np.vander(x, deg + 1, increasing=True) * w[:, None]
    b = y * w
    if deg >= 3 and ridge_c3 > 0:
        row = np.zeros(deg + 1); row[3] = ridge_c3
        A, b = np.vstack([A, row]), np.append(b, 0.0)
    coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    if not want_cov:
        return coef, None
    r = b - A @ coef
    s2 = float(r @ r) / max(len(x) - (deg + 1), 1)
    return coef, np.linalg.pinv(A.T @ A) * s2


rng = np.random.default_rng(0)
n = 40
x = np.sort(rng.uniform(3, 40, n))
y = 0.02 * x + 1e-3 * x**2 + rng.normal(0, .1, n)
w = 1 / np.maximum(x, .5)
N = 20000
full = timeit.timeit(lambda: weighted_polyfit(x, y, w, 3, 0.5), number=N) / N * 1e6
nocov = timeit.timeit(lambda: polyfit_nocov(x, y, w, 3, 0.5, False), number=N) / N * 1e6
print(f'weighted_polyfit us {full:.1f}  no-cov us {nocov:.1f}  pinv-part us {full-nocov:.1f}')
print(f'per _robust_fit saved (10 of 13 calls) ~ {10*(full-nocov)/1000:.3f} ms; x2 calls/frame ~ {20*(full-nocov)/1000:.3f} ms')

# 逐位相同检查：模拟 Huber 循环，只在最后一轮算 cov
same = True
for trial in range(200):
    y2 = y + rng.normal(0, .3, n)
    for deg in (1, 2, 3):
        wr = np.ones(n)
        for it in range(4):
            c1, v1 = weighted_polyfit(x, y2, w * wr, deg, 0.5)
            c2, v2 = polyfit_nocov(x, y2, w * wr, deg, 0.5, want_cov=(it == 3))
            same &= np.array_equal(c1, c2)
            if it == 3:
                same &= np.array_equal(v1, v2)
            z = np.abs(y2 - np.polyval(c1[::-1], x)) / .1
            wr = np.where(z <= 1.5, 1., 1.5 / np.maximum(z, 1e-9))
print('bitwise identical coef/final cov:', bool(same))
