"""R4a-1：原函数与向量化版本取最小值对比（含零散噪点与不含噪点两种掩码）。"""
import sys, timeit
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/07_整理记录/代码审核_v0.32.6_20261204/复现/R4a-1")
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    import bench_road_components as B
import bench_min as M
import numpy as np
for name, mk in (('clean', M.make), ('noisy', B.make)):
    for bands in (1, 2):
        mask, hidden = mk(0, bands)
        s = B.Stub(); s.occlusion_mask = hidden
        a = B.RoadExtractor._road_components(s, mask); b = B.vectorized(s, mask)
        same = a[0] == b[0] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
        f = min(timeit.repeat(lambda: B.RoadExtractor._road_components(s, mask), number=20, repeat=9))/20*1e3
        v = min(timeit.repeat(lambda: B.vectorized(s, mask), number=20, repeat=9))/20*1e3
        print(f'{name} bands={bands} identical={same} loop={f:.2f}ms vec={v:.2f}ms saved={f-v:.2f}ms')
