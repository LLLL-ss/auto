"""R4a-1：拆分计时 connectedComponents 与 Python 循环部分。"""
import sys, time, importlib.util
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/07_整理记录/代码审核_v0.32.6_20261204/复现/R4a-1")
import numpy as np, cv2
import bench_road_components as B
for bands in (1, 2):
    mask, hidden = B.make(0, bands)
    vis = mask.copy(); vis[hidden] = 0
    reps = 50
    t0 = time.perf_counter()
    for _ in range(reps): cv2.connectedComponents(vis, connectivity=4)
    cc = (time.perf_counter()-t0)/reps*1e3
    B.s.occlusion_mask = hidden
    t0 = time.perf_counter()
    for _ in range(reps): B.RoadExtractor._road_components(B.s, mask)
    full = (time.perf_counter()-t0)/reps*1e3
    t0 = time.perf_counter()
    for _ in range(reps): B.vectorized(B.s, mask)
    vec = (time.perf_counter()-t0)/reps*1e3
    print(f'bands={bands} cc={cc:.2f}ms loop_total={full:.2f}ms vec_total={vec:.2f}ms loop_overhead~{full-cc:.2f}ms vec_overhead~{vec-cc:.2f}ms')
