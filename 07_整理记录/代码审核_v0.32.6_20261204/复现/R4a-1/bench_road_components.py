"""R4a-1 微基准：_road_components 逐列循环 vs 向量化（合成雨刷掩码，640x360 工作分辨率）。"""
import sys, time
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
import cv2
import numpy as np
from ruralav.perception.road_extract import RoadExtractor

W, H = 640, 360


class Stub(RoadExtractor):
    def __init__(self):
        self.W, self.H = W, H


def vectorized(self, mask):
    hidden = self.occlusion_mask
    if hidden is None:
        n, labels = cv2.connectedComponents(mask, connectivity=4)
        return n, labels, mask
    visible = mask.copy()
    visible[hidden] = 0
    topology = visible.copy()
    transitions = np.diff(np.pad(hidden.astype(np.int8), ((1, 1), (0, 0))), axis=0)
    sv, su = np.nonzero(transitions == 1)
    ev, eu = np.nonzero(transitions == -1)
    so, eo = np.lexsort((sv, su)), np.lexsort((ev, eu))
    v0, u, v1, ue = sv[so], su[so], ev[eo], eu[eo]
    limit = max(2, int(.18 * self.H))
    ok = (u == ue) & (v0 > 0) & (v0 < v1) & (v1 < self.H) & (v1 - v0 <= limit)
    v0c = np.clip(v0 - 1, 0, self.H - 1); v1c = np.minimum(v1, self.H - 1)
    ok &= (visible[v0c, u] > 0) & (visible[v1c, u] > 0)
    if ok.any():
        diff = np.zeros((self.H + 1, self.W), np.int32)
        np.add.at(diff, (v0[ok], u[ok]), 1)
        np.add.at(diff, (v1[ok], u[ok]), -1)
        topology[np.cumsum(diff, axis=0)[:self.H] > 0] = 1
    n, labels = cv2.connectedComponents(topology, connectivity=4)
    return n, labels, visible


def make(seed, bands):
    rng = np.random.default_rng(seed)
    mask = np.zeros((H, W), np.uint8)
    vv, uu = np.mgrid[0:H, 0:W]
    mask[(vv > 150) & (np.abs(uu - W / 2) < (vv - 140) * 1.2)] = 1
    mask[rng.random((H, W)) < .02] ^= 1
    hidden = np.zeros((H, W), bool)
    for k in range(bands):
        c = 180 + 50 * k + rng.uniform(-10, 10); slope = rng.uniform(-.4, .4); th = rng.uniform(15, 50)
        mid = c + slope * (uu - W / 2)
        hidden |= np.abs(vv - mid) < th / 2
    hidden[rng.random((H, W)) < .003] = True   # 零散噪点：增加段数
    return mask, hidden


s = Stub()
for bands in (1, 2):
    for seed in range(5):
        mask, hidden = make(seed, bands)
        s.occlusion_mask = hidden
        a = RoadExtractor._road_components(s, mask)
        b = vectorized(s, mask)
        same = a[0] == b[0] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
        nseg = int((np.diff(np.pad(hidden.astype(np.int8), ((1, 1), (0, 0))), axis=0) == 1).sum())
        reps = 30
        t0 = time.perf_counter()
        for _ in range(reps): RoadExtractor._road_components(s, mask)
        t1 = time.perf_counter()
        for _ in range(reps): vectorized(s, mask)
        t2 = time.perf_counter()
        print(f"bands={bands} seed={seed} segs={nseg} identical={same} "
              f"loop={(t1-t0)/reps*1e3:.2f}ms vec={(t2-t1)/reps*1e3:.2f}ms")
