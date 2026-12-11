"""R4a-1：取多次最小值，分别计时 原函数 / 向量化 / 仅 connectedComponents / 仅循环部分。"""
import sys, timeit
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
import numpy as np, cv2
from ruralav.perception.road_extract import RoadExtractor
W, H = 640, 360
class Stub(RoadExtractor):
    def __init__(self): self.W, self.H = W, H
def make(seed, bands):
    rng = np.random.default_rng(seed)
    mask = np.zeros((H, W), np.uint8); vv, uu = np.mgrid[0:H, 0:W]
    mask[(vv > 150) & (np.abs(uu - W/2) < (vv - 140)*1.2)] = 1
    mask[rng.random((H, W)) < .02] ^= 1
    hidden = np.zeros((H, W), bool)
    for k in range(bands):
        c = 180 + 50*k + rng.uniform(-10, 10); sl = rng.uniform(-.4, .4); th = rng.uniform(15, 50)
        hidden |= np.abs(vv - (c + sl*(uu - W/2))) < th/2
    return mask, hidden
def loop_only(s, mask):
    hidden = s.occlusion_mask; visible = mask.copy(); visible[hidden] = 0; topology = visible.copy()
    tr = np.diff(np.pad(hidden.astype(np.int8), ((1, 1), (0, 0))), axis=0)
    sv, su = np.nonzero(tr == 1); ev, eu = np.nonzero(tr == -1)
    so, eo = np.lexsort((sv, su)), np.lexsort((ev, eu)); limit = max(2, int(.18*s.H))
    for a, b in zip(so, eo):
        u = su[a]; v0 = sv[a]; v1 = ev[b]
        if u == eu[b] and 0 < v0 < v1 < s.H and v1 - v0 <= limit and visible[v0-1, u] and visible[v1, u]:
            topology[v0:v1, u] = 1
    return topology
for bands in (1, 2):
    mask, hidden = make(0, bands)
    s = Stub(); s.occlusion_mask = hidden
    nseg = int((np.diff(np.pad(hidden.astype(np.int8), ((1, 1), (0, 0))), axis=0) == 1).sum())
    f = lambda: RoadExtractor._road_components(s, mask)
    l = lambda: loop_only(s, mask)
    vis = mask.copy(); vis[hidden] = 0
    c = lambda: cv2.connectedComponents(vis, connectivity=4)
    r = {k: min(timeit.repeat(g, number=20, repeat=7))/20*1e3 for k, g in (('full', f), ('loop_prep', l), ('cc', c))}
    print(f"bands={bands} segs={nseg} full={r['full']:.2f}ms loop+prep={r['loop_prep']:.2f}ms cc={r['cc']:.2f}ms")
