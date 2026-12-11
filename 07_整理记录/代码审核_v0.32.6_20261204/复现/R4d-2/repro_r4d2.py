# R4d-2 复现：原 _strip 与 int32 求和版逐位比较与计时（不改项目文件）
import sys, time, re, inspect, textwrap, cProfile, pstats, io
sys.path.insert(0, r'D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim')
import numpy as np, cv2, math
from ruralav.perception import wiper as W
from ruralav.perception.wiper import WiperOcclusion

src = textwrap.dedent(inspect.getsource(WiperOcclusion._strip))
pat = re.compile(r'(\b\w+(?:\[[^\]]*\])?)\.mean\(1\)')
new_src, n = pat.subn(r'_m(\1)', src)
print('替换 .mean(1) 处数:', n)
ns = dict(W.__dict__)
ns['_m'] = lambda a: a.sum(1, dtype=np.int32)/a.shape[1]
exec(new_src, ns)
class Patched(WiperOcclusion):
    pass
Patched._strip = ns['_strip']

rng = np.random.default_rng(0)
base = cv2.GaussianBlur(rng.integers(30, 200, (720, 1280, 3)).astype(np.uint8), (31, 31), 0)
def frames():
    out = []
    for k in range(1, 41):
        img = base.copy()
        if k % 4 == 2:
            y0 = 200 + (k*7) % 200; dy = [120, -150, 0, 260, -60][k % 5]
            cv2.line(img, (0, y0), (1279, y0+dy), (10, 10, 10), 60)
        if k % 4 == 3:
            cv2.line(img, (0, 500), (1279, 300), (12, 12, 12), 50)
        out.append(img)
    return out
fs = frames()

def run(cls):
    wp = cls({}, 1280, 720); wp.update(base, 0.)
    res, ts = [], []
    for k, img in enumerate(fs, 1):
        s = time.perf_counter(); o = wp.update(img, k/16.); ts.append((time.perf_counter()-s)*1e3)
        res.append((o.active, o.coverage, o.confidence, o.mask.copy()))
    return res, np.array(ts)

for rep in range(2):
    a, ta = run(WiperOcclusion)
    b, tb = run(Patched)
same = all(x[0] == y[0] and x[1] == y[1] and x[2] == y[2] and np.array_equal(x[3], y[3]) for x, y in zip(a, b))
act = np.array([x[0] for x in a])
print('逐帧结果完全相同:', same, ' 有遮挡帧数:', int(act.sum()), '/', len(a))
print('原版  遮挡帧 %.1f ms 中位, 无遮挡帧 %.1f ms' % (np.median(ta[act]), np.median(ta[~act])))
print('int32 遮挡帧 %.1f ms 中位, 无遮挡帧 %.1f ms' % (np.median(tb[act]), np.median(tb[~act])))

# 合成随机掩码上直接比较
for p in (.05, .3, .7):
    d = (rng.random((360, 640)) < p).astype(np.uint8)
    ok = np.array_equal(d.mean(1), d.sum(1, dtype=np.int32)/640) and np.array_equal(d[:, :64].mean(1), d[:, :64].sum(1, dtype=np.int32)/64)
    print('p=%.2f 逐位相同 %s' % (p, ok))

wp = WiperOcclusion({}, 1280, 720); wp.update(base, 0.)
pr = cProfile.Profile(); pr.enable()
for k, img in enumerate(fs, 1): wp.update(img, 100+k/16.) if False else wp.update(img, k/16.)
pr.disable(); s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats('tottime').print_stats(8); print(s.getvalue()[:2500])
