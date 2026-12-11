# R4d-1 复核：真实 connect_approach 计时 + 内存中包围盒版本逐位对比（不改项目文件）
import sys, time, inspect, textwrap, types
ROOT = r'D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim'
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + '/tests')
import numpy as np, cv2
import ruralav.perception.approach_path as AP
from test_approach_path import bend_scene

src = inspect.getsource(AP)
old = """                h,w=evidence.shape
                raster=np.zeros((h,w),np.uint8)
                pixels=np.rint(projected*[w/cam.width,h/cam.height]).astype(np.int32)
                cv2.polylines(raster,[pixels],False,1,1,cv2.LINE_8)
                if not np.all(evidence[raster>0]>=.5):"""
new = """                h,w=evidence.shape
                pixels=np.rint(projected*[w/cam.width,h/cam.height]).astype(np.int32)
                x0,y0=pixels.min(0);x1,y1=pixels.max(0)
                raster=np.zeros((y1-y0+1,x1-x0+1),np.uint8)
                cv2.polylines(raster,[pixels-[x0,y0]],False,1,1,cv2.LINE_8)
                if not np.all(evidence[y0:y1+1,x0:x1+1][raster>0]>=.5):"""
assert old in src
mod = types.ModuleType('ap_bbox'); exec(compile(src.replace(old, new), 'ap_bbox', 'exec'), mod.__dict__)
mod.__dict__['__package__'] = 'ruralav.perception'

calls = [0]; _pl = cv2.polylines
def counting(*a, **k):
    calls[0] += 1; return _pl(*a, **k)

def same(a, b):
    if a is b: return True
    for f in ('ref_ground','ref_px','left_ground','right_ground','center_ground','center_px'):
        x, y = getattr(a, f), getattr(b, f)
        if not np.array_equal(x, y, equal_nan=True): return False
    return a.conf_parts == b.conf_parts and a.reason == b.reason

rng = np.random.default_rng(1)
for scale in (1, 1.6):  # 640x360 与 1024x576
    for sign in (-1., 1.):
        cfg, cam, road, motion, ev = bend_scene(sign)
        if scale != 1:
            ev = cv2.resize(ev, (int(640*scale), int(360*scale)), interpolation=cv2.INTER_NEAREST)
        variants = [('clean', ev)]
        for r in (225, 260, 299):
            b = ev.copy(); b[int(r*scale), :] = 0; variants.append(('wall%d' % r, b))
        noisy = ev.copy(); noisy[rng.random(ev.shape) < .002] = 0; variants.append(('noise', noisy))
        for name, e in variants:
            AP.cv2.polylines = counting; calls[0] = 0
            a = AP.connect_approach(road, motion, cam, e, cfg); n = calls[0]
            AP.cv2.polylines = _pl
            b = mod.connect_approach(road, motion, cam, e, cfg)
            N = 30
            t = time.perf_counter()
            for _ in range(N): AP.connect_approach(road, motion, cam, e, cfg)
            ta = (time.perf_counter()-t)/N*1e3
            t = time.perf_counter()
            for _ in range(N): mod.connect_approach(road, motion, cam, e, cfg)
            tb = (time.perf_counter()-t)/N*1e3
            print('%dx%d sign=%+d %-7s raster_checks=%3d connected=%s same=%s  orig %.2f ms  bbox %.2f ms' % (
                e.shape[1], e.shape[0], sign, name, n, a is not road, same(a, b), ta, tb))
