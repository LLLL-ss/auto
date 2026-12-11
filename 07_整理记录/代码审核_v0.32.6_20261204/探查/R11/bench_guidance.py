"""R11 microbenchmark: road guidance band checks and the wiper grid (synthetic input, no video)."""
import sys, time, math
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
from ruralav import pipeline  # noqa: F401  torch before anything else
import numpy as np, cv2
from ruralav.geometry.camera import CameraModel
from ruralav.planning.road_guidance import VisibleRoadGuidance
from ruralav.config import load_config

cfg = load_config()
cam = CameraModel(1280, 720, 2280., 2280., 640., 360., math.radians(3.), 0., 1.47, True, None, None, "synthetic")
g = VisibleRoadGuidance(cfg, cam, {"cam_height_m": 1.47}, {}, stabilize_extent=False)
h, w = 360, 640

def road_mask(hole_x=None):
    xx = np.linspace(7.5, 40, 300)
    yc = .002*xx**2
    left = np.column_stack(cam.ground_to_image(xx, yc+2.6))
    right = np.column_stack(cam.ground_to_image(xx, yc-2.6))
    poly = np.vstack((left, right[::-1]))*[w/1280, h/720]
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.rint(poly).astype(np.int32)], 1)
    if hole_x is not None:
        u, v = cam.ground_to_image(np.array([hole_x]), np.array([.002*hole_x**2]))
        cv2.circle(m, (int(u[0]*w/1280), int(v[0]*h/720)), 3, 0, -1)
    return m

xx = np.linspace(8., 25., 86)
points = np.column_stack((xx, .002*xx**2))
half = .9+.25

def timeit(fn, n=200):
    fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter()-t)/n*1e3

mask = road_mask()
print("band ok:", g._checked_band(points, half, cam, 1., mask, check_sections=True) is not None)
print("checked_band sections  %.3f ms" % timeit(lambda: g._checked_band(points, half, cam, 1., mask, check_sections=True)))
print("checked_band no-sect   %.3f ms" % timeit(lambda: g._checked_band(points, half, cam, 1., mask)))
sec = points[:, None, :]+g._normal(points)[:, None, :]*np.linspace(-half, half, 17)[None, :, None]
flat = sec.reshape(-1, 2)
print("section projection only %.3f ms" % timeit(lambda: cam.ground_to_image(*flat.T)))

holed = road_mask(hole_x=18.)
calls = [0]
orig = g._checked_band
def counted(*a, **k):
    calls[0] += 1
    return orig(*a, **k)
g._checked_band = counted
res = g._supported_prefix(points, half, cam, 1., holed)
print("prefix len:", None if res is None else len(res[0]), "checked_band calls:", calls[0])
g._checked_band = orig
print("supported_prefix w/ hole %.3f ms" % timeit(lambda: g._supported_prefix(points, half, cam, 1., holed), 100))

# wiper: per-frame np.indices grid vs cached grid (same arithmetic, bitwise identical)
for (ww, wh) in [(640, 360), (320, 180)]:
    def fresh():
        yy, xxg = np.indices((wh, ww), np.float32)
        fy = yy-.03*(xxg-(ww-1)/2.)
        return np.uint8((fy >= 100) & (fy <= 140))*255
    YY, XX = np.indices((wh, ww), np.float32)
    CX = XX-(ww-1)/2.
    def cached():
        fy = YY-.03*CX
        return np.uint8((fy >= 100) & (fy <= 140))*255
    assert np.array_equal(fresh(), cached())
    print("wiper grid %dx%d fresh %.3f ms cached %.3f ms" % (ww, wh, timeit(fresh), timeit(cached)))

# duplicated (preview_evidence >= .5).astype(uint8)
pe = np.random.rand(h, w).astype(np.float32)
print("evidence>=.5 uint8 %.3f ms" % timeit(lambda: (pe >= .5).astype(np.uint8)))
