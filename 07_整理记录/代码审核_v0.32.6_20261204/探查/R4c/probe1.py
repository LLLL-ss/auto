import sys, time, math
sys.path.insert(0, r'D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim')
import numpy as np, cv2
from ruralav.geometry.camera import CameraModel
from ruralav.perception import reference_offset as ro, visible_verge as vv, preview_verge as pv, verge_fit as vf
from ruralav.types import RoadGeometry

# 1) offset_ratio range
for r in (.25, .6, -.7):
    cfg = {'reference_path': {'mode': 'keep_right', 'offset_ratio': r}}
    print('offset_ratio', r, 'from_left', ro.reference_fraction_from_left(cfg),
          'from_right_edge', ro.reference_fraction_from_edge(cfg, edge_is_left=False))

# synthetic camera 1280x720, hfov 100
W, H = 1280, 720
f = .5*W/math.tan(math.radians(50))
cam = CameraModel(W, H, f, f, W/2, H/2, math.atan((H/2-.47*H)/f) if False else math.radians(5), 0.)
print('horizon_v', cam.horizon_v())
# curved road in ground, width 4h, curving left (radius 15h)
h, w = 360, 640
paved = np.zeros((h, w), np.float32)
R = 15.; s = np.linspace(0, 20, 400)
cx_, cy_ = R*np.sin(s/R), R*(1-np.cos(s/R))
polys = []
for off in (+2., -2.):
    nx, ny = -np.sin(s/R), np.cos(s/R)
    gx, gy = cx_ + off*nx + 1.0, cy_ + off*ny
    u, v = cam.ground_to_image(gx, gy)
    polys.append(np.c_[u, v])
left, right = polys
poly = np.vstack([left[np.isfinite(left).all(1)], right[np.isfinite(right).all(1)][::-1]])
cv2.fillPoly(paved, [np.rint(poly*[w/W, h/H]).astype(np.int32)], 1.)
paved = cv2.GaussianBlur(paved, (5, 5), 0)
print('paved frac', (paved > .85).mean())
evidence = paved.copy()
cfg = {'reference_path': {'mode': 'keep_right', 'offset_ratio': .25}, 'obstacles': {'default_width_h': 4., 'corridor_width_ratio': .5, 'corridor_margin_m': .3}}
road = RoadGeometry(status='fail')
for name, fn in [('_candidates', lambda: pv._candidates(paved, evidence, cam, 4., cfg)),
                 ('_local_candidates', lambda: pv._local_candidates(paved, evidence, cam, 4., cfg)),
                 ('preview_road', lambda: pv.preview_road(road, None, paved, evidence, cam, cfg))]:
    out = fn(); t0 = time.perf_counter()
    for _ in range(10): out = fn()
    dt = (time.perf_counter()-t0)/10*1e3
    print(name, 'ms', round(dt, 2), 'n' if isinstance(out, list) else '', len(out) if isinstance(out, list) else out.conf_parts.get('preview_only'))
pr = pv.preview_road(road, None, paved, evidence, cam, cfg)
if pr.usable:
    print('ref pts', len(pr.ref_ground), 'local', pr.conf_parts.get('local_contour'))
    e = pr.left_ground if pr.conf_parts.get('verge_width_fraction', .75) == .75 else pr.right_ground
    # time verge_observations with / without width check
    ch = pv.verge_observations
    c = max(pv._candidates(paved, evidence, cam, 4., cfg) or pv._local_candidates(paved, evidence, cam, 4., cfg), key=lambda c: c['length'])
    for cw in (False, True):
        t0 = time.perf_counter()
        for _ in range(10): b, err = vf.verge_observations(c['edge'], c['normal'], 4., paved, cam, check_width=cw)
        print('verge_observations check_width', cw, 'ms', round((time.perf_counter()-t0)/10*1e3, 2), 'finite err', None if err is None else int(np.isfinite(err).sum()))
    # normal_corridor timing & self-intersection loop
    pr2 = pr
    t0 = time.perf_counter()
    for _ in range(10): poly = vv.normal_corridor(pr2, cam, cfg)
    print('normal_corridor ms', round((time.perf_counter()-t0)/10*1e3, 2), 'poly', None if poly is None else len(poly))
