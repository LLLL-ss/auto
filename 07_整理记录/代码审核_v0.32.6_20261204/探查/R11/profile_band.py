"""R11: where does _checked_band spend its time (synthetic input)."""
import sys, math, cProfile, pstats
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
from ruralav import pipeline  # noqa: F401
import numpy as np, cv2
from ruralav.geometry.camera import CameraModel
from ruralav.planning.road_guidance import VisibleRoadGuidance
from ruralav.config import load_config

cfg = load_config()
cam = CameraModel(1280, 720, 2280., 2280., 640., 360., math.radians(3.), 0., 1.47, True, None, None, "synthetic")
g = VisibleRoadGuidance(cfg, cam, {"cam_height_m": 1.47}, {}, stabilize_extent=False)
h, w = 360, 640
xx = np.linspace(7.5, 40, 300); yc = .002*xx**2
l = np.column_stack(cam.ground_to_image(xx, yc+2.6)); r = np.column_stack(cam.ground_to_image(xx, yc-2.6))
mask = np.zeros((h, w), np.uint8)
cv2.fillPoly(mask, [np.rint(np.vstack((l, r[::-1]))*[w/1280, h/720]).astype(np.int32)], 1)
maskf = mask.astype(np.float32)
px = np.linspace(8., 25., 86); points = np.column_stack((px, .002*px**2)); half = 1.15
print('mask dtype uint8 bbox', [int(v) for v in cv2.boundingRect(mask)])
pr = cProfile.Profile(); pr.enable()
for _ in range(300):
    g._checked_band(points, half, cam, 1., maskf, check_sections=True)
pr.disable()
pstats.Stats(pr).sort_stats('tottime').print_stats(12)
