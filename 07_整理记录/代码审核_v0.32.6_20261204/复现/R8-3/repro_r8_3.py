import sys, math
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
import numpy as np
from ruralav.config import load_config
from ruralav.geometry.calibration import build_camera
cfg = load_config()
intr = {"fx": 2280., "fy": 2280., "cx": 640., "cy": 360.}
for h in (1.47, 0, -1.5, float("nan"), "1.5"):
    calib = {"image_size": [1280, 720], "intrinsics": intr, "extrinsics": {"camera_height_m": h, "pitch_deg": 3.0, "yaw_deg": 0.0}}
    try:
        cam = build_camera(cfg, 1280, 720, calib, None)
        x, y = cam.image_to_ground([640, 640], [600, 700])
        print("h=%r -> calibrated=%s unit=%s height_m=%r ground_x=%s" % (h, cam.calibrated, cam.unit, cam.height_m, x))
    except Exception as e:
        print("h=%r -> %s: %s" % (h, type(e).__name__, e))
# singular homography
Hs = [[1, 2, 3], [2, 4, 6], [0, 0.001, 1]]
calib = {"image_size": [1280, 720], "intrinsics": {}, "extrinsics": {"camera_height_m": 1.5}, "ground_homography": Hs}
cam = build_camera(cfg, 1280, 720, calib, None)
print("singular H accepted: calibrated=%s det=%g" % (cam.calibrated, np.linalg.det(cam.H)))
try:
    cam.ground_to_image([5.0], [0.0])
except Exception as e:
    print("ground_to_image ->", type(e).__name__, e)
