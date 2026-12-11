"""Print the camera / self-calibration parameters stored in a cache's meta.pkl for every video."""
import math
import pickle
import sys
from pathlib import Path

PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
sys.path.insert(0, str(PROJECT / "01_软件" / "rural_av_sim"))
cache = Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT / "07_整理记录" / "车速读数恢复与出弯回正_v0.23.0_20261113" / "cache"
for folder in sorted(p for p in cache.iterdir() if (p / "meta.pkl").exists()):
    meta = pickle.load((folder / "meta.pkl").open("rb"))
    print(folder.name[-7:], meta["width"], meta["height"])
    for camera in meta["cameras"]:
        if camera is None:
            continue
        print("   cam fx=%.1f cx=%.1f cy=%.1f pitch=%.3f deg yaw=%.3f deg h=%.3f calibrated=%s" % (
            camera.fx, camera.cx, camera.cy, math.degrees(camera.pitch), math.degrees(camera.yaw), camera.height_m, camera.calibrated))
        print("   note:", getattr(camera, "note", ""))
    selfcal = meta.get("selfcal") or {}
    print("   selfcal:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in selfcal.items()
                          if isinstance(v, (int, float, str, bool)) and not str(k).startswith("_")})
