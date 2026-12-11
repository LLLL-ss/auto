"""Explain why the vehicle-pinned band is rejected on a frame (dev aid)."""
import sys
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP/"tools"))
from ruralav.planning import anchored_guidance as ag  # noqa: E402

original = ag.VehicleAnchoredGuidance._update


def _update(self, guidance, prediction, t_s, mask, speed_mps):
    out = original(self, guidance, prediction, t_s, mask, speed_mps)
    if guidance.valid and not getattr(out, "vehicle_anchored", False):
        import cv2
        camera, scale = self._camera_for(guidance)
        x0 = self._near_x(camera, scale)
        centre, offset = self._pin(guidance.center_ground, x0, 25., t_s)
        if centre is None:
            src = np.asarray(guidance.center_ground)
            print(f"   PIN NONE x0 {x0:.2f} src x {src[0,0]:.2f}..{src[-1,0]:.2f} len {len(src)}", flush=True)
            return out
        half = 1.15
        tangent = np.gradient(centre, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        h, w = mask.shape
        msg = []
        for n in (13, 25, 40, len(centre)):
            n = min(n, len(centre))
            c, nn = centre[:n], normal[:n]
            polygon = np.vstack((c+half*nn, (c-half*nn)[::-1]))
            px = self._project(camera, scale, polygon)
            raster = np.zeros((h, w), np.uint8)
            cv2.fillPoly(raster, [np.rint(px*[w/camera.width, h/camera.height]).astype(np.int32)], 1)
            cov = raster > 0
            bad = cov & (mask < .5)
            ys, xs = np.nonzero(bad)
            where = (f"rows {ys.min()}-{ys.max()} cols {xs.min()}-{xs.max()}" if len(ys) else "-")
            msg.append(f"{c[-1,0]-c[0,0]:.0f}m:{np.mean(mask[cov]>=.5):.3f} bad {len(ys)} {where}")
        print(f"   UNANCHORED off {offset:.2f} src0 {np.asarray(guidance.center_ground)[0].round(2)} mask {w}x{h} | "+" | ".join(msg), flush=True)
    return out


ag.VehicleAnchoredGuidance._update = _update
import repro_corridor_seek  # noqa: E402
repro_corridor_seek.main()
