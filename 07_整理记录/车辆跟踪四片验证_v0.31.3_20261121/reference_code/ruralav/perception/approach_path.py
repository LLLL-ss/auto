"""Join a visible bend reference to the vehicle's visible forward approach.

The join is a pavement-supported planning hypothesis. It does not add road
centre observations, and cannot enable steering commands.
"""
from __future__ import annotations

from dataclasses import replace
import cv2
import numpy as np


def connect_approach(road, motion, cam, evidence, cfg):
    from .visible_verge import pixel_support

    if (not road.usable or road.path_model != 'polyline'
            or road.conf_parts.get('approach_connector') or not motion.valid
            or motion.confidence < .5 or abs(motion.yaw_rate_deg_s) < 3.
            or not cfg.get('road', {}).get('visible_verge', {}).get('connect_approach', True)):
        return road
    cam = road.path_camera if road.path_camera is not None else cam
    points = np.asarray(road.ref_ground, float)
    width = float(road.width)
    sign = float(np.sign(motion.yaw_rate_deg_s))
    if len(points) < 6 or not np.isfinite(width) or width <= 0:
        return road
    # Use the vehicle's forward ray, including the camera yaw. The image
    # centre is not generally the vehicle's forward direction.
    forward = np.linspace(.5, 45., 320) * cam.height_m
    ray = np.c_[forward, np.zeros(len(forward))]
    supported, uv = pixel_support(ray, evidence, cam)
    near = np.flatnonzero(supported & (uv[:, 1] <= .96*cam.height)
                          & (uv[:, 1] >= .80*cam.height))
    if not len(near):
        return road
    start = ray[near[0]]
    # A current near-vehicle segment needs no invented replacement.
    if (np.linalg.norm(points[0]-start) < .35*width
            or road.ref_px[0, 1] >= .86*cam.height):
        return road
    gradients = np.gradient(points, axis=0)
    tangent = gradients / np.maximum(np.linalg.norm(gradients, axis=1)[:, None], 1e-8)
    parameter = np.linspace(0., 1., 64)[:, None]
    candidates = []
    for index in np.unique(np.linspace(0, len(points)-4, min(12, len(points)-3)).astype(int)):
        target = points[index]
        end_tangent = tangent[index]
        delta = target-start
        length = float(np.linalg.norm(delta))
        if (delta[0] <= .30*width or delta[1]*sign <= .10*width
                or length > 6.*width or end_tangent[0] < -.15
                or end_tangent[1]*sign < .15):
            continue
        for handle in (.35, .55, .75):
            control1 = start + [handle*length, 0.]
            # A steep observed tangent with a shallow endpoint bearing needs
            # a shorter terminal handle, otherwise the control point crosses
            # to the opposite side and introduces an artificial counterturn.
            terminal = min(handle*length, .8*abs(delta[1])/max(abs(end_tangent[1]), 1e-8))
            control2 = target - terminal*end_tangent
            s = parameter
            curve = ((1-s)**3*start + 3*(1-s)**2*s*control1
                     + 3*(1-s)*s*s*control2 + s**3*target)
            velocity = np.gradient(curve, axis=0)
            speed = np.linalg.norm(velocity, axis=1)
            acceleration = np.gradient(velocity, axis=0)
            curvature = ((velocity[:, 0]*acceleration[:, 1]-velocity[:, 1]*acceleration[:, 0])
                         / np.maximum(speed**3, 1e-9))
            # Forward progress, one turn direction, and no curvature cusp.
            if (np.any(speed < 1e-6) or np.min(velocity[:, 0]) < -.001
                    or np.min(velocity[:, 1]*sign) < -.001
                    or np.min(curvature*sign) < -.02/width
                    or np.max(np.abs(curvature))*width > 1.25):
                continue
            normal = np.c_[-velocity[:, 1], velocity[:, 0]] / speed[:, None]
            # Require room on both sides, not just green centre pixels.
            valid = True
            for offset in (-.12, 0., .12):
                ok, projected = pixel_support(curve + offset*width*normal, evidence, cam)
                if not ok.all():
                    valid = False
                    break
                # Check every rasterised segment too. Checking vertices alone
                # can jump over a thin curb/obstacle between two samples.
                h,w=evidence.shape
                raster=np.zeros((h,w),np.uint8)
                pixels=np.rint(projected*[w/cam.width,h/cam.height]).astype(np.int32)
                cv2.polylines(raster,[pixels],False,1,1,cv2.LINE_8)
                if not np.all(evidence[raster>0]>=.5):
                    valid=False
                    break
            if not valid:
                continue
            score = (np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()
                     + .1*width*np.mean((curvature*width)**2))
            candidates.append((score, index, curve, normal))
    if not candidates:
        return road
    _, index, curve, normal = min(candidates, key=lambda item: item[0])
    prefix = curve[:-1]
    reference = np.vstack([prefix, points[index:]])
    # Preserve the current measured/inferred centre segment. The approach
    # hypothesis is deliberately absent from the centreline layer/export.
    center = road.center_ground[index:]
    f = cfg['reference_path']
    ratio = float(f['offset_ratio']) if f['mode'] == 'keep_right' else 0.
    left = np.vstack([prefix + (.5+ratio)*width*normal[:-1], road.left_ground[index:]])
    right = np.vstack([prefix - (.5-ratio)*width*normal[:-1], road.right_ground[index:]])
    _, rp = pixel_support(reference, evidence, cam)
    cp = road.center_px[index:]
    return replace(road, ref_ground=reference, ref_px=rp, center_ground=center, center_px=cp,
                   left_ground=left, right_ground=right,
                   x_near=float(reference[:, 0].min()), x_far=float(reference[:, 0].max()),
                   confidence=min(.35, road.confidence),
                   reason=road.reason+'；近车参考连接段经当前路面检查（推算）',
                   conf_parts={**road.conf_parts, 'approach_connector': 1.,
                               'approach_points': len(prefix),
                               'inferred_fraction': max(road.conf_parts.get('inferred_fraction', 0.), len(prefix)/len(reference)),
                               'approach_length_h': float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()/cam.height_m)})
