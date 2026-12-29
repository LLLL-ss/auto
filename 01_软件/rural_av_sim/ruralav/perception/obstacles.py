"""障碍物检测与跟踪（Ultralytics YOLO26 + ByteTrack），行驶走廊判断和尺度变化法 TTC。

本模块在未标定时按框底位置划分远/中/近区，用框高的对数变化率估计碰撞时间
（TTC ≈ 1 / (d ln h / dt)，只需相对尺度变化，不需要距离和焦距）。
参考米数由独立 ranging 模块计算并标明估算来源。
"""
from __future__ import annotations

import logging
import math
from collections import defaultdict, deque
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

from ..config import resolve_path
from ..types import Obstacle
from .occlusion import ShortOcclusionTracker, WeakConfirmation
from .background_shift import BackgroundShift
from .track_width import observed_vehicle_edges
from .classification import ClassConsensus, distinct_detections
from .inference import FixedShapeInference, detection_rows
from .occlusion_support import box_overlap, filter_blade_detections

log = logging.getLogger(__name__)


def apply_vehicle_observations(obstacles, width, height):
    """Keep the track ID but use this exposure's measured vehicle footprint."""
    for ob in obstacles:
        if (ob.cls not in ("car", "truck", "bus") or ob.detection_source != "detector"
                or ob.observation_age_s != 0. or ob.detector_box is None):
            continue
        try:
            a, b, c, d = ob.detector_box
            if 0 <= a < c <= width and 0 <= b < d <= height:
                ob.box = ob.detector_box
        except (TypeError, ValueError):
            # Malformed optional detector coordinates must not drop the track.
            continue


def provisional_obstacles(detections, names, shown, width, height, options):
    """Strong near detections that the tracker has not released yet.

    The tracker shows a new object from its second frame, and a near object that
    moves more than its own overlap between frames (a vehicle passing close by)
    is dropped and started again. Near the vehicle that delay is most of the
    time the object is visible. A detection of this frame that is confident,
    large or low in the image, and not already shown is therefore shown at
    once, without a track id; the tracker takes it over on the next frame.
    These are current detector observations, never predicted boxes.
    """
    o = options or {}
    if not o.get("enabled", True) or not len(detections):
        return []
    minimum = float(o.get("min_conf", .60))
    fragment_overlap = .6
    bottom, tall = float(o.get("bottom_ratio", .60))*height, float(o.get("height_ratio", .15))*height
    boxes = np.asarray([ob.box for ob in shown], dtype=np.float32).reshape(-1, 4)
    group = lambda name: "vehicle" if name in ("car", "bus", "truck") else name
    # v0.34.0: a track whose class is held (classification_source "track_hold") still stands for this frame's
    # detection, which carries the detector's class (original_cls). Without this a held bicycle / motorcycle or animal
    # came back as a second, untracked box of the detector's class (four times in the four recordings) and that box
    # covered the ground contact of the held target. With the hold off (hold_frames 0) nothing changes.
    groups = [{group(ob.cls), group(ob.original_cls)}
              if getattr(ob, "classification_source", "") == "track_hold" and getattr(ob, "original_cls", "")
              else {group(ob.cls)} for ob in shown]
    out = []
    for row in detections[np.argsort(-detections[:, 4])]:
        box = np.clip(row[:4], [0, 0, 0, 0], [width-1, height-1, width-1, height-1])
        if row[4] < minimum or min(box[2:]-box[:2]) < 8 or not (box[3] >= bottom or box[3]-box[1] >= tall):
            continue
        name = names[int(row[5])]
        if len(boxes):
            lo, hi = np.maximum(boxes[:, :2], box[:2]), np.minimum(boxes[:, 2:], box[2:])
            inter = np.prod(np.maximum(hi-lo, 0.), axis=1)
            area = float(np.prod(box[2:]-box[:2]))
            others = np.prod(boxes[:, 2:]-boxes[:, :2], axis=1)
            same = np.array([group(name) in g for g in groups])
            duplicate = ((inter/np.maximum(area+others-inter, 1e-6) >= .3)
                         | (inter >= fragment_overlap*np.minimum(area, others)))
            if group(name) == "vehicle":
                # A new cut-in can overlap most of a clipped flank, even
                # at high IoU. Neither overlap test establishes identity
                # if the new vehicle's centre lies beyond the shown one.
                center = .5*(box[0]+box[2])
                duplicate &= (boxes[:, 0] <= center) & (center <= boxes[:, 2])
                # A cut-in can enter the driving band before crossing the
                # camera centre. Within one fragment allowance of the axis,
                # keep a distinct inward extension even if the two centres
                # still overlap. Extra width at the outer edge does not count.
                axis = .5*width
                allowance = (1.-fragment_overlap)*(box[2]-box[0])
                if box[0]-allowance <= axis <= box[2]+allowance:
                    duplicate &= (boxes[:, 0] <= max(axis, box[0]+allowance))
                    duplicate &= (boxes[:, 2] >= min(axis, box[2]-allowance))
            if np.any(same & duplicate):
                continue
        out.append(Obstacle(track_id=None, cls=name, score=float(row[4]), box=tuple(float(v) for v in box)))
        boxes = np.vstack((boxes, box[None]))
        groups.append({group(name)})
    return out


def reacquire_lost(detections, associated, names, tracker, strong, max_age_frames=24, minimum=.10, followed=None):
    """Let a weak detection resume a recently lost confirmed track.

    ByteTrack re-activates a lost track only from a high-score detection. An
    object that comes close often keeps being detected, but weakly (partly out
    of view, unusual clothing, rain), so once three frames are missed it could
    never be picked up again and vanished exactly while passing the vehicle.
    A weak detection of the same kind at the lost track's predicted position is
    therefore offered to the tracker as an association candidate. Only the
    association score changes; display and ranging keep the model score, and
    every such box is a detector observation of this frame.

    `followed` maps a track id to (box, per-frame pixel motion) of the box that
    optical flow followed after the last detection. The tracker's own
    prediction of an unobserved near object drifts within a few frames, so the
    lost track is moved to that followed position before association.
    """
    lost = [t for t in getattr(tracker, "lost_stracks", [])
            if tracker.frame_id+1-t.end_frame <= max_age_frames and t.is_activated]
    if not lost or not len(detections):
        return associated
    family = lambda name: "vehicle" if name in ("car", "bus", "truck") else name
    out = associated
    for track in lost:
        age = tracker.frame_id+1-track.end_frame
        seen = (followed or {}).get(track.track_id)
        if seen is not None and track.mean is not None:
            box, motion, frames = seen
            box = np.asarray(box, dtype=np.float64)
            shift = np.asarray(motion, dtype=np.float64)*max(frames-1, 0)
            tlwh = np.r_[box[:2]+shift, box[2:]-box[:2]]
            track.mean[:4] = track.convert_coords(tlwh)
            track.mean[4:6] = motion
            track.mean[6:] = 0.
        predicted = np.asarray(track.xyxy, dtype=np.float32)
        size = predicted[2:]-predicted[:2]
        if not np.isfinite(predicted).all() or np.any(size <= 1):
            continue
        # The prediction of an unobserved track drifts; widen the gate with age.
        grow = min(.5, .04*age)
        gate = np.r_[predicted[:2]-grow*size, predicted[2:]+grow*size]
        best, best_score = -1, 0.
        for i, row in enumerate(detections):
            if row[4] < minimum or out[i, 4] >= strong or family(names[int(row[5])]) != family(names[int(track.cls)]):
                continue
            box = row[:4]
            lo, hi = np.maximum(gate[:2], box[:2]), np.minimum(gate[2:], box[2:])
            inter = float(np.prod(np.maximum(hi-lo, 0.)))
            area = float(np.prod(box[2:]-box[:2]))
            ratio = area/max(float(np.prod(size)), 1.)
            if inter >= .5*area and .4 <= ratio <= 3. and row[4] > best_score:
                best, best_score = i, float(row[4])
        if best >= 0:
            if out is associated:
                out = associated.copy()
            out[best, 4] = strong+1e-4
    return out


class ObstacleDetector:
    def __init__(self, cfg: dict, device: str):
        o = cfg["obstacles"]
        from ultralytics import YOLO
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils.checks import check_yaml
        from ultralytics.cfg import DEFAULT_CFG_DICT

        w = resolve_path(o["weights"])
        if not w.exists():
            raise FileNotFoundError(f"检测权重不存在：{w}。请先运行 python tools/download_models.py")
        self.model = YOLO(str(w))
        names = self.model.names
        want = set(o["classes"])
        self.class_ids = [i for i, n in names.items() if n in want]
        self.names = names
        self.vehicle_cls = set(o.get("vehicle_classes") or [])
        self.conf, self.imgsz = float(o["conf"]), int(o["imgsz"])
        tracker_path = resolve_path(o["tracker"])
        if not tracker_path.exists():
            tracker_path = check_yaml(str(o["tracker"]))
        with open(tracker_path, encoding="utf-8") as handle:
            tracker_opts = yaml.safe_load(handle)
        self.tracker = BYTETracker(SimpleNamespace(**tracker_opts))
        occlusion = o.get("occlusion", {})
        self.low_conf = float(occlusion.get("low_conf", .1))
        self.strong = float(tracker_opts["new_track_thresh"])
        self.reacquire_s = float(occlusion.get("reacquire_s", 1.5))
        self.weak = WeakConfirmation(names, tracker_opts["new_track_thresh"],
                                      float(occlusion.get("new_conf", .18)),
                                      int(occlusion.get("confirm_frames", 3)))
        self.recovery = ShortOcclusionTracker(float(occlusion.get("hold_s", .25)),
                                              int(occlusion.get("work_width", 640)),
                                              int(occlusion.get("max_tracks", 8)),
                                              near_hold_s=float(occlusion.get("near_hold_s", .25)))
        from .inference import prepare_detector
        self.device = prepare_detector(self.model, device)
        self.half = device == "cuda" and bool(o.get("fp16", True))
        self.precision = ({"quantize": 16 if self.half else 32} if "quantize" in DEFAULT_CFG_DICT
                          else {"half": self.half})
        self.graph_enabled = device == "cuda" and bool(o.get("cuda_graph", True))
        self.inference = None
        self.win = float(o["ttc_window_s"])
        self.min_n, self.min_rate = int(o["ttc_min_samples"]), float(o["ttc_min_rate"])
        self.hist: dict[int, deque] = defaultdict(lambda: deque(maxlen=64))
        self.last_t = None
        self.exposure_times = deque(maxlen=int(tracker_opts["track_buffer"])+1)
        self.followed = {}
        self.classification = ClassConsensus(cfg)
        self.background_shift = BackgroundShift() if o.get("background_shift", False) else None
        self.observed_vehicle_width = bool(o.get("observed_vehicle_width", False))
        self.instant = o.get("instant_near", {})
        # Traffic lights are read from the same forward pass. They are not obstacles: their boxes
        # bypass tracking and are returned as untracked entries that the pipeline separates at once.
        lights = o.get("traffic_lights") or {}
        self.light_ids = ([i for i, n in names.items() if n == "traffic light"]
                          if lights.get("enabled", False) else [])
        self.predict_ids = self.class_ids+[i for i in self.light_ids if i not in self.class_ids]

    def reset(self) -> None:
        """跳转后清空跟踪器和尺度历史。"""
        self.tracker.reset()
        self.weak.reset()
        self.recovery.reset()
        self.hist.clear()
        self.classification.reset()
        if self.background_shift is not None:
            self.background_shift.reset()
        self.followed = {}
        self.exposure_times.clear()
        self.last_t = None

    def infer_rows(self, img: np.ndarray) -> np.ndarray:
        """Run the detector without reading or advancing tracking history."""
        data = detection_rows(self.model, getattr(self, "inference", None), img, conf=self.low_conf,
                              imgsz=self.imgsz, **self.precision, max_det=100, classes=self.predict_ids,
                              device=self.device, verbose=False)
        if self.graph_enabled and self.inference is None:
            self.inference = FixedShapeInference(self.model.predictor.model, label="YOLO")
            self.model.predictor.inference = self.inference
        return data

    def detect(self, img: np.ndarray, t: float, occlusion_mask=None, *, trace=None) -> list[Obstacle]:
        return self.track_rows(img, t, self.infer_rows(img), occlusion_mask, trace=trace)

    def track_rows(self, img, t, data, occlusion_mask=None, *, trace=None) -> list[Obstacle]:
        from ultralytics.engine.results import Boxes

        if self.last_t is not None and not 0 < t - self.last_t <= .5:
            self.reset()
        self.last_t = t
        out: list[Obstacle] = []
        # Keep the detector output distinct from boxes/scores supplied to the tracker.
        raw = data
        light_rows = np.empty((0, 6), np.float32)
        if self.light_ids and len(data):
            is_light = np.isin(data[:, 5].astype(int), self.light_ids)
            light_rows, data = data[is_light], data[~is_light]
        screened = filter_blade_detections(data, occlusion_mask)
        data = distinct_detections(screened, self.names)
        associated = self.weak.update(data)
        if self.reacquire_s > 0:
            # ByteTrack counts frames, including empty ones. Convert the time
            # limit using actual exposures: a single fast frame must not
            # resurrect a departed car, nor a slow one discard a recent lead.
            while self.exposure_times and t-self.exposure_times[0] > self.reacquire_s+1e-9:
                self.exposure_times.popleft()
            max_age = len(self.exposure_times)
            self.exposure_times.append(t)
            for tid in list(self.followed):
                box, motion, frames = self.followed[tid]
                self.followed[tid] = (box, motion, frames+1)
                if frames+1 > max_age:
                    del self.followed[tid]
            associated = reacquire_lost(data, associated, self.names, self.tracker, self.strong,
                                        max_age, self.low_conf, self.followed)
        # Advance exactly once, including empty frames. Recovery never injects
        # a predicted box as a detector observation into ByteTrack.
        if self.background_shift is not None:
            self.background_shift.update(img, data[:, :4], self.tracker.tracked_stracks, t, occlusion_mask)
        tracks = self.tracker.update(Boxes(associated, img.shape[:2]))
        H = img.shape[0]
        for row in tracks:
            box, tid, c = row[:4], int(row[4]), int(row[6])
            box = np.clip(box, [0, 0, 0, 0], [img.shape[1] - 1, H - 1, img.shape[1] - 1, H - 1])
            if not np.isfinite(box).all():
                continue        # no usable box for this track in this frame (see pipeline._placeable)
            index = int(row[-1])
            s = float(data[index, 4])
            edges = (observed_vehicle_edges(box, data, index, self.names, img.shape, occlusion_mask)
                     if self.observed_vehicle_width else None)
            ob = Obstacle(track_id=tid, cls=self.names[c], score=s,
                          box=edges if edges is not None else tuple(float(v) for v in box),
                          detector_box=tuple(float(v) for v in data[index, :4]),
                          detector_width_used=edges is not None)
            if s >= self.conf and box[3] < H - 2 and box_overlap(occlusion_mask, box) <= .10:
                h = self.hist[tid]
                if h and t - h[-1][0] > .2:
                    h.clear()
                h.append((t, float(box[3] - box[1])))
                ob.ttc_s = self._ttc(h, t)
            else:
                self.hist.pop(tid, None)
            out.append(ob)
        out = self.classification.update(out, t)
        # A clipped flank's smoothed rectangle can still cover a newly
        # visible lead. Correct it before flow recovery and near-box dedup,
        # keeping the tracker and its scale history independent of this fix.
        apply_vehicle_observations(out, img.shape[1], H)
        out = (self.recovery.update(img, t, out, occlusion_mask=occlusion_mask) if occlusion_mask is not None
               else self.recovery.update(img, t, out))
        # Where each shown track is now and how fast it moves in the image:
        # the starting point for picking it up again after it is lost.
        for ob in out:
            if ob.track_id is None:
                continue
            prior = self.followed.get(ob.track_id)
            motion = np.zeros(2)
            if prior is not None and prior[2] == 1:
                motion = (np.asarray(ob.box[:2])+np.asarray(ob.box[2:])-np.asarray(prior[0][:2])-np.asarray(prior[0][2:]))/2
                motion = .5*motion+.5*np.asarray(prior[1])
            self.followed[ob.track_id] = (ob.box, motion, 0)
        out += provisional_obstacles(data, self.names, out, img.shape[1], H, self.instant)
        for row in light_rows:
            if np.isfinite(row[:4]).all() and box_overlap(occlusion_mask, row[:4]) <= .5:
                out.append(Obstacle(track_id=None, cls="traffic light", score=float(row[4]),
                                    box=tuple(float(v) for v in row[:4])))
        if len(self.hist) > 200:
            alive = {o.track_id for o in out}
            for k in [k for k in self.hist if k not in alive]:
                del self.hist[k]
        if trace is not None:
            args = (t, raw, screened, data, associated, tracks, out)
            if hasattr(trace, "with_tracker"):
                shift = self.background_shift.last_shift if self.background_shift is not None else None
                trace.with_tracker(*args, tracker=self.tracker, shift=shift)
            else:
                trace(*args)
        return out

    def describe(self):
        return {"weights": str(self.model.ckpt_path), "imgsz": self.imgsz, "fp16": self.half,
                "background_shift": self.background_shift is not None,
                "observed_vehicle_width": self.observed_vehicle_width,
                "low_conf": self.low_conf, "new_conf": self.weak.minimum,
                "confirm_frames": self.weak.frames, "hold_s": self.recovery.hold_s,
                "recovery": "forward_backward_lk", "extra_network_passes": 0,
                "classification": {"enabled": self.classification.enabled,
                                   "window_s": self.classification.window,
                                   "evidence": "current_and_recent_detector_scores_within_class_family"},
                "inference": self.inference.describe() if self.inference else {"enabled": self.graph_enabled}}

    def _ttc(self, h: deque, t: float) -> float:
        pts = [(tt, hh) for tt, hh in h if t - tt <= self.win and hh > 4]
        if len(pts) < self.min_n:
            return math.inf
        ts = np.array([p[0] for p in pts])
        lh = np.log([p[1] for p in pts])
        rate = float(np.polyfit(ts - ts[-1], lh, 1)[0])
        return 1.0 / rate if rate > self.min_rate else math.inf


def assign_zones(obstacles: list[Obstacle], corridor: np.ndarray | None, horizon_v: float, img_h: int,
                 zone_mid: float, zone_near: float, cam=None,parametric=False) -> None:
    """按框底位置划分区域；判断框底是否与行驶走廊重叠；标定时给出接地点坐标。"""
    for ob in obstacles:
        x1, y1, x2, y2 = ob.box
        r = (y2 - horizon_v) / max(img_h - horizon_v, 1.0)
        ob.zone = "truncated" if y2 >= img_h - 3 else "near" if r >= zone_near else "mid" if r >= zone_mid else "far"
        ob.in_corridor = False
        if corridor is not None and len(corridor) >= 4:
            ob.in_corridor = (_box_in_parametric_corridor(corridor,x1,x2,y2) if parametric else
                             _box_in_corridor(corridor, x1, x2, y2, ob.zone == "truncated"))
        if (cam is not None and cam.calibrated and ob.zone != "truncated"
                and ob.detection_source != "optical_flow" and not ob.wiper_contact_occluded
                and ob.wiper_overlap <= .50):
            gx, gy = cam.image_to_ground([(x1 + x2) / 2], [y2])
            ob.x_m, ob.y_m = float(gx[0]), float(gy[0])
        elif ob.wiper_contact_occluded or ob.wiper_overlap > .50:
            ob.x_m = ob.y_m = math.nan


def build_corridor(road, cam, cfg: dict, vehicle: dict | None,return_indices=False):
    """行驶走廊多边形（原图像素）：左边界近→远，再接右边界远→近。
    沿同一条参考路径构建，并受当前左右道路边界限制。"""
    if road.path_model=='polyline' and road.usable:
        from .visible_verge import normal_corridor
        return normal_corridor(road,cam,cfg,vehicle,return_indices=return_indices)
    unavailable=(None,None) if return_indices else None
    o = cfg["obstacles"]
    if road.usable and road.ref_ground is not None:
        xs, yc = road.ref_ground[:, 0], road.ref_ground[:, 1]
        width = road.width
        if (road.left_ground is not None and road.right_ground is not None
                and len(road.left_ground) == len(xs) == len(road.right_ground)):
            local = road.left_ground[:, 1] - road.right_ground[:, 1]
            if np.isfinite(local).all() and np.all(local > 0):
                width = local
    else:
        return unavailable
    if cam.calibrated and vehicle and vehicle.get("width_m"):
        half = float(vehicle["width_m"]) / 2 + float(o["corridor_margin_m"])
    else:
        half = 0.5 * float(o["corridor_width_ratio"]) * width
    left_y, right_y = yc+half, yc-half
    if road.left_ground is not None and road.right_ground is not None:
        # In a right-hand reference path the available room on either side
        # is unequal. Clamp each side, rather than widening over the verge.
        if len(road.left_ground) == len(xs) == len(road.right_ground):
            margin = .02*(road.left_ground[:,1]-road.right_ground[:,1])
            left_y = np.minimum(left_y, road.left_ground[:,1]-margin)
            right_y = np.maximum(right_y, road.right_ground[:,1]+margin)
    lu, lv = cam.ground_to_image(xs, left_y)
    ru, rv = cam.ground_to_image(xs, right_y)
    left, right = np.stack([lu, lv], 1), np.stack([ru, rv], 1)
    perspective_slope = 0.
    if road.conf_parts.get('fit_degree') == 1:
        pu, pv = cam.ground_to_image(xs, yc)
        delta_v = np.abs(np.diff(pv))
        valid = np.isfinite(delta_v) & (delta_v > 1e-6)
        for side_width in (pu-lu, ru-pu):
            slopes = np.abs(np.diff(side_width))[valid] / delta_v[valid]
            slopes = slopes[np.isfinite(slopes)]
            if len(slopes):
                perspective_slope = max(perspective_slope, float(np.max(slopes)))
    ok = (np.isfinite(left).all(1) & np.isfinite(right).all(1)
          & (left_y > yc) & (right_y < yc))
    if road.support_mask is not None:
        mask=road.support_mask
        mh,mw=mask.shape
        pu,pv=cam.ground_to_image(xs,yc)
        for i in np.flatnonzero(ok):
            row=int(round(pv[i]*mh/cam.height))
            col=int(round(pu[i]*mw/cam.width))
            if not (0<=row<mh and 0<=col<mw and mask[row,col]):
                ok[i]=False
                continue
            line=mask[row].astype(bool)
            changes=np.diff(np.r_[False,line,False].astype(np.int8))
            starts,ends=np.flatnonzero(changes==1),np.flatnonzero(changes==-1)-1
            k=np.flatnonzero((starts<=col)&(ends>=col))
            if not len(k):
                ok[i]=False
                continue
            a,b=starts[k[0]]*cam.width/mw,ends[k[0]]*cam.width/mw
            left[i,0]=max(left[i,0],a)
            right[i,0]=min(right[i,0],b)
            ok[i] &= left[i,0]+1.<right[i,0]
    # A missing segment must not be bridged with a filled polygon.
    ids = np.flatnonzero(ok)
    if len(ids):
        chunks = np.split(ids, np.flatnonzero(np.diff(ids)>1)+1)
        ids = max(chunks, key=len)
        ok[:] = False
        ok[ids] = True
    if ok.sum() < 2:
        return unavailable
    left,right=left[ok],right[ok]
    window=int(o.get("corridor_smoothing_samples",5))
    if window>=3 and len(left)>=window:
        window+=1-window%2
        pad=window//2
        # Pixel segmentation can leave a jagged verge. Smooth conservatively:
        # the left side may only move right, the right side only left. This
        # does not invent road or widen over a boundary/obstacle.
        lu=np.mean(np.lib.stride_tricks.sliding_window_view(np.pad(left[:,0],(pad,pad),mode='edge'),window),axis=1)
        ru=np.mean(np.lib.stride_tricks.sliding_window_view(np.pad(right[:,0],(pad,pad),mode='edge'),window),axis=1)
        pu,pv=cam.ground_to_image(xs[ok],yc[ok])
        epsilon=np.minimum(2.,.2*(right[:,0]-left[:,0]))
        left[:,0]=np.maximum(left[:,0],np.minimum(lu,pu-epsilon))
        right[:,0]=np.minimum(right[:,0],np.maximum(ru,pu+epsilon))
        limit=float(o.get('corridor_width_slope_limit',1.0))
        if limit > 0:
            # A wide straight road can expand faster than one pixel per row
            # under perspective. Preserve that measured affine widening;
            # otherwise the limiter pulls its left edge into the right lane.
            limit = max(limit, perspective_slope)
        wl,wr=pu-left[:,0],right[:,0]-pu
        if limit>0 and np.all(wl>0) and np.all(wr>0):
            # A narrow current observation limits neighboring width as well.
            # This Lipschitz minorant removes abrupt width flares while every
            # new edge remains inside its original supported cross section.
            distance=np.abs(pv[:,None]-pv[None,:])
            wl=np.min(wl[None,:]+limit*distance,axis=1)
            wr=np.min(wr[None,:]+limit*distance,axis=1)
            left[:,0]=np.maximum(left[:,0],pu-wl)
            right[:,0]=np.minimum(right[:,0],pu+wr)
    polygon=np.vstack([left, right[::-1]])
    # Sampled cross-sections can be individually supported while the filled
    # polygon bridges a narrow segmentation gap between them. Reject that
    # corridor instead of presenting unsupported pavement as drivable space.
    if road.support_mask is not None:
        mh, mw = road.support_mask.shape
        raster = np.zeros((mh, mw), np.uint8)
        scaled = np.rint(polygon * [mw / cam.width, mh / cam.height]).astype(np.int32)
        cv2.fillPoly(raster, [scaled], 1)
        covered = raster > 0
        if covered.any():
            support = road.support_mask >= .5
            if float(np.mean(~support[covered])) > .05:
                return unavailable
    return (polygon,np.flatnonzero(ok)) if return_indices else polygon


def prepare_polynomial_corridor(road,cam,cfg,vehicle=None):
    """Share the visible corridor range with a polynomial's drawn samples."""
    from dataclasses import replace
    polygon,ids=build_corridor(road,cam,cfg,vehicle,return_indices=True)
    if ids is None:
        if road.left_ground is not None and road.right_ground is not None:
            y=road.ref_ground[:,1]
            inside=(road.left_ground[:,1]>y)&(road.right_ground[:,1]<y)
            if not inside.any():
                return replace(road,status='fail',confidence=0.,coef=None,ref_coef=None,
                    center_px=None,ref_px=None,center_ground=None,ref_ground=None,
                    reason='参考路径超出当前观测边界，已撤销路径与走廊'),None
        return road,None
    if len(ids)==len(road.ref_ground):return road,polygon
    reference=road.ref_ground[ids]
    changes={key:getattr(road,key)[ids] for key in
             ['ref_ground','ref_px','center_ground','center_px','left_ground','right_ground']
             if getattr(road,key) is not None}
    return replace(road,**changes,x_near=float(reference[:,0].min()),x_far=float(reference[:,0].max()),
        conf_parts={**road.conf_parts,'corridor_clipped_points':len(road.ref_ground)-len(ids)}),polygon


def approaching_in_path(boxes, corridor, horizon_v, image_height, zone_mid):
    """Check unconfirmed *current* footprints on the uncut path, before anchoring."""
    if not boxes or corridor is None or len(corridor) < 4:
        return False
    threshold = horizon_v + zone_mid*(image_height-horizon_v)
    return any(threshold <= foot < image_height and left < right and top < foot
               and _box_in_parametric_corridor(corridor, left, right, foot)
               for left, top, right, foot in boxes)


def _box_in_parametric_corridor(poly, x1, x2, yb, *, trimmed=False):
    points = np.asarray(poly, float)
    if not np.isfinite(points).all() or not points[:, 1].min() <= yb <= points[:, 1].max():
        return False
    # Half-open edge tests below count shared vertices once, but would
    # otherwise drop the entire nearest cross-section of the polygon.
    if yb == points[:, 1].max():
        yb = math.nextafter(yb, -math.inf)
    intersections = []
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        if (a[1] <= yb < b[1]) or (b[1] <= yb < a[1]):
            intersections.append(float(a[0]+(yb-a[1])*(b[0]-a[0])/(b[1]-a[1])))
    intersections.sort()
    for a, b in zip(intersections[::2], intersections[1::2]):
        overlap = min(x2, b)-max(x1, a)
        # Empty padding has already been removed from a verified contact.
        # Any remaining intersection with the independent path is a hazard.
        if overlap > (0. if trimmed else .25*min(x2-x1, b-a)):
            return True
    return False


def _box_in_corridor(poly: np.ndarray, x1: float, x2: float, yb: float, truncated: bool) -> bool:
    """在框底所在行求走廊左右界，判断框底与走廊的横向重叠；比走廊最近端更近的框按最近端判断。"""
    n = len(poly) // 2
    a, b = poly[:n], poly[n:][::-1]
    v_near, v_far = float(a[:, 1].max()), float(a[:, 1].min())
    yb = v_near if truncated else min(yb, v_near)
    if yb < v_far:
        return False
    oa, ob = np.argsort(a[:, 1]), np.argsort(b[:, 1])
    ua = float(np.interp(yb, a[oa, 1], a[oa, 0]))
    ub = float(np.interp(yb, b[ob, 1], b[ob, 0]))
    lo, hi = min(ua, ub), max(ua, ub)
    inter = min(x2, hi) - max(x1, lo)
    if truncated:            # 贴住画面下沿的框（多为身旁车辆）：框中心在走廊内，或至少一半宽度在走廊内
        return lo <= 0.5 * (x1 + x2) <= hi or inter >= 0.5 * (x2 - x1)
    return inter > 0.25 * min(x2 - x1, hi - lo)
