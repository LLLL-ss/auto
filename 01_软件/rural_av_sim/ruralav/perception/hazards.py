"""路面落石/大件障碍物检测：与通用检测器并行的第二个 YOLO 模型，只输出 rock / debris / object。

通用检测器（COCO 类别）不认识落石。这里的模型用本项目录像上的模型标注（未经人工核对）训练，
标注口径是“大到影响汽车通行、位于行车路面上的障碍物”。结果并入障碍物列表，之后与其他障碍物
走同一条链路（走廊判断、测距、行为建议）。

每帧都运行检测网络，不沿用上一帧的框。显示前做多帧确认：同一目标在最近 `window_frames` 帧中
至少 `confirm_frames` 帧被检出才显示，高置信度（`instant_conf`）的当帧显示。落石是静止物，
不计算尺度变化法 TTC。
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import replace

import cv2
import numpy as np

from ..config import camera_vision_active, resolve_path
from ..types import Obstacle
from .occlusion_support import box_overlap

log = logging.getLogger(__name__)

ID_BASE = 900000        # 与 ByteTrack 的编号分开


def _iou(a, b) -> float:
    w = min(a[2], b[2])-max(a[0], b[0])
    h = min(a[3], b[3])-max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.
    inter = w*h
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)


def _same_object(track_box, box) -> bool:
    """Association between consecutive frames. Far rocks are a dozen pixels and move by a
    comparable amount, so centre distance relative to size is used besides overlap."""
    if _iou(track_box, box) >= .2:
        return True
    tw, th = track_box[2]-track_box[0], track_box[3]-track_box[1]
    bw, bh = box[2]-box[0], box[3]-box[1]
    if not .4 <= (bw*bh)/max(tw*th, 1.) <= 2.5:
        return False
    dx = (box[0]+box[2]-track_box[0]-track_box[2])/2
    dy = (box[1]+box[3]-track_box[1]-track_box[3])/2
    return (dx*dx+dy*dy)**.5 <= .75*max(tw, th)+6.


class _Track:
    __slots__ = ("tid", "box", "cls", "hits", "last_t", "shown")

    def __init__(self, tid, box, cls, t, window):
        self.tid, self.box, self.cls, self.last_t, self.shown = tid, box, cls, t, False
        self.hits = deque([True], maxlen=window)


def simulator_paper(img, box, cls, score):
    """Small pale scraps on the near CARLA road. Keep raised, dark or uncertain shapes."""
    if cls != 'object' or score >= .8 or img.shape[:2] != (480, 640):
        return False
    x, y, right, bottom = map(round, box)
    w, h = right-x, bottom-y
    if not (300 <= y and bottom <= 425 and 6 <= h <= 26 and 12 <= w <= 44
            and 1.35*h <= w <= 4*h and x > 1 and right < 638):
        return False
    patch = img[y:bottom, x:right]
    low, high = patch.min(axis=2), patch.max(axis=2)
    white = (low >= 170) & (high-low <= 45)
    # The white face occupies part of a box with grey asphalt around it.
    # Reject dark edges/shadows, painted solid blocks and tall components.
    if not .22 <= white.mean() <= .68 or np.mean(low < 65) > .04:
        return False
    rows, cols = np.nonzero(white)
    return bool(np.ptp(cols) >= .60*w and np.ptp(rows) <= .65*w
                and np.mean((low >= 75) & (high <= 155) & (high-low <= 35)) >= .20)


def pavement_patch(image, previous, pavement, ob, camera, transform):
    """Test whether a thin bright patch follows the measured ground plane.

    This only decides whether a rectangular detection should punch a hole
    in the road mask. The original detection still goes to the risk assessor.
    """
    if (ob.cls != "object" or ob.original_cls not in ("", "object") or not 0. < ob.score < .85
            or ob.detection_source != "detector" or ob.classification_source != "detector"
            or ob.observation_age_s != 0. or ob.wiper_overlap or ob.wiper_contact_occluded
            or not camera.calibrated or previous is None or image.shape != previous.shape
            or transform is None or not np.isfinite(transform).all()):
        return False
    x, y, r, b = map(round, ob.box)
    w, h = r-x, b-y
    height, width = image.shape[:2]
    pad = max(4, round(.007*width))
    if (w < 12 or h < 5 or w < 1.35*h or min(x, y) < pad or r+pad > width or b+pad > height):
        return False
    forward, lateral = camera.image_to_ground([x, r], [b, b])
    if (not np.isfinite([forward, lateral]).all() or min(forward) < 1.9
            or max(forward) > 5. or abs(lateral[1]-lateral[0]) > .36):
        return False
    ph, pw = pavement.shape
    roi = pavement[int((y-pad)*ph/height):int((b+pad)*ph/height)+1,
                   int((x-pad)*pw/width):int((r+pad)*pw/width)+1]
    if not roi.size or not np.all(roi >= .95):
        return False
    chip = image[y-pad:b+pad, x-pad:r+pad]
    # The complete face needs to be isolated on asphalt, without a shadow
    # or a connected dark edge. A single hot pixel is not a bright patch.
    def face(patch):
        low = patch.min(axis=2)
        return (low >= 170) & (patch.max(axis=2)-low <= 45)

    dark = (chip.min(axis=2) < 65).astype(np.uint8)
    if cv2.boxFilter(dark, -1, (3, 3), normalize=False).max() >= 4:
        return False
    mask = face(chip)
    if not .22 <= mask.sum()/(w*h) <= .74:
        return False
    points = cv2.findNonZero(mask.astype(np.uint8))
    (cx, cy), shape, _ = cv2.minAreaRect(points)
    short, long = sorted(shape)
    if (not .75*w <= long <= 1.18*w or not .15*long <= short <= .44*long
            or abs(cx-pad-w/2) > .15*w or abs(cy-pad-h/2) > .25*h):
        return False
    # Warp just the box and its immediate surround. Require enough parallax
    # that a stationary image or an unrelated patch cannot verify itself.
    local = np.array([[1., 0., pad-x], [0., 1., pad-y], [0., 0., 1.]]) @ transform
    predicted = cv2.warpPerspective(previous, local, (w+2*pad, h+2*pad))
    expected = face(predicted)
    if np.count_nonzero(expected & mask) < .5*np.count_nonzero(expected | mask):
        return False
    return np.count_nonzero(face(previous[y-pad:b+pad, x-pad:r+pad]) & mask) < .1*mask.sum()


def pavement_cover(image, previous, pavement, ob, obstacles, camera, transform):
    """Check a closed lid twice and require independent motion on the ground plane."""
    # Only the calibrated RGB geometry is shared with the older reviewer.
    # No simulator metadata or actor projection participates in this check.
    from ..carla_road_cover import _matches_cover, vision_cover

    if (ob.cls != 'object' or ob.track_id is None or not 0. < ob.score < .75
            or ob.detection_source != 'detector' or ob.observation_age_s != 0.
            or ob.classification_source != 'detector' or ob.original_cls not in ('', 'object')
            or ob.wiper_overlap or ob.wiper_contact_occluded or not camera.calibrated
            or previous is None or previous.shape != image.shape or pavement is None
            or transform is None or not np.isfinite(transform).all() or not np.isfinite(ob.box).all()):
        return False

    def closed_lid(frame, target):
        # A directly measured footprint has no upper pixel-size limit.
        # The second check handles boxes that include trailing asphalt.
        return _matches_cover(frame, target.box, camera) or vision_cover(frame, target, camera)

    l, t, r, b = map(round, ob.box)
    pad = max(4, round(.1*(r-l)))
    x, y, right, bottom = l-pad, t-pad, r+pad, b+pad
    h, w = image.shape[:2]
    if min(x, y) < 0 or right >= w or bottom >= h or not closed_lid(image, ob):
        return False
    if any(other is not ob and other.box[0] < right and other.box[2] > x
           and other.box[1] < bottom and other.box[3] > y for other in obstacles):
        return False
    ph, pw = pavement.shape
    support = pavement[y*ph//h:bottom*ph//h+1, x*pw//w:right*pw//w+1]
    if not support.size or not np.all(support >= .95):
        return False
    current = image[y:bottom, x:right]
    # Obstructions can lie between the sampled rings or on the trailing
    # edge. Require the whole footprint to be neutral with no dark cluster.
    suspect = (current.min(axis=2) < 65) | (np.ptp(current, axis=2) > 36)
    if cv2.boxFilter(suspect.astype(np.uint8), -1, (3, 3), normalize=False).max() >= 4:
        return False
    try:
        inverse = np.linalg.inv(transform)
    except np.linalg.LinAlgError:
        return False
    corners = np.float32([[[l, t], [r, t], [l, b], [r, b]]])
    prior = cv2.perspectiveTransform(corners, inverse)[0]
    prior_box = (*prior.min(axis=0), *prior.max(axis=0))
    if not np.isfinite(prior).all() or not closed_lid(previous, replace(ob, box=prior_box)):
        return False

    gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    level, _ = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255, cv2.THRESH_OTSU)
    face = gray > level

    def overlap(patch):
        match = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) > level
        return np.count_nonzero(face & match) / max(1, np.count_nonzero(face | match))

    local = np.array([[1., 0., -x], [0., 1., -y], [0., 0., 1.]]) @ transform
    predicted = cv2.warpPerspective(previous, local, (right-x, bottom-y))
    # An unchanged image (including at a standstill) cannot establish relief.
    return overlap(predicted) >= .75 and overlap(previous[y:bottom, x:right]) <= .55


class HazardDetector:
    def __init__(self, cfg: dict, device: str):
        o = cfg["obstacles"]["hazards"]
        from ultralytics import YOLO
        from ultralytics.cfg import DEFAULT_CFG_DICT

        w = resolve_path(o["weights"])
        if not w.exists():
            raise FileNotFoundError(f"落石检测权重不存在：{w}")
        self.model = YOLO(str(w))
        self.names = self.model.names
        want = set(o.get("classes") or self.names.values())
        self.class_ids = [i for i, n in self.names.items() if n in want]
        self.imgsz = int(o.get("imgsz", 1280))
        self.conf = float(o.get("conf", .25))                 # 新目标门槛
        self.low_conf = float(o.get("low_conf", .10))         # 已有目标的延续门槛
        self.instant = float(o.get("instant_conf", .50))
        self.confirm = int(o.get("confirm_frames", 3))
        self.window = int(o.get("window_frames", 5))
        self.max_gap = float(o.get("max_gap_s", .40))
        self.min_side = float(o.get("min_side_px", 8.))
        from .inference import prepare_detector
        self.device = prepare_detector(self.model, device)
        self.half = device == "cuda" and bool(o.get("fp16", True))
        self.graph_enabled = (device == "cuda" and camera_vision_active(cfg)
                              and bool(cfg["obstacles"].get("cuda_graph", True)))
        self.inference = None
        self.precision = ({"quantize": 16 if self.half else 32} if "quantize" in DEFAULT_CFG_DICT
                          else {"half": self.half})
        self.tracks: list[_Track] = []
        self.next_id = ID_BASE
        self.last_t = None

    def reset(self) -> None:
        self.tracks = []
        self.last_t = None

    def detect(self, img: np.ndarray, t: float, others=(), occlusion_mask=None) -> list[Obstacle]:
        """`others` = obstacles of the general detector on this frame; a hazard box lying
        inside one of them (load on a truck, a person's bag) is not reported."""
        if self.last_t is not None and not 0 < t-self.last_t <= .5:
            self.reset()
        self.last_t = t
        from .inference import detection_rows
        data = detection_rows(self.model, getattr(self, "inference", None), img, conf=self.low_conf,
                              imgsz=self.imgsz, **self.precision, max_det=50, classes=self.class_ids,
                              device=self.device, verbose=False)
        # The predictor exists only after the first forward. Replay just the
        # fixed-shape network, leaving per-frame NMS and tracking unchanged.
        if getattr(self, "graph_enabled", False) and self.inference is None:
            from .inference import FixedShapeInference
            self.inference = FixedShapeInference(self.model.predictor.model, label="Hazard YOLO")
            self.model.predictor.inference = self.inference
        H, W = img.shape[:2]
        found = []
        for row in data[np.argsort(-data[:, 4])] if len(data) else []:
            box = tuple(float(v) for v in np.clip(row[:4], [0, 0, 0, 0], [W-1, H-1, W-1, H-1]))
            if min(box[2]-box[0], box[3]-box[1]) < self.min_side or box_overlap(occlusion_mask, np.asarray(box)) > .5:
                continue
            area = (box[2]-box[0])*(box[3]-box[1])
            inside = False
            for ob in others:
                # A flow track may still cover pavement just exposed by a
                # passing vehicle. Only this exposure's detections can veto it.
                if ob.detection_source != 'detector' or ob.observation_age_s != 0.:
                    continue
                a = ob.box
                iw, ih = min(a[2], box[2])-max(a[0], box[0]), min(a[3], box[3])-max(a[1], box[1])
                if iw > 0 and ih > 0 and iw*ih >= .8*area:
                    inside = True
                    break
            if inside or any(_iou(box, f[0]) > .6 for f in found):
                continue
            found.append((box, float(row[4]), self.names[int(row[5])]))

        # Expire before association. Otherwise one weak detection after a
        # vehicle clears can refresh an already expired, confirmed track.
        self.tracks = [k for k in self.tracks if t-k.last_t <= self.max_gap+1e-9]
        out, used = [], set()
        for track in self.tracks:
            best = None
            for i, (box, score, _) in enumerate(found):
                if i not in used and _same_object(track.box, box) and (best is None or score > found[best][1]):
                    best = i
            if best is None:
                track.hits.append(False)
                continue
            used.add(best)
            box, score, name = found[best]
            track.box, track.cls, track.last_t = box, name, t
            track.hits.append(True)
            if score >= self.instant or sum(track.hits) >= self.confirm:
                track.shown = True
            if track.shown:
                out.append(Obstacle(track_id=track.tid, cls=name, score=score, box=box))
        for i, (box, score, name) in enumerate(found):
            if i in used or score < self.conf:
                continue
            track = _Track(self.next_id, box, name, t, self.window)
            self.next_id += 1
            self.tracks.append(track)
            if score >= self.instant:
                track.shown = True
                out.append(Obstacle(track_id=track.tid, cls=name, score=score, box=box))
        return out

    def describe(self) -> dict:
        return {"weights": str(self.model.ckpt_path), "imgsz": self.imgsz, "fp16": self.half,
                "classes": [self.names[i] for i in self.class_ids], "conf": self.conf, "low_conf": self.low_conf,
                "instant_conf": self.instant, "confirm": f"{self.confirm}/{self.window} frames",
                "labels": "model-labelled training data, not human-verified", "extra_network_passes": 1}


def build_hazard_detector(cfg: dict, device: str):
    """None when disabled or the weights are missing (the rest of the pipeline is unaffected)."""
    o = (cfg.get("obstacles") or {}).get("hazards") or {}
    if not cfg["obstacles"].get("enabled", True) or not o.get("enabled", False):
        return None
    if bool(o.get("cuda_only", True)) and device != "cuda":
        log.info("落石检测仅在 CUDA 上运行，当前设备 %s，已关闭", device)
        return None
    try:
        return HazardDetector(cfg, device)
    except Exception as exc:        # missing weights must not stop the main pipeline
        if device.startswith("npu:"):
            raise
        log.warning("落石检测未启用：%s", exc)
        return None
