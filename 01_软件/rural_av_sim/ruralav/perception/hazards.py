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

import numpy as np

from ..config import resolve_path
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
        self.device = 0 if device == "cuda" else "cpu"
        self.half = device == "cuda" and bool(o.get("fp16", True))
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
        res = self.model.predict(img, conf=self.low_conf, imgsz=self.imgsz, **self.precision, max_det=50,
                                 classes=self.class_ids, device=self.device, verbose=False)[0]
        data = (res.boxes.data.cpu().numpy().astype(np.float32) if res.boxes is not None
                else np.empty((0, 6), np.float32))
        H, W = img.shape[:2]
        found = []
        for row in data[np.argsort(-data[:, 4])] if len(data) else []:
            box = tuple(float(v) for v in np.clip(row[:4], [0, 0, 0, 0], [W-1, H-1, W-1, H-1]))
            if min(box[2]-box[0], box[3]-box[1]) < self.min_side or box_overlap(occlusion_mask, np.asarray(box)) > .5:
                continue
            area = (box[2]-box[0])*(box[3]-box[1])
            inside = False
            for ob in others:
                a = ob.box
                iw, ih = min(a[2], box[2])-max(a[0], box[0]), min(a[3], box[3])-max(a[1], box[1])
                if iw > 0 and ih > 0 and iw*ih >= .8*area:
                    inside = True
                    break
            if inside or any(_iou(box, f[0]) > .6 for f in found):
                continue
            found.append((box, float(row[4]), self.names[int(row[5])]))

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
        self.tracks = [k for k in self.tracks if t-k.last_t <= self.max_gap]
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
        log.warning("落石检测未启用：%s", exc)
        return None
