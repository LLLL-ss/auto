"""Current-box duplicate handling and bounded, within-family class evidence."""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import math

import numpy as np

from .occlusion import pairwise_iou


def class_family(name):
    if name in {"car", "bus", "truck"}:
        return "vehicle"
    if name in {"bicycle", "motorcycle"}:
        return "cycle"
    if name in {"dog", "horse", "sheep", "cow"}:
        return "animal"
    return name


def distinct_detections(data, names):
    """Resolve nearly identical competing labels while retaining rider + cycle.

    A nested child/person on a bicycle is a separate target. Other distinct
    objects need much more than ordinary overlap to be treated as duplicates.
    """
    data = np.asarray(data, dtype=np.float32).reshape(-1, 6)
    overlaps = pairwise_iou(data[:, :4], data[:, :4])
    keep = []
    for i in np.argsort(-data[:, 4], kind="stable"):
        if not np.isfinite(data[i]).all() or np.any(data[i, 2:4] <= data[i, :2]):
            continue
        current = names[int(data[i, 5])]
        duplicate = False
        for j in keep:
            prior = names[int(data[j, 5])]
            rider_pair = {class_family(current), class_family(prior)} == {"person", "cycle"}
            threshold = .7 if class_family(current) == class_family(prior) else .85
            if not rider_pair and overlaps[i, j] > threshold:
                duplicate = True
                break
        if not duplicate:
            keep.append(i)
    return data[keep]


class ClassConsensus:
    """Use recent spatially consistent detector scores, never propagate a box.

    Only sibling vehicle/cycle/animal labels can vote against each other.
    Current decisive evidence wins immediately. Missing detections contribute
    no votes, and stale IDs or a new object at another position start fresh.

    v0.34.0 track class hold (obstacles.classification.hold_frames, 0 = off as in v0.33.0): once a track has a class,
    a change to a sibling class of the same family (car / truck / bus; bicycle / motorcycle; the animals) is shown only
    after the new class has been the result for hold_frames detector observations in a row; until then the track keeps
    its class (classification_source "track_hold", original_cls = the detector's class of this frame). A change to
    another family is shown at once. A gap longer than hold_gap_s or a box that does not overlap the last one
    (IoU < 0.3) starts the track afresh, so a re-used id does not inherit the class of another object. On the four
    Virtual KITTI 2 clone scenes most class changes of one car were single frames (car-truck-car); the class feeds the
    height prior of the ranger (car 1.5 m, truck 3.0 m), so a one-frame change also moved the height-based distance.
    """
    def __init__(self, cfg):
        opts = cfg.get("obstacles", {}).get("classification", {})
        self.enabled = bool(opts.get("enabled", True))
        self.window = float(opts.get("window_s", .4))
        self.decisive = float(opts.get("decisive_conf", .75))
        self.margin = float(opts.get("consensus_ratio", 1.4))
        self.hold_frames = int(opts.get("hold_frames", 0))
        self.hold_gap = float(opts.get("hold_gap_s", .5))
        self.reset()

    def reset(self):
        self.history = {}
        self.held = {}          # track id -> (t, box, shown class, pending class, pending count)
        self.last_t = None

    def update(self, observations, t):
        if self.last_t is not None and not 0 < t-self.last_t <= self.window:
            held = self.held if self.hold_frames > 0 and 0 < t-self.last_t <= self.hold_gap else {}
            self.reset()
            self.held = held
        self.last_t = t
        if not self.enabled:
            self.history.clear()
            return observations
        # Retain evidence briefly across a missing observation, without adding
        # a vote or changing its original timestamp. This cannot create output.
        output = []
        history = {tid: prior for tid, prior in self.history.items()
                   if 0 <= t-prior[0] <= self.window}
        for ob in observations:
            if ob.track_id is None or ob.detection_source != "detector":
                output.append(ob)
                continue
            prior = self.history.get(ob.track_id)
            compatible = (prior is not None and 0 < t-prior[0] <= self.window
                          and class_family(prior[2]) == class_family(ob.cls)
                          and float(pairwise_iou([ob.box], [prior[1]])[0, 0]) >= .3)
            samples = deque((r for r in prior[3] if t-r[0] <= self.window), maxlen=16) if compatible else deque(maxlen=16)
            if ob.score >= self.decisive:
                samples.clear()
            samples.append((t, ob.cls, ob.score))
            votes = {}
            for when, name, score in samples:
                votes[name] = votes.get(name, 0.) + score*math.exp(-(t-when)/self.window)
            winner = max(votes, key=votes.get)
            revised = (winner != ob.cls and len(samples) >= 3 and ob.score < self.decisive
                       and votes[winner] >= self.margin*votes[ob.cls]
                       and sum(name == winner for _, name, _ in samples) >= 2)
            history[ob.track_id] = (t, ob.box, ob.cls, samples)
            if revised:
                ob = replace(ob, cls=winner, original_cls=ob.cls,
                    classification_source="temporal_consensus",
                    classification_note=f"同一目标近{self.window:.2f}秒内类别证据复核：{ob.cls} → {winner}；保留当前检测框与原始分数")
            if self.hold_frames > 0:
                ob = self._hold(ob, t)
            output.append(ob)
        self.history = history
        if self.hold_frames > 0:
            self.held = {tid: state for tid, state in self.held.items() if 0 <= t-state[0] <= self.hold_gap}
        return output

    def _hold(self, ob, t):
        """Track class hold (see the class docstring). Only detector observations with a track id come here."""
        state = self.held.get(ob.track_id)
        if (state is None or not 0 < t-state[0] <= self.hold_gap
                or float(pairwise_iou([ob.box], [state[1]])[0, 0]) < .3
                or class_family(state[2]) != class_family(ob.cls)):
            self.held[ob.track_id] = (t, ob.box, ob.cls, None, 0)
            return ob
        _, _, shown, pending, count = state
        if ob.cls == shown:
            self.held[ob.track_id] = (t, ob.box, shown, None, 0)
            return ob
        count = count+1 if pending == ob.cls else 1
        if count >= self.hold_frames:
            self.held[ob.track_id] = (t, ob.box, ob.cls, None, 0)
            return ob
        self.held[ob.track_id] = (t, ob.box, shown, ob.cls, count)
        detected = ob.original_cls or ob.cls
        return replace(ob, cls=shown, original_cls=detected, classification_source="track_hold",
                       classification_note=f"同一目标类别保持：本帧检测为 {detected}，须连续 {self.hold_frames} 次才改，"
                                           f"目前 {count} 次；仍按 {shown} 显示与测距")
