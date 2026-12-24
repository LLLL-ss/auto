"""Cross-check person detections against current-frame pole/sign semantics.

Only positive, spatially supported fixture evidence can revise a label. Missing
human segmentation by itself is never a reason to discard an obstacle.
"""
from __future__ import annotations

from dataclasses import replace
import math

import cv2
import numpy as np


def human_candidate(ob):
    """Use the same current detector evidence before and after segmentation."""
    if ob.cls == "person":
        return True
    if (ob.cls != "object" or ob.score >= .75 or ob.detection_source != "detector"
            or ob.observation_age_s != 0.):
        return False
    x1, y1, x2, y2 = ob.box
    return x2 > x1 and y2 - y1 >= max(20., 1.15 * (x2 - x1))


class PersonSemanticReview:
    def __init__(self, cfg):
        opts = cfg.get("obstacles", {}).get("person_review", {})
        self.enabled = bool(opts.get("enabled", True))
        self.fixture_min = float(opts.get("fixture_probability", .28))
        self.human_max = float(opts.get("human_probability_max", .22))
        self.ratio = float(opts.get("fixture_human_ratio", 1.6))
        self.min_fraction = float(opts.get("fixture_fraction", .45))
        self.max_gap = float(opts.get("history_s", .25))
        self.striped_posts = bool(opts.get("striped_posts", True))
        # A standing person is about as tall as the camera is high, so the head
        # reaches the horizon row at any distance. A post whose top stays far
        # below the horizon is too short to be one. Needs no metric scale.
        self.short_ratio = float(opts.get("short_height_ratio", .55))
        self.short_decisive = float(opts.get("short_decisive_ratio", .45))
        self.short_aspect = float(opts.get("short_min_aspect", 1.5))
        self.short_min_drop = float(opts.get("short_min_drop_px", 40.))
        self.camera_height = float(opts.get("camera_height_m", 1.47))
        # A detector may emit a low-confidence generic object for a distant or
        # partially occluded pedestrian. Semantic review may promote that
        # label only with repeated, current human evidence.
        self.object_human_min = float(opts.get("object_human_probability_min", .45))
        self.object_human_margin = float(opts.get("object_human_fixture_margin", 1.25))
        self.object_confirm_frames = int(opts.get("object_human_confirm_frames", 2))
        # Standing cattle and horses are also about camera height. Posts and
        # kerb stones detected as "cow" stay far below the horizon. Always two
        # frames. A lying animal is low too: it is relabelled but still shown.
        self.animal_ratio = float(opts.get("animal_short_height_ratio", .55))
        self.animal_classes = set(opts.get("animal_classes", ["cow", "horse"]))
        self.reset()

    def reset(self):
        self.history = {}
        self.last_t = None
        self.last_reviews = []

    def describe(self):
        return dict(enabled=self.enabled, evidence="current_segformer_probabilities",
                    extra_network_passes=0, fixture_probability=self.fixture_min,
                    human_probability_max=self.human_max, fixture_human_ratio=self.ratio,
                    fixture_fraction=self.min_fraction, striped_posts=self.striped_posts)

    @staticmethod
    def evidence(box, context, width, height):
        if context is None or context.ndim != 3 or context.shape[0] != 2:
            return None
        x1, y1, x2, y2 = box
        if not all(math.isfinite(v) for v in box) or x2 <= x1 or y2 <= y1:
            return None
        # Evaluate the visible box, including partial bodies. Grid coordinates
        # match the half-pixel convention of bilinear probability upsampling.
        x1, x2 = np.clip([x1, x2], 0, width)
        y1, y2 = np.clip([y1, y2], 0, height)
        if x2 - x1 < 8 or y2 - y1 < 20:
            return None
        _, hh, ww = context.shape
        xs = (x1 + (np.arange(12, dtype=np.float32) + .5) * (x2 - x1) / 12) * ww / width - .5
        ys = (y1 + (np.arange(24, dtype=np.float32) + .5) * (y2 - y1) / 24) * hh / height - .5
        xx, yy = np.meshgrid(xs, ys)
        sampled = cv2.remap(context.transpose(1, 2, 0), xx, yy, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        if not np.isfinite(sampled).all():
            return None
        human, fixture = sampled[..., 0], sampled[..., 1]
        return dict(human=float(human.mean()), fixture=float(fixture.mean()),
                    fixture_fraction=float(((fixture > human) & (fixture >= .25)).mean()))

    @staticmethod
    def striped_post(image, box):
        if image is None:
            return False
        x1, y1, x2, y2 = box
        width, height = x2 - x1, y2 - y1
        if height < 24 or width <= 0 or height / width < 2.:
            return False
        hh, ww = image.shape[:2]
        a, c = np.clip(np.rint([x1 + .25 * width, x2 - .25 * width]), 0, ww).astype(int)
        b, d = np.clip(np.rint([y1 + .25 * height, y2]), 0, hh).astype(int)
        if c - a < 3 or d - b < 12:
            return False
        crop = image[b:d, a:c]
        if len(crop) > 160:
            crop = cv2.resize(crop, (max(3, round(crop.shape[1] * 160 / len(crop))), 160))
        hue, saturation, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
        red = (((hue <= 12) | (hue >= 170)) & (saturation >= 70) & (value >= 45)).mean(1)
        white = ((saturation <= 100) & (value >= 100)).mean(1)
        if red.mean() < .18 or white.mean() < .25 or red.mean() + white.mean() < .75:
            return False
        labels = np.where((red >= .4) & (red > white), 1,
                          np.where((white >= .4) & (white > red), 2, 0))
        runs = []
        for label in labels:
            if runs and runs[-1][0] == label:
                runs[-1][1] += 1
            else:
                runs.append([int(label), 1])
        stable = [label for label, n in runs if label and n >= max(2, round(.067 * len(crop)))]
        alternating = [label for i, label in enumerate(stable) if i == 0 or label != stable[i - 1]]
        return len(alternating) >= 4

    def relative_height(self, box, horizon_v, height, obstacles=(), min_aspect=0.):
        """Object height as a fraction of the camera height, from the horizon row alone.

        Rows below the horizon scale with (camera height - point height) / distance,
        so (bottom - top) / (bottom - horizon) is the height in camera heights.
        Returns None when the box cannot be measured this way: bottom cut by the
        image, too close to the horizon, wide (crouching or partly hidden body),
        or carried by a cycle.
        """
        x1, y1, x2, y2 = box
        if (horizon_v is None or not math.isfinite(horizon_v) or y2 >= height-3
                or y2-horizon_v < self.short_min_drop or x2 <= x1
                or (y2-y1)/(x2-x1) < min_aspect):
            return None
        for other in obstacles:
            if other.cls in ("motorcycle", "bicycle"):
                a, b, c, d = other.box
                if min(x2, c)-max(x1, a) > .3*(x2-x1) and min(y2, d)-max(y1, b) > 0:
                    return None
        return (y2-y1)/(y2-horizon_v)

    def update(self, obstacles, context, image_size, t, image=None, horizon_v=None):
        self.last_reviews = []
        if self.last_t is not None and not 0 < t - self.last_t <= self.max_gap:
            self.reset()
        self.last_t = t
        if not self.enabled or (context is None and horizon_v is None):
            self.history.clear()
            return obstacles
        width, height = image_size
        out, history = [], {}
        for ob in obstacles:
            animal = ob.cls in self.animal_classes
            # The same ID can alternate between person and object. A vote
            # for a human must never corroborate a pole (or vice versa).
            key = (ob.track_id, ob.cls)
            prior = self.history.get(key) if ob.track_id is not None else None
            compatible = (prior is not None and 0 < t - prior[0] <= self.max_gap
                          and self._overlap(ob.box, prior[1]) > .3)
            ambiguous_object = ob.cls == "object" and human_candidate(ob)
            if ob.cls != "person" and not animal and not ambiguous_object:
                out.append(ob)
                continue
            ev = None if animal else self.evidence(ob.box, context, width, height)
            if ambiguous_object:
                if (ev is None or ev["human"] < self.object_human_min
                        or ev["human"] < self.object_human_margin * ev["fixture"]):
                    out.append(ob)
                    continue
                votes = prior[2] + 1 if compatible else 1
                revised = votes >= self.object_confirm_frames
                if ob.track_id is not None:
                    history[key] = (t, ob.box, votes)
                self.last_reviews.append(dict(track_id=ob.track_id, box=ob.box, score=ob.score,
                                              **ev, ambiguous_object=True, revised=bool(revised)))
                if revised:
                    note = ("当前帧语义复核：人体语义连续确认；"
                            f"人体 {ev['human']:.2f}，设施 {ev['fixture']:.2f}；原检测类别为通用目标")
                    out.append(replace(ob, cls="person", original_cls=ob.cls,
                                       classification_source="semantic_review",
                                       classification_note=note))
                else:
                    out.append(ob)
                continue
            relative = self.relative_height(ob.box, horizon_v, height, obstacles,
                                            0. if animal else self.short_aspect)
            short = relative is not None and relative < (self.animal_ratio if animal else self.short_ratio)
            if ev is None:
                if not short:
                    out.append(ob)
                    continue
                ev = dict(human=0., fixture=0., fixture_fraction=0.)
            # Segmentation that clearly sees a human body outranks the size test.
            short = short and ev["human"] < .55
            fixture = (ev["fixture"] >= self.fixture_min and ev["human"] < self.human_max
                       and ev["fixture"] >= self.ratio * ev["human"]
                       and ev["fixture_fraction"] >= self.min_fraction)
            # Repeated horizontal red/white bands on a narrow vertical stem
            # corroborate the scene model when a small post resembles clothes.
            # Color alone, or absent human segmentation alone, cannot relabel.
            striped = (self.striped_posts and ev["fixture"] >= .06 and ev["human"] < .55
                       and self.striped_post(image, ob.box))
            fixture = fixture or striped or short
            votes = prior[2] + 1 if fixture and compatible else int(fixture)
            decisive = (ev["fixture"] >= .4 and ev["human"] <= .20
                        and ev["fixture"] >= 2.5 * ev["human"]
                        and ev["fixture_fraction"] >= .55)
            decisive = decisive or (striped and ev["fixture"] >= .25 and ev["fixture_fraction"] >= .4)
            # Far below a child's height: no need to wait for a second frame.
            decisive = decisive or (short and not animal and relative < self.short_decisive)
            revised = fixture and (votes >= 2 or decisive)
            if ob.track_id is not None:
                if fixture:
                    history[key] = (t, ob.box, votes)
                elif compatible and ev["human"] < .55:
                    # Keep a positive vote briefly across an inconclusive
                    # frame, without extending its original timestamp.
                    history[key] = prior
            self.last_reviews.append(dict(track_id=ob.track_id, box=ob.box, score=ob.score,
                                          **ev, striped_post=bool(striped), short=bool(short),
                                          relative_height=relative, revised=bool(revised)))
            if revised:
                note = ("当前帧语义复核：杆体/标牌支持高于人体；"
                        f"人体 {ev['human']:.2f}，设施 {ev['fixture']:.2f}；原检测类别为行人")
                if short and not striped:
                    note = ("几何复核：目标顶端远低于地平线，估计高约"
                            f"{relative*self.camera_height:.1f}米（按相机高度{self.camera_height:g}米），"
                            + ("不足站立的牛马，按路桩/路缘石处理；原检测类别为" + ob.cls if animal
                               else "不足站立行人，按路桩/立柱处理；原检测类别为行人"))
                elif striped:
                    note = ("当前帧杆体形态与设施语义联合复核：竖直结构含至少四段交替红白色带；"
                            f"人体 {ev['human']:.2f}，设施 {ev['fixture']:.2f}；原检测类别为行人")
                ob = replace(ob, cls="roadside_object", ttc_s=math.inf, original_cls=ob.cls,
                             classification_source="semantic_review", classification_note=note)
            out.append(ob)
        self.history = history
        return out

    @staticmethod
    def _overlap(a, b):
        intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
        area_a = (a[2] - a[0]) * (a[3] - a[1])
        area_b = (b[2] - b[0]) * (b[3] - b[1])
        return intersection / max(area_a + area_b - intersection, 1e-6)
