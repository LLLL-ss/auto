"""Speed references and causal observed speeds for displacement prediction."""
from __future__ import annotations

import csv
import logging
import math
from pathlib import Path

import numpy as np

from .config import resolve_path
from .osd import parse_speed_candidates

log = logging.getLogger(__name__)


class SpeedSource:
    def __init__(self, cfg: dict, video_path=None):
        s = cfg["speed"]
        self.const = float(s["constant_kmh"]) / 3.6
        self.label = f"常数 {s['constant_kmh']} km/h"
        self.t = self.v = None
        self.observation_t = self.observation_v = None
        self.max_age = float(cfg.get("prediction", {}).get("speed_max_age_s", 1.5))
        self.prediction_speed_source = cfg.get("prediction", {}).get("speed_source", "osd_csv")
        self.prediction_label = "unavailable"
        if s["source"] == "osd_csv" and s.get("osd_csv"):
            p = resolve_path(s["osd_csv"])
            ts, vs = [], []
            with open(p, encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    if row.get("speed_kmh") not in (None, ""):
                        ts.append(float(row["t_s"]))
                        vs.append(float(row["speed_kmh"]) / 3.6)
            if len(ts) >= 2:
                self.t, self.v = np.asarray(ts), np.asarray(vs)
                self.label = f"OSD 车速（{p.name}）"
            else:
                log.warning("OSD 车速文件无有效数据，改用常数车速：%s", p)
        prediction_path = cfg.get("prediction", {}).get("osd_csv")
        if not prediction_path and s["source"] == "osd_csv":
            prediction_path = s.get("osd_csv")
        if not prediction_path and video_path:
            prediction_path = f"outputs/osd/{Path(video_path).stem}_osd.csv"
        if prediction_path and self.prediction_speed_source == "osd_csv":
            p = resolve_path(prediction_path)
            if p.is_file():
                values = []
                recover = bool(cfg.get("prediction", {}).get("recover_osd_speed", True))
                jump = float(cfg.get("prediction", {}).get("recover_max_jump_kmh", 12.))
                self.recovered = 0
                last = None                       # (t, km/h) of the last accepted reading
                with p.open(encoding="utf-8-sig", newline="") as f:
                    for row in csv.DictReader(f):
                        try:
                            timestamp = float(row["t_s"])
                        except (KeyError, TypeError, ValueError):
                            continue
                        try:
                            kmh = float(row["speed_kmh"])
                        except (KeyError, TypeError, ValueError):
                            kmh = math.nan
                        if not math.isfinite(kmh) and recover and last is not None:
                            # The extraction dropped rows whose unit text was misread
                            # ("29RM/H" for "29KM/H"). The digits were read; re-parse the
                            # stored OCR text and accept the candidate nearest the last
                            # reading when it is a plausible change for the elapsed time.
                            candidates = parse_speed_candidates(row.get("raw_speed") or "")
                            if candidates:
                                value = min(candidates, key=lambda c: abs(c-last[1]))
                                if abs(value-last[1]) <= jump*max(1., timestamp-last[0]):
                                    kmh = value
                                    self.recovered += 1
                        if math.isfinite(timestamp) and math.isfinite(kmh) and 0 <= kmh <= 216:
                            values.append((timestamp, kmh / 3.6))
                            last = (timestamp, kmh)
                # Sort once; later observations at an identical timestamp win.
                values = sorted(dict(values).items())
                if values:
                    self.observation_t, self.observation_v = np.asarray(values, float).T
                    self.prediction_label = f"OSD历史车速（{p.name}）"
                    if self.recovered:
                        self.prediction_label += f"，其中{self.recovered}行由原始读数文本重新解析"

    def at(self, t_s: float) -> float:
        if self.t is None:
            return self.const
        return float(np.interp(t_s, self.t, self.v))

    def observed_at(self, t_s: float) -> tuple[float, str]:
        """Use only current/past OSD; gaps never become the configured 30 km/h."""
        if self.prediction_speed_source == "constant":
            return self.const, "constant_assumption"
        if self.observation_t is None or not math.isfinite(t_s):
            return math.nan, "unavailable"
        index = int(np.searchsorted(self.observation_t, t_s, side="right")) - 1
        if index < 0 or t_s - self.observation_t[index] > self.max_age:
            return math.nan, "unavailable"
        return float(self.observation_v[index]), "osd_csv_causal"

    def observation_key_at(self, t_s: float) -> float | None:
        """Identify the causal OSD row, so held rows are not new evidence."""
        _, source = self.observed_at(t_s)
        if source != "osd_csv_causal":
            return None
        index = int(np.searchsorted(self.observation_t, t_s, side="right")) - 1
        return float(self.observation_t[index])
