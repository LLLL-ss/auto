"""Speed references and causal observed speeds for displacement prediction."""
from __future__ import annotations

import csv
import logging
import math
import threading
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .config import carla_live_vehicle, resolve_path
from .osd import parse_speed_candidates

log = logging.getLogger(__name__)


def operator_speed_kmh(kmh) -> float:
    """Validate the operator setting before converting units or updating a spin box."""
    if isinstance(kmh, bool):
        return math.nan
    try:
        value = float(kmh)
    except (TypeError, ValueError, OverflowError):
        return math.nan
    return value if 0. <= value <= 120. else math.nan


class SpeedSample(NamedTuple):
    """Immutable speed, provenance and observation identity for one exposure."""

    mps: float
    source: str
    key: float | int | None = None


_UNAVAILABLE = SpeedSample(math.nan, "unavailable")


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
        # 实时模式（live.active，见 ruralav.live.live_config）：没有录像的 OSD 车速可读，车速由操作员按车辆仪表
        # 设定，界面上可随时改；设为 0 = 车辆停着（行驶建议按刹车等待，见 vehicle.hold_at_zero_speed）。
        self.live = bool((cfg.get("live") or {}).get("active"))
        self._live_lock = threading.Lock()
        self._live_mps = math.nan
        self._carla = self.live and carla_live_vehicle(cfg.get('vehicle', {}))
        self._carla_frame = None
        if self.live:
            if self._carla:
                self.label = self.prediction_label = 'CARLA 实测车速'
            else:
                self.set_live_kmh((cfg.get("live") or {}).get("speed_kmh"))
            return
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
            stem = Path(video_path).stem
            candidates = (
                resolve_path("../../测试&运行缓存/运行数据/osd") / f"{stem}_osd.csv",
                resolve_path("outputs/osd") / f"{stem}_osd.csv",
            )
            prediction_path = next((str(item) for item in candidates if item.is_file()), str(candidates[0]))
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

    def set_live_kmh(self, kmh) -> float:
        """实时模式：设定当前车速（km/h）。无效值（空、负数、超过 120）= 车速不可用，不给转向建议。"""
        # A queued UI event must not be labelled as measured chassis speed.
        if not self.live or self._carla:
            return math.nan
        value = operator_speed_kmh(kmh)
        with self._live_lock:
            self._live_mps = value / 3.6
        text = "未设定" if not math.isfinite(value) else f"{value:g} km/h"
        self.label = self.prediction_label = f"操作员设定车速 {text}（实时模式，不是实测）"
        return value

    def set_carla_speed(self, kmh: float | None, frame: int | None) -> None:
        """One measurement per simulator frame, including a valid zero at rest."""
        if not self._carla:
            return
        valid = (type(frame) is int and frame >= 0 and type(kmh) in (int, float)
                 and 0. <= kmh < math.inf)
        with self._live_lock:
            self._live_mps = kmh / 3.6 if valid else math.nan
            self._carla_frame = frame if valid else None

    def _live_speed(self) -> float:
        with self._live_lock:
            return self._live_mps

    def at(self, t_s: float) -> float:
        """Legacy interpolated reference for offline plots. Decisions use sample_at."""
        if self.live:
            # Pure Pursuit rejects a missing speed. Preserve a measured zero.
            return self._live_speed()
        if self.t is None:
            return self.const
        return float(np.interp(t_s, self.t, self.v))

    def sample_at(self, t_s: float) -> SpeedSample:
        """Read the value and its identity together, without looking ahead."""
        if self.live:
            with self._live_lock:
                if not math.isfinite(self._live_mps):
                    return _UNAVAILABLE
                if self._carla:
                    return SpeedSample(self._live_mps, "carla_telemetry", self._carla_frame)
                return SpeedSample(self._live_mps, "live_operator")
        if self.prediction_speed_source == "constant":
            return SpeedSample(self.const, "constant_assumption")
        if self.observation_t is None or not math.isfinite(t_s):
            return _UNAVAILABLE
        index = int(np.searchsorted(self.observation_t, t_s, side="right")) - 1
        if index < 0 or t_s - self.observation_t[index] > self.max_age:
            return _UNAVAILABLE
        return SpeedSample(float(self.observation_v[index]), "osd_csv_causal", float(self.observation_t[index]))

    def observed_at(self, t_s: float) -> tuple[float, str]:
        sample = self.sample_at(t_s)
        return sample.mps, sample.source

    def observation_key_at(self, t_s: float) -> float | int | None:
        """Held rows retain their identity. Operator settings have no sample key."""
        return self.sample_at(t_s).key
