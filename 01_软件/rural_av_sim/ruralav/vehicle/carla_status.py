"""Parse CARLA-only measurements carried by the existing AT+STA reply."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .protocol import STEER_MAX, VALUE_MAX

MAX_REPLY_AGE_S = 2.5
MAX_LANE_STATUS_AGE_S = .8
_INTEGER = re.compile(r"^[+-]?\d+$")


@dataclass(frozen=True)
class CarlaStatus:
    nav: bool
    hits: int | None
    wheel_deg: float | None
    heading_deg: float | None
    lateral_m: float | None
    yaw_deg: float | None
    speed_kmh: float | None
    frame: int | None
    protocol_steer: int | None
    steer_at: int | None
    block: str | None
    local_lane: bool = False
    vision_tl14: bool = False
    gear: str = "?"
    throttle: int | None = None
    brake: int | None = None

    @property
    def local_lane_ready(self) -> bool:
        return (self.local_lane and not self.nav and self.hits == 0 and self.block is None
                and self.speed_kmh is not None and self.frame is not None and self.frame >= 0)

    @property
    def route_valid(self) -> bool:
        return self.nav and self.hits == 0 and self.steer_at is not None


def _float(values: dict[str, str], key: str) -> float | None:
    raw = values.get(key)
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _int(values: dict[str, str], key: str) -> int | None:
    raw = values.get(key)
    if raw is None or not _INTEGER.fullmatch(raw):
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def parse_carla_status(reply: str) -> CarlaStatus | None:
    """Return the latest CARLA STA line, preserving missing or invalid readings as ``None``."""
    lines = []
    for line in reply.splitlines():
        parts = line.split()
        if not parts or parts[0] != "STA":
            continue
        fields = [part.split("=", 1) for part in parts[1:] if "=" in part]
        values = dict(fields)
        if "CARLA" in values:
            lines.append((values, len(values) == len(fields)))
    if not lines or lines[-1][0].get("CARLA") != "1":
        return None

    values, unique_fields = lines[-1]
    protocol_steer = _parse_protocol_steer(values.get("T", ""))
    guide = _int(values, "GUIDE")
    speed = _float(values, 'V')
    block = values.get("BLOCK", "").lower()
    if block in ("", "none"):
        block = None

    def command(key):
        value = _int(values, key)
        return value if unique_fields and value is not None and 0 <= value <= VALUE_MAX else None

    return CarlaStatus(
        vision_tl14=unique_fields and values.get("VTL") == "14",
        gear=values["G"] if unique_fields and values.get("G") in ("D", "N", "R") else "?",
        throttle=command("Y"), brake=command("X"),
        nav=values.get("NAV") == "1",
        local_lane=(unique_fields and values.get('NAV') == '0' and values.get('LANE') == '1'
                    and values.get('SER') == 'SIM' and values.get('CTRL') == 'NET' and values.get('UPPER') == '1'
                    and 'BLOCK' in values and not {'GUIDE', 'HD', 'LAT', 'YAW'}.intersection(values)),
        hits=_int(values, "HIT"),
        wheel_deg=_float(values, "WH"),
        heading_deg=_float(values, "HD"),
        lateral_m=_float(values, "LAT"),
        yaw_deg=_float(values, "YAW"),
        speed_kmh=speed if speed is not None and speed >= 0. else None,
        frame=_int(values, "FRAME"),
        protocol_steer=protocol_steer,
        steer_at=guide if guide is not None and abs(guide) <= STEER_MAX else None,
        block=block,
    )


def _parse_protocol_steer(raw: str) -> int | None:
    if raw == "M":
        return 0
    if len(raw) not in (2, 3) or raw[0] not in "LR" or not raw[1:].isdecimal():
        return None
    value = int(raw[1:])
    if value > STEER_MAX:
        return None
    return value if raw[0] == "L" else -value
