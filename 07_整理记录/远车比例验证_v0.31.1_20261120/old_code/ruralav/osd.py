"""行车记录仪画面叠加文字（OSD）解析：车速、GPS、转向灯、时间。

画面中的这些文字由记录仪烧录，属于视频本身的数据；用 OCR 读取后可作为弱参考（例如用 GPS 轨迹
计算航向变化，检验视觉方向角）。OCR 有误读，解析时做字符纠正和物理合理性检查。
"""
from __future__ import annotations

import itertools
import math
import re

# 区域 [x0, y0, x1, y1]，占图像宽高比例（两台车 1280×720 画面布局相同）
REGIONS = {
    "speed": (0.844, 0.0, 1.0, 0.07),
    "turn": (0.0, 0.396, 0.203, 0.458),
    "gps": (0.0, 0.903, 0.406, 0.958),
    "time": (0.328, 0.0, 0.594, 0.0625),
}
# 该字体下 OCR 常见混淆：每个字母可能对应的数字（按可能性排序）
_AMBIG = {"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "|": "1", "i": "1", "S": "35", "s": "35",
          "B": "83", "Z": "2", "z": "2", "G": "6", "g": "9", "q": "9"}


def _variants(s: str, limit: int = 3) -> list[str]:
    """把可能误读的字母展开成候选数字串（最多展开 limit 个歧义字符）。"""
    slots, n_amb = [], 0
    for ch in s:
        opts = _AMBIG.get(ch)
        if opts and len(opts) > 1 and n_amb < limit:
            n_amb += 1
            slots.append(list(opts))
        else:
            slots.append([opts[0] if opts else ch])
    return ["".join(p) for p in itertools.product(*slots)]


# 数字后面的单位 "KM/H" 在该字体下常被读成 RM/H、RI/H、M/H、MH、/H、H 等（K 读成 R 或丢失）。
# 单位必须紧跟数字且以 H 结尾（或保留 K），否则不当作车速读数。
_SPEED = re.compile(r"^\s*([0-9OSILBZ|]{1,3})\s*(?:K[A-Z/]{0,3}|R?[MI]?/?H)")


def parse_speed_candidates(text: str) -> list[float]:
    """'39KM/H'、'S9KM/H'、'11KI/H'、'29RM/H'、'44M/H' → 候选车速（km/h）。"""
    m = _SPEED.search((text or "").upper())
    if not m:
        return []
    out = []
    for v in _variants(m.group(1)):
        if v.isdigit() and 0 <= int(v) <= 150:
            out.append(float(v))
    return out


def parse_gps_candidates(text: str) -> list[tuple[float, float]]:
    """'24. 40. 92942N 101. 38. 89954E'（度. 分.分的小数）→ 候选十进制度 (lat, lon)。"""
    t = (text or "").replace(",", ".").replace(" ", "")
    out = []
    for s in _variants(t):
        m = re.search(r"(\d{1,2})\.(\d{1,2})\.(\d{3,6})N.*?(\d{2,3})\.(\d{1,2})\.(\d{3,6})E", s)
        if not m or int(m.group(2)) >= 60 or int(m.group(5)) >= 60:
            continue
        lat = int(m.group(1)) + float(f"{m.group(2)}.{m.group(3)}") / 60.0
        lon = int(m.group(4)) + float(f"{m.group(5)}.{m.group(6)}") / 60.0
        if 0 < lat < 60 and 70 < lon < 140:
            out.append((lat, lon))
    return out


def parse_speed(text: str) -> float | None:
    c = parse_speed_candidates(text)
    return c[0] if c else None


def parse_gps(text: str) -> tuple[float, float] | None:
    c = parse_gps_candidates(text)
    return c[0] if c else None


def parse_turn(text: str) -> str:
    if not text:
        return ""
    return "left" if "左" in text else "right" if "右" in text else ""


def parse_time(text: str) -> str:
    m = re.search(r"(20\d\d)\D?(\d\d)\D?(\d\d)\D*(\d\d):(\d\d):(\d\d)", text or "")
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)} {m.group(4)}:{m.group(5)}:{m.group(6)}" if m else ""


def haversine_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    r = 6371000.0
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dp, dl = p2 - p1, math.radians(b[1] - a[1])
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))
