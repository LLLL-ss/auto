"""Local observations only. No connection to the vehicle or control configuration."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
from contextlib import contextmanager
from dataclasses import asdict, astuple, dataclass, fields
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import protocol


@dataclass(frozen=True)
class Sample:
    """Steer uses signed protocol units and front-wheel degrees (left positive).
    Speed uses AT+Y units and measured km/h.
    """
    at: str
    vehicle: str
    condition: str
    kind: str
    command: int
    value: float
    note: str = ''

    def __post_init__(self):
        for text in (self.at, self.vehicle, self.condition, self.note):
            if type(text) is not str or '\0' in text:
                raise ValueError('样本时间、车辆、工况和备注须为有效文本')
            text.encode('utf-8')
        if not self.vehicle.strip() or not self.condition.strip():
            raise ValueError('请填写车辆和工况')
        stamp = self.at[:-1] + '+00:00' if self.at.endswith('Z') else self.at
        if datetime.fromisoformat(stamp).tzinfo is None:
            raise ValueError('记录时间须包含时区')
        if self.kind not in ('steer', 'speed'):
            raise ValueError('样本类型无效')
        low, high = (-30, 30) if self.kind == 'steer' else (120, 254)
        if type(self.command) is not int or not low <= self.command <= high:
            raise ValueError(f'指令须为 {low} 至 {high} 的整数')
        if type(self.value) not in (int, float) or not abs(self.value) <= sys.float_info.max:
            raise ValueError('实测值须为有限数字')
        if self.kind == 'speed' and self.value < 0:
            raise ValueError('实测速度不能为负')
        if self.kind == 'steer' and abs(self.value) >= 90:
            raise ValueError('请填写前轮转角，绝对值须小于 90°，请勿填写方向盘角。')


def _record(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError('标定样本存在重复字段')
    return dict(pairs)


def load_samples(path: Path) -> list[Sample]:
    try:
        raw = path.read_text(encoding='utf-8-sig')
    except FileNotFoundError:
        return []
    try:
        rows = json.loads(raw, object_pairs_hook=_record)
        if not isinstance(rows, list):
            raise ValueError('标定档案须为样本列表')
        return [Sample(**row) for row in rows]
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError('标定档案损坏，原文件已保留') from exc


def _checked(rows):
    if not isinstance(rows, list) or not all(isinstance(row, Sample) for row in rows):
        raise ValueError('需要标定样本列表')
    return rows.copy()


def save_samples(path: Path, samples: list[Sample], *, expected: list[Sample]) -> None:
    data = json.dumps([asdict(s) for s in _checked(samples)], ensure_ascii=False, allow_nan=False, indent=2)
    previous = _checked(expected)
    with _locked(path):
        if load_samples(path) != previous:
            raise ValueError(f'{path.name} 已变更，请重新加载')
        with _staged(path, data):
            pass


def profile_key(options: dict) -> str:
    # Never include connection settings or operator credentials in the draft.
    return hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Draft:
    vehicle: str
    condition: str
    steer_command: int
    speed_command: int
    angle: str
    speed: str
    note: str
    profile: str
    floor: int
    cruise: int
    slow: int
    units: float
    limit: int

    def __post_init__(self):
        for text, length in ((self.vehicle, 80), (self.condition, 80), (self.note, 240),
                             (self.angle, 64), (self.speed, 64), (self.profile, 64)):
            if type(text) is not str or '\0' in text or len(text.encode('utf-16-le')) > 2 * length:
                raise ValueError('标定草稿文本无效')
        if not re.fullmatch('[0-9a-f]{64}', self.profile):
            raise ValueError('标定草稿配置标识无效')
        for n, low, high in ((self.steer_command, -protocol.STEER_MAX, protocol.STEER_MAX),
                             (self.speed_command, protocol.LIVE_THROTTLE_MIN, protocol.VALUE_MAX),
                             (self.floor, protocol.LIVE_THROTTLE_MIN, protocol.THROTTLE_START),
                             (self.cruise, protocol.LIVE_THROTTLE_MIN, protocol.THROTTLE_ACTIVE_MAX),
                             (self.slow, protocol.LIVE_THROTTLE_MIN, protocol.THROTTLE_ACTIVE_MAX),
                             (self.limit, 1, protocol.STEER_MAX)):
            if type(n) is not int or not low <= n <= high:
                raise ValueError('标定草稿数值越界')
        if type(self.units) not in (float, int) or not .01 <= self.units <= 30:
            raise ValueError('标定草稿转向系数无效')


def load_draft(path: Path) -> Draft | None:
    try:
        return Draft(**json.loads(path.read_text(encoding='utf-8-sig'), object_pairs_hook=_record))
    except FileNotFoundError:
        return None
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError('标定草稿损坏，原文件已保留') from exc


@contextmanager
def draft_update(path: Path, draft: Draft, *, expected: Draft | None):
    """Check and stage the draft before writing history under the same writer lock."""
    with _locked(path):
        if load_draft(path) != expected:
            raise ValueError('草稿已变更，请关闭其他窗口并重新加载。')
        if draft == expected:
            yield
            return
        data = json.dumps(asdict(draft), ensure_ascii=False, allow_nan=False, indent=2)
        with _staged(path, data):
            yield


@contextmanager
def _locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.name + '.lock')
    try:
        with lock.open('x'):
            pass
    except FileExistsError:
        raise OSError(f'{path.name} 正在写入，请稍后重试。') from None
    try:
        yield
    finally:
        lock.unlink()


@contextmanager
def _staged(path, data):
    temp = NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8')
    try:
        with temp:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
        yield
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def _cell(value):
    if isinstance(value, str) and re.match(r'[\s\ufeff]*[=+@＝＋－＠\t\r\n-]', value):
        return "'" + value
    return value


def export_csv(path: Path, samples: list[Sample]) -> None:
    rows = _checked(samples)
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(f.name for f in fields(Sample))
        for sample in rows:
            writer.writerow(_cell(v) for v in astuple(sample))
