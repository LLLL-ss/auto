"""配置：config.ini（带中文注释，记事本可改）。串口缺省值取自旧 mobserv 的 jinnrun.ini（[mob] COM / CBR）。

车载电脑是 Windows 10 企业版：只用 Python 3.8 标准库（configparser），不依赖 PyYAML。
记事本在 Win10 1903 之前（LTSC 2016 / 2019 即属此类）默认按 ANSI（GBK）保存，之后默认 UTF-8，读取时两种都接受。
"""
from __future__ import annotations

import configparser
import copy
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
DEFAULT_PATH = HERE / "config.ini"


def _find_jinnrun() -> Path:
    """旧 mobserv 的 jinnrun.ini：依次找服务端目录、上一级、上一级的 模拟软件/无人驾驶程序（开发机的目录结构）。
    车载电脑上可以把 jinnrun.ini 拷到服务端目录，或者直接在 config.ini 里写 port / baud。"""
    for candidate in (HERE / "jinnrun.ini", HERE.parent / "jinnrun.ini",
                      HERE.parent / "模拟软件" / "无人驾驶程序" / "jinnrun.ini"):
        if candidate.is_file():
            return candidate
    return HERE / "jinnrun.ini"


JINNRUN = _find_jinnrun()

DEFAULTS = {
    "network": {"host": "0.0.0.0", "udp_port": 8002, "tcp_port": 8002, "web_port": 8090,
                "open_browser": True, "allow_upper_machine": False},
    "serial": {"port": "COM3", "baud": "auto", "line_ending": "cr", "reconnect_s": 3.0, "min_interval_s": 0.02,
               "simulate": False},
    "rules": {"enforce": True, "throttle_min": 170, "drive_throttle_min": 120,
              "steer_warn": 15, "gear_interval_s": 0.5},
    "safety": {"watchdog_s": 2.0, "brake_hold": 200, "park_on_start": True, "park_on_exit": True},
    "log": {"dir": "logs"},
}


def _text(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "gbk"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("gbk", "replace")


def _convert(default, text: str):
    text = text.split(";")[0].split("#")[0].strip() if not isinstance(default, str) else text.strip()
    if isinstance(default, bool):
        return text.lower() in ("1", "true", "yes", "on", "是", "开")
    if isinstance(default, int):
        return int(float(text))
    if isinstance(default, float):
        return float(text)
    return text


def read_jinnrun(path: Path = JINNRUN) -> dict:
    """旧 mobserv 的串口设置：{"port": "COM5", "baud": 115200}；读不到返回空字典。"""
    try:
        text = _text(path)
    except OSError:
        return {}
    parser = configparser.ConfigParser(strict=False, interpolation=None)
    try:
        parser.read_string(text)
        mob = parser["mob"]
    except (configparser.Error, KeyError):
        return {}
    out = {}
    if mob.get("COM", "").strip():
        out["port"] = mob["COM"].strip()
    try:
        out["baud"] = int(mob.get("CBR", "").strip())
    except ValueError:
        pass
    return out


def load(path=None) -> dict:
    p = Path(path) if path else DEFAULT_PATH
    cfg = copy.deepcopy(DEFAULTS)
    if p.exists():
        parser = configparser.ConfigParser(strict=False, interpolation=None, inline_comment_prefixes=(";", "#"))
        parser.read_string(_text(p))
        for section, values in cfg.items():
            if not parser.has_section(section):
                continue
            for key, default in values.items():
                if parser.has_option(section, key):
                    try:
                        values[key] = _convert(default, parser.get(section, key))
                    except ValueError as exc:
                        raise ValueError(f"config.ini 的 [{section}] {key} 写错了：{exc}") from None
    legacy = read_jinnrun()
    if str(cfg["serial"]["port"]).lower() == "auto":
        cfg["serial"]["port"] = legacy.get("port", "COM3")
    if str(cfg["serial"]["baud"]).lower() == "auto":
        cfg["serial"]["baud"] = legacy.get("baud", 115200)
    cfg["serial"]["baud"] = int(cfg["serial"]["baud"])
    cfg["_path"] = str(p)
    log_dir = Path(cfg["log"]["dir"])
    cfg["log"]["dir"] = str(log_dir if log_dir.is_absolute() else HERE / log_dir)
    return cfg


def save_overrides(cfg: dict, changes: dict) -> None:
    """网页里改的设置写回 config.ini：只改给出的键所在的那一行，其余行（含注释）原样保留。"""
    p = Path(cfg.get("_path") or DEFAULT_PATH)
    lines = _text(p).splitlines() if p.exists() else []
    for section, values in changes.items():
        for key, value in values.items():
            text = ("true" if value else "false") if isinstance(value, bool) else str(value)
            lines = _set_line(lines, section, key, text)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    os.replace(str(tmp), str(p))


def _set_line(lines: list, section: str, key: str, value: str) -> list:
    current, start, end = None, None, len(lines)
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            if current == section:
                end = i
                break
            current = s[1:-1].strip()
            if current == section:
                start = i
    if start is None:
        return lines + ["", f"[{section}]", f"{key} = {value}"]
    for i in range(start + 1, end):
        s = lines[i].strip()
        if s and s[0] not in ";#" and "=" in s and s.split("=", 1)[0].strip() == key:
            comment = ""
            rest = lines[i].split("=", 1)[1]
            for mark in (" ;", " #"):
                if mark in rest:
                    comment = "   " + mark.strip() + rest.split(mark, 1)[1]
                    break
            lines[i] = f"{key} = {value}{comment}"
            return lines
    lines.insert(end, f"{key} = {value}")
    return lines
