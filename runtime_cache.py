"""Inventory and recycle old files beneath the project's managed cache root."""
from __future__ import annotations

import ctypes
import os
import stat
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_ROOT = PROJECT_ROOT / "测试&运行缓存"


@dataclass(frozen=True)
class CleanupPlan:
    root: Path
    cutoff: datetime
    files: tuple[Path, ...]
    total_bytes: int


@dataclass(frozen=True)
class CleanupResult:
    recycled: tuple[Path, ...]
    failed: tuple[tuple[Path, str], ...]


def scan_old_files(root: Path, days: int, *, now: datetime | None = None) -> CleanupPlan:
    """List regular files whose modification time is older than ``days``."""
    if isinstance(days, bool) or int(days) != days or days < 1:
        raise ValueError("天数必须是大于等于 1 的整数")
    root = Path(root).resolve()
    cutoff = (now or datetime.now()) - timedelta(days=int(days))
    files: list[Path] = []
    total = 0
    if root.is_dir():
        for current, dirs, names in os.walk(root, followlinks=False):
            current_path = Path(current)
            dirs[:] = [name for name in dirs if not _is_reparse_point(current_path / name)]
            for name in names:
                path = current_path / name
                try:
                    info = path.lstat()
                except OSError:
                    continue
                if _is_reparse_point(path) or not path.is_file():
                    continue
                if datetime.fromtimestamp(info.st_mtime) < cutoff:
                    files.append(path)
                    total += info.st_size
    files.sort(key=lambda path: str(path).casefold())
    return CleanupPlan(root, cutoff, tuple(files), total)


def _is_reparse_point(path: Path) -> bool:
    try:
        attributes = path.lstat().st_file_attributes
    except (AttributeError, OSError):
        return path.is_symlink()
    return bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _send_to_recycle_bin(path: Path) -> None:
    if sys.platform != "win32":
        raise OSError("此清理功能需要 Windows 回收站")

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ("hwnd", ctypes.c_void_p),
            ("wFunc", ctypes.c_uint),
            ("pFrom", ctypes.c_wchar_p),
            ("pTo", ctypes.c_wchar_p),
            ("fFlags", ctypes.c_ushort),
            ("fAnyOperationsAborted", ctypes.c_int),
            ("hNameMappings", ctypes.c_void_p),
            ("lpszProgressTitle", ctypes.c_wchar_p),
        ]

    operation = SHFILEOPSTRUCTW(
        None,
        3,  # FO_DELETE
        str(path) + "\0",
        None,
        0x0040 | 0x0010 | 0x0004 | 0x0400,  # undo, no confirmation, silent, no error UI
        0,
        None,
        None,
    )
    result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(operation))
    if result or operation.fAnyOperationsAborted:
        raise OSError(f"Windows 回收站操作失败，代码 {result}")


def recycle_old_files(plan: CleanupPlan, *, allowed_root: Path = CACHE_ROOT) -> CleanupResult:
    """Move eligible files to the Windows Recycle Bin, refusing paths outside the managed root."""
    allowed = Path(allowed_root).resolve()
    if plan.root != allowed:
        raise ValueError("清理目录必须是项目的缓存与测试目录")
    recycled: list[Path] = []
    failed: list[tuple[Path, str]] = []
    for path in plan.files:
        try:
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(allowed) or _is_reparse_point(path):
                raise ValueError("目标不在允许清理目录内")
            if not resolved.is_file():
                continue
            if resolved.stat().st_mtime >= plan.cutoff.timestamp():
                raise ValueError("文件在扫描后更新，已跳过")
            _send_to_recycle_bin(resolved)
            recycled.append(path)
        except (OSError, ValueError) as exc:
            failed.append((path, str(exc)))
    return CleanupResult(tuple(recycled), tuple(failed))


def format_bytes(value: int) -> str:
    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if amount < 1024 or unit == "TiB":
            return f"{amount:.0f} {unit}" if unit == "B" else f"{amount:.2f} {unit}"
        amount /= 1024
    return f"{value} B"
