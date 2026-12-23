"""在临时目录接收一棵目录树，校验通过后移到服务端接收目录。"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
from pathlib import Path, PureWindowsPath

MAX_TRANSFER_BYTES = 4 * 1024 * 1024 * 1024
MAX_HEADER_BYTES = 16 * 1024 * 1024
MAX_BODY_BYTES = MAX_TRANSFER_BYTES + MAX_HEADER_BYTES + hashlib.sha256().digest_size


def receive_directory() -> Path:
    return Path(__file__).resolve().parent.parent / "文件传输" / "接收"


def choose_file():
    """车载机的嵌入式 Python 没有 Tk，用 Windows 自带文件选择器。"""
    if os.name != "nt":
        raise OSError("请在 Windows 车载电脑上选择文件")
    import ctypes
    from ctypes import wintypes as w

    class OpenFileName(ctypes.Structure):
        _fields_ = [
            ("size", w.DWORD), ("owner", w.HWND), ("instance", w.HINSTANCE),
            ("filter", w.LPCWSTR), ("custom", w.LPWSTR), ("max_custom", w.DWORD),
            ("filter_index", w.DWORD), ("filename", w.LPWSTR), ("capacity", w.DWORD),
            ("file_title", w.LPWSTR), ("max_title", w.DWORD), ("initial_dir", w.LPCWSTR),
            ("title", w.LPCWSTR), ("flags", w.DWORD), ("offset", w.WORD),
            ("extension_offset", w.WORD), ("extension", w.LPCWSTR), ("data", w.LPARAM),
            ("hook", w.LPVOID), ("template", w.LPCWSTR), ("reserved", w.LPVOID),
            ("reserved_size", w.DWORD), ("flags_ex", w.DWORD),
        ]

    buffer = ctypes.create_unicode_buffer(32768)
    options = OpenFileName()
    options.size = ctypes.sizeof(options)
    options.filename = ctypes.cast(buffer, w.LPWSTR)
    options.capacity = len(buffer)
    options.title = "选择供客户端接收的文件"
    options.flags = 0x1000 | 0x800 | 0x8 | 0x4  # 文件和路径存在、保持当前目录、隐藏只读选项
    dialog = ctypes.windll.comdlg32
    if dialog.GetOpenFileNameW(ctypes.byref(options)):
        return Path(buffer.value)
    if dialog.CommDlgExtendedError():
        raise OSError("无法打开文件选择器")
    return None


def _valid_name(name):
    return (isinstance(name, str) and name and not name.endswith((".", " "))
            and not re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
            and not PureWindowsPath(name).is_reserved())


def _entries(header):
    manifest = json.loads(header)
    if not isinstance(manifest, list) or not manifest or len(manifest) > 100000:
        raise ValueError("文件清单无效或超过 10 万项")
    entries = []
    directories = set()
    seen = set()
    for entry in manifest:
        if not isinstance(entry, list) or len(entry) != 3:
            raise ValueError("文件清单格式有误")
        name, size, modified = entry
        parts = name.split("/") if isinstance(name, str) else []
        if not parts or not all(_valid_name(p) for p in parts):
            raise ValueError("文件名包含 Windows 不支持的字符或路径")
        relative = Path(*parts)
        key = PureWindowsPath(*parts)
        if key in seen:
            raise ValueError("文件清单中有重名项目")
        seen.add(key)
        if relative.parent not in directories and (entries or len(parts) != 1):
            raise ValueError("文件必须属于同一个根目录，且父目录应在前")
        if (type(size) is not int or size < -1 or type(modified) is not int
                or not -(2 ** 63) <= modified < 2 ** 63):
            raise ValueError("文件大小或修改时间有误")
        if size == -1:
            directories.add(relative)
        entries.append((relative, size, modified))
    return entries


def _publish(source, destination):
    stem = source.name if source.is_dir() else source.stem
    suffix = source.name[len(stem):]
    dest = destination / source.name
    index = 1
    while True:
        if not os.path.lexists(dest):
            try:
                return source.rename(dest)
            except FileExistsError:
                pass
        dest = destination / f"{stem} ({index}){suffix}"
        index += 1


class FileReceiver:
    def __init__(self):
        self.directory = receive_directory()
        self.busy = threading.Lock()

    def receive(self, stream, length):
        if not self.busy.acquire(blocking=False):
            raise ValueError("车载电脑正在接收其他文件，请稍后重试")
        try:
            return self._receive(stream, length)
        finally:
            self.busy.release()

    def _receive(self, stream, length):
        # 一行 JSON 清单、顺序拼接的文件内容、32 字节 SHA-256。
        header = stream.readline(min(length, MAX_HEADER_BYTES))
        if not header.endswith(b"\n"):
            raise ValueError("清单不完整或超过 16 MiB")
        entries = _entries(header)
        digest = hashlib.sha256(header)
        total = sum(size for _, size, _ in entries if size >= 0)
        if length != len(header) + total + digest.digest_size:
            raise ValueError("文件清单与传输长度不符")
        if total > MAX_TRANSFER_BYTES:
            raise ValueError("单次传输不能超过 4 GiB")
        destination = self.directory
        destination.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(destination).free < total:
            raise ValueError("服务端接收目录所在磁盘空间不足")
        with tempfile.TemporaryDirectory(prefix=".receiving-", dir=destination) as staging:
            for relative, size, _ in entries:
                path = Path(staging) / relative
                if size == -1:
                    path.mkdir()
                    continue
                with path.open("xb") as target:
                    remaining = size
                    while remaining:
                        chunk = stream.read(min(remaining, 256 * 1024))
                        if not chunk:
                            raise ValueError("文件传输中断")
                        digest.update(chunk)
                        target.write(chunk)
                        remaining -= len(chunk)
            if stream.read(digest.digest_size) != digest.digest():
                raise ValueError("文件校验失败，请重新发送")
            for relative, _, modified in reversed(entries):
                os.utime(Path(staging) / relative, ns=(modified, modified))
            dest = _publish(Path(staging) / entries[0][0], destination)
        return {"ok": True, "path": str(dest), "bytes": total, "entries": len(entries)}
