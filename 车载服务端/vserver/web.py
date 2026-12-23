"""本机网页控制台：只用标准库 http.server（车载电脑是 Win10 企业版，不装 Flask）。

页面 static/index.html 用 ES5 + XMLHttpRequest、不用 flex gap 等新 CSS 写成：
Win10 企业版 LTSC 自带的 IE11、旧版 Edge、新版 Edge / Chrome 都能打开。
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

from . import __version__, settings
from .desktop import FileReceiver, MAX_BODY_BYTES, MAX_TRANSFER_BYTES, choose_file
from .serial_link import list_ports

STATIC = Path(__file__).resolve().parent / "static"
TYPES = {".html": "text/html; charset=utf-8", ".js": "application/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon"}
log = logging.getLogger(__name__)
MAX_DIAGNOSTIC_BYTES = 64 * 1024 * 1024
DIAGNOSTIC_SUFFIXES = {".csv", ".json", ".log", ".mp4", ".txt", ".zip"}


class Api:
    """与 HTTP 无关的接口实现，便于测试：每个方法返回 (状态码, 字典)。"""

    def __init__(self, core, cfg: dict, net=None):
        self.core, self.cfg, self.net = core, cfg, net
        self.addresses = []
        self.updates = None
        self.receiver = FileReceiver()
        self.shared_file = None
        self.selection_lock = threading.Lock()
        try:
            self.receiver.directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            log.warning("文件接收目录无法创建：%s", exc)

    def select_file(self, clear):
        if not self.selection_lock.acquire(blocking=False):
            return 409, {"ok": False, "error": "车载电脑正在选择文件"}
        try:
            if clear:
                self.shared_file = None
            else:
                selected = choose_file()
                if selected:
                    if selected.resolve() == (settings.HERE / "update.key").resolve():
                        return 403, {"ok": False, "error": "不能分享更新密钥"}
                    if not selected.is_file() or selected.is_symlink() or selected.stat().st_size > MAX_TRANSFER_BYTES:
                        return 400, {"ok": False, "error": "请选择不超过 4 GiB 的普通文件"}
                    self.shared_file = selected
            return 200, {"ok": True, "name": self.shared_file.name if self.shared_file else ""}
        except OSError as exc:
            return 500, {"ok": False, "error": str(exc)}
        finally:
            self.selection_lock.release()

    def list_files(self):
        folder = Path(self.cfg["log"]["dir"])
        files = []
        shared = self.shared_file
        if shared:
            try:
                if not shared.is_symlink() and shared.is_file():
                    files.append({"name": shared.name, "size": shared.stat().st_size, "source": "shared"})
            except OSError:
                pass  # 分享的文件可能已移走，历史日志仍可下载。
        for path in sorted(folder.glob("vserver_*.csv"), reverse=True):
            try:
                if self.log_file(path.name):
                    files.append({"name": path.name, "size": path.stat().st_size, "source": "log"})
            except OSError:
                continue
        return 200, {"ok": True, "files": files}

    def state(self, since: int = 0):
        self.core.touch_web()
        snap = self.core.snapshot(since)
        shared = self.shared_file
        snap["version"] = __version__
        snap["update_enabled"] = self.updates is not None
        snap["shared_file"] = shared.name if shared else ""
        snap["receive_dir"] = str(self.receiver.directory)
        snap["network"] = self.network()
        return 200, snap

    def network(self):
        return {"udp_port": getattr(self.net, "udp_port", self.cfg["network"]["udp_port"]),
                "tcp_port": getattr(self.net, "tcp_port", self.cfg["network"]["tcp_port"]),
                "errors": list(getattr(self.net, "errors", [])), "addresses": self.addresses}

    def diagnostics(self, since: int = 0):
        snap = self.core.diagnostics(since)
        now = datetime.now().astimezone()
        snap["version"] = __version__
        snap["server_time"] = now.isoformat(timespec="milliseconds")
        snap["unix_ms"] = int(now.timestamp() * 1000)
        snap["session"] = Path(snap["log_path"]).name if snap["log_path"].endswith(".csv") else None
        snap["network"] = self.network()
        return 200, snap

    def remote_state(self):
        """遥控器跟踪串口写入进度，只读，不刷新网页或上位机心跳。"""
        snapshot = self.core.snapshot()
        return {key: snapshot[key] for key in ("vehicle", "control", "upper_enabled", "human_takeover",
                                               "queued", "stamp")}

    def remote(self, body: dict):
        try:
            source = body.get("source", "web")
            if source not in ("web", "upper"):
                raise ValueError("未知遥控来源")
            sent = self.core.remote(str(body.get("action", "")), upper=source == "upper")
            return 200, {"ok": True, "sent": sent, "state": self.remote_state()}
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc), "state": self.remote_state()}

    def send(self, body: dict):
        try:
            return 200, {"ok": True, "sent": [self.core.send_text(str(body.get("text", "")))]}
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}

    def ports(self):
        return 200, {"ports": list_ports(), "current": self.core.serial.port, "baud": self.core.serial.baud,
                     "simulated": self.core.simulated}

    def log_file(self, name=None):
        folder = Path(self.cfg["log"]["dir"]).resolve()
        if name is None:
            path = Path(self.core.log_path)
        elif re.fullmatch(r"vserver_[0-9]{8}_[0-9]{6}(?:_[0-9]{6})?\.csv", name):
            path = folder / name
        else:
            return None
        if (path.suffix != ".csv" or not path.name.startswith("vserver_")
                or path.is_symlink() or path.resolve().parent != folder or not path.is_file()):
            return None
        return path

    def receive_diagnostic(self, filename: str, data: bytes):
        name = str(filename).strip()
        if (not name or name in (".", "..") or "/" in name or "\\" in name
                or Path(name).name != name):
            return 400, {"ok": False, "error": "文件名无效，只能提供文件名，不能包含目录"}
        if Path(name).suffix.lower() not in DIAGNOSTIC_SUFFIXES:
            return 415, {"ok": False, "error": "仅接收 CSV、JSON、LOG、MP4、TXT、ZIP 诊断文件"}
        if not data or len(data) > MAX_DIAGNOSTIC_BYTES:
            return 413, {"ok": False, "error": "文件为空或超过 64 MiB"}

        folder = self.receiver.directory
        safe_name = re.sub(r"[^\w.-]", "_", name)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = folder / f"client_{stamp}_{safe_name}"
        temporary = path.with_name(path.name + ".tmp")
        try:
            folder.mkdir(parents=True, exist_ok=True)
            temporary.write_bytes(data)
            os.replace(str(temporary), str(path))
        except OSError as exc:
            try:
                temporary.unlink()
            except OSError:
                pass
            return 500, {"ok": False, "error": f"诊断文件保存失败：{exc}"}
        self.core.event("INFO", "诊断上传", name, f"已保存 {path.name}（{len(data)} 字节）")
        return 200, {"ok": True, "filename": path.name, "bytes": len(data), "path": str(path)}

    def receive_tree(self, stream, length: int, *, check_only=False):
        if check_only:
            if self.receiver.busy.locked():
                return 409, {"ok": False, "error": "车载电脑正在接收其他文件，请稍后重试"}
            return 200, {"ok": True, "ready": True}
        if length <= 0 or length > MAX_BODY_BYTES:
            return 413, {"ok": False, "error": "传输为空或超过 4 GiB"}
        try:
            result = self.receiver.receive(stream, length)
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}
        except OSError as exc:
            return 500, {"ok": False, "error": f"写入服务端接收目录失败：{exc}"}
        self.core.event("INFO", "文件接收", result["path"],
                        f"完成 {result['entries']} 项，{result['bytes']} 字节")
        return 200, result

    def serial(self, body: dict):
        port = str(body.get("port", "")).strip()
        try:
            baud = int(body.get("baud") or self.core.serial.baud)
        except (TypeError, ValueError):
            return 400, {"ok": False, "error": "波特率必须是数字"}
        if not port:
            return 400, {"ok": False, "error": "没有选择串口"}
        if self.core.simulated:
            return 400, {"ok": False, "error": "模拟车辆模式不使用串口（不带 --sim 重新启动）"}
        with self.core._lock:
            if self.core.maintenance:
                return 409, {"ok": False, "error": "服务端更新中，暂不能修改串口"}
            self.core.serial.change_port(port, baud)
        self.core.event("INFO", "本机", "", f"切换串口：{port} @ {baud}")
        try:
            settings.save_overrides(self.cfg, {"serial": {"port": port, "baud": baud}})
        except OSError as exc:
            return 200, {"ok": True, "warning": f"已切换，但没能保存到 config.ini：{exc}"}
        return 200, {"ok": True}

    def options(self, body: dict):
        try:
            self.core.set_options(body.get("watchdog_s"), body.get("enforce"), body.get("allow_upper_machine"))
            settings.save_overrides(self.cfg, {"safety": {"watchdog_s": self.core.watchdog_s},
                                               "rules": {"enforce": self.core.enforce},
                                               "network": {"allow_upper_machine": self.core.upper_enabled}})
        except (TypeError, ValueError, OSError) as exc:
            return 400, {"ok": False, "error": str(exc)}
        return 200, {"ok": True}


def _handler(api: Api):
    class Handler(BaseHTTPRequestHandler):
        server_version = "VehicleServer/" + __version__

        def log_message(self, fmt, *args):     # 不在控制台刷每个请求
            pass

        def _json(self, code: int, data: dict) -> None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _file(self, name: str) -> None:
            path = (STATIC / name).resolve()
            if STATIC.resolve() not in path.parents or not path.is_file():
                self.send_error(404)
                return
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", TYPES.get(path.suffix, "application/octet-stream"))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-UA-Compatible", "IE=edge")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _download(self, path):
            if path is None or not path.is_file() or path.is_symlink():
                self._json(404, {"ok": False, "error": "文件不存在或已取消发送"})
                return
            try:
                stream = path.open("rb")
            except OSError:
                self._json(403, {"ok": False, "error": "无法打开所选文件"})
                return
            with stream:
                # 只截取本次请求开始时的长度，网络传输期间不持有车辆控制锁。
                if str(path) == getattr(api.core, "log_path", None):
                    with api.core._lock:
                        if api.core._log_file:
                            api.core._log_file.flush()
                        size = os.fstat(stream.fileno()).st_size
                else:
                    size = os.fstat(stream.fileno()).st_size
                if size > MAX_TRANSFER_BYTES:
                    self._json(413, {"ok": False, "error": "文件超过 4 GiB"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8" if path.suffix == ".csv"
                                 else "application/octet-stream")
                filename = quote(path.name, safe="")
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(size))
                self.end_headers()
                remaining = size
                while remaining:
                    chunk = stream.read(min(256 * 1024, remaining))
                    if not chunk:
                        self.close_connection = True
                        return
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_GET(self):
            url = urlparse(self.path)
            try:
                if url.path in ("/", "/index.html"):
                    self._file("index.html")
                elif url.path.startswith("/static/"):
                    self._file(url.path[len("/static/"):])
                elif url.path in ("/api/state", "/api/diagnostics"):
                    since = parse_qs(url.query).get("since", ["0"])[0]
                    read = api.diagnostics if url.path == "/api/diagnostics" else api.state
                    self._json(*read(int(since) if re.fullmatch(r"[0-9]{1,19}", since) else 0))
                elif url.path == "/api/update/status":
                    if api.updates is None:
                        self._json(403, {"ok": False, "error": "请先安装配对包并使用 run.py 启动"})
                    else:
                        nonce = parse_qs(url.query).get("nonce", [""])[0]
                        self._json(*api.updates.status(nonce))
                elif url.path == "/api/remote/state":
                    self._json(200, {"ok": True, "state": api.remote_state()})
                elif url.path == "/api/ports":
                    self._json(*api.ports())
                elif url.path == "/api/files/list":
                    self._json(*api.list_files())
                elif url.path.startswith("/api/files/download/"):
                    name = unquote(url.path[len("/api/files/download/"):])
                    source = parse_qs(url.query).get("source", ["log"])[0]
                    path = None
                    if source == "shared":
                        shared = api.shared_file
                        if shared and name == shared.name:
                            path = shared
                    elif source == "log":
                        path = api.log_file(name)
                    self._download(path)
                elif url.path == "/api/log":
                    self._download(api.log_file())
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_POST(self):
            url = urlparse(self.path)
            try:
                raw_length = self.headers.get("Content-Length") or "0"
                if (not re.fullmatch(r"[0-9]{1,12}", raw_length) or self.headers.get("Transfer-Encoding")
                        or len(self.headers.get_all("Content-Length", [])) > 1):
                    self.close_connection = True
                    self._json(400, {"ok": False, "error": "请求长度无效"})
                    return
                length = int(raw_length)
                if url.path == "/api/update/apply":
                    from patch_host import MAX_BYTES
                    self.close_connection = True
                    if api.updates is None:
                        self._json(403, {"ok": False, "error": "未启用更新"})
                        return
                    if not 0 < length <= MAX_BYTES:
                        self._json(413, {"ok": False, "error": "更新包为空或超过 4 MiB"})
                        return
                    signature = self.headers.get("X-Update-Signature", "")
                    if not re.fullmatch("[0-9a-f]{64}", signature):
                        self._json(403, {"ok": False, "error": "需要更新签名"})
                        return
                    self.connection.settimeout(15)
                    data = self.rfile.read(length)
                    if len(data) != length:
                        self._json(400, {"ok": False, "error": "补丁不完整"})
                        return
                    if not api.receiver.busy.acquire(False):
                        self._json(409, {"ok": False, "error": "车载端正在接收文件"})
                        return
                    try:
                        result = api.updates.apply(data, signature)
                        self._json(*result)
                    finally:
                        api.receiver.busy.release()
                    return
                if api.updates and api.core.maintenance and url.path not in ("/api/remote", "/api/send"):
                    self._json(409, {"ok": False, "error": "服务端正在更新"})
                    return
                if url.path in ("/api/files/select", "/api/files/clear"):
                    if self.client_address[0] != "127.0.0.1" or self.headers.get("X-Local-Dialog") != "1":
                        self._json(403, {"ok": False, "error": "请在车载电脑的本机控制台选择文件"})
                    else:
                        self._json(*api.select_file(url.path.endswith("/clear")))
                    return
                if url.path == "/api/diagnostics/upload":
                    if length <= 0 or length > MAX_DIAGNOSTIC_BYTES:
                        self.close_connection = True
                        self._json(413, {"ok": False, "error": "文件为空或超过 64 MiB"})
                        return
                    filename = parse_qs(url.query).get("filename", [""])[0]
                    data = self.rfile.read(length)
                    if len(data) != length:
                        self._json(400, {"ok": False, "error": "上传数据长度不完整"})
                        return
                    self._json(*api.receive_diagnostic(filename, data))
                    return
                if url.path in ("/api/files/check", "/api/files/upload"):
                    # 错误清单会提前返回，未读的数据不能作为下一条请求。
                    self.close_connection = True
                    self.connection.settimeout(60)
                    self._json(*api.receive_tree(self.rfile, length,
                                                 check_only=url.path == "/api/files/check"))
                    return
                raw = self.rfile.read(min(length, 65536)) if length else b""
                try:
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                except ValueError:
                    body = {}
                if not isinstance(body, dict):
                    body = {}
                route = {"/api/remote": api.remote, "/api/send": api.send, "/api/serial": api.serial,
                         "/api/settings": api.options}.get(url.path)
                if route is None:
                    self.send_error(404)
                    return
                self._json(*route(body))
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception as exc:          # noqa: BLE001  网页按钮出错不能让服务端退出
                log.exception("网页请求出错")
                self._json(500, {"ok": False, "error": f"服务端内部错误：{exc}"})

    return Handler


class WebServer:
    def __init__(self, api: Api, host: str, port: int):
        self.server = ThreadingHTTPServer((host, int(port)), _handler(api))
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, name="web", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=2.)
