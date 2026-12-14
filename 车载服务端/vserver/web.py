"""本机网页控制台：只用标准库 http.server（车载电脑是 Win10 企业版，不装 Flask）。

页面 static/index.html 用 ES5 + XMLHttpRequest、不用 flex gap 等新 CSS 写成：
Win10 企业版 LTSC 自带的 IE11、旧版 Edge、新版 Edge / Chrome 都能打开。
"""
from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import settings
from .serial_link import list_ports

STATIC = Path(__file__).resolve().parent / "static"
TYPES = {".html": "text/html; charset=utf-8", ".js": "application/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon"}
log = logging.getLogger(__name__)


class Api:
    """与 HTTP 无关的接口实现，便于测试：每个方法返回 (状态码, 字典)。"""

    def __init__(self, core, cfg: dict, net=None):
        self.core, self.cfg, self.net = core, cfg, net
        self.addresses = []

    def state(self, since: int = 0):
        self.core.touch_web()
        snap = self.core.snapshot(since)
        snap["network"] = {"udp_port": getattr(self.net, "udp_port", self.cfg["network"]["udp_port"]),
                           "tcp_port": getattr(self.net, "tcp_port", self.cfg["network"]["tcp_port"]),
                           "errors": list(getattr(self.net, "errors", [])), "addresses": self.addresses}
        return 200, snap

    def remote(self, body: dict):
        try:
            return 200, {"ok": True, "sent": self.core.remote(str(body.get("action", "")))}
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}

    def send(self, body: dict):
        try:
            return 200, {"ok": True, "sent": [self.core.send_text(str(body.get("text", "")))]}
        except ValueError as exc:
            return 400, {"ok": False, "error": str(exc)}

    def ports(self):
        return 200, {"ports": list_ports(), "current": self.core.serial.port, "baud": self.core.serial.baud,
                     "simulated": self.core.simulated}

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
        server_version = "VehicleServer/1.0"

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

        def do_GET(self):
            url = urlparse(self.path)
            try:
                if url.path in ("/", "/index.html"):
                    self._file("index.html")
                elif url.path.startswith("/static/"):
                    self._file(url.path[len("/static/"):])
                elif url.path == "/api/state":
                    since = parse_qs(url.query).get("since", ["0"])[0]
                    self._json(*api.state(int(since) if since.isdigit() else 0))
                elif url.path == "/api/ports":
                    self._json(*api.ports())
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_POST(self):
            url = urlparse(self.path)
            try:
                length = int(self.headers.get("Content-Length") or 0)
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
