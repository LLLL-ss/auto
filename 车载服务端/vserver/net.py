"""上位机接入：UDP 与 TCP 同时监听（默认都是 8002，协议文档的“车载电脑:8002”）。

与行车画面分析软件（rural_av_sim 的 ruralav/vehicle/transport.py）对应：
  UDP：它从一个未绑定的套接字发数据报，并在同一套接字上 recvfrom 读回传 —— 这里回给数据报的来源地址；
  TCP：一条长连接，回传写回同一连接。
一包里可以有多条指令，按 CR / LF / CRLF 分行。回复的每一行以 CRLF 结尾。
"""
from __future__ import annotations

import logging
import socket
import threading

from .rules import split_lines

log = logging.getLogger(__name__)


class NetServer:
    def __init__(self, core, host: str = "0.0.0.0", udp_port: int = 8002, tcp_port: int = 8002):
        self.core, self.host = core, host
        self.udp_port, self.tcp_port = int(udp_port), int(tcp_port)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.udp = self.tcp = None
        self.clients: dict[str, socket.socket] = {}
        self._lock = threading.Lock()

    def start(self) -> None:
        errors = []
        try:
            self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.udp.bind((self.host, self.udp_port))
            self.udp.settimeout(.2)
            self.udp_port = self.udp.getsockname()[1]
            self._spawn(self._udp_loop, "udp")
        except OSError as exc:
            errors.append(f"UDP {self.udp_port}：{exc}")
            self.udp = None
        try:
            self.tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
            self.tcp.bind((self.host, self.tcp_port))
            self.tcp.listen(4)
            self.tcp.settimeout(.2)
            self.tcp_port = self.tcp.getsockname()[1]
            self._spawn(self._tcp_loop, "tcp")
        except OSError as exc:
            errors.append(f"TCP {self.tcp_port}：{exc}")
            self.tcp = None
        for e in errors:
            self.core.event("WARN", "网络", "", f"{e}（端口被占用？旧 mobserv.exe 或另一个服务端是否还开着）")
        if self.udp or self.tcp:
            self.core.event("INFO", "网络", "", "监听 " + "，".join(
                x for x in ((f"UDP {self.udp_port}" if self.udp else ""), (f"TCP {self.tcp_port}" if self.tcp else "")) if x))
        self.errors = errors

    def _spawn(self, target, name) -> None:
        t = threading.Thread(target=target, name=name, daemon=True)
        self._threads.append(t)
        t.start()

    # ------------------------------------------------------------ UDP
    def _udp_loop(self) -> None:
        sock = self.udp
        while not self._stop.is_set():
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            except ConnectionResetError:      # Windows：上次回给对方的数据报被拒收（对方已关），忽略
                continue
            except OSError:
                if self._stop.is_set():
                    return
                continue
            source = f"UDP {addr[0]}:{addr[1]}"

            def reply(text, addr=addr):
                sock.sendto(text.encode("utf-8") + b"\r\n", addr)
            lines, rest = split_lines(data)
            if rest.strip():
                lines.append(rest.decode("utf-8", "replace").strip())   # 数据报末尾没写结束符也算一行
            for line in lines:
                self.core.handle_line(line, source, reply, defer_status=True)

    # ------------------------------------------------------------ TCP
    def _tcp_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, addr = self.tcp.accept()
            except socket.timeout:
                continue
            except OSError:
                if self._stop.is_set():
                    return
                continue
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._spawn(lambda c=conn, a=addr: self._tcp_client(c, a), "tcp-client")

    def _tcp_client(self, conn: socket.socket, addr) -> None:
        source = f"TCP {addr[0]}:{addr[1]}"
        lock = threading.Lock()

        def reply(text):
            with lock:
                conn.sendall(text.encode("utf-8") + b"\r\n")
        with self._lock:
            self.clients[source] = conn
        self.core.event("INFO", source, "", "上位机已连接")
        conn.settimeout(.2)
        buffer = b""
        try:
            while not self._stop.is_set():
                try:
                    data = conn.recv(4096)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if not data:
                    break
                lines, buffer = split_lines(buffer + data)
                if len(buffer) > 4096:
                    buffer = b""
                for line in lines:
                    self.core.handle_line(line, source, reply, defer_status=True)
        finally:
            with self._lock:
                self.clients.pop(source, None)
            try:
                conn.close()
            except OSError:
                pass
            self.core.event("INFO", source, "", "上位机断开连接")

    def close(self) -> None:
        self._stop.set()
        for sock in (self.udp, self.tcp):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        with self._lock:
            for conn in list(self.clients.values()):
                try:
                    conn.close()
                except OSError:
                    pass
        for t in self._threads:
            t.join(timeout=1.)
