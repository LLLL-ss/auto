"""把 AT 指令送到车辆（或模拟车辆）的三种方式，以及只演练不发送的方式。

  udp         每条指令一个数据报，直接发到车载电脑 IP:端口。
  tcp         一条长连接，直接发到车载电脑 IP:端口。
  http_relay  经 yunweb 中继：GET /AutoID:<编号>/at<指令去掉 AT+>，中继把 "AT+…\\r\\n" 转给已注册的车辆；
              GET /AutoID:<编号>/atreturn 读取车辆最近的回传文本。

send() 不抛网络异常：结果里的 ok 只表示传输层接受了发送（http_relay 还表示中继答复 OK，即车辆已注册）。
TCP 写入成功不证明远端应用已处理；UDP 没有送达确认，ok 只说明数据报已发出。VehicleLink 必须另收有效 STA 才确认服务端在线。
"""
from __future__ import annotations

import http.client
import socket
import time
from typing import NamedTuple
from urllib.parse import quote

from .protocol import Command

KINDS = ("udp", "tcp", "http_relay")
KIND_TEXT = {"udp": "UDP 直连", "tcp": "TCP 直连", "http_relay": "yunweb 中继（HTTP）", "dry_run": "演练（不发送）"}


class SendResult(NamedTuple):
    ok: bool
    reply: str = ""
    error: str = ""
    fatal: bool = False      # 不必再重试：对端明确拒收


UDP_REJECTED = "目标端口没有程序在接收（端口不可达）：请核对主机和端口"


def _decode(data: bytes) -> str:
    for encoding in ("utf-8", "gbk"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("gbk", "replace")


def describe_link(options: dict) -> str:
    """界面和记录里显示的链路说明，例如 “UDP 直连 192.168.1.9:8002 · 演练（只记录，不发送）”。"""
    kind, host, port = options.get("kind"), options.get("host"), options.get("port")
    if kind == "http_relay":
        target = f"yunweb 中继 http://{host}:{port}/AutoID:{options.get('auto_id', 255)}"
    else:
        target = f"{'UDP' if kind == 'udp' else 'TCP'} 直连 {host}:{port}"
    return target + (" · 演练（只记录，不发送）" if options.get("dry_run", True) else " · 实际发送")


class DryRunTransport:
    kind, confirms_delivery = "dry_run", False

    def __init__(self, options: dict | None = None):
        self.options = dict(options or {})
        self.sent: list[Command] = []

    def describe(self) -> str:
        return describe_link({**self.options, "dry_run": True}) if self.options else "演练（只记录，不发送）"

    def send(self, command: Command) -> SendResult:
        self.sent.append(command)
        return SendResult(True)

    def read_reply(self) -> str:
        return ""

    def close(self) -> None:
        pass


class UdpTransport:
    kind, confirms_delivery = "udp", False

    def __init__(self, options: dict):
        self.host, self.port = str(options["host"]), int(options["port"])
        self.line_ending = options.get("line_ending", "cr")
        self.sock: socket.socket | None = None
        self.address = None
        self.rejected = False
        self._inbox: list[bytes] = []

    def describe(self) -> str:
        return describe_link({"kind": "udp", "host": self.host, "port": self.port, "dry_run": False})

    def _open(self) -> None:
        family, kind, proto, _, self.address = socket.getaddrinfo(self.host, self.port, type=socket.SOCK_DGRAM)[0]
        self.sock = socket.socket(family, kind, proto)
        self.sock.setblocking(False)

    def _drain(self) -> None:
        """收下已到达的回传；对端拒收上一个数据报时记下 rejected（Windows 以连接重置报告 ICMP 端口不可达）。"""
        while self.sock is not None:
            try:
                self._inbox.append(self.sock.recvfrom(4096)[0])
            except BlockingIOError:
                break
            except ConnectionResetError:
                self.rejected = True
            except OSError:
                break

    def _transmit(self, command: Command) -> str:
        """发出一个数据报；失败时返回原因。"""
        try:
            if self.sock is None:
                self._open()
            self.sock.sendto(command.encode(self.line_ending), self.address)
        except OSError as exc:
            self.close()
            return f"UDP 发送失败：{exc}"
        return ""

    def send(self, command: Command) -> SendResult:
        self._drain()
        if self.rejected:
            # 先前的指令没有被接收：不能当作已送达继续往下发。
            self.rejected = False
            if command.kind == "estop":
                # 急刹例外。被拒收的是上一个数据报，对端可能刚刚重新启动：这一条照发，但仍然报告失败，
                # 由状态机按重试间隔继续发，直到有一次发出之前没有拒收。
                self._transmit(command)
            return SendResult(False, error=UDP_REJECTED, fatal=True)
        error = self._transmit(command)
        return SendResult(False, error=error) if error else SendResult(True)

    def read_reply(self) -> str:
        """已到达的回传文本。对端拒收时返回空，rejected 保持为真，由调用方按链路不通处理。"""
        self._drain()
        data, self._inbox = b"".join(self._inbox), []
        return _decode(data).strip()

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None


class TcpTransport:
    kind, confirms_delivery = "tcp", True

    def __init__(self, options: dict):
        self.host, self.port = str(options["host"]), int(options["port"])
        self.line_ending = options.get("line_ending", "cr")
        self.timeout = float(options.get("timeout_s", 1.))
        self.sock: socket.socket | None = None

    def describe(self) -> str:
        return describe_link({"kind": "tcp", "host": self.host, "port": self.port, "dry_run": False})

    def send(self, command: Command) -> SendResult:
        try:
            if self.sock is None:
                self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
                self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.sock.settimeout(self.timeout)
            self.sock.sendall(command.encode(self.line_ending))
        except OSError as exc:
            self.close()
            return SendResult(False, error=f"TCP 连接或发送失败：{exc}")
        return SendResult(True)

    def read_reply(self) -> str:
        if self.sock is None:
            return ""
        chunks = []
        self.sock.settimeout(0.)
        while True:
            try:
                data = self.sock.recv(4096)
            except (BlockingIOError, socket.timeout):
                break
            except OSError:
                self.close()
                break
            if not data:
                self.close()
                break
            chunks.append(data)
        return _decode(b"".join(chunks)).strip()

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None


RELAY_REPLY_MAX = 64*1024     # 中继答复的字节上限；正常答复只有几十字节


class RelayReplyError(http.client.HTTPException):
    """中继答复过长或超过总时限：按发送失败处理，不让收发线程卡住或退出。"""


class HttpRelayTransport:
    kind, confirms_delivery = "http_relay", True

    def __init__(self, options: dict):
        self.host, self.port = str(options["host"]), int(options["port"])
        self.auto_id = str(options.get("auto_id", 255))
        self.timeout = float(options.get("timeout_s", 1.))

    def describe(self) -> str:
        return describe_link({"kind": "http_relay", "host": self.host, "port": self.port, "auto_id": self.auto_id,
                              "dry_run": False})

    def _get(self, tail: str) -> bytes:
        # 中继在 8080 端口答复后不主动断开，这里按 Content-Length 读完即关闭，每条指令一个连接。
        # timeout_s 只限制单次收发；整条请求另有总时限，答复长度也有上限：对端异常（逐字节慢发、
        # 巨大的 Content-Length）时按失败返回，急停不会排在它后面等。
        deadline = time.monotonic() + 2.*self.timeout
        connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            connection.request("GET", f"/AutoID:{quote(self.auto_id, safe='')}/{tail}",
                               headers={"Connection": "close"})
            response = connection.getresponse()
            length = response.getheader("Content-Length")
            if length and length.strip().isdigit() and int(length) > RELAY_REPLY_MAX:
                raise RelayReplyError(f"答复长度 {length} 超过上限 {RELAY_REPLY_MAX} 字节")
            body = bytearray()
            while True:
                if time.monotonic() > deadline:
                    raise RelayReplyError(f"答复超过总时限 {2.*self.timeout:.1f} s")
                chunk = response.read1(4096)
                if not chunk:
                    return bytes(body)
                body += chunk
                if len(body) > RELAY_REPLY_MAX:
                    raise RelayReplyError(f"答复超过上限 {RELAY_REPLY_MAX} 字节")
        finally:
            connection.close()

    def send(self, command: Command) -> SendResult:
        try:
            body = self._get("at" + quote(command.suffix, safe=":,./=_-"))
        except (OSError, http.client.HTTPException, ValueError, MemoryError, OverflowError) as exc:
            return SendResult(False, error=f"中继不可达：{exc}")
        text = _decode(body).strip()
        if text.startswith("OK"):
            return SendResult(True, text[2:].strip())
        if text.startswith("未") or body.startswith(b"\xce\xb4"):
            return SendResult(False, error=f"中继答复“未连接”：编号 {self.auto_id} 的车辆没有在中继注册")
        return SendResult(False, error=f"中继答复：{text[:80] or '（空）'}")

    def read_reply(self) -> str:
        try:
            body = self._get("atreturn")
        except (OSError, http.client.HTTPException, ValueError, MemoryError, OverflowError):
            return ""
        text = _decode(body).strip()
        return "" if text.startswith("未") or body.startswith(b"\xce\xb4") else text

    def close(self) -> None:
        pass


def create_transport(options: dict):
    """按配置创建链路；dry_run 优先于 kind。"""
    if options.get("dry_run", True):
        return DryRunTransport(options)
    kind = options.get("kind")
    if kind not in KINDS:
        raise ValueError(f"vehicle.transport.kind={kind!r} 非法，可选：{', '.join(KINDS)}")
    return {"udp": UdpTransport, "tcp": TcpTransport, "http_relay": HttpRelayTransport}[kind](options)


def estop_repeat(options: dict, transport) -> int:
    """每次急刹发出的条数。UDP 发出就算成功，丢了无从知道：连发 timing.estop_repeat 条；有送达确认的
    发送方式只发一条。演练模式按配置的发送方式演练，记录与实发一致。"""
    kind = transport.kind if transport.kind != "dry_run" else options["transport"].get("kind")
    return int(options["timing"]["estop_repeat"]) if kind == "udp" else 1


def wait_reply(transport, delay_s: float) -> str:
    """命令行用：等待车辆处理指令后读取回传。"""
    time.sleep(max(0., delay_s))
    return transport.read_reply()
