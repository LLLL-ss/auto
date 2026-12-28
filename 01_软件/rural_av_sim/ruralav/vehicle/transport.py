"""把 AT 指令送到车辆（或模拟车辆）的三种方式，以及只演练不发送的方式。

  udp         每条指令一个数据报，直接发到车载电脑 IP:端口。
  tcp         一条长连接，直接发到车载电脑 IP:端口。
  http_relay  经 yunweb 中继：GET /AutoID:<编号>/at<指令去掉 AT+>，中继把 "AT+…\\r\\n" 转给已注册的车辆；
              GET /AutoID:<编号>/atreturn 读取车辆最近的回传文本。

send() 不抛网络异常：结果里的 ok 只表示传输层接受了发送（http_relay 还表示中继答复 OK，即车辆已注册）。
TCP 写入成功不证明远端应用已处理；UDP 没有送达确认，ok 只说明数据报已发出。VehicleLink 必须另收有效 STA 才确认服务端在线。
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import socket
import stat
import tempfile
import time
from pathlib import Path, PureWindowsPath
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


class RemoteRejected(RuntimeError):
    """A rejected command can still carry an authoritative control snapshot."""

    def __init__(self, message, state):
        super().__init__(message)
        self.state = state


class ServerControlApi:
    """Call the vehicle server's HTTP API."""

    def __init__(self, options: dict):
        self.options = options
        self.host = self._host()
        self.port = int(options.get("control_api_port", 8090))

    def _host(self) -> str:
        host = str(self.options.get("control_api_host") or "").strip()
        if not host and self.options.get("kind") != "http_relay":
            host = str(self.options.get("host") or "").strip()
        return host

    @property
    def configured(self) -> bool:
        return bool(self.host)

    def remote(self, action: str) -> dict:
        body = json.dumps({"action": action, "source": "upper"}, ensure_ascii=False).encode("utf-8")
        return self._remote_request("POST", "/api/remote", body)

    def remote_state(self) -> dict:
        return self._remote_request("GET", "/api/remote/state").get("state")

    def _remote_request(self, method: str, path: str, body: bytes | None = None) -> dict:
        if not self.configured:
            raise ValueError("请填写车载服务端的接口主机地址")
        timeout = float(self.options.get("timeout_s", 1.))
        connection = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            connection.request(method, path, body,
                               {"Content-Type": "application/json; charset=utf-8"})
            response = connection.getresponse()
            payload = response.read(65537)
            if len(payload) > 65536:
                raise ValueError("车载服务端接口答复超过 64 KiB")
            data = json.loads(payload.decode("utf-8")) if payload else {}
            if not isinstance(data, dict):
                raise ValueError("车载服务端返回了无效数据")
            if response.status != 200 or not data.get("ok"):
                raise RemoteRejected(data.get("error") or f"车载服务端接口返回 HTTP {response.status}",
                                     data.get("state"))
            return data
        except (OSError, http.client.HTTPException, UnicodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"车载服务端遥控接口不可用：{exc}") from exc
        finally:
            connection.close()

    def upload_path(self, selected_path, transfer_code: str = "", progress=None) -> dict:
        """保留旧版服务端的可选参数，新版直接上传。"""
        if not self.configured:
            raise ValueError("请填写车载服务端接口主机")
        source = Path(selected_path).absolute()
        if not source.name:
            raise ValueError("请选择具体文件或文件夹")
        manifest, files = self._transfer_manifest(source)
        header = json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"
        if len(header) > 16 * 1024 * 1024:
            raise ValueError("文件夹项目过多，清单超过 16 MiB")
        total = sum(info.st_size for _, info in files)
        if total > 4 * 1024 * 1024 * 1024:
            raise ValueError("单次传输不能超过 4 GiB")
        digest = hashlib.sha256(header)
        body_length = len(header) + total + digest.digest_size
        connection = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            headers = {"X-Transfer-Code": transfer_code.strip().lower()} if transfer_code else {}
            connection.request("POST", "/api/files/check", b"", headers)
            if self._transfer_reply(connection).get("ready") is not True:
                raise RuntimeError("车载服务端未准备好接收文件")
            connection.close()
            connection.connect()
            connection.sock.settimeout(120)
            connection.putrequest("POST", "/api/files/upload")
            connection.putheader("Content-Type", "application/octet-stream")
            connection.putheader("Content-Length", str(body_length))
            for key, value in headers.items():
                connection.putheader(key, value)
            connection.endheaders()
            connection.send(header)
            sent = len(header)
            for path, original in files:
                with path.open("rb") as stream:
                    current = os.fstat(stream.fileno())
                    if not os.path.samestat(original, current) or current.st_size != original.st_size:
                        raise RuntimeError(f"传输期间文件已变化：{path}")
                    remaining = original.st_size
                    while remaining:
                        chunk = stream.read(min(remaining, 256 * 1024))
                        if not chunk:
                            raise RuntimeError(f"传输期间文件已缩短：{path}")
                        digest.update(chunk)
                        connection.send(chunk)
                        remaining -= len(chunk)
                        sent += len(chunk)
                        if progress is not None:
                            progress(sent, body_length)
                    current = os.fstat(stream.fileno())
                    if current.st_size != original.st_size or current.st_mtime_ns != original.st_mtime_ns:
                        raise RuntimeError(f"传输期间文件已变化：{path}")
            connection.send(digest.digest())
            data = self._transfer_reply(connection)
            if not isinstance(data.get("path"), str) or not data["path"]:
                raise RuntimeError("服务端未返回保存位置")
            if progress is not None:
                progress(body_length, body_length)
            return data
        except (OSError, http.client.HTTPException, UnicodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"发送到车载电脑失败：{exc}") from exc
        finally:
            connection.close()

    def list_server_files(self) -> list[dict]:
        if not self.configured:
            raise ValueError("请填写车载服务端接口主机")
        connection = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            connection.request("GET", "/api/files/list")
            files = self._transfer_reply(connection, limit=16 * 1024 * 1024).get("files")
            if not isinstance(files, list):
                raise ValueError("服务端文件列表格式错误")
            for item in files:
                if (not isinstance(item, dict) or not isinstance(item.get("name"), str)
                        or item.get("source") not in ("shared", "log")
                        or type(item.get("size")) is not int or item["size"] < 0):
                    raise ValueError("服务端文件信息格式错误")
            return files
        except (OSError, http.client.HTTPException, UnicodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"读取车载服务端文件列表失败：{exc}") from exc
        finally:
            connection.close()

    def download_server_file(self, name: str, destination, progress=None, *, source="log") -> Path:
        if not self.configured:
            raise ValueError("请填写车载服务端接口主机")
        if (not name or PureWindowsPath(name).name != name or name.endswith((".", " "))
                or PureWindowsPath(name).is_reserved() or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name)
                or source not in ("log", "shared")):
            raise ValueError("服务端文件名或来源无效")
        folder = Path(destination)
        connection = http.client.HTTPConnection(self.host, self.port, timeout=120)
        try:
            url = "/api/files/download/" + quote(name, safe="") + "?source=" + source
            connection.request("GET", url)
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f"文件不可用，请刷新列表（HTTP {response.status}）")
            total = int(response.getheader("Content-Length", "-1"))
            if not 0 <= total <= 4 * 1024**3:
                raise RuntimeError("文件长度无效或超过 4 GiB")
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".receiving-", dir=folder) as staging:
                temporary = Path(staging) / name
                remaining = total
                with temporary.open("xb") as stream:
                    while remaining:
                        chunk = response.read(min(remaining, 256 * 1024))
                        if not chunk:
                            raise RuntimeError("服务端文件下载不完整")
                        stream.write(chunk)
                        remaining -= len(chunk)
                        if progress:
                            progress(total - remaining, total)
                target = folder / name
                index = 1
                while True:
                    try:
                        if os.path.lexists(target):
                            raise FileExistsError
                        return temporary.rename(target)
                    except FileExistsError:
                        target = folder / f"{temporary.stem} ({index}){temporary.suffix}"
                        index += 1
        except (OSError, http.client.HTTPException) as exc:
            raise RuntimeError(f"接收车载服务端文件失败：{exc}") from exc
        finally:
            connection.close()

    @staticmethod
    def _transfer_reply(connection, limit=65536):
        response = connection.getresponse()
        payload = response.read(limit + 1)
        if response.status == 403:
            raise RuntimeError("车载服务端仍要求接收码，请更新并重启车载服务端")
        if response.status == 404:
            raise RuntimeError("请核对接口地址并更新车载服务端，当前接口不支持文件传输")
        if len(payload) > limit:
            raise ValueError("车载服务端文件列表或答复过长")
        data = json.loads(payload.decode("utf-8")) if payload else {}
        if not isinstance(data, dict):
            raise ValueError("车载服务端文件接口答复格式错误")
        if response.status != 200 or not data.get("ok"):
            raise RuntimeError(data.get("error") or f"车载服务端返回 HTTP {response.status}")
        return data

    @staticmethod
    def _transfer_manifest(source: Path):
        manifest, files = [], []

        def add(path: Path):
            if len(manifest) >= 100000:
                raise ValueError("单次传输不能超过 10 万项")
            info = path.lstat()
            relative = path.relative_to(source.parent).as_posix()
            is_junction = os.name == "nt" and info.st_reparse_tag == stat.IO_REPARSE_TAG_MOUNT_POINT
            if stat.S_ISLNK(info.st_mode) or is_junction:
                raise ValueError(f"不支持符号链接或目录联接：{path}")
            if stat.S_ISDIR(info.st_mode):
                manifest.append([relative, -1, info.st_mtime_ns])
                for child in sorted(path.iterdir(), key=lambda item: item.name.lower()):
                    add(child)
            elif stat.S_ISREG(info.st_mode):
                manifest.append([relative, info.st_size, info.st_mtime_ns])
                files.append((path, info))
            else:
                raise ValueError(f"不支持的文件类型：{path}")

        add(source)
        return manifest, files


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
        self._partial = b""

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
            return SendResult(False, error=f"TCP 连接或发送失败：{exc}", fatal=True)
        return SendResult(True)

    def read_reply(self) -> str:
        if self.sock is None:
            return ""
        # TCP preserves bytes, not message boundaries. Decode complete lines
        # only. A short read must not consume a pending status query.
        received = bytearray(self._partial)
        try:
            self.sock.settimeout(0.)
            while len(received) <= 64 * 1024:
                data = self.sock.recv(4096)
                if not data:
                    self.close()
                    break
                received.extend(data)
        except (BlockingIOError, socket.timeout):
            pass
        except OSError:
            self.close()
        end = max(received.rfind(b"\n"), received.rfind(b"\r")) + 1
        if self.sock is not None:
            if len(received) - end > 64 * 1024:
                self.close()
            else:
                self._partial = bytes(received[end:])
        return _decode(bytes(received[:end])).strip()

    def close(self) -> None:
        self._partial = b""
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
