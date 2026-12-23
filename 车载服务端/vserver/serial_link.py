"""车辆串口：连接、断线自动重连、按行读取下位机回传。另有 SimSerial：没有车时的模拟车辆（演练 / 测试用）。"""
from __future__ import annotations

import logging
import threading
import time

from . import rules

log = logging.getLogger(__name__)


def list_ports() -> list[dict]:
    try:
        from serial.tools import list_ports as lp
    except ImportError:
        return []
    return [{"device": p.device, "description": p.description or ""} for p in lp.comports()]


class SerialLink:
    """后台线程负责打开 / 重连和读取；write() 在调用方线程里同步写出。

    on_line(text)：收到下位机一行回传；on_state(connected, message)：连接状态变化。"""

    def __init__(self, port: str, baud: int, line_ending: str = "cr", reconnect_s: float = 3.0,
                 on_line=None, on_state=None, opener=None):
        self.port, self.baud = str(port), int(baud)
        self.ending = b"\r\n" if line_ending == "crlf" else b"\r"
        self.reconnect_s = float(reconnect_s)
        self.on_line = on_line or (lambda text: None)
        self.on_state = on_state or (lambda ok, msg: None)
        self._opener = opener
        self._dev = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.connected = False
        self.message = "尚未连接"
        self.simulated = False
        self._retry_at = 0.          # 断开 / 写入失败后，到这个时刻才重新打开（不在 reconnect_s 之内反复开关）

    # ------------------------------------------------------------ 连接
    def _open_device(self):
        if self._opener is not None:
            return self._opener(self.port, self.baud)
        try:
            import serial
        except ImportError as exc:
            raise OSError("没有安装 pyserial：python -m pip install pyserial") from exc
        return serial.Serial(self.port, self.baud, timeout=0.1, write_timeout=0.5)

    def _set_state(self, ok: bool, message: str) -> None:
        changed = (ok, message) != (self.connected, self.message)
        self.connected, self.message = ok, message
        if changed:
            self.on_state(ok, message)

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="serial", daemon=True)
        self._thread.start()

    def change_port(self, port: str, baud: int | None = None) -> None:
        with self._lock:
            self.port = str(port)
            if baud:
                self.baud = int(baud)
            self._close_locked()
            self._retry_at = 0.          # 操作员换了串口：立即尝试
        self._set_state(False, f"正在切换到 {self.port}…")

    def _close_locked(self) -> None:
        if self._dev is not None:
            try:
                self._dev.close()
            except Exception:      # noqa: BLE001
                pass
            self._dev = None

    def _run(self) -> None:
        buffer = b""
        while not self._stop.is_set():
            with self._lock:
                dev = self._dev
            if dev is None:
                wait = self._retry_at - time.monotonic()
                if wait > 0:
                    self._stop.wait(min(wait, self.reconnect_s))
                    continue
                try:
                    dev = self._open_device()
                except Exception as exc:      # noqa: BLE001  打不开就过一会儿再试
                    self._set_state(False, f"{self.port} 打不开：{exc}")
                    self._stop.wait(self.reconnect_s)
                    continue
                with self._lock:
                    if self._stop.is_set():
                        try:
                            dev.close()
                        except Exception:  # noqa: BLE001
                            pass
                        break
                    self._dev = dev
                self._set_state(True, f"{self.port} @ {self.baud}")
                buffer = b""
            try:
                data = dev.read(256)
            except Exception as exc:          # noqa: BLE001  拔线等
                with self._lock:
                    if self._dev is dev:
                        self._close_locked()
                        self._retry_at = time.monotonic() + self.reconnect_s
                self._set_state(False, f"{self.port} 断开：{exc}")
                continue
            if not data:
                continue
            buffer += data
            *lines, buffer = buffer.replace(b"\r\n", b"\n").replace(b"\r", b"\n").split(b"\n")
            for raw in lines:
                text = raw.decode("utf-8", "replace").strip() if raw else ""
                if text:
                    try:
                        text = raw.decode("utf-8").strip()
                    except UnicodeDecodeError:
                        text = raw.decode("gbk", "replace").strip()
                    self.on_line(text)

    def write(self, text: str) -> str:
        """写出一条指令（自动加结束符）。成功返回 ""，失败返回原因。"""
        with self._lock:
            dev = self._dev
            if dev is None:
                return f"串口未连接（{self.message}）"
            try:
                dev.write(text.encode("ascii") + self.ending)
                flush = getattr(dev, "flush", None)
                if flush is not None:
                    flush()
            except Exception as exc:          # noqa: BLE001
                self._close_locked()
                self._retry_at = time.monotonic() + self.reconnect_s
                error = f"{self.port} 写入失败：{exc}"
            else:
                return ""
        self._set_state(False, error)
        return error

    def status_line(self) -> str | None:
        """Return the connected device's live status when it provides one."""
        with self._lock:
            dev = self._dev
        getter = getattr(dev, "status_line", None)
        return getter() if callable(getter) else None

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            self._close_locked()
        if self._thread is not None:
            self._thread.join(timeout=3.)


class SimDevice:
    """模拟下位机：按协议更新状态，AT+STA 时回一行 "STA G=.. Y=.. X=.. T=.. V=.."（V 是按油门粗算的示意车速）。"""

    def __init__(self):
        self.gear, self.throttle, self.brake, self.steer, self.speed = "N", 254, 200, 0, 0.
        self.tap_until = 0.
        self._out = b""
        self._t = time.monotonic()
        self._lock = threading.Lock()

    def _integrate(self) -> None:
        now = time.monotonic()
        dt, self._t = now - self._t, now
        if (self.gear not in "DR" or self.brake or now < self.tap_until
                or not 0 <= self.throttle <= rules.THROTTLE_ACTIVE_MAX):
            target = 0.
        else:
            level = max(0, rules.THROTTLE_ACTIVE_MAX - self.throttle)
            target = .2 + level / (rules.THROTTLE_ACTIVE_MAX - rules.THROTTLE_ACTIVE_MIN) * 8.
        self.speed += (target - self.speed) * min(1., dt * .8)

    def write(self, data: bytes) -> None:
        text = data.decode("ascii", "replace").strip()
        with self._lock:
            self._integrate()
            if text in ("AT+D249", "AT+R249", "AT+B249"):
                self.gear = {"AT+D249": "D", "AT+R249": "R", "AT+B249": "N"}[text]
            elif text.startswith("AT+C"):
                self.brake, self.throttle = 0, int(text[4:])
            elif text.startswith("AT+Y"):
                self.throttle = int(text[4:])
            elif text == "AT+B1":
                self.brake, self.throttle, self.speed = 254, 254, 0.
            elif text == "AT+B250":
                self.tap_until = time.monotonic() + .18
            elif text.startswith("AT+B") or text.startswith("AT+X"):
                self.brake = int(text[4:])
            elif text == "AT+TM":
                self.steer = 0
            elif text.startswith("AT+TL"):
                self.steer = int(text[5:])
            elif text.startswith("AT+TR"):
                self.steer = -int(text[5:])
            elif text == "AT+STA":
                t = "M" if self.steer == 0 else f"{'L' if self.steer > 0 else 'R'}{abs(self.steer)}"
                self._out += (f"STA G={self.gear} Y={self.throttle} X={self.brake} T={t} "
                              f"V={self.speed:.1f}\r\n").encode()

    def read(self, size: int) -> bytes:
        time.sleep(.02)
        with self._lock:
            data, self._out = self._out[:size], self._out[size:]
            return data

    def close(self) -> None:
        pass


def sim_opener(port, baud):
    return SimDevice()
