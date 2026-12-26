"""实时画面输入：USB / 板载摄像头或网络视频流（RTSP、HTTP），上车测试时按当前画面实时分析。

与 VideoSource 的读帧接口相同（read / time_of / seek / close，width / height / fps / next_idx），区别：

1. 后台线程不停取帧，read() 只交出比上一次更新的**最新一帧**。处理跟不上相机时丢掉中间的旧帧，
   不排队——排队会让画面越来越滞后，车辆按几秒前的路打方向。丢了多少帧计入 dropped。
2. 帧时间是取到这一帧的真实时刻（单调时钟，从第一帧起算），不是“帧号 / 帧率”。
   处理慢时相邻两帧的时间差就是真实的间隔，时域平滑和运动估计按真实时间走。
3. 不能后退、跳转：seek() 不做任何事；frame_count 为 0。

可选把取到的每一帧原样录下来（mp4 + 逐帧时刻 CSV），供事后用离线模式复核同一段路。
mp4 的帧率按开头约 3 秒实测的取帧帧率定（很多 USB 摄像头经 DirectShow 报 0 帧/秒），复看时长与实际一致。
"""
from __future__ import annotations

import copy
import csv
import logging
import math
import queue
import re
import sys
import threading
import time
from collections import OrderedDict, deque
from urllib.request import Request, urlopen

import cv2
import numpy as np

from .config import capture_config, resolve_path

log = logging.getLogger(__name__)

PREFIX = "live:"
_BACKENDS = {"auto": None, "any": "CAP_ANY", "dshow": "CAP_DSHOW", "msmf": "CAP_MSMF",
             "ffmpeg": "CAP_FFMPEG", "v4l2": "CAP_V4L2", "gstreamer": "CAP_GSTREAMER"}


class _CarlaMjpegPackets:
    """Read the local CARLA multipart stream as JPEG packets so frame comments survive."""

    def __init__(self, source, timeout):
        request = Request(source, headers={"Accept": "multipart/x-mixed-replace"})
        self.response = urlopen(request, timeout=max(.5, float(timeout)))
        boundary = self.response.headers.get_param("boundary")
        if not boundary:
            self.release()
            raise OSError("CARLA 相机流缺少 multipart boundary")
        if isinstance(boundary, str):
            boundary = boundary.encode("ascii")
        self.boundary = b"--" + boundary.lstrip(b"-")

    def isOpened(self):
        return self.response is not None

    def get(self, _property):
        return 0.

    def set(self, _property, _value):
        return False

    def _read_exact(self, size):
        data = bytearray()
        while len(data) < size and self.response is not None:
            chunk = self.response.read(size - len(data))
            if not chunk:
                break
            data.extend(chunk)
        return bytes(data)

    def read(self):
        if self.response is None:
            return False, None
        while True:
            line = self.response.readline()
            if not line:
                return False, None
            token = line.strip()
            if token == self.boundary:
                break
            if token == self.boundary + b"--":
                return False, None
        length = None
        while True:
            line = self.response.readline()
            if line in (b"", b"\r\n", b"\n"):
                break
            name, separator, value = line.partition(b":")
            if separator and name.strip().lower() == b"content-length":
                try:
                    length = int(value.strip())
                except ValueError as exc:
                    raise OSError("CARLA 相机帧长度无效") from exc
        if length is None or length < 4:
            raise OSError("CARLA 相机帧缺少有效 Content-Length")
        packet = self._read_exact(length)
        if len(packet) != length:
            raise OSError("CARLA 相机帧未完整传输")
        return True, np.frombuffer(packet, dtype=np.uint8).reshape(1, -1)

    def release(self):
        response, self.response = self.response, None
        if response is not None:
            response.close()


def is_live(path) -> bool:
    """界面和工作线程用 "live:<来源>" 表示实时画面，与录像文件路径区分。"""
    return isinstance(path, str) and path.strip().lower().startswith(PREFIX)


def live_path(source) -> str:
    return f"{PREFIX}{str(source).strip()}"


def parse_source(spec):
    """"live:0" / "0" → 摄像头编号 0；其余（rtsp://…、http://…、设备路径）原样作为地址。"""
    text = str(spec).strip()
    if text.lower().startswith(PREFIX):
        text = text[len(PREFIX):].strip()
    if not text:
        raise ValueError("没有指定实时画面来源：填摄像头编号（0、1…）或视频流地址（rtsp://…、http://…）")
    return int(text) if re.fullmatch(r"\d{1,2}", text) else text


def describe_source(source) -> str:
    if isinstance(source, int):
        return f"摄像头 {source}"
    return re.sub(r"//[^/@]*@", "//***@", str(source))     # 地址里的用户名密码不显示


def session_name(options: dict | None, source) -> str:
    """这一路实时画面的名字。不是文件：用于匹配相机档案（camera_profiles.match）、给录像命名。

    live.name 填车牌（如“云E29729”）即可沿用该车的地平线、消失点等档案参数。"""
    name = str((options or {}).get("name") or "").strip()
    if not name:
        name = f"camera{source}" if isinstance(source, int) else "stream"
    name = re.sub(r'[\\/:*?"<>|\s]+', "_", name)
    return f"live_{name}"


def live_config(cfg: dict, options: dict | None) -> dict:
    """实时模式用的配置副本。

    - 不从“录像”里抽帧估计消失点（没有录像可抽）：用相机档案 / 配置里的地平线，再由 dynamic_horizon 在线修正；
    - 不读某段录像的方向盘传感器 CSV、OSD 车速 CSV（时间对不上）；
    - 车速取自 SpeedSource，未接入测速的摄像头使用操作员设定值。
    """
    out = capture_config(cfg)
    out.setdefault("camera", {})["auto_horizon"] = False
    out["camera"].setdefault("detect_side_opening", True)
    out.setdefault("steering_wheel", {})["sensor_csv"] = None
    out.setdefault("speed", {})["source"] = "constant"
    out.setdefault("prediction", {})["osd_csv"] = None
    live = out.setdefault("live", {})
    live.update(copy.deepcopy(options or {}))
    live["active"] = True
    # Latest-frame live input has no lookahead frame to move to another
    # process. Loading and IPC for that unused worker only increases age.
    if not live.get("pipelined", False):
        out["frontend_process"] = False
    return out


def _api(backend: str, source) -> int:
    backend = str(backend or "auto").lower()
    if backend not in _BACKENDS:
        raise ValueError(f"live.backend 只能是 {'/'.join(_BACKENDS)}，不是 {backend!r}")
    if _BACKENDS[backend] is None:
        # Windows 上 USB 摄像头用 DirectShow 打开快得多（MSMF 首次打开常要 5–10 秒）。
        return cv2.CAP_DSHOW if isinstance(source, int) and sys.platform == "win32" else cv2.CAP_ANY
    return int(getattr(cv2, _BACKENDS[backend], cv2.CAP_ANY))


def _fixed_fps(value) -> float:
    """live.record_fps：auto / null / 0 = 开头实测；数字 = 固定按该帧率写录像（1–240）。"""
    if value is None or str(value).strip().lower() in ("", "auto", "0", "0.0"):
        return 0.
    try:
        fps = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"live.record_fps 只能是 auto 或 1–240 的数字，不是 {value!r}") from None
    if not 1. <= fps <= 240.:
        raise ValueError(f"live.record_fps 只能是 auto 或 1–240 的数字，不是 {value!r}")
    return fps


class LiveSource:
    live = True
    _last_rec_clock = None
    _preview_wakeup = None
    _preview_pending = False
    seek_offset = 0
    frame_count = 0
    duration_s = 0.0

    def __init__(self, spec, options: dict | None = None, name: str = "live", cancel=None):
        """cancel：可选的无参函数，返回 True 时放弃等第一帧（关窗口 / 换来源时不用等满 open_timeout_s）。"""
        o = dict(options or {})
        self._cancel = cancel or (lambda: False)
        self.source = parse_source(spec)
        self.label = describe_source(self.source)
        self.path = live_path(self.source)
        self.frame_timeout = float(o.get("frame_timeout_s", 2.0))
        open_timeout = float(o.get("open_timeout_s", 8.0))
        self._cond = threading.Condition()
        self._rec_lock = threading.Lock()
        self._stop = False
        self._thread = None
        self._writer = self._times_file = self._times_csv = None
        self._rec_pending = None      # 录制刚开始、还没实测出帧率时缓存的帧：[(取到的时刻, 墙钟文字, 画面)]
        self._rec_bytes = 0
        self._rec_written = 0
        # 写盘（编码 mp4、写 CSV）放在单独的线程里：磁盘慢时不拖慢取帧。积压超过 _REC_BUFFER_BYTES 时丢录像帧（mp4 与 CSV 同步丢）。
        self._rec_queue = None
        self._rec_thread = None
        self._rec_queued_bytes = 0
        self.record_dropped = 0
        self._resync = False
        self.record_path = None
        self.record_error = ""
        self.record_fps = 0.          # 录像文件写入的帧率（实测出来之前为 0）
        self.record_fps_source = ""   # measured（开头实测）| camera（相机报告且与实测相符）| fixed（live.record_fps 指定）| nominal
        self.record_note = ""         # 关闭时核对：整段实际帧率与写入帧率相差较大时的说明
        self.recorded = 0
        self.error = ""
        self._carla_packets = self.source == 'http://127.0.0.1:18080/video'
        self.cap = (_CarlaMjpegPackets(self.source, max(open_timeout, self.frame_timeout))
                    if self._carla_packets else self._open(o))
        if self._carla_packets:
            log.info("CARLA 本机相机按原始 JPEG 包读取")
        img = None
        deadline = time.perf_counter() + open_timeout
        while time.perf_counter() < deadline and not self._stop:
            if self._cancel():
                self.cap.release()
                raise IOError(f"已取消打开 {self.label}")
            ok, frame = self._read_frame()
            if ok and frame is not None and frame.size:
                img = frame
                break
            time.sleep(.05)
        if img is None:
            self.cap.release()
            raise IOError(f"{self.label} 已打开，但 {open_timeout:g} 秒内没有取到画面（摄像头被占用、地址不通或格式不支持）")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        self.height, self.width = img.shape[:2]
        fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.)
        self.camera_fps = fps if 1. <= fps <= 240. else 0.     # 相机报告的帧率；0 = 没报告（很多 USB 摄像头经 DirectShow 报 0）
        self.fps = self.camera_fps or float(o.get("nominal_fps", 25.))
        self._clock0 = time.perf_counter()
        self._latest = (1, self._clock0, img)        # (取帧序号, 取到的时刻, 画面)
        self._taken = 0                               # 已交出的最大取帧序号
        self._grab_times: deque = deque([self._clock0], maxlen=60)
        self._times: OrderedDict = OrderedDict()      # 交出的帧号 → 帧时间（秒）
        self._clocks: OrderedDict = OrderedDict()     # 交出的帧号 → 取到的时刻（单调时钟）
        self.next_idx = 0
        self.grabbed = 1
        self.dropped = 0
        log.info("实时画面：%s，%dx%d，相机报告 %.1f 帧/秒", self.label, self.width, self.height, fps)
        if o.get("record"):
            self._start_recording(o, name, img)
        self._thread = threading.Thread(target=self._grab_loop, name="live-capture", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ 打开 / 录制
    def _read_frame(self):
        ok, img = self.cap.read()
        if ok and self._carla_packets and img is not None and img.ndim == 2 and img.shape[0] == 1:
            # Even older senders can include scene data in JPEG comments.
            # Decode only BGR pixels, exactly like a regular camera.
            try:
                img = cv2.imdecode(img, cv2.IMREAD_COLOR)
            except cv2.error:
                img = None
            ok = img is not None
        return ok, img

    def _open(self, o: dict):
        api = _api(o.get("backend", "auto"), self.source)
        cap = cv2.VideoCapture(self.source, api)
        if not cap.isOpened() and api != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(self.source, cv2.CAP_ANY)
        if not cap.isOpened():
            raise IOError(f"无法打开实时画面：{self.label}。检查摄像头编号或视频流地址，以及是否被其他程序占用。")
        fourcc = str(o.get("fourcc") or "").strip()
        if len(fourcc) == 4:          # 多数 USB 摄像头要 MJPG 才能跑到 720p 30 帧（先设格式，再设分辨率）
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        if o.get("width") and o.get("height"):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(o["width"]))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(o["height"]))
        if o.get("fps"):
            cap.set(cv2.CAP_PROP_FPS, float(o["fps"]))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)           # 驱动支持时少缓存几帧，降低延迟
        return cap

    # 录制帧率：mp4 只能存一个固定帧率，写错了离线复看会快放 / 慢放（相机报 0 时原来按 nominal_fps=25 写，
    # 实际 30 帧/秒的摄像头复看慢 17%，7 帧/秒的复看快 3.5 倍）。现在开头先缓存约 record_probe_s 秒（默认 3 秒）的帧，
    # 用这段实测的取帧帧率建 VideoWriter，再把缓存的帧写进去；逐帧真实时刻仍写 *_times.csv。
    _REC_BUFFER_BYTES = 256 << 20     # 实测期间最多缓存这么多画面数据（1920×1080 约 40 帧），超出就提前定帧率
    _CAMERA_FPS_TOLERANCE = .2        # 相机报告的帧率与实测相差在 20% 内时用相机报告值（数值更整齐）

    def _start_recording(self, o: dict, name: str, img) -> None:
        try:
            folder = resolve_path(o.get("record_dir") or "../../测试&运行缓存/运行数据/live_records")
            folder.mkdir(parents=True, exist_ok=True)
            stem = f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
            path = folder / f"{stem}.mp4"
            self._rec_fourcc = str(o.get("record_fourcc") or "mp4v")
            self._rec_probe_s = max(0., float(o.get("record_probe_s", 3.0)))
            # 低帧率相机几秒也只有十几帧，估不准（本机 1280×1024 约 7 帧/秒、每约 20 帧一帧慢一拍：3 秒 21 帧估出 6.77–7.03，差到 3.5%）：至少攒够这么多帧
            self._rec_probe_frames = max(2, int(o.get("record_probe_frames", 60)))
            self._rec_fixed_fps = _fixed_fps(o.get("record_fps", "auto"))
            # 先试建一次写入器：编码器或目录不可用时马上报出来，不等实测完
            probe = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*self._rec_fourcc),
                                    self._rec_fixed_fps or self.fps, (self.width, self.height))
            ok = probe.isOpened()
            probe.release()
            if not ok:
                raise IOError(f"无法写入 {path}（编码 {self._rec_fourcc}）")
            self._times_file = open(folder / f"{stem}_times.csv", "w", newline="", encoding="utf-8")
            self._times_csv = csv.writer(self._times_file)
            self._times_csv.writerow(["record_frame", "t_s", "wall_time"])
            self.record_path = path
            self._rec_pending = []
            self._record(img, self._clock0)
            log.info("实时画面录制到 %s", path)
        except Exception as exc:      # noqa: BLE001  录不了不影响实时分析
            self.record_error = str(exc)
            self._rec_pending = None
            if self._times_file is not None:
                self._times_file.close()
                self._times_file = None
            log.warning("实时画面无法录制：%s", exc)

    def _record(self, img, clock: float) -> None:
        with self._rec_lock:
            if self._writer is not None:
                if self._write_locked(img, clock, time.strftime("%Y-%m-%d %H:%M:%S")):
                    self.recorded += 1
                return
            if self._rec_pending is None:
                return
            self._rec_pending.append((clock, time.strftime("%Y-%m-%d %H:%M:%S"), img))
            self._rec_bytes += img.nbytes
            self.recorded += 1
            if (self._rec_fixed_fps or self._rec_bytes >= self._REC_BUFFER_BYTES
                    or clock - self._rec_pending[0][0] >= self._rec_probe_s
                    and len(self._rec_pending) >= self._rec_probe_frames):
                self._open_writer_locked()

    def _write_locked(self, img, clock: float, wall: str) -> bool:
        """交给写盘线程；积压太多（磁盘跟不上）时丢掉这一帧录像，返回 False。"""
        if self._rec_queued_bytes + img.nbytes > self._REC_BUFFER_BYTES:
            self.record_dropped += 1
            if self.record_dropped == 1:
                log.warning("实时画面录像：磁盘写入跟不上，开始丢录像帧（分析不受影响）")
            return False
        self._rec_queued_bytes += img.nbytes
        self._rec_queue.put((img, clock, wall))
        return True

    def _writer_loop(self) -> None:
        q = self._rec_queue
        while True:
            item = q.get()
            if item is None:
                return
            img, clock, wall = item
            try:
                self._writer.write(img)
                # A driver can deliver buffered frames less than 0.1 ms apart.
                self._times_csv.writerow([self._rec_written, f"{clock - self._clock0:.9f}", wall])
            except Exception as exc:      # noqa: BLE001  录像出错不影响实时分析；界面会显示
                if not self.record_error:
                    self.record_error = f"录像写入出错：{exc}"
                    log.warning("实时画面%s", self.record_error)
            self._rec_written += 1
            self._last_rec_clock = clock
            with self._rec_lock:
                self._rec_queued_bytes -= img.nbytes

    def _measured_record_fps(self, pending) -> tuple[float, str]:
        """按缓存帧的取到时刻估计录制帧率：(帧数 − 1) / 时间跨度，含驱动偶尔慢一拍的帧，整段时长才对得上。"""
        if self._rec_fixed_fps:
            return self._rec_fixed_fps, "fixed"
        # 打开后最初几帧可能是驱动里积压、一下子到的：去掉开头那些间隔不到中位间隔一半的帧再算。
        # 不按比例砍掉开头（本机 1280×1024 每隔约 20 帧就有一帧慢一拍到 270 ms，砍掉开头会把慢帧也砍掉，估高 6%）。
        frames = pending
        if len(pending) >= 6:
            gaps = [b[0] - a[0] for a, b in zip(pending, pending[1:])]
            half = sorted(gaps)[len(gaps) // 2] * .5
            start = 0
            while start < len(gaps) - 4 and gaps[start] < half:
                start += 1
            frames = pending[start:]
        span = frames[-1][0] - frames[0][0] if len(frames) > 1 else 0.
        measured = (len(frames) - 1) / span if span > 0 else 0.
        if 1. <= measured <= 240.:
            if self.camera_fps and abs(self.camera_fps - measured) <= self._CAMERA_FPS_TOLERANCE * measured:
                return self.camera_fps, "camera"
            return round(measured, 3), "measured"
        return self.fps, "camera" if self.camera_fps else "nominal"

    def _open_writer_locked(self) -> None:
        pending, self._rec_pending, self._rec_bytes = self._rec_pending or [], None, 0
        if not pending:
            return
        fps, source = self._measured_record_fps(pending)
        writer = cv2.VideoWriter(str(self.record_path), cv2.VideoWriter_fourcc(*self._rec_fourcc),
                                 fps, (self.width, self.height))
        if not writer.isOpened():
            writer.release()
            self.record_error = f"无法写入 {self.record_path}"
            log.warning("实时画面无法录制：%s", self.record_error)
            return
        self._writer, self.record_fps, self.record_fps_source = writer, float(fps), source
        self._rec_queue = queue.Queue()
        self._rec_thread = threading.Thread(target=self._writer_loop, name="live-record", daemon=True)
        self._rec_thread.start()
        for clock, wall, img in pending:
            if not self._write_locked(img, clock, wall):
                self.recorded -= 1          # recorded 只计真正排进写盘的帧，与 mp4 / CSV 一致
        log.info("实时画面录像按 %.2f 帧/秒写入（%s；相机报告 %.1f）", fps, source, self.camera_fps)

    def _check_record_rate_locked(self) -> None:
        """整段实际帧率与写入帧率相差超过 3%（例如开头之后自动曝光把帧率拉低）：mp4 时长会不准，
        离线复核要以 *_times.csv 的逐帧时刻为准。"""
        if not self._rec_written or not self.record_fps or self._last_rec_clock is None:
            return
        span = self._last_rec_clock - self._clock0
        if self._rec_written > 2 and span > 0:
            actual = (self._rec_written - 1) / span
            if abs(actual - self.record_fps) > .03 * self.record_fps:
                self.record_note = (f"整段实际 {actual:.2f} 帧/秒，录像按 {self.record_fps:.2f} 帧/秒写入，"
                                    "mp4 时长不准，复核以逐帧时刻 CSV 为准")
                log.warning("实时画面录像：%s", self.record_note)
        if self.record_dropped:
            note = f"磁盘写入跟不上，录像少了 {self.record_dropped} 帧（mp4 与时刻 CSV 一致，按 CSV 时刻复核）"
            self.record_note = f"{self.record_note}；{note}" if self.record_note else note
            log.warning("实时画面录像：%s", note)

    # ------------------------------------------------------------ 取帧线程
    def _grab_loop(self) -> None:
        failing_since = None
        while not self._stop:
            ok, img = self._read_frame()
            now = time.perf_counter()
            if self._stop:
                break
            if not ok or img is None or not img.size:
                failing_since = failing_since or now
                if now - failing_since > self.frame_timeout:
                    with self._cond:
                        self.error = f"{self.label} {now - failing_since:.0f} 秒没有画面"
                        self._cond.notify_all()
                time.sleep(.02)
                continue
            failing_since = None
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            if img.shape[:2] != (self.height, self.width):    # 网络流中途改分辨率：处理链路按打开时的尺寸建好
                img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA)
            self._record(img, now)
            with self._cond:
                self._latest = (self._latest[0] + 1, now, img)
                self.grabbed = self._latest[0]
                self._grab_times.append(now)
                self.error = ""
                self._cond.notify_all()
                if self._preview_wakeup is not None and not self._preview_pending:
                    # Only enqueue a zero-argument Qt event. Keeping registration
                    # and emission under the same lock makes detach a barrier
                    # before the GUI deletes its receiver.
                    self._preview_pending = True
                    try:
                        self._preview_wakeup()
                    except RuntimeError:
                        # Tearing down the GUI must not interrupt capture.
                        self._preview_wakeup = None

    # ------------------------------------------------------------ 与 VideoSource 相同的接口
    def read(self):
        """等到比上一次更新的一帧（最多 frame_timeout_s 秒），交出最新的那一帧；中间没处理的帧丢弃。"""
        deadline = time.perf_counter() + self.frame_timeout
        with self._cond:
            while self._latest[0] <= self._taken and not self._stop:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    self.error = self.error or f"{self.label} {self.frame_timeout:g} 秒没有新画面"
                    return self.next_idx, None
                self._cond.wait(remaining)
            if self._stop:
                return self.next_idx, None
            seq, clock, img = self._latest
            if self._resync:
                self._resync = False            # 开始 / 继续之前（加载模型、暂停）相机出的帧不算丢帧
            else:
                self.dropped += max(0, seq - self._taken - 1)
            self._taken = seq
        idx = self.next_idx
        self.next_idx += 1
        self._times[idx] = clock - self._clock0
        self._clocks[idx] = clock
        while len(self._times) > 512:
            self._times.popitem(last=False)
            self._clocks.popitem(last=False)
        return idx, img

    def time_of(self, idx: int) -> float:
        t = self._times.get(idx)
        return float(t) if t is not None else time.perf_counter() - self._clock0

    def set_preview_wakeup(self, enqueue) -> None:
        """Register a nonblocking queued notification, or detach it with None."""
        with self._cond:
            self._preview_wakeup = None if self._stop else enqueue
            self._preview_pending = False

    def preview_after(self, sequence: int):
        """Borrow the newest (sequence, clock, image) read-only, without consuming it."""
        with self._cond:
            self._preview_pending = False
            if not self._stop and self._latest[0] > sequence:
                return self._latest
        return None

    def capture_clock(self, idx: int) -> float:
        return self._clocks.get(idx, math.nan)

    def capture_age_ms(self, idx: int) -> float:
        """这一帧从取到至今过了多久（毫秒）：画面延迟。"""
        clock = self._clocks.get(idx)
        return math.nan if clock is None else (time.perf_counter() - clock) * 1e3

    def capture_fps(self) -> float:
        with self._cond:
            times = list(self._grab_times)
        return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 2 and times[-1] > times[0] else 0.

    def seek(self, idx: int) -> None:
        """实时画面不能跳转；保留接口供通用代码调用。"""

    def resync(self) -> None:
        """开始或继续分析前调用：下一次 read() 照样交最新一帧，但此前没分析的帧不计入 dropped。

        dropped 只表示“分析期间因处理跟不上而跳过的帧”；加载模型、暂停期间相机出的帧不是丢帧。"""
        with self._cond:
            self._resync = True

    def interrupt(self) -> None:
        """让等待中的 read() 立即返回（退出时用）。"""
        with self._cond:
            self._stop = True
            self._preview_wakeup = None
            self._cond.notify_all()

    def close(self) -> None:
        self.interrupt()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.)
        if thread is None or not thread.is_alive():
            self.cap.release()
        else:
            # 取帧线程还卡在 read 里（例如 USB 摄像头被拔出，DirectShow 的 read 可能长时间不返回）：现在释放可能在
            # 驱动里崩溃，不释放则再打开同一摄像头会报“被占用”。交给一个后台线程，等取帧线程退出后再释放。
            cap = self.cap

            def release_later():
                thread.join()
                cap.release()
                log.info("%s 已释放（取帧线程退出后）", self.label)

            threading.Thread(target=release_later, name="live-release", daemon=True).start()
            log.warning("%s 的取帧线程 3 秒内没有退出（摄像头可能已拔出）：退出后自动释放", self.label)
        with self._rec_lock:
            if self._rec_pending:          # 录制不到 record_probe_s 秒就关了：按已有的帧定帧率写出
                self._open_writer_locked()
            rec_thread, rec_queue = self._rec_thread, self._rec_queue
        if rec_thread is not None:
            rec_queue.put(None)            # 写完已排队的帧再停
            rec_thread.join(timeout=60.)
        with self._rec_lock:
            if self._writer is not None and (rec_thread is None or not rec_thread.is_alive()):
                self._writer.release()
                self._writer = None
                self._check_record_rate_locked()
            if self._times_file is not None and (rec_thread is None or not rec_thread.is_alive()):
                self._times_file.close()
                self._times_file = None
