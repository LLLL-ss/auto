"""视频读取：顺序读帧、按帧号跳转（自动修正 OpenCV 的跳转偏移）。"""
from __future__ import annotations

from array import array
from bisect import bisect_left
import csv
import logging
import math
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


def recorded_frame_times(path: str | Path, frame_count: int) -> memoryview | None:
    """Read the capture clock saved by LiveSource, or use FPS for the entire file."""
    if frame_count <= 0:
        return None
    video = Path(path)
    table = video.with_name(video.stem + "_times.csv")
    times = array("d")
    try:
        with table.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream, strict=True)
            header = next(rows, [])
            if header not in (["record_frame", "t_s"], ["record_frame", "t_s", "wall_time"]):
                raise ValueError("缺少录制帧号或采集时间列")
            for row in rows:
                if len(row) != len(header) or row[0] != str(len(times)) or len(times) >= frame_count:
                    raise ValueError("帧号或列数与录制记录不符")
                stamp = float(row[1])
                if not times:
                    origin = stamp
                # Match the recorder's precision even when subtracting a non-zero origin.
                relative = round(stamp - origin, 9)
                if not math.isfinite(stamp) or stamp < 0 or (times and relative <= times[-1]):
                    raise ValueError("采集时间无效或未递增")
                times.append(relative)
        if len(times) != frame_count:
            raise ValueError("时间表与视频帧数不同")
    except FileNotFoundError:
        return None
    except (OSError, ValueError, csv.Error) as exc:
        log.warning("录制时间表不可用，整段改用视频帧率：%s（%s）", table, exc)
        return None
    return memoryview(times).toreadonly()


def frame_time(index: int, fps: float, times: memoryview | None) -> float:
    if times is None or index < 0:
        return index / fps
    if index < len(times):
        return times[index]
    # The recorder has no timestamp for the end of the last frame.
    return times[-1] + (index - len(times) + 1) / fps


def frame_range(source, start_s: float, end_s: float | None) -> tuple[int, int]:
    """Use [start, end) on the capture clock. Keep ordinary video rounding unchanged."""
    times = getattr(source, "recorded_times", None)
    if times is not None:
        return bisect_left(times, start_s), len(times) if end_s is None else bisect_left(times, end_s)
    stop = source.frame_count if end_s is None else min(source.frame_count, int(round(end_s * source.fps)))
    return int(round(start_s * source.fps)), stop


class VideoSource:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if not Path(self.path).exists():
            raise FileNotFoundError(f"视频不存在：{self.path}")
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise IOError(f"无法打开视频：{self.path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 25.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.recorded_times = recorded_frame_times(self.path, self.frame_count)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.next_idx = 0                    # 下一次 read() 返回的帧号
        self.seek_offset = self._probe_seek_offset()

    @property
    def duration_s(self) -> float:
        return self.time_of(self.frame_count) if self.fps else 0.0

    def _probe_seek_offset(self) -> int:
        """部分 MP4 用 CAP_PROP_POS_FRAMES 跳转会落在相邻帧上。
        与顺序解码结果比对，求出需要加的偏移量。"""
        ref_idx = 24
        if self.frame_count < ref_idx + 8:
            return 0
        seq = []
        for _ in range(ref_idx + 4):
            ok, img = self.cap.read()
            if not ok:
                break
            seq.append(cv2.resize(img, (96, 54)).astype(np.int16))
        best, best_err = 0, None
        # 开头就有帧解不出来（文件损坏）：没有可比对的参照帧，不做修正，交给后面的读帧去报告。
        for off in (0, 1, -1, 2) if len(seq) > ref_idx else ():
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, ref_idx + off)
            ok, img = self.cap.read()
            if not ok:
                continue
            err = float(np.abs(cv2.resize(img, (96, 54)).astype(np.int16) - seq[ref_idx]).mean())
            if best_err is None or err < best_err:
                best, best_err = off, err
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.next_idx = 0
        if best:
            log.info("视频跳转偏移修正：%+d 帧（%s）", best, Path(self.path).name)
        return best

    def read(self) -> tuple[int, np.ndarray | None]:
        ok, img = self.cap.read()
        if not ok:
            return self.next_idx, None
        idx = self.next_idx
        self.next_idx += 1
        return idx, img

    def seek(self, idx: int) -> None:
        idx = int(max(0, min(idx, max(self.frame_count - 1, 0))))
        if idx == self.next_idx:
            return
        if idx == 0:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        else:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx + self.seek_offset)
        self.next_idx = idx

    def time_of(self, idx: int) -> float:
        return frame_time(idx, self.fps, self.recorded_times)

    def close(self) -> None:
        self.cap.release()
