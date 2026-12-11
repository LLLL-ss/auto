"""视频读取：顺序读帧、按帧号跳转（自动修正 OpenCV 的跳转偏移）。"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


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
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.next_idx = 0                    # 下一次 read() 返回的帧号
        self.seek_offset = self._probe_seek_offset()

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0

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
        return idx / self.fps

    def close(self) -> None:
        self.cap.release()
