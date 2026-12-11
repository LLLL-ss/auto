# R3-1 复现：前瞻读帧失败后下一次 read() 帧号错位（假 cap，不加载模型）
import sys
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
import numpy as np
from ruralav.video import VideoSource

class FakeCap:
    """真实帧号 0..N-1；帧 bad 解码失败（read 返回 False），之后继续返回 bad+1。"""
    def __init__(self, n, bad):
        self.n, self.bad, self.pos = n, bad, 0
    def read(self):
        if self.pos >= self.n:
            return False, None
        p = self.pos; self.pos += 1
        if p == self.bad:
            return False, None
        img = np.full((4, 4, 3), p % 256, np.uint8)   # 像素值 = 真实帧号
        return True, img

src = VideoSource.__new__(VideoSource)
src.cap = FakeCap(12, bad=5); src.fps = 16.0; src.next_idx = 0; src.frame_count = 12

i0, i1 = 0, 12
ahead = None
rows = []
while True:                      # 与 export.py:493-512 的读帧逻辑一致
    idx, img = ahead if ahead is not None else src.read()
    ahead = None
    if img is None or idx >= i1:
        break
    if idx + 1 < i1:
        ahead = src.read()
        if ahead[1] is None:
            ahead = None
    rows.append((idx, int(img[0, 0, 0]), src.time_of(idx)))
for idx, true, t in rows:
    print(f"label={idx:2d} true={true:2d} t={t:.4f} {'<-- 错位' if idx != true else ''}")
print("frames written:", len(rows))
