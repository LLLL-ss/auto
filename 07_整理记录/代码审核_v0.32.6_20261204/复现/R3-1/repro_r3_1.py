# R3-1 复现：前瞻读帧失败后再读，帧号是否错位
import sys, os, tempfile
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
import numpy as np, cv2
from ruralav.video import VideoSource


class FakeCap:
    """模拟 OpenCV：第 bad 帧解不出返回 False，之后继续返回后面的帧（已跳过坏帧）。"""
    def __init__(self, n, bad):
        self.n, self.bad, self.pos = n, bad, 0
    def read(self):
        if self.pos >= self.n:
            return False, None
        p = self.pos
        self.pos += 1
        if p == self.bad:
            return False, None
        img = np.full((4, 4, 3), p, np.uint8)   # 像素值 = 真实帧号
        return True, img


def export_loop(src, i0, i1):
    """逐字照抄 export.py 493-512 行的读帧逻辑，记录 (标注帧号, 真实帧号)。"""
    out = []
    ahead = None
    while True:
        idx, img = ahead if ahead is not None else src.read()
        ahead = None
        if img is None or idx >= i1:
            break
        if idx + 1 < i1:
            ahead = src.read()
            if ahead[1] is not None:
                pass
            else:
                ahead = None
        out.append((idx, int(img[0, 0, 0])))
    return out


print("== A: 模拟坏帧（第 10 帧解码失败，之后的帧可解）==")
src = VideoSource.__new__(VideoSource)
src.cap, src.fps, src.next_idx = FakeCap(20, 10), 16.0, 0
res = export_loop(src, 0, 20)
for lab, real in res:
    if lab != real:
        print(f"  标注帧号 {lab:2d}  真实帧 {real:2d}  time_of={lab/16:.4f}s 应为 {real/16:.4f}s  <-- 错位")
print("  导出帧数", len(res), "错位帧数", sum(l != r for l, r in res))

print("== B: 真实 OpenCV，MJPG AVI 里破坏一帧 ==")
d = tempfile.mkdtemp(prefix="r31_")
p = os.path.join(d, "t.avi")
w = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"MJPG"), 16, (64, 48))
for i in range(40):
    w.write(np.full((48, 64, 3), i * 5, np.uint8))
w.release()
b = bytearray(open(p, "rb").read())
# 找出所有 JPEG SOI，破坏第 20 帧的数据（整段填 0，保留长度）
sois = [i for i in range(len(b) - 3) if b[i:i+3] == b"\xff\xd8\xff"]
print("  JPEG 帧数", len(sois))
s, e = sois[20], sois[21]
b[s:e - 8] = bytes(e - 8 - s)
open(p, "wb").write(bytes(b))
cap = cv2.VideoCapture(p)
seq = []
for k in range(45):
    ok, img = cap.read()
    seq.append((k, ok, None if img is None else int(round(img[0, 0, 0] / 5))))
fails = [k for k, ok, _ in seq if not ok]
print("  read() 返回 False 的调用序号:", fails)
after = [(k, v) for k, ok, v in seq if ok and fails and k > fails[0]]
print("  首次失败之后仍成功的读:", after[:5])
