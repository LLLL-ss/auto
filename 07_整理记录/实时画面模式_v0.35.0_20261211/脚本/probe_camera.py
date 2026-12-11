"""实测 USB 摄像头在几种格式 / 分辨率下的实际画面尺寸与稳定帧率。

用法：python probe_camera.py [摄像头编号=0] [每种测量秒数=6] [预热秒数=1.5]
每种组合重新打开摄像头（CAP_DSHOW），按 live.py 相同顺序设置：先 FOURCC，再宽高，再 BUFFERSIZE=1。
预热期内的帧不计（开头几帧常常慢或是黑帧），之后连续 read() 统计帧间隔。
结果打印成表格，并写到 ../实测/camera_probe.csv。
"""
import csv
import statistics
import sys
import time
from pathlib import Path

import cv2

CAM = int(sys.argv[1]) if len(sys.argv) > 1 else 0
MEASURE_S = float(sys.argv[2]) if len(sys.argv) > 2 else 6.
WARMUP_S = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
OUT = Path(__file__).resolve().parents[1] / "实测"

CASES = [  # (说明, fourcc, 宽, 高)
    ("默认（不设置）", "", None, None),
    ("MJPG 640x480", "MJPG", 640, 480),
    ("YUY2 640x480", "YUY2", 640, 480),
    ("MJPG 1280x720", "MJPG", 1280, 720),
    ("YUY2 1280x720", "YUY2", 1280, 720),
]


def fourcc_text(value) -> str:
    v = int(value)
    s = "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))
    return s if s.isprintable() and s.strip() else f"0x{v:08x}"


def probe(label, fourcc, w, h):
    t_open = time.perf_counter()
    cap = cv2.VideoCapture(CAM, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return dict(case=label, error="打不开")
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    if w and h:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    first = None
    deadline = time.perf_counter() + 8.
    while time.perf_counter() < deadline:
        ok, img = cap.read()
        if ok and img is not None and img.size:
            first = time.perf_counter()
            break
    if first is None:
        cap.release()
        return dict(case=label, error="8 秒内没有画面")
    open_s = first - t_open
    while time.perf_counter() - first < WARMUP_S:
        cap.read()
    stamps, shapes, fails, means = [], set(), 0, []
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < MEASURE_S:
        ok, img = cap.read()
        now = time.perf_counter()
        if not ok or img is None or not img.size:
            fails += 1
            continue
        stamps.append(now)
        shapes.append(img.shape[:2]) if False else shapes.add(img.shape[:2])
        if len(stamps) % 10 == 0:
            means.append(float(img.mean()))
    row = dict(case=label,
               requested=f"{fourcc or '-'} {w or '-'}x{h or '-'}",
               actual=" / ".join(f"{b}x{a}" for a, b in sorted(shapes)),
               reported_fourcc=fourcc_text(cap.get(cv2.CAP_PROP_FOURCC)),
               reported_fps=round(float(cap.get(cv2.CAP_PROP_FPS) or 0), 2),
               frames=len(stamps), fails=fails, open_s=round(open_s, 2))
    cap.release()
    if len(stamps) > 2:
        gaps = [(b - a) * 1e3 for a, b in zip(stamps, stamps[1:])]
        gaps_sorted = sorted(gaps)
        row.update(fps=round((len(stamps) - 1) / (stamps[-1] - stamps[0]), 2),
                   gap_median_ms=round(statistics.median(gaps), 1),
                   gap_p90_ms=round(gaps_sorted[int(.9 * len(gaps))], 1),
                   gap_max_ms=round(gaps_sorted[-1], 1),
                   brightness=round(statistics.mean(means), 1) if means else None)
        # 前后两半的帧率：看是否稳定（自动曝光在暗处会把帧率拉低）
        half = len(stamps) // 2
        a, b = stamps[:half], stamps[half:]
        row["fps_1st_half"] = round((len(a) - 1) / (a[-1] - a[0]), 2) if len(a) > 2 else None
        row["fps_2nd_half"] = round((len(b) - 1) / (b[-1] - b[0]), 2) if len(b) > 2 else None
    return row


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in CASES:
        r = probe(*case)
        print(r, flush=True)
        rows.append(r)
        time.sleep(.5)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(OUT / "camera_probe.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        wr.writerows(rows)
    print("写入", OUT / "camera_probe.csv")


if __name__ == "__main__":
    main()
