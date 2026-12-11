"""只录不分析：真摄像头 LiveSource 录 N 秒，核对 mp4 帧率 / 时长与逐帧时刻 CSV 是否一致。

用法：python record_check.py [秒数=20] [摄像头=0] [宽=640] [高=480] [fourcc=]
模拟分析链路约 9 帧/秒的读取节奏（每 110 ms read 一次），录制本身与读取无关、录下相机出的每一帧。
"""
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "01_软件" / "rural_av_sim"
sys.path.insert(0, str(ROOT))

from ruralav.live import LiveSource  # noqa: E402
from ruralav.video import VideoSource  # noqa: E402

SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 20.
CAM = sys.argv[2] if len(sys.argv) > 2 else "0"
W = int(sys.argv[3]) if len(sys.argv) > 3 else 640
H = int(sys.argv[4]) if len(sys.argv) > 4 else 480
FOURCC = sys.argv[5] if len(sys.argv) > 5 else ""

src = LiveSource(f"live:{CAM}", {"record": True, "record_dir": str(ROOT / "outputs" / "live_records_check"),
                                 "width": W, "height": H, "fourcc": FOURCC}, "live_check")
t0 = time.perf_counter()
while time.perf_counter() - t0 < SECONDS:
    src.read()
    time.sleep(.11)
src.close()
vs = VideoSource(src.record_path)
with open(Path(src.record_path).with_name(Path(src.record_path).stem + "_times.csv"), encoding="utf-8") as f:
    t = [float(r["t_s"]) for r in csv.DictReader(f)]
real = t[-1] - t[0] + 1 / vs.fps
print(f"{src.width}x{src.height} 相机报告 {src.camera_fps} 帧/秒；写入 {src.record_fps:.3f}（{src.record_fps_source}）；"
      f"整段实际 {(len(t) - 1) / (t[-1] - t[0]):.3f} 帧/秒")
print(f"VideoSource：{vs.fps:.3f} 帧/秒 {vs.frame_count} 帧 时长 {vs.duration_s:.2f} 秒；CSV {len(t)} 行 真实 {real:.2f} 秒；"
      f"差 {vs.duration_s - real:+.2f} 秒（{(vs.duration_s - real) / real:+.1%}）；交给分析 {src.next_idx} 帧 丢 {src.dropped}；"
      f"提示：{src.record_note or '无'}")
vs.cap.release()
