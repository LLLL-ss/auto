"""从行车视频的叠加文字（OSD）读取车速、GPS、转向灯和时间，输出 CSV。

用法：python tools/extract_osd.py 视频... [--hz 2] [--out ../../测试&运行缓存/运行数据/osd]
输出列：t_s, frame, speed_kmh, lat, lon, turn, osd_time, gps_ok, raw_speed, raw_gps, raw_turn
说明：OCR 有误读；GPS 相邻样本隐含速度 > 45 m/s 时判为误读并置空，车速跳变 > 25 km/h 时置空。
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from ruralav.config import resolve_path  # noqa: E402
from ruralav.osd import REGIONS, haversine_m, parse_gps_candidates, parse_speed_candidates, parse_time, parse_turn  # noqa: E402


def crop(img, key):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = REGIONS[key]
    return img[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)]


def run(video: Path, out_dir: Path, hz: float) -> Path:
    from rapidocr_onnxruntime import RapidOCR

    ocr = RapidOCR()
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(fps / hz)))
    out = out_dir / f"{video.stem}_osd.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    last_gps, last_gps_t, last_v = None, None, None
    t0 = time.time()
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "frame", "speed_kmh", "lat", "lon", "turn", "osd_time", "gps_ok", "raw_speed", "raw_gps", "raw_turn"])
        for i in range(n):
            if i % step:
                if not cap.grab():
                    break
                continue
            ok, img = cap.read()
            if not ok:
                break
            raw = {}
            for k in ("speed", "gps", "turn", "time"):
                res, _ = ocr(crop(img, k), use_det=False, use_cls=False)
                raw[k] = res[0][0].strip() if res else ""
            t = i / fps
            vc = parse_speed_candidates(raw["speed"])
            if last_v is not None and vc:
                vc.sort(key=lambda c: abs(c - last_v))
            v = vc[0] if vc else None
            if v is not None and last_v is not None and abs(v - last_v) > 25:
                v = None
            if v is not None:
                last_v = v
            gc = parse_gps_candidates(raw["gps"])
            if last_gps is not None and gc:
                gc.sort(key=lambda c: haversine_m(last_gps, c))
            g = gc[0] if gc else None
            gps_ok = 0
            if g is not None:
                if last_gps is None or haversine_m(last_gps, g) <= 45.0 * max(t - last_gps_t, 0.5):
                    last_gps, last_gps_t, gps_ok = g, t, 1
                else:
                    g = None
            w.writerow([round(t, 3), i, "" if v is None else v, "" if g is None else f"{g[0]:.7f}",
                        "" if g is None else f"{g[1]:.7f}", parse_turn(raw["turn"]), parse_time(raw["time"]), gps_ok,
                        raw["speed"], raw["gps"], raw["turn"]])
            if (i // step) % 200 == 0:
                print(f"{video.name}: {i}/{n} 帧，{time.time() - t0:.0f} s", flush=True)
    cap.release()
    print(f"完成 {out}（{time.time() - t0:.0f} s）", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--hz", type=float, default=2.0, help="采样频率（次/秒）")
    ap.add_argument("--out", default="../../测试&运行缓存/运行数据/osd")
    a = ap.parse_args()
    for v in a.videos:
        run(Path(v), resolve_path(a.out), a.hz)


if __name__ == "__main__":
    main()
