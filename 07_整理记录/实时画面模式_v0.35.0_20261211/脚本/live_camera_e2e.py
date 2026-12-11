"""真摄像头端到端：live:0（不替换 VideoCapture），跑真实的 PlaybackWorker 实时模式。

用法：python live_camera_e2e.py [运行秒数=30] [设定车速 km/h=15] [来源=0] [pipelined=0|1]

统计：处理帧率、画面延迟中位 / P90、丢帧、转向建议有效帧数与无效原因、车辆行驶方式（target_from_result）、
行驶建议；录像能否被 VideoSource 打开、时长与实际是否一致。结果写到 ../实测/：
  e2e_frames.csv（逐帧）、e2e_summary.txt（汇总）、e2e_annotated_*.png（Renderer 画出的标注帧）。
摄像头前是什么就分析什么：转向建议无效时如实报告原因，不改算法。
"""
import csv
import math
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "01_软件" / "rural_av_sim"
OUT = Path(__file__).resolve().parents[1] / "实测"
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import ruralav  # noqa: E402,F401
import ruralav.pipeline  # noqa: E402,F401  先于 PyQt5 加载 torch 的 DLL（同 gui/app.py）
from ruralav.config import load_config  # noqa: E402

RUN_S = float(sys.argv[1]) if len(sys.argv) > 1 else 30.
SPEED = float(sys.argv[2]) if len(sys.argv) > 2 else 15.
SOURCE = sys.argv[3] if len(sys.argv) > 3 else "0"
PIPELINED = len(sys.argv) > 4 and sys.argv[4].lower() in ("1", "true", "pipelined")
TAG = "_pipelined" if PIPELINED else ""
lines = []


def say(*a):
    text = " ".join(str(x) for x in a)
    print(text, flush=True)
    lines.append(text)


def pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def main():
    from PyQt5.QtCore import QCoreApplication, QTimer
    from ruralav.gui.worker import PlaybackWorker
    from ruralav.vehicle.mapping import target_from_result, recorded_speed_kmh

    OUT.mkdir(parents=True, exist_ok=True)
    app = QCoreApplication(sys.argv)
    cfg = load_config()
    ratio = float(cfg["steering_wheel"].get("steering_ratio") or 15.)
    options = {"name": "", "speed_kmh": SPEED, "record": True, "record_dir": "outputs/live_records_camera",
               "width": 640, "height": 480, "fourcc": "", "backend": "auto", "pipelined": PIPELINED}
    worker = PlaybackWorker(cfg, f"live:{SOURCE}", live_options=options)
    rows, meta, statuses, errors, saved = [], {}, [], [], {}
    clock = {}

    def on_frame(d):
        if not d.get("playing"):
            return
        now = time.perf_counter()
        clock.setdefault("start", now)
        r = d["result"]
        turn = r.steering_wheel_turn
        p = r.prediction
        target = target_from_result(r, cfg["vehicle"], ratio)
        row = {"n": len(rows), "frame_idx": r.frame_idx, "t_s": round(r.t_s, 4), "wall_s": round(now - clock["start"], 3),
               "latency_ms": round(d.get("live_latency_ms", math.nan), 1), "proc_ms": round(d.get("proc_ms", math.nan), 1),
               "dropped": d.get("live_dropped"), "grabbed": d.get("live_grabbed"), "recorded": d.get("live_recorded"),
               "capture_fps": round(d.get("live_capture_fps", 0.), 2),
               "speed_kmh": round(recorded_speed_kmh(r), 1), "speed_source": getattr(p, "speed_source", ""),
               "steer_valid": bool(turn.valid), "steer_deg": round(turn.angle_deg, 1) if turn.valid else "",
               "steer_kind": getattr(turn, "measurement_kind", ""), "steer_note": "" if turn.valid else turn.note,
               "pred_valid": bool(getattr(p, "valid", False)), "pred_source": getattr(p, "source", ""),
               "pred_conf": round(float(getattr(p, "confidence", math.nan)), 3),
               "motion_status": getattr(p, "motion_observation_status", ""),
               "road_valid": bool(getattr(r.road, "valid", False)),
               "road_conf": round(float(getattr(r.road, "confidence", math.nan)), 3),
               "road_mask_share": round(float((r.road_mask > 0).mean()), 3) if r.road_mask is not None else 0.,
               "guidance_valid": bool(getattr(r.road_guidance, "valid", False)) if r.road_guidance is not None else False,
               "guidance_note": getattr(r.road_guidance, "note", "") if r.road_guidance is not None else "",
               "advisory_reason": getattr(r.advisory, "reason", ""), "tip": getattr(r.advisory, "tip", ""),
               "advisory": getattr(r.advisory, "state", ""), "drive_mode": target.mode, "drive_reason": target.reason,
               "steer_units": target.steer_units if hasattr(target, "steer_units") else ""}
        rows.append(row)
        # 标注结果图：第 5 帧、中间一帧、第一帧有效转向建议
        image = d.get("image")
        for key, cond in (("early", len(rows) == 5), ("mid", now - clock["start"] >= RUN_S / 2 and "mid" not in saved),
                          ("steer_valid", turn.valid and "steer_valid" not in saved)):
            if cond and image is not None and key not in saved:
                path = OUT / f"e2e_annotated_{key}{TAG}.png"
                image.save(str(path))
                saved[key] = (str(path), r.frame_idx, round(r.t_s, 2))

    def on_open(m):
        meta.update(m)
        worker.send("play")

    worker.opened.connect(on_open)
    worker.frame_ready.connect(on_frame)
    worker.status.connect(statuses.append)
    worker.failed.connect(errors.append)
    worker.finished.connect(app.quit)
    started = time.perf_counter()

    def tick():
        if errors:
            app.quit()
        elif "start" in clock and time.perf_counter() - clock["start"] >= RUN_S and "stopping" not in clock:
            clock["stopping"] = time.perf_counter()
            worker.stop()
        elif time.perf_counter() - started > RUN_S + 240:
            errors.append("超时：240 秒内没有开始分析")
            app.quit()

    timer = QTimer()
    timer.timeout.connect(tick)
    timer.start(100)
    worker.start()
    app.exec_()
    worker.wait(15000)
    src = getattr(worker, "src", None)

    if errors:
        say("FAILED:", errors[-1])
    info = meta.get("info", {}) or {}
    say("来源:", meta.get("source"), "| 画面:", meta.get("size"), "| 相机报告帧率:", getattr(src, "camera_fps", None),
        "| 设备:", info.get("device"), "| 档案:", info.get("profile"), "| 车速来源:", info.get("speed_source"))
    say("录像:", meta.get("record_path"), "| 录像错误:", meta.get("record_error") or "无")
    if not rows:
        say("没有分析结果；状态:", statuses[-5:])
    else:
        with open(OUT / f"e2e_frames{TAG}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        span = rows[-1]["t_s"] - rows[0]["t_s"]
        say(f"分析帧数 {len(rows)}，画面时间跨度 {span:.2f} 秒，处理帧率 {(len(rows) - 1) / span:.2f} 帧/秒，"
            f"相机取帧 {rows[-1]['capture_fps']:.2f} 帧/秒")
        lat = [r["latency_ms"] for r in rows if math.isfinite(r["latency_ms"])]
        proc = [r["proc_ms"] for r in rows if math.isfinite(r["proc_ms"])]
        say(f"画面延迟（取到→结果交出）中位 {statistics.median(lat):.0f} ms，P90 {pct(lat, .9):.0f} ms，最大 {max(lat):.0f} ms")
        say(f"单帧处理中位 {statistics.median(proc):.0f} ms，P90 {pct(proc, .9):.0f} ms")
        first, last = rows[0], rows[-1]
        grabbed = last["grabbed"] - first["grabbed"]
        dropped = last["dropped"] - first["dropped"]
        say(f"分析期间相机出 {grabbed} 帧，交给分析 {len(rows) - 1} 帧，丢 {dropped} 帧（{dropped / max(grabbed, 1):.0%}）；"
            f"整段累计 取 {last['grabbed']} / 丢 {last['dropped']} / 录 {last['recorded']}")
        ts = [r["t_s"] for r in rows]
        say("帧时间单调递增:", all(b > a for a, b in zip(ts, ts[1:])))
        say("车速:", Counter((r["speed_kmh"], r["speed_source"]) for r in rows).most_common())
        valid = [r for r in rows if r["steer_valid"]]
        say(f"转向建议有效 {len(valid)}/{len(rows)} 帧", Counter(r["steer_kind"] for r in rows).most_common())
        if valid:
            ang = [r["steer_deg"] for r in valid]
            say(f"  有效角范围 {min(ang):.1f} .. {max(ang):.1f} 度，中位 {statistics.median(ang):.1f}")
        say("  无效原因:", Counter(r["steer_note"] for r in rows if not r["steer_valid"]).most_common())
        say("走廊预测有效:", sum(r["pred_valid"] for r in rows), "| 预测来源:", Counter(r["pred_source"] for r in rows).most_common(),
            "| 运动观测:", Counter(r["motion_status"] for r in rows).most_common())
        conf = [r["pred_conf"] for r in rows if math.isfinite(r["pred_conf"])]
        if conf:
            say(f"预测置信度 中位 {statistics.median(conf):.2f}，最小 {min(conf):.2f}，最大 {max(conf):.2f}")
        say("道路几何有效:", sum(r["road_valid"] for r in rows), "| 路面掩膜占画面 中位",
            statistics.median(r["road_mask_share"] for r in rows), "| 道路置信度 中位",
            statistics.median(r["road_conf"] for r in rows if math.isfinite(r["road_conf"])) if any(math.isfinite(r["road_conf"]) for r in rows) else "无")
        say("走廊建议有效:", sum(r["guidance_valid"] for r in rows), "| 说明:", Counter(r["guidance_note"] for r in rows).most_common(3))
        say("行驶建议:", Counter(r["advisory"] for r in rows).most_common(), "| 原因:",
            Counter(r["advisory_reason"] for r in rows).most_common(3), "| 提示:", Counter(r["tip"] for r in rows).most_common(2))
        say("车辆行驶方式:", Counter(r["drive_mode"] for r in rows).most_common())
        say("  方式原因:", Counter((r["drive_mode"], r["drive_reason"]) for r in rows).most_common(6))
    say("标注图:", saved)
    # 录像复核：VideoSource 能否打开，时长与实际是否一致
    path = meta.get("record_path")
    if path and Path(path).is_file():
        from ruralav.video import VideoSource
        vs = VideoSource(path)
        times_csv = Path(path).with_name(Path(path).stem + "_times.csv")
        with open(times_csv, encoding="utf-8") as f:
            t = [float(x["t_s"]) for x in csv.DictReader(f)]
        real = t[-1] - t[0] + (1 / vs.fps if vs.fps else 0)
        say(f"录像 VideoSource：{vs.width}x{vs.height}，{vs.fps:.3f} 帧/秒，{vs.frame_count} 帧，时长 {vs.duration_s:.2f} 秒；"
            f"CSV {len(t)} 行，真实时长 {real:.2f} 秒，差 {vs.duration_s - real:+.2f} 秒（{(vs.duration_s - real) / real:+.1%}）")
        say("录像帧率来源:", getattr(src, "record_fps_source", ""), "| 写入帧率:", getattr(src, "record_fps", ""),
            "| 提示:", getattr(src, "record_note", "") or "无")
        ok, img = vs.read()[1] is not None, None
        say("录像第一帧可读:", ok)
        vs.cap.release()
    say("最后状态:", statuses[-3:])
    (OUT / f"e2e_summary{TAG}.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
