"""入口。

  python main.py gui [视频] [--config 配置]                 图形界面（播放、逐帧、倍速、导出）
  python main.py live [摄像头编号|视频流地址] [--speed km/h]  实时画面：按摄像头/视频流当前画面分析（上车测试）
  python main.py process 视频... [--start 秒] [--end 秒]    批量处理，导出 CSV 和标注视频
  python main.py info 视频                                  显示相机模型、消失点和后端信息
  python main.py vehicle check|send|demo|run|setup          实验车 / 模拟车接入（AT 协议），见 vehicle --help
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import ruralav  # noqa: F401  （设置环境变量）
from ruralav.config import LIVE_VEHICLE_CONFIG, ConfigError, load_config, with_detector_size


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("ultralytics", "PIL", "matplotlib", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def cmd_process(a) -> int:
    from ruralav.export import export_session

    # One offline export only: preserve the user's camera profile, ranging scale and GUI settings.
    cfg = with_detector_size(load_config(a.config), a.detector_size)
    for v in a.videos:
        t0 = time.time()

        def prog(done, total, fps):
            sys.stdout.write(f"\r{v}: {done}/{total} 帧 ({100 * done / max(total, 1):.1f}%)  {fps:.1f} 帧/秒   ")
            sys.stdout.flush()

        folder, summ = export_session(cfg, v, a.out, a.start, a.end, None if a.video is None else a.video == "on",
                                      progress=prog)
        print(f"\n完成：{folder}（{time.time() - t0:.0f} s）")
        print(json.dumps({k: summ[k] for k in ("frames", "vehicle_turn_valid_ratio", "vehicle_turn_direction_ratio", "vehicle_turn_confidence_mean",
                                                 "throughput_fps")}, ensure_ascii=False))
    return 0


def cmd_info(a) -> int:
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource

    cfg = load_config(a.config)
    src = VideoSource(a.video)
    pipe = Pipeline(cfg, a.video, src.width, src.height)
    print(json.dumps({"fps": src.fps, "frames": src.frame_count, "size": [src.width, src.height],
                      "seek_offset": src.seek_offset, **pipe.describe()}, ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_gui(a) -> int:
    from ruralav.gui.app import run_gui

    return run_gui(a.video, a.config)


def cmd_live(a) -> int:
    from ruralav.gui.app import run_gui
    from ruralav.live import parse_source

    try:
        source = None if a.source is None else parse_source(a.source)
    except ValueError as exc:
        print(f"实时画面来源无效：{exc}", file=sys.stderr)
        return 2
    live = {"source": source, "speed_kmh": a.speed, "name": a.name,
            "width": a.width, "height": a.height, "fourcc": a.fourcc, "backend": a.backend,
            "record": False if a.no_record else None}
    return run_gui(None, a.config or str(LIVE_VEHICLE_CONFIG), live=live,
                   connect_vehicle=a.connect_vehicle, autoplay_live=a.autoplay)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="行车视频车辆转向角度分析软件")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd")
    g = sub.add_parser("gui", help="图形界面")
    g.add_argument("video", nargs="?")
    g.add_argument("--config")
    sub.add_parser('calibration', help='打开实车标定，不启动摄像头或连接车辆')
    pr = sub.add_parser("process", help="批量处理并导出")
    pr.add_argument("videos", nargs="+")
    pr.add_argument("--config")
    pr.add_argument("--detector-size", type=int, choices=(832, 1280),
                    help="通用检测器输入尺寸；1280 用于离线小目标对照，缺省沿用配置，不改变相机标定")
    pr.add_argument("--start", type=float, default=0.0, help="起始时间（秒）")
    pr.add_argument("--end", type=float, default=None, help="结束时间（秒），缺省到视频结尾")
    pr.add_argument("--video", choices=["on", "off"], default=None, help="是否导出标注视频，缺省按配置")
    pr.add_argument("--out", default=None, help="输出目录，缺省按配置 export.out_dir")
    lv = sub.add_parser("live", help="实时画面（摄像头 / 视频流）图形界面，上车测试用")
    lv.add_argument("source", nargs="?", help="摄像头编号（0、1…）或视频流地址（rtsp://…）；缺省沿用上次的选择，没有则为 0")
    lv.add_argument("--config")
    lv.add_argument("--speed", type=float, help="设定车速 km/h（实时画面没有 OSD 车速）；界面里可随时改")
    lv.add_argument("--name", help="车辆/相机名，用于匹配 camera_profiles（如 云E29729）")
    lv.add_argument("--width", type=int)
    lv.add_argument("--height", type=int)
    lv.add_argument("--fourcc", help="摄像头图像格式，如 MJPG")
    lv.add_argument("--backend", choices=["auto", "any", "dshow", "msmf", "ffmpeg", "v4l2", "gstreamer"])
    lv.add_argument("--no-record", action="store_true", help="不录制原始画面")
    lv.add_argument("--connect-vehicle", action="store_true", help="实时画面打开后自动连接当前车辆服务端并查询状态")
    lv.add_argument("--autoplay", action="store_true", help="实时画面加载后立即开始分析")
    inf = sub.add_parser("info", help="显示相机模型与后端信息")
    inf.add_argument("video")
    inf.add_argument("--config")
    from ruralav.vehicle import cli as vehicle_cli

    vehicle_cli.add_parser(sub)
    a = p.parse_args(argv)
    _setup_logging(a.verbose)
    if a.cmd == 'calibration':
        from ruralav.gui.app import run_gui
        return run_gui(None, str(LIVE_VEHICLE_CONFIG), calibration=True)
    if a.cmd is None or a.cmd == "gui":
        if a.cmd is None:
            a.video, a.config = None, None
        return cmd_gui(a)
    try:
        return {"process": cmd_process, "info": cmd_info, "live": cmd_live, "vehicle": vehicle_cli.run}[a.cmd](a)
    except ConfigError as exc:
        # 配置写错不是程序出错：说明原因即可，不打印调用栈。
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()      # the front-end process, when the app is frozen
    sys.exit(main())
