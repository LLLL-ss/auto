"""命令行的车辆接入：链路检查、人工指令、协议时序演示、无界面边分析边输出、保存接入设置。

  python main.py vehicle check                         发 AT+STA 检查链路并读取回传
  python main.py vehicle send D249 TL5 STA             逐条发送人工指令（换挡指令自动保持间隔）
  python main.py vehicle demo                          按协议时序走一遍起步、转向、减速、停车、挂空挡
  python main.py vehicle run 视频 [--start 秒 --end 秒]  按录像时间演练并记录指令，不向车辆发送
  python main.py vehicle setup --transport http_relay --host 127.0.0.1 --port 8080 --live   保存接入设置

链路选项对各子命令通用；不带 --live 时沿用配置（默认演练，不向网络发送）。
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime

from .. import config as settings
from ..config import load_config, resolve_path, save_vehicle_settings, validate_vehicle
from . import protocol
from .controller import DriveTarget, VehicleController
from .link import CONNECTION_TEXT, USABLE, VehicleLink
from .simulator import SimulatedVehicle
from .transport import KINDS, create_transport, describe_link, estop_repeat, wait_reply

DEMO = ((4.0, "cruise", 0.), (2.5, "cruise", 3.), (2.5, "cruise", -3.), (2.0, "slow", 0.), (1.5, "hold", None))


def add_parser(subparsers) -> None:
    p = subparsers.add_parser("vehicle", help="实验车 / 模拟车接入（AT 协议）",
                              description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = p.add_subparsers(dest="action", required=True)
    for name, text in (("check", "检查链路"), ("send", "发送人工指令"), ("demo", "协议时序演示"),
                       ("run", "边分析录像边演练指令，不向车辆发送"), ("setup", "保存接入设置")):
        s = actions.add_parser(name, help=text)
        s.add_argument("--config")
        s.add_argument("--transport", choices=KINDS, help="发送方式")
        s.add_argument("--host")
        s.add_argument("--port", type=int)
        s.add_argument("--auto-id", help="http_relay：车辆在中继里的编号")
        mode = s.add_mutually_exclusive_group()
        mode.add_argument("--live", action="store_true", help="实际向网络发送")
        mode.add_argument("--dry-run", action="store_true", help="只演练和记录，不发送")
        if name == "send":
            s.add_argument("commands", nargs="+", help="指令，可省略 AT+，如 D249 TL5 STA")
        elif name == "run":
            s.add_argument("video")
            s.add_argument("--start", type=float, default=0., help="起始时间（秒）")
            s.add_argument("--end", type=float, default=None, help="结束时间（秒），缺省到视频结尾")
        elif name == "setup":
            s.add_argument("--show-panel", choices=("on", "off"), help="启动软件时是否显示车辆接入面板")


def _link_overrides(a) -> dict:
    link = {key: value for key, value in (("kind", a.transport), ("host", a.host), ("port", a.port)) if value is not None}
    if a.auto_id is not None:
        link["auto_id"] = int(a.auto_id) if a.auto_id.isdigit() else a.auto_id
    if a.live or a.dry_run:
        link["dry_run"] = not a.live
    return link


def _config(a) -> dict:
    cfg = load_config(a.config)
    cfg["vehicle"]["transport"].update(_link_overrides(a))
    if a.action == 'run':
        # File timestamps can never establish fresh physical observations.
        if a.live:
            raise settings.ConfigError('录像只能演练指令。请用 live 打开实时摄像头并确认对应车辆。')
        cfg['vehicle']['transport']['dry_run'] = True
    validate_vehicle(cfg)
    return cfg


def _stamp() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def _send(transport, command, checker: SimulatedVehicle | None = None) -> bool:
    result = transport.send(command)
    if checker is not None:
        checker.handle(command.text, time.monotonic())
    tail = "" if result.ok else f"  失败：{result.error}"
    print(f"{_stamp()}  {command.text:10s} {command.label}{tail}", flush=True)
    return result.ok


def _report(checker: SimulatedVehicle) -> None:
    print(f"协议自检（按协议文档核对本次发出的 {len(checker.received)} 条指令）："
          f"{len(checker.violations)} 项违规，{len(checker.warnings)} 项提醒")
    for line in checker.violations + checker.warnings:
        print("  " + line)


def cmd_check(a) -> int:
    cfg = _config(a)
    link = cfg["vehicle"]["transport"]
    transport = create_transport(link)
    print(describe_link(link))
    try:
        ok = _send(transport, protocol.STATUS)
        if not ok:
            return 2
        if transport.kind == "dry_run":
            print("演练模式：没有向网络发送。加 --live 实际检查链路。")
            return 0
        reply = wait_reply(transport, float(link["return_delay_s"]))
        print(f"车辆回传：{reply}" if reply else "没有收到车辆回传。" +
              ("" if transport.confirms_delivery else "UDP 没有送达确认，无法据此判断车辆是否收到。"))
        return 0
    finally:
        transport.close()


def cmd_send(a) -> int:
    cfg = _config(a)
    link = cfg["vehicle"]["transport"]
    active_min = (cfg['vehicle']['throttle']['active_min'] if cfg['vehicle'].get('carla_navigation')
                  else protocol.THROTTLE_ACTIVE_MIN)
    commands = [protocol.raw(text, active_min=active_min) for text in a.commands]
    transport = create_transport(link)
    interval = max(float(cfg["vehicle"]["timing"]["gear_interval_s"]), protocol.GEAR_INTERVAL_S)
    pause = float(cfg["vehicle"]["timing"]["command_interval_s"])
    print(describe_link(link))
    last_gear = None
    try:
        for i, command in enumerate(commands):
            if i:
                time.sleep(pause)
            if command.kind == "gear":
                if last_gear is not None:
                    time.sleep(max(0., interval - (time.monotonic() - last_gear)))
                last_gear = time.monotonic()
            if not _send(transport, command):
                return 2
        if any(c.kind == "status" for c in commands) and transport.kind != "dry_run":
            reply = wait_reply(transport, float(link["return_delay_s"]))
            print(f"车辆回传：{reply}" if reply else "没有收到车辆回传。")
        return 0
    finally:
        transport.close()


def cmd_demo(a) -> int:
    """状态机按固定脚本走一遍；指令同时交给协议模拟器核对时序和取值。"""
    cfg = _config(a)
    link = cfg["vehicle"]["transport"]
    # 演示只展示行驶指令的时序，也不读取回传：不发定时的 AT+STA。
    cfg["vehicle"]["timing"]["status_interval_s"] = 0.
    controller, transport, checker = VehicleController(cfg["vehicle"]), create_transport(link), SimulatedVehicle()
    print(describe_link(link))
    print("脚本：直行 → 向左 3 → 向右 3 → 减速 → 刹车等待 → 停车挂空挡")
    ok, finished = True, False
    try:
        controller.engage(time.monotonic())
        schedule, end = [], time.monotonic() + 1.
        for duration, mode, units in DEMO:
            schedule.append((end, end + duration, mode, units))
            end += duration
        parked = False
        while ok:
            now = time.monotonic()
            segment = next((s for s in schedule if s[0] <= now < s[1]), None)
            if segment is not None:
                controller.set_target(DriveTarget(segment[2], segment[3], "演示"), now)
            elif now >= end and not parked:
                controller.disengage(now)
                parked = True
            elif parked and not controller.busy:
                break
            command = controller.poll(now)
            if command is None:
                time.sleep(.01)
                continue
            ok = _send(transport, command, checker)
            if ok:
                controller.sent(time.monotonic())
        finished = ok
        if ok:
            _report(checker)
        return 0 if ok and not checker.violations else 2
    except KeyboardInterrupt:
        return 130
    finally:
        # 没有走完停车挂空挡（Ctrl+C、发送失败、意外错误）而行驶指令已经发出过：车辆可能还在走，发急刹
        # （UDP 没有送达确认，连发几条，与界面的急停相同）。
        if not finished and controller.commanded:
            print("演示没有走完：发送急刹", flush=True)
            for attempt in range(estop_repeat(cfg["vehicle"], transport)):
                if attempt:
                    time.sleep(controller.command_interval)
                _send(transport, protocol.EMERGENCY_STOP)
        transport.close()


def cmd_run(a) -> int:
    from ..pipeline import Pipeline
    from ..video import VideoSource, frame_range

    cfg = _config(a)
    src = VideoSource(a.video)
    pipe = Pipeline(cfg, a.video, src.width, src.height, front_process=True)
    link = VehicleLink(cfg, log_dir=resolve_path(cfg["vehicle"]["log"]["dir"]))
    print(describe_link(cfg["vehicle"]["transport"]))
    shown = 0

    def show_events() -> dict:
        nonlocal shown
        state = link.snapshot()
        fresh = min(state["event_total"] - shown, len(state["events"]))
        for stamp, kind, command, label, detail in state["events"][len(state["events"]) - fresh:] if fresh else ():
            print("  ".join(part for part in (stamp, f"{kind:4s}", command, label, detail) if part), flush=True)
        shown = state["event_total"]
        return state

    try:
        link.connect()
        deadline = time.monotonic() + float(cfg["vehicle"]["transport"]["timeout_s"]) + 2.
        while link.snapshot()["connection"] == "checking" and time.monotonic() < deadline:
            time.sleep(.05)
        state = show_events()
        if state["connection"] not in USABLE:
            print(f"链路不可用：{CONNECTION_TEXT[state['connection']]} {state['error']}")
            return 2
        first, last = frame_range(src, max(0., a.start), a.end)
        recorded = getattr(src, "recorded_times", None) is not None
        if recorded and first >= last:
            print("指定时间范围内没有录制帧")
            return 0
        src.seek(first)
        link.set_auto(True)
        wall0, printed, ahead = None, -1., None
        while True:
            idx, image = ahead if ahead is not None else src.read()
            ahead = None
            if image is None or idx >= last:
                break
            # Decode the next frame first so the front-end process can work on it meanwhile (as in export).
            lookahead = None
            if idx + 1 < last:
                ahead = src.read()
                if ahead[1] is not None:
                    lookahead = (ahead[0], src.time_of(ahead[0]), ahead[1])
                else:
                    ahead = None
            t = src.time_of(idx)
            result = (pipe.process(idx, t, image, lookahead) if lookahead is not None
                      else pipe.process(idx, t, image))
            if recorded:
                # Wait before publishing the next dry-run observation. Never give a
                # file a live capture stamp or rush to catch up after a slow frame.
                if wall0 is not None:
                    deadline = wall0 + t
                    while (remaining := deadline - time.monotonic()) > 0.:
                        time.sleep(min(remaining, .25))
                wall0 = time.monotonic() - t
            link.update(result)
            state = show_events()
            if t - printed >= 1.:
                printed = t
                print(f"          视频 {t:7.2f} s  {state['reason'] or '—'} → {state['mode_text']}  {state['note']}",
                      flush=True)
            if state["connection"] not in USABLE:
                print(f"链路中断：{state['error']}")
                return 2
            if recorded:
                continue
            # 按视频时间实时进行（从首帧处理完算起）；处理慢于实时就不等待。
            if wall0 is None:
                wall0 = time.monotonic() - (t - first / src.fps)
            time.sleep(max(0., (t - first / src.fps) - (time.monotonic() - wall0)))
        return 0
    except KeyboardInterrupt:
        print("已中断：停车并挂空挡")
        return 130
    finally:
        link.close()
        state = show_events()
        print(f"已发 {state['sent']} 条，失败 {state['failed']} 条" +
              (f"；记录：{state['log_path']}" if state["log_path"] else ""))
        if hasattr(pipe, "close"):
            pipe.close()
        src.close()


def cmd_setup(a) -> int:
    values = {}
    if _link_overrides(a):
        values["transport"] = _link_overrides(a)
    if a.show_panel:
        values["enabled"] = a.show_panel == "on"
    if not values:
        raise ValueError("没有给出要保存的设置；见 python main.py vehicle setup --help")
    save_vehicle_settings(values, a.config)
    cfg = load_config(a.config)
    print(f"已保存到 {settings.vehicle_settings_path_for_config(a.config)}")
    print(describe_link(cfg["vehicle"]["transport"]))
    print(f"启动时显示车辆接入面板：{'是' if cfg['vehicle']['enabled'] else '否'}")
    return 0


def run(a) -> int:
    try:
        return {"check": cmd_check, "send": cmd_send, "demo": cmd_demo, "run": cmd_run, "setup": cmd_setup}[a.action](a)
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
