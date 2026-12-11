"""真实识别流程里的短段核对：在录像的一段上运行 `vehicle run`（演练模式），从外面记下每一帧交给车辆的转向目标。

  python pipeline_check.py --out ../复现输出/pipeline_check/after [--video 29415_2] [--start 220] [--end 268]
                           [--app tree/base/01_软件/rural_av_sim] [--set section.key=value ...]

运行的就是 ruralav.vehicle.cli.cmd_run，与 `python main.py vehicle run 视频 --start S --end E --dry-run` 相同：识别
流程逐帧分析录像，车辆链路和指令状态机按视频时间实时输出（识别慢于实时就不等），不向网络发送。只在外面加了两处，
代码路径不变：
  - 配置照常读取（含界面里保存的接入设置），再加上 --set 的取值，指令记录目录改为 --out；
  - 包住 VehicleLink.update：每一帧在它之后记下显示的建议角 angle_deg、滤波目标 filter_target_deg、来源与有效性、
    转向比、行驶建议，以及链路交给指令状态机的行驶方式和转向目标（link.target）。
--app 指向另一份源码（如修改前备份解压出的 tree/base）时，配置文件和模型仍取本项目的（RURALAV_RESOURCE_DIR）；
那份源码不认识的配置项不起作用（v0.32.5 不认识 vehicle.steering.angle、center_band_units，其余取值与它自己的相同）。

输出在 --out：frames.csv（逐帧）、vehicle_*.csv（链路自己的指令记录）、check.txt（下面的核对，同时打印）：
  - 每一帧的转向目标与两种独立换算比较：按滤波目标（没有滤波目标时取显示角）、按显示角，都是 角 / 转向比
    × units_per_front_wheel_deg（invert 时取负）。源码的 vehicle/mapping.py 读滤波目标、配置为 filtered 时应与
    前者逐帧相同，否则应与后者相同；
  - 指令记录里发出的每一条（含定时的 AT+STA）按发出时刻交给协议模拟车辆核对；转向每条的变化量与间隔；
  - 识别是否跟得上实时，两帧之间超过看门狗时间（timing.watchdog_s）的停顿，以及看门狗因此刹车的次数。
退出码 0：cmd_run 正常结束，协议核对没有违规，没有发送失败，转向目标与应有的换算逐帧相同。
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
APP = PROJECT / "01_软件" / "rural_av_sim"
VIDEOS = PROJECT / "02_原始数据" / "行车录像"
COLUMNS = ("frame", "t", "wall_s", "valid", "kind", "angle_deg", "filter_target_deg", "ratio", "advisory", "mode",
           "steer_target_units", "expected_filtered", "expected_shown")
NAMES = {"expected_filtered": "滤波目标", "expected_shown": "显示角"}


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def level(text: str):
    """The steering level a command asks for, left positive; None for the other commands."""
    if text == "AT+TM":
        return 0
    if text.startswith("AT+TL"):
        return int(text[5:])
    if text.startswith("AT+TR"):
        return -int(text[5:])
    return None


def spread(values, digits=3) -> str:
    values = sorted(values)
    if not values:
        return "—"
    pick = lambda q: values[min(len(values) - 1, int(round(q * (len(values) - 1))))]  # noqa: E731
    return f"中位 {pick(.5):.{digits}f}，90% {pick(.9):.{digits}f}，最大 {values[-1]:.{digits}f}"


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--video", default="29415_2")
    a.add_argument("--start", type=float, default=220.)
    a.add_argument("--end", type=float, default=268.)
    a.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE")
    args = a.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    app_dir = args.app.resolve()
    if app_dir != APP.resolve():
        os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(app_dir))
    os.chdir(app_dir)

    import yaml
    import ruralav
    from ruralav import config as resource
    from ruralav.vehicle import cli, mapping
    from ruralav.vehicle.link import VehicleLink
    from ruralav.vehicle.simulator import SimulatedVehicle

    sets = []
    for item in args.set:
        dotted, value = item.split("=", 1)
        sets.append((dotted.split("."), yaml.safe_load(value)))
    load = cli.load_config

    def configured(path=None, overrides=None):
        cfg = load(path, overrides)
        for keys, value in sets:
            section = cfg["vehicle"]
            for key in keys[:-1]:
                section = section[key]
            section[keys[-1]] = value
        cfg["vehicle"]["log"]["dir"] = str(out)
        return cfg

    cli.load_config = configured
    rows, links = [], []
    update = VehicleLink.update
    wall0 = time.monotonic()

    def observed(self, result, live=True):
        update(self, result, live)
        if not links:
            links.append(self)
        turn = getattr(result, "steering_wheel_turn", None)
        steering = self.options["steering"]
        gain = float(steering["units_per_front_wheel_deg"]) * (-1. if steering.get("invert") else 1.)
        angle = getattr(turn, "angle_deg", math.nan)
        angle = float(angle) if finite(angle) else math.nan
        filt = getattr(turn, "filter_target_deg", math.nan)
        filt = float(filt) if finite(filt) else math.nan
        ratio = getattr(turn, "steering_ratio", math.nan)
        ratio = float(ratio) if finite(ratio) and ratio > 0 else self.default_ratio
        target = self.target
        rows.append(dict(frame=result.frame_idx, t=float(result.t_s), wall_s=time.monotonic() - wall0,
                         valid=bool(getattr(turn, "valid", False)), kind=getattr(turn, "measurement_kind", ""),
                         angle_deg=angle, filter_target_deg=filt, ratio=ratio, advisory=result.advisory.state,
                         mode=target.mode, steer_target_units=target.steer_units,
                         expected_filtered=(filt if finite(filt) else angle) / ratio * gain,
                         expected_shown=angle / ratio * gain))

    VehicleLink.update = observed
    video = next(p for p in sorted(VIDEOS.glob("*.mp4")) if args.video in p.stem)
    head = (f"ruralav {ruralav.__version__} | code {Path(ruralav.__file__).parent} | 配置与模型 "
            f"{getattr(resource, 'PROJECT_ROOT', '?')} | {video.name} {args.start:g}–{args.end:g} s | "
            f"--set {' '.join(args.set) or '—'}")
    print(head, flush=True)
    code = cli.cmd_run(argparse.Namespace(config=None, transport=None, host=None, port=None, auto_id=None,
                                          live=False, dry_run=True, video=str(video), start=args.start, end=args.end))
    print(f"cmd_run returned {code}", flush=True)
    if not rows or not links:
        (out / "check.txt").write_text(f"{head}\ncmd_run 返回 {code}，没有收到画面结果\n", "utf-8")
        return 1

    with (out / "frames.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: "" if r[k] is None else (f"{r[k]:.6f}" if isinstance(r[k], float) else r[k])
                             for k in COLUMNS})

    link = links[0]
    steering = link.options["steering"]
    reads_filter = "filter_target_deg" in Path(mapping.__file__).read_text("utf-8")
    expected = ("expected_filtered" if reads_filter and steering.get("angle", "filtered") == "filtered"
                else "expected_shown")
    accept = set(steering.get("accept", ["suggested"]))
    targeted = [r for r in rows if r["steer_target_units"] is not None]
    match = {}
    for key in NAMES:
        gaps = [abs(r["steer_target_units"] - r[key]) for r in targeted]
        match[key] = (sum(g <= 1e-9 for g in gaps), max(gaps, default=0.))
    untargeted = [r for r in rows if r["valid"] and r["kind"] in accept and finite(r["angle_deg"])
                  and r["steer_target_units"] is None]
    lag = [(r["wall_s"] - rows[0]["wall_s"]) - (r["t"] - rows[0]["t"]) for r in rows]
    wall = rows[-1]["wall_s"] - rows[0]["wall_s"]
    span = rows[-1]["t"] - rows[0]["t"]
    watchdog = float(link.options["timing"]["watchdog_s"])
    stalls = [(rows[i]["t"], rows[i]["wall_s"] - rows[i - 1]["wall_s"]) for i in range(1, len(rows))
              if rows[i]["wall_s"] - rows[i - 1]["wall_s"] > watchdog]
    lines = [head, f"cmd_run 返回 {code}",
             f"vehicle.steering 配置：angle = {steering.get('angle', '（没有这一项）')}，center_band_units = "
             f"{steering.get('center_band_units', '（没有这一项）')}；这份源码的 vehicle/mapping.py "
             + ("读滤波目标" if reads_filter else "不读滤波目标，angle 不起作用")
             + f" → 转向目标应按{NAMES[expected]}换算",
             f"帧：{len(rows)}（{rows[0]['frame']}..{rows[-1]['frame']}，视频 {rows[0]['t']:.2f}–{rows[-1]['t']:.2f} s），"
             f"有转向目标 {len(targeted)}，其中带滤波目标 {sum(finite(r['filter_target_deg']) for r in targeted)}；"
             f"有建议角却没有转向目标 {len(untargeted)}",
             *(f"转向目标与按{NAMES[key]}换算相比：{n} / {len(targeted)} 帧相同，最大差 {m:.2e} 单位"
               + ("（应逐帧相同）" if key == expected else "") for key, (n, m) in match.items()),
             "滤波目标与显示角换算后之差（单位）："
             + spread([abs(r["expected_filtered"] - r["expected_shown"]) for r in targeted]),
             f"识别与实时：视频 {span:.1f} s 用了 {wall:.1f} s，每秒处理 {(len(rows) - 1) / wall:.1f} 帧（录像每秒 "
             f"{(len(rows) - 1) / span:.1f} 帧）；每帧处理完时比视频时间晚（s）{spread(lag)}",
             f"两帧之间超过看门狗时间 {watchdog:g} s 的停顿：{len(stalls)} 次"
             + ("（" + "，".join(f"视频 {t:.2f} s 这一帧之前停了 {g:.2f} s" for t, g in stalls) + "）" if stalls else "")]

    log = Path(link.log_path) if link.log_path else max(out.glob("vehicle_*.csv"), key=lambda p: p.stat().st_mtime)
    with log.open(encoding="utf-8-sig") as stream:
        events = list(csv.DictReader(stream))
    sent = [(float(e["elapsed_s"]), e["command"], e["video_t_s"]) for e in events if e["event"] == "TX" and e["command"]]
    errors = [e for e in events if e["event"] == "ERR"]
    timeouts = [e for e in events if e["event"] == "TX" and e["command"] == "AT+X200"
                and "超时" in e.get("controller_note", "")]
    checker = SimulatedVehicle()
    for elapsed, text, _ in sent:
        checker.handle(text, elapsed)
    steer = [(elapsed, text, video_t) for elapsed, text, video_t in sent if level(text) is not None]
    steps = [abs(level(y[1]) - level(x[1])) for x, y in zip(steer, steer[1:])]
    gaps = [y[0] - x[0] for x, y in zip(steer, steer[1:])]
    counts = Counter(text[:5] if text.startswith(("AT+TL", "AT+TR", "AT+Y")) else text for _, text, _ in sent)
    start = next((i for i, (_, text, _) in enumerate(sent) if text == "AT+C200"), len(sent) - 1)
    lines += [f"指令记录：{log.name}；发出 {len(sent)} 条（其中定时查询 AT+STA {counts['AT+STA']} 条），失败 {len(errors)} 条",
              f"协议核对（按协议文档逐条核对发出的指令和时刻）：{len(checker.violations)} 项违规，"
              f"{len(checker.warnings)} 项提醒", *("  " + x for x in checker.violations + checker.warnings),
              "各类指令：" + "，".join(f"{k} {v}" for k, v in sorted(counts.items())),
              f"看门狗刹车（画面结果超时：松油门并刹车）：{len(timeouts)} 次"
              + ("，刹车时链路手里最新一帧的视频时间 " + "、".join(f"{e['video_t_s']} s" for e in timeouts)
                 if timeouts else ""),
              f"转向指令 {len(steer)} 条：相邻两条相差最多 {max(steps, default=0)} 个单位，"
              f"间隔最短 {min(gaps, default=math.nan):.3f} s",
              "开始（视频时间 s 与指令，到第一条 AT+C200）："
              + "  ".join(f"{v} {t[3:]}" for _, t, v in sent[:start + 1] if t != "AT+STA"),
              "结束（最后 6 条，定时查询除外）：" + "  ".join(f"{v} {t[3:]}" for _, t, v in
                                                    [s for s in sent if s[1] != "AT+STA"][-6:]),
              "转向指令（视频时间 s 与指令）："]
    for i in range(0, len(steer), 10):
        lines.append("  " + "  ".join(f"{v} {t[3:]}" for _, t, v in steer[i:i + 10]))
    n, m = match[expected]
    ok = code == 0 and not checker.violations and not errors and n == len(targeted) and m <= 1e-9
    lines.append("核对：通过" if ok else "核对：没有通过")
    (out / "check.txt").write_text("\n".join(lines) + "\n", "utf-8")
    print("\n".join(lines), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
