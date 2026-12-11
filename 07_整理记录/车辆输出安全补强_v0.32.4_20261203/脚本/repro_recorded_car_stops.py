"""The car in the recording comes to a stop: how long does the software keep the connected vehicle under throttle?

Every stop in the four recordings is taken from the speed read off the picture (outputs/osd/*_osd.csv, two
readings a second, whole km/h): a stop begins with the first reading of 0 km/h and ends with the next reading
above 0. For each one the real recognition pipeline processes the frames from 6 s before the stop to 9 s
after it, or to 4 s after the car moves again, or to the beginning of the next stop, whichever comes first.
Each frame result goes through the project's own mapping (vehicle.mapping.target_from_result) into the
project's command state machine (VehicleController), exactly as VehicleLink.update() does.

Nothing is sent anywhere and no thread or socket is involved: the state machine runs on a virtual clock that
follows the video time (playback at 1x), polled every 10 ms, and every command it issues is taken as sent.
The result therefore does not depend on how fast this computer processes the frames.

Counted per stop, from its first frame at 0 km/h to the end of its window: the frames on which the picture
reads 0 km/h, and those of them on which the vehicle is under throttle according to the commands issued
(started with AT+C200 and the throttle not released).

    python repro_recorded_car_stops.py [output.json]
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[3] / "01_软件" / "rural_av_sim"
VIDEOS = APP.parents[1] / "02_原始数据" / "行车录像"
sys.path.insert(0, str(APP))

import ruralav  # noqa: E402
from ruralav.config import load_config  # noqa: E402
from ruralav.pipeline import Pipeline  # noqa: E402
from ruralav.vehicle.controller import VehicleController  # noqa: E402
from ruralav.vehicle.mapping import target_from_result  # noqa: E402
from ruralav.video import VideoSource  # noqa: E402

NAMES = ("云E29415_1", "云E29415_2", "云E29729_1", "云E29729_2")
BEFORE_S, AFTER_S, MOVING_AGAIN_S, STEP = 6., 9., 4., .01
DRIVING = ("cruise", "slow")


def stops(name: str) -> list[tuple[float, float]]:
    """(time of the first 0 km/h reading, time of the next reading above 0) for every stop."""
    out, start, last = [], None, None
    with open(APP / "outputs" / "osd" / f"{name}_osd.csv", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            try:
                t, kmh = float(row["t_s"]), float(row["speed_kmh"])
            except (KeyError, TypeError, ValueError):
                continue
            if kmh == 0 and start is None:
                start = t
            elif kmh != 0 and start is not None:
                out.append((start, t))
                start = None
            last = t
    if start is not None:
        out.append((start, last))
    return out


def under_throttle(c: VehicleController) -> bool:
    return c.motion == "rolling" and c.throttle is not None and c.throttle < c.released


def window(pipe, src, cfg, ratio, begin_s: float, end_s: float) -> dict:
    """Process one window and run the state machine over it. Times in the result are video seconds."""
    controller = VehicleController(cfg["vehicle"])
    first = max(0, int(round(begin_s * src.fps)))
    last = min(src.frame_count, int(round(end_s * src.fps)))
    pipe.reset()
    src.seek(first)
    clock, t0 = 0., None
    rows, commands = [], []
    for _ in range(first, last):
        idx, image = src.read()
        if image is None:
            break
        t = src.time_of(idx)
        result = pipe.process(idx, t, image)
        target = target_from_result(result, cfg["vehicle"], ratio)
        speed, _ = pipe.speed.observed_at(t)
        if t0 is None:
            t0 = t
            controller.engage(0.)
        clock = max(clock, t - t0)
        controller.set_target(target, clock)
        frame_end = t - t0 + 1. / src.fps
        while clock < frame_end - 1e-9:
            command = controller.poll(clock)
            if command is not None:
                controller.sent(clock)
                if command.kind != "status":
                    commands.append([round(t0 + clock, 2), idx, command.text])
            clock = round(clock + STEP, 6)
        rows.append({
            "frame": idx, "t": round(t, 4), "kmh": round(speed * 3.6, 1) if math.isfinite(speed) else None,
            "advice": result.advisory.state, "mode": target.mode, "reason": target.reason,
            "steering": target.steer_units is not None, "throttle_on": under_throttle(controller),
            "motion": controller.motion, "throttle": controller.throttle, "note": controller.note})
    return {"rows": rows, "commands": commands}


def summarize(name: str, begin: float, end: float, run: dict) -> dict:
    """Only the frames from the beginning of this stop on are counted; the lead-in is there to get the vehicle rolling."""
    before = [r for r in run["rows"] if r["t"] < begin - 1e-6]
    rows = [r for r in run["rows"] if r["t"] >= begin - 1e-6]
    stopped = [r for r in rows if r["kmh"] == 0]
    driven = [r for r in stopped if r["throttle_on"]]
    released = next((t for t, _, text in run["commands"] if t >= begin - 1e-6 and text == "AT+Y254"), None)
    braked = next((t for t, _, text in run["commands"] if t >= begin - 1e-6 and text.startswith("AT+X")), None)
    return {
        "recording": name, "stop_begins_s": round(begin, 2), "car_moves_again_s": round(end, 2),
        "window_frames": [run["rows"][0]["frame"], run["rows"][-1]["frame"]] if run["rows"] else None,
        "vehicle_under_throttle_when_the_car_stopped": bool(before and before[-1]["throttle_on"]),
        "frames_at_0_kmh": len(stopped),
        "at_0_kmh_and_told_to_drive": sum(r["mode"] in DRIVING for r in stopped),
        "at_0_kmh_told_to_drive_with_steering": sum(r["mode"] in DRIVING and r["steering"] for r in stopped),
        "at_0_kmh_under_throttle": len(driven),
        "under_throttle_until_s_after_stop": round(max(r["t"] for r in driven) - begin + 1. / 16, 2) if driven else 0.,
        "throttle_released_s_after_stop": None if released is None else round(released - begin, 2),
        "brake_s_after_stop": None if braked is None else round(braked - begin, 2),
        "advice_at_0_kmh": {a: sum(r["advice"] == a for r in stopped) for a in sorted({r["advice"] for r in stopped})},
        "commands_from_the_stop_on": [f"{t - begin:+.2f}s {text}" for t, _, text in run["commands"] if t >= begin - .5],
        "frames": run["rows"],
    }


def main() -> None:
    out = []
    for name in NAMES:
        episodes = stops(name)
        if not episodes:
            print(f"{name}: no reading of 0 km/h in this recording", flush=True)
            continue
        video = VIDEOS / f"{name}.mp4"
        cfg = load_config(None)
        ratio = float(cfg["steering_wheel"].get("steering_ratio") or 15.)
        src = VideoSource(video)
        pipe = Pipeline(cfg, video, src.width, src.height)
        try:
            for i, (begin, end) in enumerate(episodes):
                following = episodes[i + 1][0] if i + 1 < len(episodes) else math.inf
                run = window(pipe, src, cfg, ratio, begin - BEFORE_S, min(begin + AFTER_S, end + MOVING_AGAIN_S, following))
                row = summarize(name, begin, end, run)
                out.append(row)
                print(f"{name}  stop at {begin:7.2f} s ({end - begin:5.1f} s long): vehicle "
                      f"{'under throttle' if row['vehicle_under_throttle_when_the_car_stopped'] else 'not rolling   '} "
                      f"when it began; {row['frames_at_0_kmh']:3d} frames at 0 km/h, told to drive on "
                      f"{row['at_0_kmh_and_told_to_drive']:3d} (with a steering suggestion on "
                      f"{row['at_0_kmh_told_to_drive_with_steering']:3d}), vehicle under throttle on "
                      f"{row['at_0_kmh_under_throttle']:3d}, until {row['under_throttle_until_s_after_stop']:.2f} s "
                      f"after the stop began", flush=True)
        finally:
            pipe.close()
            src.close()
    driven = [r for r in out if r["at_0_kmh_under_throttle"]]
    print(f"ruralav {ruralav.__version__}: {len(out)} stops; the vehicle was under throttle while the picture read "
          f"0 km/h in {len(driven)} of them, on {sum(r['at_0_kmh_under_throttle'] for r in out)} of "
          f"{sum(r['frames_at_0_kmh'] for r in out)} frames; longest: "
          f"{max((r['under_throttle_until_s_after_stop'] for r in out), default=0.):.2f} s after the stop began")
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps({"version": ruralav.__version__, "stops": out}, ensure_ascii=False),
                                     encoding="utf-8")


if __name__ == "__main__":
    main()
