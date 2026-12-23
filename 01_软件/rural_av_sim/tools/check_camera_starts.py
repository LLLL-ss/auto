"""Audit new-start targets on saved timing traces. No connections, controller polls or vehicle I/O."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from ruralav.config import LIVE_VEHICLE_CONFIG, carla_live_vehicle, load_config
from ruralav.types import (Advisory, FrameResult, PredictionOutput, RoadGeometry, RoadGuidanceOutput,
                           SteeringOutput, TrafficSignal, VehicleTurn)
from ruralav.vehicle.link import START_SIGNAL_HOLD, VehicleLink
from ruralav.vehicle.mapping import MOVING_MODES, target_from_result
from ruralav.vehicle.transport import DryRunTransport


def audit(cfg, rows, log_dir):
    """Keep the test vehicle braked. Assume a visible corridor to isolate the signal veto."""
    now = rows[0]["captured"]
    start = now
    link = VehicleLink(cfg, DryRunTransport(), log_dir=log_dir, clock=lambda: now)
    link.connection = "dry_run"
    link.controller.motion = "braked"
    carla = carla_live_vehicle(link.options)
    output = []
    try:
        for i, row in enumerate(rows):
            now = row["ready"]
            if carla:
                link._consume_reply("STA G=N Y=254 X=200 T=M V=0 SER=SIM UPPER=1 CTRL=NET CARLA=1 NAV=0 LANE=1 "
                                    f"HIT=0 BLOCK=none FRAME={100+i} VTL=14", visible=True)
            frame = FrameResult(
                i, row["captured"]-start, RoadGeometry(), SteeringOutput(),
                advisory=Advisory(row["advice"]), lane_capture_time=row["captured"],
                road_guidance=RoadGuidanceOutput(valid=True, reason="Synthetic corridor for signal audit"),
                steering_wheel_turn=VehicleTurn(valid=True, angle_deg=0., source="steering_wheel_corridor",
                                                measurement_kind="suggested", steering_ratio=15.),
                prediction=PredictionOutput(raw_speed_mps=0. if carla else 10./3.6,
                                            speed_source="carla_telemetry" if carla else "live_operator"),
                signal=TrafficSignal(state=row["light"], raw_state=row["raw"], turning=row["turning"],
                                     observation_age_s=row.get("observation_age_s", 0.)),
            )
            initial = target_from_result(frame, link.options, link.default_ratio)
            link.update(frame)
            output.append((row["captured"], initial.mode, link.target.mode,
                           link.target.mode == "hold" and link._start_signal_pending
                           and link.target.reason == START_SIGNAL_HOLD))
    finally:
        link.close()
    return output


def score(scene, output):
    if scene not in ("light_pairH", "light_pairI", "light_pairJ", "light9"):
        raise ValueError("Expected one of the four latest-frame scenarios")
    truth = ROOT/"outputs/carla_check"/f"guic21b_{scene}"/"lamps.jsonl"
    lamps = [json.loads(line) for line in truth.read_text(encoding="utf8").splitlines() if line.strip()]
    switches = [b["wall"] for a, b in zip(lamps, lamps[1:])
                if a["state"] == "Red" and b["state"] == "Green"]
    if len(switches) != 1:
        raise ValueError("Expected one red-to-green transition")
    red = [row for row in output if row[0] < switches[0]]
    return dict(red_frames=len(red), moving_before_checks=sum(x[1] in MOVING_MODES for x in red),
                held_by_guard=sum(x[3] for x in red),
                moving_after_checks=sum(x[2] in MOVING_MODES for x in red),
                green_window_moving=sum(x[2] in MOVING_MODES for x in output if x[0] >= switches[0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cadence", type=Path, help="Output of compare_camera_cadence.py")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    source = json.loads(args.cadence.read_bytes())["scenes"]
    profiles = {}
    carla = ROOT.parents[1] / "09_模拟软件" / "CARLA"
    for path in (None, LIVE_VEHICLE_CONFIG, carla/"client_lane.yaml",
                 carla/"client_vision.yaml", carla/"client_carla.yaml"):
        cfg = load_config(path)
        cfg["vehicle"]["transport"]["dry_run"] = True
        label = path.name if path else "recording"
        scenes = profiles[label] = {}
        totals = Counter()
        for scene, tests in source.items():
            scenes[scene] = {}
            for name, sample in tests.items():
                with TemporaryDirectory() as folder:
                    outputs = audit(cfg, sample["trace"], folder)
                stats = score(scene, outputs)
                scenes[scene][name] = stats
                totals.update(stats)
        print(label, dict(totals))
    report = dict(method="Isolated braked controller. Assumed valid visual corridor and fresh steering, "
                         "simulated operator speed 10 km/h "
                         "or simulator telemetry zero. No connection, polls or vehicle commands. "
                         "Input traces without observation age assume fresh votes.", profiles=profiles)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
