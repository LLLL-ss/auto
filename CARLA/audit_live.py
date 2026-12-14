"""Read-only Town10HD audit. Run with CARLA's Python: audit_live.py 05 06 07."""
import argparse
import csv
import json
import math
import os
import re
import sys
from collections import Counter
from itertools import groupby, pairwise
from pathlib import Path

from acceptance import BASE

root = Path(os.environ.get('RURALAV_CARLA_ROOT', 'E:/CARLA_0.9.16'))
sys.path.insert(0, str(root / 'PythonAPI/site-packages'))
import carla

STOP_KMH = 0.1
RESUME_KMH = 1.0
MIN_STOP_S = 1.0


def segment(waypoint):
    return waypoint.road_id, waypoint.section_id, waypoint.lane_id


def check_gap(road_map, pos, frame):
    projected = road_map.get_waypoint(pos)
    candidates = []
    if projected:
        for lane in (projected, projected.get_left_lane(), projected.get_right_lane()):
            if not lane or lane.lane_type != carla.LaneType.Driving:
                continue
            distance = pos.distance_2d(lane.transform.location)
            half_width = lane.lane_width / 2
            candidates.append(dict(segment=segment(lane), distance_m=round(distance, 5),
                                   half_width_m=round(half_width, 5), inside=distance <= half_width))
    return dict(frame=frame, x=pos.x, y=pos.y, lanes=candidates,
                inside_any=any(item["inside"] for item in candidates))


def coverage(rows, road_map, expected):
    observed = set()
    gaps = []
    mismatches = 0
    distance = 0.0
    previous = None
    for row in rows:
        pos = carla.Location(x=float(row["x_m"]), y=float(row["y_m"]), z=float(row["z_m"]))
        if previous is not None:
            distance += math.hypot(pos.x - previous.x, pos.y - previous.y)
        previous = pos
        waypoint = road_map.get_waypoint(pos, project_to_road=False)
        if waypoint is None:
            gaps.append(check_gap(road_map, pos, int(row["frame"])))
            continue
        key = segment(waypoint)
        recorded = tuple(int(row[k]) for k in ("road_id", "section_id", "lane_id"))
        if key != recorded or waypoint.is_junction != (row["is_junction"] == "True"):
            mismatches += 1
        if not waypoint.is_junction:
            observed.add(key)
    return dict(
        distance_2d_m=round(distance, 2),
        visited_road_count=len({key[0] for key in observed}),
        covered=len(observed & expected), expected=len(expected),
        server_count=max(int(r["road_segments"]) for r in rows),
        visited=sorted(observed), missing=sorted(expected - observed),
        extra=sorted(observed - expected), id_mismatches=mismatches,
        reported_off_road=sum(r["on_road"] == "False" for r in rows),
        null_waypoints=len(gaps), outside_after_recheck=sum(not g["inside_any"] for g in gaps),
        rechecks=gaps,
    )


def stop_summary(rows, parked):
    """Use wall seconds. Include light braking just before the vehicle stops."""
    speeds = [float(r["speed_kmh"]) for r in rows]
    times = [float(r["wall_time"]) for r in rows]
    first_move = next((i for i, speed in enumerate(speeds) if speed > RESUME_KMH), None)
    events = []
    longest = 0.0
    if first_move is not None:
        start = None
        for i in range(first_move, len(rows) + 1):
            at_end = i == len(rows)
            if start is None:
                if not at_end and speeds[i] < STOP_KMH:
                    start = i
                continue
            if not at_end and speeds[i] < STOP_KMH:
                continue
            if at_end and parked:
                break
            duration = times[i - 1] - times[start]
            longest = max(longest, duration)
            if duration >= MIN_STOP_S:
                blocks = [r["block"] for r in rows[start:i]]
                # A light can clear while the GUI's brake hold is still active.
                before = []
                for j in range(start - 1, first_move - 1, -1):
                    if times[start] - times[j] > 1 or speeds[j] < STOP_KMH:
                        break
                    if float(rows[j]["brake"]) > 0 and rows[j]["block"] in ("red", "yellow"):
                        before.append(rows[j]["block"])
                before.reverse()
                cause = next((b for b in before + blocks if b in ("red", "yellow")), "other")
                resume = next((j for j in range(i, len(rows)) if speeds[j] > RESUME_KMH), None)
                events.append(dict(
                    start_frame=int(rows[start]["frame"]), duration_s=round(duration, 2),
                    cause=cause, preceding_brake_lights=sorted(set(before)), blocks=sorted(set(blocks)),
                    resumed_frame=int(rows[resume]["frame"]) if resume is not None else None,
                ))
            start = None
    stats = {}
    for cause in ("red", "yellow", "other"):
        stops = [e for e in events if e["cause"] == cause]
        stats[cause] = dict(count=len(stops), resumed=sum(e["resumed_frame"] is not None for e in stops))
    return dict(
        capture_to_first_move_s=round(times[first_move] - times[0], 2) if first_move is not None else None,
        longest_stationary_s=round(longest, 2), by_cause=stats, events=events,
    )


def gui_summary(path):
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.endswith("\n")]
    first = next((i for i, row in enumerate(records) if row["engaged"]), len(records))
    active = records[first:]
    frames = [int(m[1]) for row in active if (m := re.search(r"\bFRAME=(\d+)", row["last_reply"]))]
    moving = next((row for row in active if (speed := re.search(r"\bV=([0-9.]+)", row["last_reply"]))
                   and float(speed[1]) > RESUME_KMH), None)
    return dict(
        samples=len(records), after_engage=len(active),
        first_engaged_s=round(active[0]["t"], 2) if active else None,
        engaged_to_motion_reply_s=round(moving["t"] - active[0]["t"], 2) if moving else None,
        frame_range=[frames[0], frames[-1]] if frames else None,
        disengaged_samples=sum(not r["engaged"] for r in active),
        unusable_samples=sum(not r["usable"] or r["connection"] != "online" for r in active),
        paused_samples=sum(not r["playing"] for r in active),
        collision_latched=any(r["collision_latched"] for r in records),
        estop_latched=any(r["estop_latched"] for r in records),
        sent=max((r["sent"] for r in records), default=0),
        failed=max((r["failed"] for r in records), default=0),
        modes=Counter(r["mode"] for r in active),
    )


def front_clearance(rows, road_map):
    """Independent scoring of the Lincoln MKZ bumper, using the recorded poses only."""
    # vehicle.lincoln.mkz_2020 bounding_box.location.x + extent.x, extent.y.
    front, half = 2.446191 - .006292, .918357
    entered = outside = 0
    for row in rows:
        angle = math.radians(float(row['yaw_deg']))
        dx, dy = math.cos(angle), math.sin(angle)
        x = float(row['x_m']) + front * dx
        y = float(row['y_m']) + front * dy
        z = float(row['z_m'])
        probes = [carla.Location(x=x - lateral*dy, y=y + lateral*dx, z=z) for lateral in (-half, 0., half)]
        lanes = [road_map.get_waypoint(p, project_to_road=False) for p in probes]
        entered += any(wp is not None and wp.is_junction for wp in lanes)
        outside += any(wp is None for wp in lanes)
    # At rest, find the nearest junction along the lane at 0.1 m resolution.
    distances = []
    for lane in lanes:
        if lane is None:
            continue
        for step in range(601):
            if lane.is_junction:
                distances.append(step / 10.)
                break
            choices = lane.next(.1)
            if not choices:
                break
            if any(wp.is_junction for wp in choices):
                distances.append((step + 1) / 10.)
                break
            if len(choices) != 1:
                break
            lane = choices[0]
    return dict(junction_samples=entered, outside_samples=outside, probe_count=len(rows) * 3,
                final_junction_gap_m=min(distances) if distances else None)


def audit(run, road_map, expected):
    gui = BASE / f"gui{run}"
    capture = BASE / "rgb" / f"live-{run}"
    parking = gui / "parked.json"
    state = json.loads(parking.read_text(encoding="utf-8")) if parking.exists() else {}
    parked = state.get("gear") == "N" and state["speed_kmh"] < STOP_KMH
    with (capture / "telemetry.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(line for line in stream if line.endswith("\n")))
    if not rows:
        raise ValueError(f"No complete telemetry in {capture}")
    routes = [int(k) for k, _ in groupby(r["route_id"] for r in rows)]
    times = [float(r["wall_time"]) for r in rows]
    wheel = [float(r["wheel_deg"]) for r in rows]
    parking_keys = ("gear", "speed_kmh", "brake_at", "throttle_at", "collision_count",
                    "visited_road_segments", "route_id", "watchdog_fired", "backend_ok", "route_error")
    result = dict(
        samples=len(rows), wall_s=round(times[-1] - times[0], 2),
        max_sample_gap_s=round(max((b - a for a, b in pairwise(times)), default=0), 3),
        max_kmh=round(max(float(r["speed_kmh"]) for r in rows), 3),
        min_throttle_at=min(int(r["throttle_at"]) for r in rows),
        wheel_range_deg=[round(min(wheel), 3), round(max(wheel), 3)],
        route_switches=len(routes) - 1, routes=routes,
        collisions=max(int(r["collision_count"]) for r in rows),
        coverage=coverage(rows, road_map, expected),
        stops=stop_summary(rows, parked), gui=gui_summary(gui / "records.jsonl"),
        parked=parked, parking={k: state.get(k) for k in parking_keys} if state else None,
    )
    if state.get('local_lane'):
        result['front'] = front_clearance(rows, road_map)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument('--offline', action='store_true', help='使用已导出的 Town10HD_Opt.xodr 复查轨迹')
    args = parser.parse_args()
    if any(not re.fullmatch(r'[A-Za-z0-9_-]+', run) for run in args.runs):
        parser.error('Invalid run id')
    # Separate native CARLA cache messages from the JSON report.
    with os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8") as report:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        if args.offline:
            road_map = carla.Map('Town10HD_Opt', (BASE / 'Town10HD_Opt.xodr').read_text(encoding='utf-8'))
        else:
            client = carla.Client("127.0.0.1", 2000)
            client.set_timeout(10)
            road_map = client.get_world().get_map()
        if road_map.name.rsplit("/", 1)[-1] != "Town10HD_Opt":
            raise RuntimeError(f"Unexpected map: {road_map.name}")
        expected = {segment(w) for w in road_map.generate_waypoints(1.0) if not w.is_junction}
        result = dict(
            map=road_map.name, road_count=len({k[0] for k in expected}), segment_count=len(expected),
            stop_below_kmh=STOP_KMH, min_stop_wall_s=MIN_STOP_S, resume_above_kmh=RESUME_KMH,
            runs={run: audit(run, road_map, expected) for run in args.runs},
        )
        print(json.dumps(result), file=report)


if __name__ == "__main__":
    main()
