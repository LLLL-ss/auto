"""Collect short CARLA live-vision runs for the sealed map split.

The launcher keeps CARLA's live-vision path and the same camera/configuration as
the real-camera path.  It uses the existing ``gui_run.py`` harness to engage the
simulated vehicle, while ``traffic/start.py`` owns CARLA, the camera service and
background traffic.  This is a data-collection utility only.  It does not train
or tune a model and it never modifies the real-vehicle configuration.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import sys
import time

import psutil

from prepare_map_split_dataset import DATASET, TRAIN_MAPS, TEST_MAPS, create
from start_simulation import CARLA_ROOT, CAPTURE_ROOT as RESULTS, find_client_python


CARLA = Path(__file__).resolve().parent
CARLA_PYTHON = CARLA_ROOT / "venv/Scripts/python.exe"
CLIENT_PYTHON = find_client_python()
START = CARLA / "traffic" / "start.py"
GUI = CARLA / "gui_run.py"
CAPTURE_ROOT = RESULTS / "rgb"

PROFILES = {
    "empty": (0, 0),
    "low": (4, 6),
    "normal": (12, 18),
}


def _run_id(map_name: str, profile: str, seed: int) -> str:
    return f"{map_name.lower()}-{profile}-s{seed}"


def _stop(proc: sp.Popen, log):
    descendants = []
    try:
        parent = psutil.Process(proc.pid)
        descendants = parent.children(recursive=True)
    except (psutil.Error, OSError):
        parent = None
    if proc.poll() is not None:
        descendants = [child for child in descendants if child.is_running()]
    else:
        try:
            if os.name == "nt":
                proc.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                proc.send_signal(signal.SIGINT)
            proc.wait(timeout=30)
        except (sp.TimeoutExpired, OSError):
            if proc.poll() is None and os.name == "nt":
                sp.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       stdout=log, stderr=sp.STDOUT, check=False)
            try:
                proc.wait(timeout=10)
            except sp.TimeoutExpired:
                proc.kill()
    # CTRL_BREAK stops the Python owner, but Windows may leave CARLA and the
    # service alive while their sockets unwind.  They belong to this owner and
    # must be closed before the next map starts.
    for child in reversed(descendants):
        try:
            if child.is_running():
                child.terminate()
        except psutil.Error:
            pass
    gone, alive = psutil.wait_procs(descendants, timeout=8)
    for child in alive:
        try:
            child.kill()
        except psutil.Error:
            pass


def _health():
    import urllib.request
    try:
        with urllib.request.urlopen("http://127.0.0.1:18080/healthz", timeout=1.5) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:
        return {}


def _capture_summary(capture: Path):
    summary = {"images": 0, "telemetry_rows": 0, "min_frame": None, "max_frame": None,
               "frame_gaps": 0, "max_frame_gap": 0, "max_speed_kmh": 0.,
               "collisions": 0, "off_road_rows": 0, "brake_rows": 0}
    images = []
    if capture.is_dir():
        for path in capture.glob("*.jpg"):
            if path.stem.isdigit():
                images.append(int(path.stem))
    images.sort()
    summary["images"] = len(images)
    if images:
        summary["min_frame"], summary["max_frame"] = images[0], images[-1]
        gaps = [b - a for a, b in zip(images, images[1:]) if b - a > 1]
        summary["frame_gaps"], summary["max_frame_gap"] = len(gaps), max(gaps, default=0)
    telemetry = capture / "telemetry.csv"
    if not telemetry.is_file():
        return summary
    with telemetry.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    summary["telemetry_rows"] = len(rows)
    for row in rows:
        try:
            summary["max_speed_kmh"] = max(summary["max_speed_kmh"], float(row.get("speed_kmh") or 0))
        except ValueError:
            pass
        try:
            summary["collisions"] = max(summary["collisions"], int(float(row.get("collision_count") or 0)))
        except ValueError:
            pass
        if str(row.get("on_road", "True")).lower() in {"false", "0"}:
            summary["off_road_rows"] += 1
        try:
            if float(row.get("brake") or 0) > .01:
                summary["brake_rows"] += 1
        except ValueError:
            pass
    return summary


def collect_one(map_name: str, profile: str, seed: int, duration: int, fps: int, root: Path):
    vehicles, walkers = PROFILES[profile]
    partition = "train" if map_name in TRAIN_MAPS else "test"
    run_id = _run_id(map_name, profile, seed)
    run_dir = root / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / f"{run_id}.launcher.log"
    gui_log_path = run_dir / f"{run_id}.gui.log"
    gui_dir = RESULTS / f"gui{run_id}"
    gui_dir.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, RURALAV_CARLA_ROOT=str(CARLA_ROOT), PYTHONIOENCODING="utf-8",
               PYTHONDONTWRITEBYTECODE="1")
    command = [str(CARLA_PYTHON), "-B", "-u", str(START), "--map", map_name,
               "--live-vision", "--no-client", "--offscreen", "--no-browser", "--capture",
               "--vehicles", str(vehicles), "--walkers", str(walkers), "--seed", str(seed),
               "--fps", str(fps), "--camera-fps", str(fps)]
    capture = None
    started = time.time()
    status = "startup_failed"
    launcher_code = None
    gui_code = None
    gui_proc = None
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = sp.Popen(command, cwd=CARLA, env=env, stdout=log, stderr=sp.STDOUT,
                        creationflags=getattr(sp, "CREATE_NEW_PROCESS_GROUP", 0))
        try:
            deadline = time.monotonic() + 100
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    launcher_code = proc.returncode
                    break
                text = log_path.read_text(encoding="utf-8", errors="replace")
                match = re.search(r"仿真录像目录为\s+(.+?)\s*$", text, re.MULTILINE)
                if match:
                    capture = Path(match.group(1).strip())
                health = _health()
                if capture is not None and health.get("frames", 0) and health.get("ok"):
                    status = "camera_ready"
                    break
                time.sleep(.5)
            if status != "camera_ready":
                raise RuntimeError(f"CARLA startup failed for {map_name}: {launcher_code}")
            gui_command = [str(CLIENT_PYTHON), "-B", "-u", str(GUI), run_id,
                           "--live-vision", "--timeout", str(duration)]
            with gui_log_path.open("w", encoding="utf-8", errors="replace") as gui_log:
                gui_proc = sp.Popen(gui_command, cwd=CARLA, env=env, stdout=gui_log, stderr=sp.STDOUT,
                                    creationflags=getattr(sp, "CREATE_NO_WINDOW", 0))
                try:
                    gui_code = gui_proc.wait(timeout=duration + 35)
                except sp.TimeoutExpired:
                    sp.run(["taskkill", "/PID", str(gui_proc.pid), "/T", "/F"],
                           stdout=gui_log, stderr=sp.STDOUT, check=False)
                    gui_code = gui_proc.wait(timeout=10)
            status = "completed" if gui_code == 0 else "gui_failed"
        except BaseException as exc:
            log.write(f"collector error: {type(exc).__name__}: {exc}\n")
            log.flush()
        finally:
            if gui_proc is not None and gui_proc.poll() is None:
                try:
                    gui_proc.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
                    gui_proc.wait(timeout=10)
                except (OSError, sp.TimeoutExpired):
                    if gui_proc.poll() is None and os.name == "nt":
                        sp.run(["taskkill", "/PID", str(gui_proc.pid), "/T", "/F"],
                               stdout=log, stderr=sp.STDOUT, check=False)
            _stop(proc, log)
            launcher_code = proc.returncode
    if capture is None:
        candidates = sorted(CAPTURE_ROOT.glob("traffic-*"), key=lambda p: p.stat().st_mtime, reverse=True)
        capture = candidates[0] if candidates and candidates[0].stat().st_mtime >= started - 1 else Path("")
    summary = _capture_summary(capture) if capture else {}
    if summary.get("collisions", 0):
        failure = "collision"
    elif summary.get("off_road_rows", 0):
        failure = "off_road"
    elif summary.get("max_frame_gap", 0) > 15:
        failure = "frame_gap"
    elif summary.get("max_speed_kmh", 0) < 1:
        failure = "stationary_capture"
    elif status == "gui_failed":
        failure = "gui_failure"
    else:
        failure = ""
    record = {
        "run_id": run_id, "map": map_name, "partition": partition, "seed": seed,
        "vehicles": vehicles, "walkers": walkers, "traffic_profile": profile,
        "mode": "live-vision", "capture_path": str(capture) if capture else "",
        "gui_path": str(gui_dir), "launcher_log": str(log_path), "gui_log": str(gui_log_path),
        "status": status, "launcher_exit_code": launcher_code, "gui_exit_code": gui_code,
        "started_at": started, "ended_at": time.time(), "duration_s": duration,
        "label_status": "pending_manual_review", "eligibility": "candidate" if partition == "train" else "sealed_test",
        "failure_type": failure, "summary": summary,
        "command": command,
    }
    (run_dir / f"{run_id}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--maps", default=",".join(TRAIN_MAPS + TEST_MAPS))
    parser.add_argument("--profiles", default="normal")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duration", type=int, default=30)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--dataset-root", type=Path, default=DATASET)
    args = parser.parse_args(argv)
    create(args.dataset_root)
    maps = [item.strip() for item in args.maps.split(",") if item.strip()]
    profiles = [item.strip() for item in args.profiles.split(",") if item.strip()]
    unknown = [item for item in maps if item not in TRAIN_MAPS + TEST_MAPS]
    if unknown:
        parser.error("unknown map(s): " + ", ".join(unknown))
    if any(item not in PROFILES for item in profiles):
        parser.error("profiles: " + ", ".join(PROFILES))
    for map_index, map_name in enumerate(maps):
        for profile_index, profile in enumerate(profiles):
            # A different seed per map/profile avoids reusing the same traffic layout.
            seed = args.seed + map_index * 17 + profile_index * 101
            collect_one(map_name, profile, seed, args.duration, args.fps, args.dataset_root)


if __name__ == "__main__":
    main()
