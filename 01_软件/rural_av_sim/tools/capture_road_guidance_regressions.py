"""Capture current-frame road and preview geometry for CPU-only diagnostics."""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]
RECORD = ROOT / "07_整理记录/道路约束走廊与转角_v0.18.0_20261109"
CASES = (
    ("sharp_bend", "云E29729_2", 1760, 1888),
    ("normal_oncoming", "云E29415_1", 720, 816),
    ("reported_exit", "云E29415_1", 4896, 5024),
)


def source_hashes():
    paths = sorted([*APP.glob("ruralav/**/*.py"), *APP.glob("configs/*.yaml")])
    return {str(path.relative_to(APP)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def main():
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(APP))
    from ruralav.config import load_config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    import torch

    RECORD.mkdir(parents=True, exist_ok=True)
    destination = RECORD / "regression_geometry.pkl"
    hashes = source_hashes()
    payload = dict(cases={}, source_sha256=hashes,
        row_format=("frame_idx", "t_s", "result_road_pickle", "preview_geometry_pickle",
                    "camera_copy", "current_observed_speed_mps"))
    for name, stem, start, end in CASES:
        video = ROOT / "02_原始数据/行车录像" / (stem + ".mp4")
        before = video.stat()
        source = VideoSource(video)
        pipe = Pipeline(load_config(), video, source.width, source.height)
        pending = []
        original_update = pipe.road_guidance.update

        def capture(road, timestamp, speed):
            pending.append((pickle.dumps(road, protocol=5), speed))
            return original_update(road, timestamp, speed)

        pipe.road_guidance.update = capture
        rows = []
        started = time.perf_counter()
        source.seek(start)
        for index in range(start, end):
            frame, pixels = source.read()
            assert frame == index and pixels is not None
            result = pipe.process(frame, source.time_of(frame), pixels)
            assert len(pending) == 1
            preview, speed = pending.pop()
            rows.append((frame, result.t_s, pickle.dumps(result.road, protocol=5), preview,
                         pickle.loads(pickle.dumps(pipe.cam, protocol=5)), speed))
            if (index-start+1) % 64 == 0:
                print(f"{name}: {index-start+1}/{end-start}", flush=True)
        payload["cases"][name] = dict(rows=rows, cfg=pipe.cfg, cam=pipe.cam,
            selfcal=pipe.selfcal, vehicle=pipe.vehicle, video=str(video),
            start=start, end=end, elapsed_s=time.perf_counter()-started,
            video_bytes=before.st_size, video_mtime_ns=before.st_mtime_ns,
            fps=source.fps, width=source.width, height=source.height)
        with destination.open("wb") as stream:
            pickle.dump(payload, stream, protocol=5)
        after = video.stat()
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        print(f"DONE {name}: {len(rows)} frames; {time.perf_counter()-started:.1f}s", flush=True)
        source.close()
        del source, pipe, original_update, capture
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    final_hashes = source_hashes()
    drift = {path: {"before": hashes.get(path), "after": final_hashes.get(path)}
             for path in hashes.keys() | final_hashes.keys()
             if hashes.get(path) != final_hashes.get(path)}
    payload["source_hash_drift"] = drift
    with destination.open("wb") as stream:
        pickle.dump(payload, stream, protocol=5)
    metadata = {name: {key: value for key, value in case.items()
                       if key not in ("rows", "cfg", "cam", "selfcal", "vehicle")}
                for name, case in payload["cases"].items()}
    (RECORD / "regression_geometry_manifest.json").write_text(json.dumps(
        dict(cases=metadata, source_sha256=hashes, source_hash_drift=drift), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SAVED {destination}", flush=True)


if __name__ == "__main__":
    main()
