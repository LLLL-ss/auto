"""Verify current-frame person/fixture classification in source and the EXE."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT.parents[1] / "07_整理记录/行人误检优化_v0.5.6"
VIDEOS = ROOT.parents[1] / "02_原始数据/行车录像"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()
    RECORD.mkdir(parents=True, exist_ok=True)
    prefix = "exe" if args.exe else "source"
    entry = [str(args.exe.resolve())] if args.exe else [sys.executable, str(ROOT / "packaging/desktop_entry.py")]
    cwd = args.exe.resolve().parent if args.exe else ROOT
    env = {**os.environ, "PYTHONPATH": "" if args.exe else str(ROOT),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    report = dict(version="0.5.6", frozen=bool(args.exe), runs={})

    def run(name, flags):
        out = RECORD / f"{prefix}_{name}.json"
        subprocess.run([*entry, *flags, "--out", str(out)], cwd=cwd, env=env,
                       check=True, timeout=240, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["success"] and data["version"] == "0.5.6" and data["frozen"] == bool(args.exe)
        return out, data

    for name, video, start, count, extra in (("default", "云E29415_2", 6752, 48, []),
                  ("fast", "云E29415_2", 6752, 48, ["--fast"]),
                  ("cpu", "云E29415_2", 6752, 48, ["--cpu"]),
                  ("bus", "云E29729_1", 736, 24, [])):
        out, data = run(name, ["--self-test", str(VIDEOS / (video + ".mp4")),
                              "--start-frame", str(start), "--frames", str(count), *extra])
        assert len(data["frames"]) == count
        observations = [ob for frame in data["frames"] for ob in frame["obstacle_ranges"]]
        assert observations and data["pipeline"]["person_review"]["extra_network_passes"] == 0
        with out.with_name(out.stem + "_obstacles.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == len(observations)
        for ob, row in zip(observations, rows):
            assert row["cls"] == ob["cls"] and row["original_cls"] == ob["original_cls"]
            assert row["classification_source"] == ob["classification_source"]
            assert row["classification_note"] == ob["classification_note"]
            assert (row["distance_m"] == "") == (ob["distance_m"] is None)
            if ob["distance_m"] is not None:
                assert abs(float(row["distance_m"]) - ob["distance_m"]) <= .00501
                assert abs(ob["distance_m"] - ob["distance_unadjusted_m"] * ob["distance_scale"]) < 1e-8
            if ob["classification_source"] == "semantic_review":
                assert ob["original_cls"] == "person" and ob["cls"] == "roadside_object"
                assert row["ttc_s"] == "" and row["distance_height_m"] == ""
            if ob["detection_source"] == "optical_flow":
                assert ob["distance_m"] is None and row["ttc_s"] == ""
        summary = dict(frames=count, observations=len(observations), csv_matches=True,
                       revised=sum(ob["classification_source"]=="semantic_review" for ob in observations))
        if name != "bus":
            target = next(frame for frame in data["frames"] if frame["frame"] == 6785)
            people = [ob for ob in target["obstacle_ranges"] if ob["cls"] == "person"]
            fixture = [ob for ob in target["obstacle_ranges"]
                       if ob["cls"] == "roadside_object" and 780 < ob["box"][0] < 825]
            assert any(680 < ob["box"][0] < 740 for ob in people), people
            assert fixture, target
            assert not any(780 < ob["box"][0] < 825 for ob in people), people
            summary.update(screenshot_person_preserved=True, screenshot_post_corrected=True,
                           screenshot_fixture_score=fixture[0]["score"])
        else:
            target = next(frame for frame in data["frames"] if frame["frame"] == 750)
            bus = [ob for ob in target["obstacle_ranges"] if ob["cls"] == "bus" and ob["box"][0] < 400]
            assert bus and .1 < bus[0]["score"] < .35
            summary["occluded_bus_preserved"] = True
        if args.exe:
            source = json.loads((RECORD / f"source_{name}.json").read_text(encoding="utf-8"))
            differences = []
            for a, b in zip(source["frames"], data["frames"]):
                assert len(a["obstacle_ranges"]) == len(b["obstacle_ranges"])
                for x, y in zip(a["obstacle_ranges"], b["obstacle_ranges"]):
                    assert x["cls"] == y["cls"] and x["classification_source"] == y["classification_source"]
                    assert x["score"] == y["score"] and x["box"] == y["box"]
                    assert (x["distance_m"] is None) == (y["distance_m"] is None)
                    if x["distance_m"] is not None:
                        differences.append(abs(x["distance_m"] - y["distance_m"]))
            summary["source_max_distance_difference_m"] = max(differences, default=0.)
            assert max(differences, default=0.) < .02
        report["runs"][name] = summary
        print(prefix, name, summary, flush=True)
    if not args.no_gui:
        _, gui = run("gui", ["--self-test-loading", str(VIDEOS / "云E29415_2.mp4"), "--seek-frame", "6785",
                             "--playback-frames", "12", "--verify-reference-scale"])
        assert gui["worker_stopped"] and gui["controls_enabled"] and all(gui["reference_roundtrip"].values())
        assert gui["displayed_frame"] == 6785
        people = [ob for ob in gui["displayed_obstacles"] if ob["cls"] == "person"]
        assert any(680 < ob["box"][0] < 740 for ob in people)
        assert not any(780 < ob["box"][0] < 825 for ob in people)
        assert "行人" in gui["distance_details"]
        report["gui"] = gui
        print(prefix, "gui", dict(success=gui["success"], fps=gui["playback"]["fps"],
                                   backward_seek_completed=gui["playback"]["backward_seek_completed"]), flush=True)
    if args.exe:
        report["exe_sha256"] = hashlib.sha256(args.exe.read_bytes()).hexdigest()
    (RECORD / f"{prefix}_发布验证.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
