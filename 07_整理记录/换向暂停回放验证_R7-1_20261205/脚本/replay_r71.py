"""replay_full.py of 小弯转向输出_v0.32.6_20261204, plus each frame's vehicle_target_deg (record key 'vt').

  python replay_r71.py --out full.pkl [the other arguments of replay_full.py]

vehicle_target_deg is what the steering stage hands to the vehicle on a direction-change pause frame (R7-1); it is
NaN on every other frame. The replay itself is replay_full.py unchanged: CorridorSteeringEstimator.update is wrapped
only to note the field of each returned turn, in call order, and the notes are added to the saved records afterwards
(replay_full appends exactly one record per update call).
"""
from __future__ import annotations

import importlib.util
import math
import pickle
import sys
from pathlib import Path

V0326 = Path(__file__).resolve().parents[2] / "小弯转向输出_v0.32.6_20261204" / "脚本"


def app_tree() -> Path:
    if "--app" in sys.argv:
        return Path(sys.argv[sys.argv.index("--app") + 1]).resolve()
    return (Path(__file__).resolve().parents[3] / "01_软件" / "rural_av_sim").resolve()


def main():
    sys.path.insert(0, str(app_tree()))
    from ruralav.planning.corridor_steering import CorridorSteeringEstimator
    notes = []
    update = CorridorSteeringEstimator.update

    def noted(self, *args, **kwargs):
        turn = update(self, *args, **kwargs)
        value = getattr(turn, "vehicle_target_deg", math.nan)
        notes.append(float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None)
        return turn

    CorridorSteeringEstimator.update = noted
    spec = importlib.util.spec_from_file_location("replay_full_v0326", V0326 / "replay_full.py")
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    replay.main()
    out = Path(sys.argv[sys.argv.index("--out") + 1])
    with out.open("rb") as stream:
        data = pickle.load(stream)
    total = sum(len(v["records"]) for v in data["videos"].values())
    if total != len(notes):
        raise SystemExit(f"{total} records but {len(notes)} update calls")
    i = 0
    for name, video in data["videos"].items():
        for r in video["records"]:
            r["vt"] = notes[i]
            i += 1
        pause = sum(1 for r in video["records"] if not r["valid"] and r["vt"] is not None)
        print(f"{name}: {pause} direction-change pause frames with a vehicle target", flush=True)
    data["r71"] = True
    with out.open("wb") as stream:
        pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print("vt added to", out, flush=True)


if __name__ == "__main__":
    main()
