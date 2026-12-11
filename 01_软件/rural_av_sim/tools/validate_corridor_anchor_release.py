"""Same-frame regressions for corridor anchoring and intersection recovery."""
from __future__ import annotations

import argparse
import copy
import pickle
import sys
from pathlib import Path

import validate_bend_corridor_release as bend

APP = Path(__file__).resolve().parents[1]
RECORD = APP.parents[1] / "07_整理记录/走廊锚定与路口恢复_v0.18.3_20261109"
CASES = (
    ("reported_intersection", "云E29729_1", 160, 288, (210, 229, 260)),
    ("reported_straight", "云E29729_1", 704, 800, (750, 753, 758, 780)),
    ("sharp_control", "云E29729_2", 1760, 1888, (1832,)),
    ("bend_control", "云E29415_1", 5936, 6096, (5997, 6052)),
    ("wiper_control", "云E29415_1", 2432, 2592, (2508,)),
)


def run_case(pipe, source, renderer, case, destination):
    """Also preserve native-GUI inputs and a causal steering CSV."""
    from ruralav.export import SteeringCSV
    destination.mkdir(parents=True, exist_ok=True)
    writer = SteeringCSV(destination / "steering.csv")
    process = pipe.process

    def recorded(*args, **kwargs):
        result = process(*args, **kwargs)
        writer.write(result)
        if result.frame_idx in case[4]:
            with (destination / f"frame_{result.frame_idx:06d}_result.pkl").open("wb") as stream:
                pickle.dump((result, copy.deepcopy(pipe.cam)), stream, protocol=5)
        return result

    pipe.process = recorded
    try:
        return bend.run_case(pipe, source, renderer, case, destination)
    finally:
        pipe.process = process
        writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("before", "after", "compare", "replay"), required=True)
    parser.add_argument("--cases", default="")
    parser.add_argument("--out", type=Path, default=RECORD / "validation")
    args = parser.parse_args()
    bend.CASES = CASES
    bend.validation.BASELINE = RECORD / "修改前_v0.18.2"
    bend.validation.CASES = CASES
    bend.validation.run_case = run_case
    selected = set(filter(None, args.cases.split(",")))
    if args.mode == "compare":
        bend.validation.compare(args.out, selected)
    elif args.mode == "replay":
        sys.path.insert(0, str(APP))
        bend.replay(args.out, selected)
    else:
        bend.validation.run(args.mode, args.out, selected)


if __name__ == "__main__":
    main()
