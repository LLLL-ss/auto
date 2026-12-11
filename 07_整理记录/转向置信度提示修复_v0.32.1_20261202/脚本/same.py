"""Are two replays the same frame by frame?

  python same.py a.pkl b.pkl

Counts the frames whose suggestion differs (availability, angle, direction, status, raw target) and, separately,
whose confidence or frame evidence differs.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path


def main():
    with Path(sys.argv[1]).open("rb") as stream:
        a = pickle.load(stream)
    with Path(sys.argv[2]).open("rb") as stream:
        b = pickle.load(stream)
    total = suggestion = confidence = evidence = road = lower = 0
    for name in a:
        for x, y in zip(a[name], b[name]):
            assert x["frame"] == y["frame"]
            total += 1
            suggestion += any(x[k] != y[k] for k in ("valid", "angle", "direction", "status", "raw"))
            confidence += x["confidence"] != y["confidence"]
            lower += x["valid"] and y["valid"] and y["confidence"] < x["confidence"]
            evidence += x["frame_score"] != y["frame_score"]
            road += x.get("road_score", x["frame_score"]) != y.get("road_score", y["frame_score"])
    print(f"{Path(sys.argv[1]).name} vs {Path(sys.argv[2]).name}: {total} frames; suggestion differs in {suggestion}, "
          f"confidence in {confidence} (lower in the second file: {lower}), frame evidence in {evidence}, road evidence in {road}")


if __name__ == "__main__":
    main()
