"""Are two vehicle-output runs (steer_sim.py) identical command for command and tick for tick?

  python same_commands.py A.pkl B.pkl

Compares, per recording: every command (time, text, controller note), the protocol violations and warnings, and the
per-10 ms arrays (continuous suggestion, quantised goal, steering sent, rolling, mode), NaN equal to NaN.
"""
import pickle
import sys

import numpy as np


def load(path):
    with open(path, "rb") as stream:
        return pickle.load(stream)


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    print(f"A {sys.argv[1]} (ruralav {a.get('version')})\nB {sys.argv[2]} (ruralav {b.get('version')})")
    same_all = True
    for video in a["videos"]:
        x, y = a["videos"][video], b["videos"][video]
        same_sent = x["sent"] == y["sent"]
        arrays = {k: np.array_equal(x[k], y[k], equal_nan=x[k].dtype.kind == "f")
                  for k in ("t", "cont", "desired", "commanded", "rolling", "mode")}
        same_checks = x["violations"] == y["violations"] and x["warnings"] == y["warnings"]
        same = same_sent and all(arrays.values()) and same_checks
        same_all &= same
        steer = sum(1 for _, text, _ in x["sent"] if text.startswith("AT+T"))
        print(f"{video}: {len(x['sent'])} / {len(y['sent'])} commands ({steer} steering), commands identical: "
              f"{same_sent}; arrays identical: {all(arrays.values())} {'' if all(arrays.values()) else arrays}; "
              f"violations {len(x['violations'])} / {len(y['violations'])}")
        if not same_sent:
            for k, (p, q) in enumerate(zip(x["sent"], y["sent"])):
                if p != q:
                    print("   first difference at", k, p, q)
                    break
    print("ALL IDENTICAL" if same_all else "DIFFERENT")


if __name__ == "__main__":
    main()
