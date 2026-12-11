"""Summary of fps_measure.ps1: frames per second per window and variant, and whether results are identical.

  python fps_report.py fps

Files are <window>_<variant>_r<round>.json as written by gui_bench.py (fps, cycle/process/render times, stage
means, one digest per frame). Printed:
  * per window: frames per second of every run, the mean per variant, and cand against base / against off;
  * result identity: cand against off (same source, speed changes switched off) and cand against cand of the
    other round (is a run repeatable at all), as the number of frames whose digest differs;
  * stage times (mean ms) of base, cand and off for the first window.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path


def differing(a, b):
    """(frames compared, frames whose digest differs)."""
    first, second = dict((i, json.dumps(d, sort_keys=True)) for i, d in a["digests"]), \
        dict((i, json.dumps(d, sort_keys=True)) for i, d in b["digests"])
    common = sorted(set(first) & set(second))
    return len(common), sum(first[i] != second[i] for i in common)


def main():
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "fps")
    runs = defaultdict(dict)                    # window -> {(variant, round): data}
    for path in sorted(folder.glob("*_r*.json")):
        window, variant, rnd = path.stem.split("_")
        runs[window][(variant, int(rnd[1:]))] = json.loads(path.read_text(encoding="utf-8"))
    if not runs:
        print("no results in", folder)
        return
    pooled = defaultdict(list)
    for window, items in sorted(runs.items()):
        any_run = next(iter(items.values()))
        print(f"\n== window {window}: {any_run['video']} from frame {any_run['start']}, {len(any_run['digests'])} frames")
        by_variant = defaultdict(list)
        for (variant, rnd), data in sorted(items.items()):
            by_variant[variant].append(data["fps"])
            t = data["timing"]
            print(f"   {variant:9s} round {rnd}: {data['fps']:6.2f} fps   cycle mean {t['cycle']['mean']:6.1f} ms "
                  f"(process {t['process']['mean']:6.1f}, draw {t['render']['mean']:5.1f}), p90 {t['cycle']['p90']:6.1f} ms")
        mean = {variant: sum(values)/len(values) for variant, values in by_variant.items()}
        for variant, value in mean.items():
            pooled[variant].append(value)
        line = "   mean: " + "  ".join(f"{variant} {value:.2f}" for variant, value in sorted(mean.items()))
        if "cand" in mean:
            for other in ("base", "off"):
                if other in mean:
                    line += f"   cand/{other} {100.*(mean['cand']/mean[other]-1.):+.1f}%"
        print(line)
        for rnd in (1, 2):
            if ("cand", rnd) in items and ("off", rnd) in items:
                n, d = differing(items[("cand", rnd)], items[("off", rnd)])
                print(f"   results cand vs off, round {rnd}: {d} of {n} frames differ")
        if ("cand", 1) in items and ("cand", 2) in items:
            n, d = differing(items[("cand", 1)], items[("cand", 2)])
            print(f"   results cand round 1 vs round 2: {d} of {n} frames differ")
        if ("base", 1) in items and ("base", 2) in items:
            n, d = differing(items[("base", 1)], items[("base", 2)])
            print(f"   results base round 1 vs round 2: {d} of {n} frames differ")
        for variant in ("nomotion", "nolook"):
            for rnd in (1, 2):
                if (variant, rnd) in items and ("cand", rnd) in items:
                    n, d = differing(items[("cand", rnd)], items[(variant, rnd)])
                    print(f"   results cand vs {variant}, round {rnd}: {d} of {n} frames differ")
    print("\n== all windows (mean of the window means)")
    overall = {variant: sum(values)/len(values) for variant, values in pooled.items() if len(values) == len(runs)}
    print("   " + "  ".join(f"{variant} {value:.2f} fps" for variant, value in sorted(overall.items())))
    if "cand" in overall:
        for other in ("base", "off"):
            if other in overall:
                print(f"   cand against {other}: {100.*(overall['cand']/overall[other]-1.):+.1f}%")
    first = runs[sorted(runs)[0]]
    print("\n== stage times, first window (mean ms, round 1)")
    names = sorted({k for (variant, rnd), data in first.items() if rnd == 1 for k, v in data["stages"].items() if v >= .5})
    shown = [variant for variant in ("base", "cand", "off") if (variant, 1) in first]
    print("   " + f"{'stage':22s}" + "".join(f"{variant:>9s}" for variant in shown))
    for name in sorted(names, key=lambda k: -max(first[(v, 1)]["stages"].get(k, 0.) for v in shown)):
        print("   " + f"{name:22s}" + "".join(f"{first[(v, 1)]['stages'].get(name, 0.):9.1f}" for v in shown))


if __name__ == "__main__":
    main()
