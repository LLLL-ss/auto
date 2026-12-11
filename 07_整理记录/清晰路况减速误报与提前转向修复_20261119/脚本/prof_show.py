"""Show a cProfile dump compactly.

  python prof_show.py prof_backend.out [--top 45] [--sort cumulative|tottime] [--callers NAME] [--callees NAME]
"""
from __future__ import annotations

import argparse
import pstats


def short(func):
    path, line, name = func
    path = path.replace("\\", "/")
    for mark in ("/ruralav/", "/site-packages/", "/lib/"):
        if mark in path:
            path = path.split(mark, 1)[1]
            break
    return f"{path}:{line}:{name}"


def main():
    a = argparse.ArgumentParser()
    a.add_argument("file")
    a.add_argument("--top", type=int, default=45)
    a.add_argument("--sort", default="cumulative")
    a.add_argument("--callers")
    a.add_argument("--callees")
    a.add_argument("--match")
    args = a.parse_args()
    stats = pstats.Stats(args.file)
    rows = stats.stats
    total = stats.total_tt
    print(f"total {total:.1f} s")
    if args.callers or args.callees:
        want = args.callers or args.callees
        for func, (cc, nc, tt, ct, callers) in rows.items():
            if want in short(func):
                print(f"== {short(func)}  calls {nc} tottime {tt:.2f} cumulative {ct:.2f}")
                if args.callers:
                    for caller, (c1, n1, t1, ct1) in sorted(callers.items(), key=lambda item: -item[1][3])[:12]:
                        print(f"     from {short(caller):70s} calls {n1:7d} cumulative {ct1:.2f}")
        if args.callees:
            found = []
            for func, (cc, nc, tt, ct, callers) in rows.items():
                for caller, (c1, n1, t1, ct1) in callers.items():
                    if want in short(caller):
                        found.append((ct1, n1, t1, short(func), short(caller)))
            for ct1, n1, t1, name, caller in sorted(found, reverse=True)[:args.top]:
                print(f"  {ct1:7.2f} s cumulative {t1:6.2f} own {n1:8d} calls  {name}   <- {caller.split(':')[-1]}")
        return
    key = 3 if args.sort == "cumulative" else 2
    listing = sorted(rows.items(), key=lambda item: -item[1][key])
    shown = 0
    for func, (cc, nc, tt, ct, callers) in listing:
        name = short(func)
        if args.match and args.match not in func[0].replace("\\", "/") + ":" + func[2]:
            continue
        print(f"  {ct:7.2f} cum {tt:7.2f} own {nc:9d} calls  {name[:120]}")
        shown += 1
        if shown >= args.top:
            break


if __name__ == "__main__":
    main()
