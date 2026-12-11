"""Compact table of a diag.py dump.  python show.py file.jsonl [first last] [--step N] [--mode road|turn|adv|parts]"""
import json
import sys

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = dict(a[2:].split("=", 1) if "=" in a else (a[2:], "1") for a in sys.argv[1:] if a.startswith("--"))
rows = [json.loads(line) for line in open(args[0], encoding="utf-8")]
first = int(args[1]) if len(args) > 1 else rows[0]["frame"]
last = int(args[2]) if len(args) > 2 else rows[-1]["frame"]
step = int(opts.get("step", 1))
mode = opts.get("mode", "road")


def f(value, width=6, digits=2):
    return ("-" if value is None else f"{value:.{digits}f}").rjust(width)


for r in rows:
    if not first <= r["frame"] <= last or (r["frame"]-first) % step:
        continue
    head = f"{r['frame']:5d} {r['road']:4s} {f(r['conf'],5)} {'W' if r['wiper'] else '.'}"
    if mode == "road":
        p = r["parts"]
        print(head, f"inf={f(p.get('inferred_fraction'),5)} bil={f(p.get('bilateral'),5)} fit={f(p.get('fit'),5)}"
              f" tmp={f(p.get('temporal'),5)} rng={f(p.get('range'),5)} cov={f(p.get('coverage'),5)}",
              r["src"][:18].ljust(18), r["adv"][:5].ljust(5), r["reason"][:60])
    elif mode == "turn":
        print(head, f"v={f(r['speed'],5,1)} yaw={f(r['yaw'],6,1)} ang={f(r['turn'],7)} raw={f(r['turn_raw'],7)}"
              f" tgt={f(r['turn_target'],7)} w={f(r['preview_w'],4)} tx={f(r['tx'],6,1)} ty={f(r['ty'],6)}"
              f" c={f(r['turn_conf'],4)}", r["turn_dir"][:5].ljust(5), r["turn_status"][:13].ljust(13),
              r["turn_src"][:14].ljust(14), f"g={f(r['g_len'],5,1)}", r["adv"][:5])
    elif mode == "adv":
        print(head, r["adv"].ljust(6), r["adv_why"][:110])
    elif mode == "parts":
        print(head, json.dumps(r["parts"], ensure_ascii=False))
    elif mode == "note":
        print(head, r["turn_note"][:200])
