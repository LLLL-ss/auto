"""Table of every stop for the record: before = the tree as this sitting found it, after = the final tree."""
import json, sys
b = json.load(open(sys.argv[1], encoding="utf-8"))
a = json.load(open(sys.argv[2], encoding="utf-8"))
def restart(s):
    c = [e for e in s["commands_from_the_stop_on"] if e.endswith("AT+C200") and float(e.split("s ")[0]) > 0]
    return c[0].split("s ")[0] + " s" if c else "-"
def started_while_stopped(s):
    return sum(1 for r in s["frames"] if r["t"] >= s["stop_begins_s"] - 1e-6 and r["kmh"] == 0 and r["note"] == "起步")
print(f"before: ruralav {b['version']} with only the steering time-out (no rule on the speed read from the picture)")
print(f"after : ruralav {a['version']} final")
print("under throttle = started with AT+C200 and the throttle not released, according to the commands issued")
print()
print(f"{'recording':11s} {'stop at s':>9s} {'lasts s':>7s} {'vehicle then':>13s} {'frames at':>9s} | {'BEFORE under':>12s} {'until':>6s} {'Y254':>6s} {'X200':>6s} | {'AFTER under':>11s} {'until':>6s} {'Y254':>6s} {'X200':>6s} | start again before / after")
print(f"{'':11s} {'':>9s} {'':>7s} {'':>13s} {'0 km/h':>9s} | {'throttle':>12s} {'s':>6s} {'s':>6s} {'s':>6s} | {'throttle':>11s} {'s':>6s} {'s':>6s} {'s':>6s} |")
tot = [0, 0, 0, 0, 0]
f = lambda v: "-" if v is None else f"{v:.2f}"
for x, y in zip(b["stops"], a["stops"]):
    assert (x["recording"], x["stop_begins_s"]) == (y["recording"], y["stop_begins_s"])
    print(f"{x['recording']:11s} {x['stop_begins_s']:9.2f} {x['car_moves_again_s'] - x['stop_begins_s']:7.1f} "
          f"{'under throttle' if x['vehicle_under_throttle_when_the_car_stopped'] else 'not rolling':>13s} {x['frames_at_0_kmh']:9d} | "
          f"{x['at_0_kmh_under_throttle']:12d} {x['under_throttle_until_s_after_stop']:6.2f} {f(x['throttle_released_s_after_stop']):>6s} {f(x['brake_s_after_stop']):>6s} | "
          f"{y['at_0_kmh_under_throttle']:11d} {y['under_throttle_until_s_after_stop']:6.2f} {f(y['throttle_released_s_after_stop']):>6s} {f(y['brake_s_after_stop']):>6s} | {restart(x)} / {restart(y)}")
    tot[0] += x["frames_at_0_kmh"]; tot[1] += x["at_0_kmh_under_throttle"]; tot[2] += y["at_0_kmh_under_throttle"]
    tot[3] += bool(x["at_0_kmh_under_throttle"]); tot[4] += bool(y["at_0_kmh_under_throttle"])
print()
print(f"{len(b['stops'])} stops, {tot[0]} frames on which the picture reads 0 km/h")
print(f"vehicle under throttle on those frames: before {tot[1]} frames in {tot[3]} stops; after {tot[2]} frame(s) in {tot[4]} stop(s)")
print(f"longest: before {max(s['under_throttle_until_s_after_stop'] for s in b['stops']):.2f} s after the stop began; after {max(s['under_throttle_until_s_after_stop'] for s in a['stops']):.2f} s")
print(f"start commands (AT+C200) issued while the picture read 0 km/h: before {sum(any(e.endswith('AT+C200') and 0 <= float(e.split('s ')[0]) for e in s['commands_from_the_stop_on']) and started_while_stopped(s) > 0 for s in b['stops'])} stops; after {sum(started_while_stopped(s) > 0 for s in a['stops'])} stops")
same = all([(r["frame"], r["kmh"], r["advice"], r["steering"]) for r in x["frames"]] == [(r["frame"], r["kmh"], r["advice"], r["steering"]) for r in y["frames"]] for x, y in zip(b["stops"], a["stops"]))
print(f"the recognition gave the same speed, advice and steering availability on every frame of both runs: {same}")
