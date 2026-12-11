"""Per-bend steering-suggestion report on the replay CSVs of all videos.

A bend is a stretch where the measured yaw rate (9-frame median) stays at or
above ``--yaw`` deg/s for at least ``--min-s`` seconds (gaps under 0.5 s merged).
For each bend:
  peak     largest |steering suggestion| (deg)
  wobble   total variation of the suggestion / (2 * peak). 1.0 = one smooth
           rise and return; 2.0 = the wheel is swung through the bend twice.
  rev10    direction reversals of the suggestion larger than 10 deg
  rawjump  P90 of the frame-to-frame change of the unfiltered target (deg)
  ratio    median |suggestion| / median |angle implied by measured yaw and speed|
           (same bicycle model and reference parameters; not a ground truth)
  blank    frames in the bend without a suggestion
  refrev   the same reversal count on the reference (angle implied by measured
           yaw and speed, 1 s median): reversals the drive itself contains (S-bends)
  exit     delay (s) at the end of the bend: time from the reference falling below
           half of its level in the bend (and staying there) to the suggestion doing so
  zero     delay (s) from the reference returning to straight (below 10 deg, sustained)
           to the suggestion returning below 10 deg; "late" counts bends above 1 s
  entry    delay (s) at the start of the bend: time from the reference exceeding 10 deg in the
           bend's direction (sustained 0.5 s) to the suggestion doing so; "ehalf" the same for
           half of the reference level in the bend. Bends already turning 3 s before are skipped.
  false    whole video: excursions of the suggestion away from zero while the reference
           (1 s median, +-0.5 s around the excursion) never reaches 8 deg (straight-road triggers)
  lag      delay (s) of the suggestion against that reference, from the best
           cross-correlation shift over the whole video (positive = suggestion late)
Engineering regression on the development videos; no steering ground truth.

Usage: python tools/bend_steering_report.py --csv <replay dir> [--list 15] [--out bends.csv]
"""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

VIDEOS = ["云E29415_1", "云E29415_2", "云E29729_1", "云E29729_2"]


def reversals(values, threshold):
    """Count swings larger than threshold between successive local extremes."""
    values = values[np.isfinite(values)]
    if len(values) < 3:
        return 0
    count, anchor, direction = 0, values[0], 0
    for v in values[1:]:
        if direction >= 0 and v < anchor-threshold:
            count += direction > 0
            direction, anchor = -1, v
        elif direction <= 0 and v > anchor+threshold:
            count += direction < 0
            direction, anchor = 1, v
        elif (direction > 0 and v > anchor) or (direction < 0 and v < anchor):
            anchor = v
    return count


def bends(df, yaw_min, min_frames, fps=16.):
    yaw = df.yaw.abs().rolling(9, center=True, min_periods=3).median().fillna(0.).to_numpy()
    on = (yaw >= yaw_min) & (df.speed.to_numpy() > 2.)
    gap = int(.5*fps)
    idx = np.flatnonzero(on)
    if not len(idx):
        return []
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i-prev > gap:
            runs.append((start, prev))
            start = i
        prev = i
    runs.append((start, prev))
    return [(a, b) for a, b in runs if b-a+1 >= min_frames]


def analyse(df, yaw_min, min_s):
    rows = []
    for a, b in bends(df, yaw_min, int(min_s*16)):
        lo, hi = max(0, a-8), min(len(df)-1, b+8)            # include entry and exit
        part = df.iloc[lo:hi+1]
        steer = part.steer_deg.to_numpy(float)
        ok = np.isfinite(steer)
        if ok.sum() < 8:
            rows.append(dict(frame=int(part.frame.iloc[0]), frames=len(part), peak=math.nan, wobble=math.nan,
                             rev10=0, rawjump=math.nan, ratio=math.nan, blank=int((~ok).sum())))
            continue
        peak = float(np.nanmax(np.abs(steer)))
        variation = float(np.nansum(np.abs(np.diff(steer[ok]))))
        raw = part.steer_raw.to_numpy(float)
        jumps = np.abs(np.diff(raw))
        kin = part.kin_deg.abs().median()
        reference = part.kin_deg.rolling(17, center=True, min_periods=5).median().to_numpy(float)
        rows.append(dict(frame=int(part.frame.iloc[0]), frames=len(part), peak=round(peak, 1),
                         wobble=round(variation/max(2.*peak, 1e-6), 2), rev10=reversals(steer, 10.),
                         rawjump=round(float(np.nanquantile(jumps, .9)), 1) if np.isfinite(jumps).any() else math.nan,
                         ratio=round(float(np.nanmedian(np.abs(steer))/kin), 2) if kin and kin > 1 else math.nan,
                         blank=int((~ok).sum()), refrev=reversals(reference, 10.),
                         **exit_delays(df, a, b), **entry_delays(df, a, b), yaw=round(float(part.yaw.abs().median()), 1),
                         speed=round(float(part.speed.median()), 1)))
    return pd.DataFrame(rows)


def _settle(values, level, start, hold=8):
    """First index >= start from which |values| stays below level for ``hold`` frames."""
    below = np.abs(values) < level
    for i in range(start, len(values)-hold):
        if below[i:i+hold].all():
            return i
    return None


def exit_delays(df, a, b, fps=16.):
    """How late the suggestion unwinds at the end of bend [a, b] (row indices)."""
    lo, hi = max(0, a), min(len(df)-1, b+96)
    reference = df.kin_deg.rolling(9, center=True, min_periods=3).median().to_numpy(float)[lo:hi+1]
    steer = df.steer_deg.to_numpy(float)[lo:hi+1]
    inside = slice(0, b-lo+1)
    level = np.nanmedian(np.abs(reference[inside]))
    out = dict(exit=math.nan, zero=math.nan)
    if not math.isfinite(level) or level < 15.:
        return out
    start = max(0, (b-lo)-40)
    reference = np.where(np.isfinite(reference), reference, np.inf)
    steer = np.where(np.isfinite(steer), steer, np.inf)
    for key, threshold in (("exit", .5*level), ("zero", 10.)):
        r, s = _settle(reference, threshold, start), _settle(steer, threshold, start)
        if r is not None and s is not None:
            out[key] = round((s-r)/fps, 2)
    return out


def _rise(values, level, start, hold=8):
    """First index >= start from which values stay above level for ``hold`` frames."""
    above = values > level
    for i in range(start, len(values)-hold):
        if above[i:i+hold].all():
            return i
    return None


def entry_delays(df, a, b, fps=16.):
    """How late the suggestion rises at the start of bend [a, b] (row indices)."""
    lo, hi = max(0, a-48), min(len(df)-1, b)
    reference = df.kin_deg.rolling(9, center=True, min_periods=3).median().to_numpy(float)[lo:hi+1]
    steer = df.steer_deg.to_numpy(float)[lo:hi+1]
    inside = reference[a-lo:]
    out = dict(entry=math.nan, ehalf=math.nan)
    if not np.isfinite(inside).any():
        return out
    signed = float(np.nanmedian(inside))
    level = abs(signed)
    if level < 15.:
        return out
    sign = 1. if signed > 0 else -1.
    reference = np.where(np.isfinite(reference), sign*reference, -np.inf)
    steer = np.where(np.isfinite(steer), sign*steer, -np.inf)
    for key, threshold in (("entry", 10.), ("ehalf", .5*level)):
        r = _rise(reference, threshold, 0)
        if r is None or r == 0:          # already turning at the start of the window
            continue
        s = _rise(steer, threshold, max(0, r-16))
        if s is not None:
            out[key] = round((s-r)/fps, 2)
    return out


def false_triggers(df):
    reference = df.kin_deg.rolling(17, center=True, min_periods=5).median().abs().fillna(0.).to_numpy(float)
    steer = np.nan_to_num(df.steer_deg.to_numpy(float))
    active = np.abs(steer) > .5
    edges = np.diff(np.r_[0, active.astype(np.int8), 0])
    count = 0
    for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if reference[max(0, start-8):stop+8].max() < 8.:
            count += 1
    return count


def lag_seconds(df, fps=16.):
    reference = df.kin_deg.rolling(9, center=True, min_periods=3).median()
    best, value = 0, -2.
    for shift in range(-8, 33):
        pair = pd.concat([df.steer_deg, reference.shift(shift)], axis=1).dropna()
        if len(pair) < 200:
            continue
        r = float(np.corrcoef(pair.iloc[:, 0], pair.iloc[:, 1])[0, 1])
        if r > value:
            best, value = shift, r
    return best/fps, value


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--yaw", type=float, default=5.)
    parser.add_argument("--min-s", type=float, default=1.5)
    parser.add_argument("--list", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    everything = []
    print(f"{'video':<10} {'bends':>5} {'wob50':>6} {'wob90':>6} {'wob>1.5':>7} {'rev10':>6} {'rawj50':>6} "
          f"{'ratio50':>7} {'ratio10':>7} {'blank':>6} {'peak50':>6} {'refrev':>6} {'lag_s':>6} {'corr':>5} "
          f"{'exit50':>6} {'exit90':>6} {'zero50':>6} {'zero90':>6} {'late':>4} "
          f"{'ent50':>6} {'ent90':>6} {'ehf50':>6} {'ehf90':>6} {'ent_n':>5} {'false':>5}")
    for video in VIDEOS:
        path = args.csv/f"{video}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, encoding="utf-8-sig")
        for key in ("steer_deg", "steer_raw", "kin_deg"):
            df[key] = pd.to_numeric(df.get(key), errors="coerce")
        b = analyse(df, args.yaw, args.min_s)
        b.insert(0, "video", video)
        everything.append(b)
        print(f"{video[-8:]:<10} {len(b):>5} {b.wobble.median():>6.2f} {b.wobble.quantile(.9):>6.2f} "
              f"{int((b.wobble > 1.5).sum()):>7} {int(b.rev10.sum()):>6} {b.rawjump.median():>6.1f} "
              f"{b.ratio.median():>7.2f} {b.ratio.quantile(.1):>7.2f} {int(b.blank.sum()):>6} {b.peak.median():>6.1f} {int(b.refrev.sum()):>6} "
              f"{lag_seconds(df)[0]:>6.2f} {lag_seconds(df)[1]:>5.2f} {b.exit.median():>6.2f} {b.exit.quantile(.9):>6.2f} "
              f"{b.zero.median():>6.2f} {b.zero.quantile(.9):>6.2f} {int((b.zero > 1.).sum()):>4} "
              f"{b.entry.median():>6.2f} {b.entry.quantile(.9):>6.2f} {b.ehalf.median():>6.2f} {b.ehalf.quantile(.9):>6.2f} "
              f"{int(b.entry.notna().sum()):>5} {false_triggers(df):>5}")
    total = pd.concat(everything, ignore_index=True)
    if args.list:
        print(total.sort_values("wobble", ascending=False).head(args.list).to_string(index=False))
    if args.out:
        total.to_csv(args.out, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
