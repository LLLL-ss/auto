"""The final candidate against the earlier runs of the same windows, frame by frame.

  python final_digest_check.py [--final fps3] [--earlier fps2]

For each window the per-frame results of <final>\\<w>_final_r1.json are compared with those of
<earlier>\\<w>_nolook_r1.json (the same settings, before the early B2 inference was taken out of the source)
and <earlier>\\<w>_off_r1.json (optical flow measured in the main process as in the unmodified software).
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, {int(frame): values for frame, values in data["digests"]}


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--final", default="fps3")
    a.add_argument("--earlier", default="fps2")
    args = a.parse_args()
    total = 0
    for path in sorted((HERE/args.final).glob("*_final_r1.json")):
        window = path.name.split("_")[0]
        data, final = load(path)
        print(f"window {window}: {data['video']} from frame {data['start']}, {len(final)} frames, {data['fps']:.2f} frames per second")
        for variant in ("nolook", "off"):
            other_data, other = load(HERE/args.earlier/f"{window}_{variant}_r1.json")
            frames = sorted(set(final) | set(other))
            bad = [f for f in frames if final.get(f) != other.get(f)]
            total += len(bad)
            keys = sorted({k for f in bad for k in set(final.get(f, {})) | set(other.get(f, {}))
                           if final.get(f, {}).get(k) != other.get(f, {}).get(k)})
            print(f"   against {variant:7s} ({other_data['fps']:.2f} frames per second): {len(bad)} of {len(frames)} frames differ"
                  + (f" in {keys}, first {bad[:5]}" if bad else ""))
    print(f"frames that differ in total: {total}")


if __name__ == "__main__":
    main()
