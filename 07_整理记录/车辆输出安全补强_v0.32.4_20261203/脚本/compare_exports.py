"""Does the software's own export give the same data before and after this round of changes?

  python compare_exports.py            run from 01_软件/rural_av_sim

The pre-change snapshot (v0.32.3_修改前.zip) is unpacked to a temporary folder and its code exports two
stretches with the project's models and settings; the working tree exports the same stretches; every CSV is
compared column by column. Timing columns differ between any two runs and are counted separately.
"""
import csv
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

APP = Path.cwd()
PROJECT = APP.parents[1]
RECORD = Path(__file__).resolve().parents[1]
VIDEOS = PROJECT / "02_原始数据" / "行车录像"
STRETCHES = (("云E29415_1", 133., 143.), ("云E29729_1", 60., 70.))
TIMING = ("_ms", "fps", "throughput", "latency")
RUN = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import ruralav
from ruralav import export
from ruralav.config import load_config
folder, summary = export.export_session(load_config(), sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), False)
print(ruralav.__version__, Path(export.__file__).parent, folder.name, summary["frames"], sep="|")
"""


def export(tree: Path, video: Path, out: Path, start: float, end: float):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
               RURALAV_RESOURCE_DIR=str(APP))                    # models, configs and calibration of the project
    done = subprocess.run([sys.executable, "-c", RUN, str(tree), str(video), str(out), str(start), str(end)], cwd=tree,
                          env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    line = done.stdout.strip().splitlines()[-1] if done.returncode == 0 else done.stderr[-1500:]
    version, code, folder, frames = line.split("|")
    return version, code, out / folder, int(frames)


def rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    with tempfile.TemporaryDirectory(prefix="ruralav_before_") as scratch:
        scratch = Path(scratch)
        with zipfile.ZipFile(RECORD / "v0.32.3_修改前.zip") as archive:
            archive.extractall(scratch / "tree")
        before_tree = scratch / "tree" / "01_软件" / "rural_av_sim"
        for name, start, end in STRETCHES:
            video = next(VIDEOS.glob(f"{name}*.mp4"))
            old = export(before_tree, video, scratch / "old", start, end)
            new = export(APP, video, scratch / "new", start, end)
            print(f"{video.name} {start:g}–{end:g} s: before = version {old[0]} ({old[3]} frames), now = version {new[0]} ({new[3]} frames)")
            for file in sorted(p.name for p in old[2].glob("*.csv")):
                a, b = rows(old[2] / file), rows(new[2] / file)
                if len(a) != len(b) or (a and a[0].keys() != b[0].keys()):
                    print(f"  {file}: {len(a)} / {len(b)} rows; same columns: {bool(a) and bool(b) and a[0].keys() == b[0].keys()}")
                    continue
                differing = {}
                for x, y in zip(a, b):
                    for key in x:
                        if x[key] != y[key]:
                            differing[key] = differing.get(key, 0)+1
                timing = {k: v for k, v in differing.items() if any(word in k for word in TIMING)}
                other = {k: v for k, v in differing.items() if k not in timing}
                print(f"  {file}: {len(a)} rows, {len(a[0]) if a else 0} columns; data columns that differ: "
                      f"{other if other else 'none'}; timing columns that differ: {len(timing)}")
            shutil.rmtree(scratch / "old")
            shutil.rmtree(scratch / "new")


if __name__ == "__main__":
    main()
