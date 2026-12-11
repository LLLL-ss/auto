"""Rebuild the source tree as it was before the second round of fixes, with the current tests on top.

  python make_tree_before.py --old <v0.32.1_修改前.zip 解压出的目录> --out <新目录>

  v0.32.1 snapshot (--old)
  + the first round's changes, from the diffs in 第一轮差异/ (made before the second round started, against the
    v0.32.1 snapshot): each is applied to the v0.32.1 file, checking every context and removed line
  + the current tests (which include the second round's new tests)

The first round was never archived as a whole; this is how its state was recovered. The result is only for
running the new tests against the old code:

  cd <新目录>/01_软件/rural_av_sim
  python -m pytest -q -p no:cacheprovider tests/test_vehicle_controller.py tests/test_vehicle_link.py ^
      tests/test_vehicle_cli.py tests/test_vehicle_gui.py
"""
import argparse
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = Path(r"D:\codex_paper\自动驾驶项目")
REL = Path("01_软件") / "rural_av_sim"
ROUND_1 = ("ruralav/vehicle/controller.py", "ruralav/vehicle/link.py", "ruralav/gui/worker.py",
           "ruralav/gui/main_window.py", "ruralav/gui/vehicle_panel.py", "ruralav/gui/widgets.py",
           "ruralav/frontend_process.py", "ruralav/pipeline.py", "ruralav/export.py")


def apply(old: list[str], diff: list[str]) -> list[str]:
    out, at, i = [], 0, 0
    while i < len(diff) and not diff[i].startswith("@@"):
        i += 1
    while i < len(diff):
        start = int(re.match(r"@@ -(\d+)", diff[i]).group(1)) - 1
        out.extend(old[at:start])
        at, i = start, i + 1
        while i < len(diff) and not diff[i].startswith("@@"):
            mark, text = diff[i][0], diff[i][1:]
            if mark in " -":
                assert old[at] == text, (at + 1, old[at], text)
                if mark == " ":
                    out.append(text)
                at += 1
            else:
                assert mark == "+", diff[i]
                out.append(text)
            i += 1
    return out + old[at:]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--old", type=Path, required=True, help="folder holding the extracted v0.32.1 snapshot")
    a.add_argument("--out", type=Path, required=True, help="folder to create")
    a.add_argument("--diffs", type=Path, default=HERE / "第一轮差异")
    a.add_argument("--tests", type=Path, default=PROJECT / REL / "tests", help="tests to put on top")
    args = a.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    shutil.copytree(args.old, args.out)
    app = args.out / REL
    for rel in ROUND_1:
        old = (args.old / REL / rel).read_text("utf8").splitlines(keepends=True)
        diff = (args.diffs / f"diff_{rel.replace('/', '_')}.diff").read_text("utf8").splitlines(keepends=True)
        rebuilt = apply(old, diff)
        (app / rel).write_text("".join(rebuilt), "utf8", newline="\n")
        print(f"{rel}: {len(old)} lines in v0.32.1 -> {len(rebuilt)} after the first round")
    shutil.rmtree(app / "tests")
    shutil.copytree(args.tests, app / "tests", ignore=shutil.ignore_patterns("__pycache__"))
    assert not (app / "ruralav" / "gui" / "errors.py").exists()
    print("tree:", app)


if __name__ == "__main__":
    main()
