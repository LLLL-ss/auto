"""Run the test functions of one test file against another source tree (do the tests tell old from new?).

  python run_tests_on.py --tree tree\\ref tree\\cand\\tests\\test_signal_distance_memory.py
"""
import argparse
import importlib.util
import os
import sys
import traceback
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("file", type=Path)
    args = ap.parse_args()
    tree = args.tree.resolve()
    test_file = args.file.resolve()
    sys.path.insert(0, str(tree))
    sys.path.insert(1, str(test_file.parent))       # helpers imported from sibling test files
    os.chdir(tree)
    import ruralav
    print("ruralav from", Path(ruralav.__file__).parent)
    spec = importlib.util.spec_from_file_location(test_file.stem, test_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    passed = failed = 0
    for name in sorted(vars(module)):
        if not name.startswith("test_") or not callable(getattr(module, name)):
            continue
        try:
            getattr(module, name)()
            passed += 1
            print("  pass", name)
        except Exception as exc:                      # noqa: BLE001 - every failure is reported
            failed += 1
            last = traceback.extract_tb(exc.__traceback__)[-1]
            print(f"  FAIL {name}: {type(exc).__name__} at line {last.lineno}: {str(exc)[:100]}")
    print(f"{passed} passed, {failed} failed")


if __name__ == "__main__":
    main()
