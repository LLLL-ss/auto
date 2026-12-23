"""Install the CARLA wheel into this folder without changing global packages."""
from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
# The legacy 1.0 installer extracts its own archive beside this script.
RUNTIME = ROOT / "runtime"
TARGET = ROOT / "PythonAPI" / "site-packages"


def main() -> int:
    if sys.maxsize <= 2**32:
        print("CARLA Windows Python API requires 64-bit Python.")
        return 2

    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    wheels = sorted(RUNTIME.rglob("*.whl"))
    compatible = [path for path in wheels if tag in path.name and "win_amd64" in path.name]
    compatible += [path for path in wheels if "py3-none-win_amd64" in path.name and path not in compatible]
    if not compatible:
        print(f"No Windows x64 CARLA wheel for Python {tag} was found under {RUNTIME}.")
        if wheels:
            print("Available wheels:")
            for wheel in wheels:
                print(f"  {wheel}")
        return 2

    TARGET.mkdir(parents=True, exist_ok=True)
    wheel = compatible[0]
    print(f"Python: {platform.python_version()} ({platform.architecture()[0]})")
    print(f"Wheel:  {wheel}")
    print(f"Target: {TARGET}")
    result = subprocess.run([
        sys.executable, "-m", "pip", "install", "--no-deps", "--upgrade",
        "--target", str(TARGET), str(wheel),
    ])
    if result.returncode:
        return result.returncode

    check = subprocess.run([
        sys.executable, "-c",
        f"import sys; sys.path.insert(0, {str(TARGET)!r}); import carla; print('CARLA Python API:', getattr(carla, '__version__', 'import OK'))",
    ])
    return check.returncode


if __name__ == "__main__":
    raise SystemExit(main())
