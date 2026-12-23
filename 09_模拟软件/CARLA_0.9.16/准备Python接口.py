"""Install the official CARLA 0.9.16 Python wheel into this isolated runtime."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("RURALAV_CARLA_ROOT") or Path(__file__).parent).expanduser().resolve()
RUNTIME = ROOT / "runtime"
TARGET = ROOT / "PythonAPI" / "site-packages"

def main() -> int:
    if sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32:
        print("CARLA 0.9.16 package includes a 64-bit Python 3.12 wheel.")
        return 2
    wheels = list((RUNTIME / "PythonAPI" / "carla" / "dist").glob("carla-0.9.16-cp312-cp312-win_amd64.whl"))
    if len(wheels) != 1:
        print("Official CARLA 0.9.16 Python 3.12 wheel was not found in the runtime.")
        return 2
    TARGET.mkdir(parents=True, exist_ok=True)
    result = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--upgrade", "--target", str(TARGET), str(wheels[0])])
    if result.returncode:
        return result.returncode
    deps = subprocess.run([sys.executable, "-m", "pip", "install", "Pillow", "numpy==1.26.4",
                           "networkx>=3,<4", "Shapely>=2,<3"])
    if deps.returncode:
        return deps.returncode
    agents = RUNTIME / "PythonAPI" / "carla"
    check = subprocess.run([sys.executable, "-c",
                            f"import sys; sys.path[:0] = [{str(TARGET)!r}, {str(agents)!r}]; "
                            "import carla, PIL; from agents.navigation.basic_agent import BasicAgent; print(carla.__file__)"])
    return check.returncode

if __name__ == "__main__":
    raise SystemExit(main())
