"""How does the configuration loader report a file that cannot be used? (read-only for the project)"""
import sys, tempfile, traceback
from pathlib import Path
sys.path.insert(0, r"d:\codex_paper\自动驾驶项目\01_软件\rural_av_sim")
from ruralav.config import ConfigError, load_config

CASES = {
    "missing file": None,
    "yaml syntax error (a tab / unbalanced bracket)": "vehicle:\n  timing: {steer_timeout_s: 0\n",
    "top level is a list": "- a\n- b\n",
    "a section given as a number": "vehicle: 5\n",
    "vehicle.timing given as a number": "vehicle:\n  timing: 3\n",
    "advisory_map given as a list": "vehicle:\n  advisory_map: [CRUISE, SLOW]\n",
    "gui given as text": "gui: fast\n",
    "not utf-8 (gbk bytes)": "vehicle:\n  log:\n    dir: 输出\n".encode("gbk"),
    "empty file": "",
    "a wrong value type": "vehicle:\n  timing:\n    steer_timeout_s: one\n",
}
with tempfile.TemporaryDirectory() as tmp:
    for name, content in CASES.items():
        path = Path(tmp) / "case.yaml"
        if content is None:
            path = Path(tmp) / "absent.yaml"
        elif isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
        try:
            load_config(path)
            print(f"{name:48s} -> accepted")
        except ConfigError as exc:
            print(f"{name:48s} -> ConfigError: {str(exc)[:110]}")
        except Exception as exc:  # noqa: BLE001
            last = traceback.extract_tb(exc.__traceback__)[-1]
            print(f"{name:48s} -> {type(exc).__name__} (not a ConfigError) at {Path(last.filename).name}:{last.lineno}: {str(exc).splitlines()[0][:90]}")
