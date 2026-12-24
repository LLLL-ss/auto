import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ruralav  # noqa: E402,F401
from ruralav import config  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _qt_application():
    """Keep one QApplication alive across GUI modules and their queued events."""
    widgets = sys.modules.get("PyQt5.QtWidgets")
    if widgets is not None:
        return widgets.QApplication.instance() or widgets.QApplication([])


@pytest.fixture(scope="session")
def _vehicle_settings_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("vehicle_settings")


# 固定一组符合“数值越小驱动力越大”的测试值；仅测试时序，不代表实车标定。
TEST_THROTTLE = {"cruise": 180, "slow": 185, "step": 5}


@pytest.fixture(autouse=True)
def _fixed_test_throttle(monkeypatch):
    original = config._load_yaml

    def load(path):
        data = original(path)
        if Path(path).resolve() == Path(config.DEFAULT_CONFIG).resolve():
            data.setdefault("vehicle", {}).setdefault("throttle", {}).update(TEST_THROTTLE)
        return data
    monkeypatch.setattr(config, "_load_yaml", load)


@pytest.fixture(autouse=True)
def _isolated_vehicle_settings(monkeypatch, _vehicle_settings_dir):
    """The operator's saved vehicle link (configs/vehicle_adjustment.json) must not leak into tests, nor tests into it."""
    path = _vehicle_settings_dir / "vehicle_adjustment.json"
    monkeypatch.setattr(config, "vehicle_settings_path", lambda: path)
    monkeypatch.setattr(config, "vehicle_history_path", lambda: _vehicle_settings_dir / "vehicle_history.json")
    yield
    for name in ("vehicle_adjustment.json", "vehicle_carla_adjustment.json", "vehicle_carla_lane_adjustment.json",
                 "vehicle_carla_vision_adjustment.json", "vehicle_live_adjustment.json", "vehicle_history.json"):
        (_vehicle_settings_dir / name).unlink(missing_ok=True)


def pytest_configure(config):
    if config.option.basetemp is None:
        project_root = Path(__file__).resolve().parents[3]
        config.option.basetemp = str(project_root / "测试&运行缓存" / "测试结果" / "pytest-tmp")
