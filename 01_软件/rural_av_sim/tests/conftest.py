import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ruralav  # noqa: E402,F401
from ruralav import config  # noqa: E402


@pytest.fixture(scope="session")
def _vehicle_settings_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("vehicle_settings")


# 车辆控制测试按这张油门表写的时序断言（起步 200 → 195 → 190 → 185 等）。实车默认值随标定改变
# （2026-12-11 实测要 170 以下车才动，默认改为 160/170、步长 10），测试仍固定用这张表，只检验时序逻辑。
TEST_THROTTLE = {"cruise": 185, "slow": 215, "step": 5}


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
    yield
    path.unlink(missing_ok=True)
