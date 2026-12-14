"""A configuration that cannot be used is reported with its reason, also when there is no console to read."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from ruralav import pipeline  # noqa: E402,F401  (torch before Qt on Windows)
import pytest  # noqa: E402
from PyQt5.QtCore import QTimer  # noqa: E402
from PyQt5.QtWidgets import QApplication, QDialog, QLabel  # noqa: E402

import main as entry  # noqa: E402
from ruralav.config import ConfigError, load_config  # noqa: E402
from ruralav.config import PROJECT_ROOT  # noqa: E402
from ruralav.geometry.calibration import build_camera, load_calibration, vehicle_params  # noqa: E402
from ruralav.gui import app as gui_app  # noqa: E402


def write(tmp_path, content):
    path = tmp_path / "edited.yaml"
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def test_a_syntax_error_in_an_edited_file_names_the_file_and_the_line(tmp_path):
    path = write(tmp_path, "vehicle:\n  timing: {steer_timeout_s: 0\n")          # the bracket is never closed
    with pytest.raises(ConfigError) as error:
        load_config(path)
    assert "edited.yaml" in str(error.value) and "YAML" in str(error.value) and "第 3 行" in str(error.value)


def test_a_file_saved_in_another_encoding_says_so(tmp_path):
    path = write(tmp_path, "vehicle:\n  log:\n    dir: 输出\n".encode("gbk"))
    with pytest.raises(ConfigError, match="UTF-8"):
        load_config(path)


def test_a_file_saved_with_a_byte_order_mark_is_read_as_before(tmp_path):
    path = write(tmp_path, "\ufeffvehicle:\n  timing:\n    steer_timeout_s: 2.5\n")
    assert load_config(path)["vehicle"]["timing"]["steer_timeout_s"] == 2.5


@pytest.mark.parametrize("content, reason", [
    (None, "配置文件不存在"),
    ("vehicle:\n  timing: {steer_timeout_s: 0\n", "配置文件格式错误"),
    ("vehicle:\n  timing:\n    steer_timeout_s: -3\n", "vehicle.timing.steer_timeout_s"),
])
def test_the_window_that_cannot_be_built_leaves_a_message_instead_of_nothing(tmp_path, monkeypatch, content, reason):
    """Started without a console (启动软件.cmd), a traceback is seen by nobody: the software seemed not to start."""
    QApplication.instance() or QApplication([])
    shown = []
    monkeypatch.setattr(gui_app, "_show_message", lambda title, text: shown.append((title, text)))
    path = tmp_path / "absent.yaml" if content is None else write(tmp_path, content)
    assert gui_app.run_gui(None, str(path)) == 2
    assert len(shown) == 1 and shown[0][0] == "软件无法启动"
    assert reason in shown[0][1] and "配置有误" in shown[0][1] and "Traceback" not in shown[0][1]


def test_an_error_that_is_not_about_the_configuration_is_shown_with_its_kind(monkeypatch):
    QApplication.instance() or QApplication([])
    shown = []
    monkeypatch.setattr(gui_app, "_show_message", lambda title, text: shown.append((title, text)))

    def broken(_config):
        raise RuntimeError("显示设备不可用")

    from ruralav.gui import main_window
    monkeypatch.setattr(main_window, "MainWindow", broken)
    assert gui_app.run_gui() == 2
    assert shown == [("软件无法启动", "软件启动时出错：\n\nRuntimeError: 显示设备不可用")]


def test_the_message_is_a_dialog_that_waits_for_the_operator(tmp_path):
    """The product's own dialog, opened for real: it shows the reason and returns once it is confirmed."""
    app = QApplication.instance() or QApplication([])
    seen = []

    def confirm():
        dialog = app.activeModalWidget()
        if not isinstance(dialog, QDialog):
            QTimer.singleShot(50, confirm)
            return
        seen.append((dialog.windowTitle(), dialog.findChild(QLabel).text()))
        dialog.accept()

    QTimer.singleShot(50, confirm)
    assert gui_app.run_gui(None, str(tmp_path / "absent.yaml")) == 2
    assert seen and seen[0][0] == "软件无法启动" and "配置文件不存在" in seen[0][1] and "absent.yaml" in seen[0][1]


def test_the_command_line_reports_a_configuration_error_without_a_traceback(tmp_path, capsys):
    path = write(tmp_path, "vehicle:\n  timing:\n    estop_repeat: 9\n")
    assert entry.main(["info", "no_such_video.mp4", "--config", str(path)]) == 2
    assert entry.main(["process", "no_such_video.mp4", "--config", str(path)]) == 2
    captured = capsys.readouterr()
    assert captured.err.count("配置错误：vehicle.timing.estop_repeat") == 2 and "Traceback" not in captured.err


def test_live_command_forwards_autoplay_and_vehicle_connection(monkeypatch):
    received = {}

    def start_gui(*args, **kwargs):
        received.update(kwargs)
        return 0

    monkeypatch.setattr(gui_app, "run_gui", start_gui)

    assert entry.main(["live", "http://127.0.0.1:18080/video", "--speed", "10",
                       "--connect-vehicle", "--autoplay"]) == 0
    assert received["connect_vehicle"] is True
    assert received["autoplay_live"] is True
    assert received["live"]["speed_kmh"] == 10.


def test_carla_client_config_loads_the_simulated_camera_and_vehicle_geometry():
    project = PROJECT_ROOT.parent.parent
    config = load_config(project / "CARLA" / "client_carla.yaml")
    calibration = load_calibration(config)
    camera = build_camera(config, 640, 480, calibration, None)
    vehicle = vehicle_params(calibration)

    assert camera.calibrated and camera.unit == "m"
    assert camera.height_m == pytest.approx(1.35)
    assert vehicle["wheelbase_m"] == pytest.approx(2.861)
    assert vehicle["rear_axle_to_camera_m"] == pytest.approx(2.989)
