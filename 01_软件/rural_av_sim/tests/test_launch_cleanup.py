"""The startup cache dialog must keep Qt responsive while it scans."""
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from runtime_cache import CleanupPlan  # noqa: E402


def test_cleanup_dialog_scans_in_background(monkeypatch):
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtWidgets import QApplication, QDialog, QLabel

    import launch

    app = QApplication.instance() or QApplication([])
    ticks = []

    def slow_scan(root, days):
        time.sleep(.25)
        return CleanupPlan(Path(root), datetime.now(), (), 0)

    monkeypatch.setattr(launch, "scan_old_files", slow_scan)
    # The suite can own many hidden dialogs. Drive only this modal child
    # and let its own event loop run, without quitting the shared QApplication.
    parent = QDialog()
    clock = QTimer(parent)
    # On Windows the coarse timer can round 20 ms to two 15.6 ms ticks.
    # Sample the event loop with the same clock type as the live preview.
    clock.setTimerType(Qt.PreciseTimer)
    started = time.monotonic()
    done = False

    def close_when_ready():
        nonlocal done
        ticks.append(time.monotonic())
        dialog = parent.findChild(QDialog)
        if dialog is None or app.activeModalWidget() is not dialog:
            return
        summary = dialog.findChild(QLabel, "summary")
        done = summary is not None and "符合条件的文件" in summary.text()
        if done or ticks[-1] - started > 2.:
            dialog.reject()

    clock.timeout.connect(close_when_ready)
    clock.start(20)
    try:
        launch.cleanup_dialog(parent)
    finally:
        clock.stop()
        parent.deleteLater()
    assert done, "清理对话框没有在后台扫描完成"
    assert len(ticks) >= 8
