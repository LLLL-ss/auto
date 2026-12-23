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
    from PyQt5.QtCore import QTimer
    from PyQt5.QtWidgets import QApplication, QDialog, QLabel

    import launch

    app = QApplication.instance() or QApplication([])
    ticks = []

    def slow_scan(root, days):
        time.sleep(.25)
        return CleanupPlan(Path(root), datetime.now(), (), 0)

    monkeypatch.setattr(launch, "scan_old_files", slow_scan)
    clock = QTimer()
    clock.timeout.connect(lambda: ticks.append(time.monotonic()))
    clock.start(20)
    started = time.monotonic()
    state = {"done": False}

    def close_when_ready():
        dialogs = [w for w in app.topLevelWidgets() if isinstance(w, QDialog)]
        if dialogs:
            summary = dialogs[-1].findChild(QLabel, "summary")
            if summary is not None and "符合条件的文件" in summary.text():
                assert len(ticks) >= 8
                dialogs[-1].accept()
                state["done"] = True
                app.quit()
                return
        if time.monotonic() - started > 2.:
            app.quit()
            raise AssertionError("清理对话框没有在后台扫描完成")
        QTimer.singleShot(20, close_when_ready)

    QTimer.singleShot(0, lambda: launch.cleanup_dialog())
    QTimer.singleShot(20, close_when_ready)
    app.exec_()
    assert state["done"]
