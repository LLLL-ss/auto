"""导出对话框与后台导出线程。"""
from __future__ import annotations

import traceback
import copy

from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                             QHBoxLayout, QLineEdit, QPushButton)

from ..config import resolve_path
from ..export import export_session


class ExportWorker(QThread):
    progress = pyqtSignal(int, int, float)
    done = pyqtSignal(str, object)
    failed = pyqtSignal(str)

    def __init__(self, cfg, video, out_dir, start_s, end_s, write_video, layers, parent=None):
        super().__init__(parent)
        self.args = (copy.deepcopy(cfg), video, out_dir, start_s, end_s, write_video, layers)
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self) -> None:
        try:
            cfg, video, out_dir, s, e, wv, layers = self.args
            folder, summ = export_session(cfg, video, out_dir, s, e, wv, layers,
                                          progress=lambda a, b, f: self.progress.emit(a, b, f),
                                          should_stop=lambda: self._stop)
            self.done.emit(str(folder), summ)
        except Exception:
            self.failed.emit(traceback.format_exc())


class ExportDialog(QDialog):
    def __init__(self, cfg: dict, duration_s: float, cur_s: float, parent=None, *, recorded=False):
        super().__init__(parent)
        self.setWindowTitle("导出车辆转向角度与标注视频")
        f = QFormLayout(self)
        self.start = QDoubleSpinBox()
        self.end = QDoubleSpinBox()
        for sb in (self.start, self.end):
            # Set precision first. Qt rounds the range as well as the current value.
            if recorded:
                sb.setDecimals(9)
            sb.setRange(0, duration_s)
            if not recorded:
                sb.setDecimals(1)
            sb.setSuffix(" s")
        self.start.setValue(cur_s)
        self.end.setValue(min(duration_s, cur_s + 60))
        f.addRow("起始时间", self.start)
        f.addRow("结束时间", self.end)
        btn_all = QPushButton("整段视频")
        btn_all.clicked.connect(lambda: (self.start.setValue(0), self.end.setValue(duration_s)))
        f.addRow("", btn_all)
        self.video = QCheckBox("导出标注视频（annotated.mp4）")
        self.video.setChecked(bool(cfg["export"]["video"]))
        f.addRow(self.video)
        row = QHBoxLayout()
        self.out = QLineEdit(str(resolve_path(cfg["export"]["out_dir"])))
        b = QPushButton("浏览…")
        b.clicked.connect(self._browse)
        row.addWidget(self.out)
        row.addWidget(b)
        f.addRow("输出目录", row)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "选择输出目录", self.out.text())
        if d:
            self.out.setText(d)

    def values(self) -> tuple[float, float, bool, str]:
        return self.start.value(), self.end.value(), self.video.isChecked(), self.out.text()
