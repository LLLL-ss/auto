"""Start the collected project using paths relative to this folder."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from runtime_cache import CACHE_ROOT, format_bytes, recycle_old_files, scan_old_files

ROOT = Path(__file__).resolve().parent
APP = ROOT / "01_软件" / "rural_av_sim"
VIDEOS = ROOT / "02_原始数据" / "行车录像"
LOGS = CACHE_ROOT / "运行数据" / "启动日志"


def menu() -> int:
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QFont
    from PyQt5.QtWidgets import QApplication, QDialog, QLabel, QPushButton, QVBoxLayout

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling)
    app = QApplication([sys.argv[0]])
    app.setStyle('Fusion')
    app.setFont(QFont('Microsoft YaHei', 10))
    dialog = QDialog()
    dialog.setWindowTitle('自动驾驶项目')
    dialog.setMinimumWidth(430)
    dialog.setStyleSheet('''
        QDialog {background:#f3f6fa;}
        QLabel {color:#53677c;}
        QLabel#title {color:#152d42;font-size:21px;font-weight:bold;}
        QPushButton {background:white;border:1px solid #d0dce6;border-radius:7px;
                     color:#193653;text-align:left;padding:12px 16px;font-size:14px;}
        QPushButton:hover, QPushButton:focus {background:#e6f4ff;border-color:#2379b9;}
        QLabel#error {color:#b3261e;}
    ''')
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(24, 22, 24, 22)
    layout.setSpacing(10)
    title = QLabel('选择工作模式')
    title.setObjectName('title')
    layout.addWidget(title)
    layout.addWidget(QLabel('准备实车测试时，可先离线核对标定记录。'))
    error = QLabel()
    error.setObjectName('error')
    error.setTextFormat(Qt.PlainText)
    error.setWordWrap(True)
    error.hide()

    def start(mode):
        try:
            main([mode])
        except OSError as exc:
            error.setText(f'启动失败，请检查运行环境。{exc}')
            error.show()
            return
        dialog.accept()

    for mode, name in (('--calibration', '实车标定      离线记录与微调'),
                       ('--live', '实时画面      打开默认摄像头'),
                       ('--video', '分析录像      打开本地录像'),
                       ('--carla', 'CARLA 仿真   启动本地模拟车辆')):
        button = QPushButton(name)
        button.setObjectName(mode[2:])
        button.setAutoDefault(False)
        button.clicked.connect(lambda checked, key=mode: start(key))
        layout.addWidget(button)

    cleanup_button = QPushButton('清理旧运行数据和测试缓存…')
    cleanup_button.setObjectName('cleanup-cache')
    cleanup_button.setAutoDefault(False)
    cleanup_button.clicked.connect(lambda: cleanup_dialog(dialog))
    layout.addWidget(cleanup_button)
    layout.addWidget(error)
    dialog.exec_()
    return 0


def cleanup_dialog(parent=None) -> None:
    from PyQt5.QtCore import QThread, pyqtSignal
    from PyQt5.QtWidgets import (
        QDialog, QFormLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton,
        QSpinBox, QVBoxLayout,
    )

    class CacheWorker(QThread):
        completed = pyqtSignal(object)
        failed = pyqtSignal(str)

        def __init__(self, operation, *args):
            super().__init__(dialog)
            self.operation, self.args = operation, args

        def run(self):
            try:
                self.completed.emit(self.operation(*self.args))
            except Exception as exc:  # noqa: BLE001 - report worker errors in the dialog
                self.failed.emit(str(exc))

    dialog = QDialog(parent)
    dialog.setWindowTitle('清理运行数据与测试缓存')
    dialog.setMinimumWidth(510)
    dialog.setStyleSheet('''
        QDialog {background:#f3f6fa;}
        QLabel {color:#53677c;}
        QLabel#summary {color:#152d42;font-size:14px;font-weight:bold;}
        QPushButton {background:white;border:1px solid #d0dce6;border-radius:7px;
                     color:#193653;padding:9px 14px;font-size:13px;}
        QPushButton:hover {background:#e6f4ff;border-color:#2379b9;}
    ''')
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(22, 20, 22, 20)
    layout.setSpacing(12)
    layout.addWidget(QLabel(f'只扫描此目录及其子目录。文件会移入 Windows 回收站。\n{CACHE_ROOT}'))
    form = QFormLayout()
    days = QSpinBox()
    days.setRange(1, 36500)
    days.setValue(7)
    days.setSuffix(' 天')
    form.addRow('清理超过', days)
    layout.addLayout(form)
    summary = QLabel()
    summary.setObjectName('summary')
    summary.setWordWrap(True)
    layout.addWidget(summary)
    date_label = QLabel()
    layout.addWidget(date_label)
    buttons = QHBoxLayout()
    buttons.addStretch(1)
    close_button = QPushButton('关闭')
    clean_button = QPushButton('移入回收站')
    clean_button.setDefault(True)
    buttons.addWidget(close_button)
    buttons.addWidget(clean_button)
    layout.addLayout(buttons)

    current_plan = None
    active_worker = None

    def set_busy(busy: bool, text: str = '') -> None:
        days.setEnabled(not busy)
        clean_button.setEnabled(not busy and bool(current_plan and current_plan.files))
        close_button.setEnabled(not busy)
        if text:
            summary.setText(text)

    def worker_failed(message: str) -> None:
        nonlocal active_worker
        active_worker = None
        set_busy(False)
        summary.setText('操作失败，请重试。')
        date_label.setText(message)

    def run_worker(operation, args, on_done, busy_text: str) -> None:
        nonlocal active_worker
        if active_worker is not None and active_worker.isRunning():
            return
        set_busy(True, busy_text)
        worker = CacheWorker(operation, *args)
        active_worker = worker

        def completed(value):
            nonlocal active_worker
            active_worker = None
            worker.deleteLater()
            on_done(value)

        worker.completed.connect(completed)
        worker.failed.connect(worker_failed)
        worker.start()

    def refresh(*_):
        nonlocal current_plan
        selected_days = days.value()

        def show_plan(plan):
            nonlocal current_plan
            current_plan = plan
            set_busy(False)
            summary.setText(f'符合条件的文件：{len(plan.files)} 个\n预计清理：{format_bytes(plan.total_bytes)}')
            date_label.setText(f'修改时间早于 {plan.cutoff:%Y-%m-%d %H:%M} 的文件会被纳入。')

        run_worker(scan_old_files, (CACHE_ROOT, selected_days), show_plan, '正在后台扫描缓存，请稍候…')

    def clean():
        if not current_plan or not current_plan.files:
            return
        answer = QMessageBox.question(
            dialog,
            '确认移入回收站',
            f'将 {len(current_plan.files)} 个文件（约 {format_bytes(current_plan.total_bytes)}）移入回收站？',
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        plan = current_plan

        def show_result(result):
            detail = f'已移入回收站：{len(result.recycled)} 个文件。'
            if result.failed:
                detail += f'\n未能移动：{len(result.failed)} 个文件。可能正在使用。'
                detail += '\n' + '\n'.join(f'{path.name}：{reason}' for path, reason in result.failed[:5])
            QMessageBox.information(dialog, '清理完成', detail)
            refresh()

        run_worker(recycle_old_files, (plan,), show_result, '正在后台移入回收站，请稍候…')

    days.valueChanged.connect(refresh)
    clean_button.clicked.connect(clean)
    close_button.clicked.connect(dialog.accept)
    refresh()
    dialog.exec_()


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ['--menu']:
        return menu()
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    temporary = CACHE_ROOT / "运行数据" / "tmp"
    temporary.mkdir(parents=True, exist_ok=True)
    env['TEMP'] = env['TMP'] = str(temporary)
    if argv[:1] == ['--carla']:
        runtime = Path(env.get('RURALAV_CARLA_ROOT') or ROOT / '09_模拟软件/CARLA_0.9.16').expanduser().resolve()
        env['RURALAV_CARLA_ROOT'] = str(runtime)
        # Keep standalone traffic tools on their explicit benchmark profiles.
        mode = [] if {'--route', '--local-lane', '--live-vision'}.intersection(argv[1:]) else ['--live-vision']
        command = [str(runtime / 'venv/Scripts/python.exe'), str(ROOT / '09_模拟软件/CARLA/traffic/start.py'),
                   '--with-client', '--offscreen', *mode, *argv[1:]]
        if Path(sys.executable).name.lower() == 'pythonw.exe':
            subprocess.Popen(command, cwd=ROOT, env=env, creationflags=subprocess.CREATE_NEW_CONSOLE)
            return 0
        return subprocess.run(command, cwd=ROOT, env=env).returncode
    if argv[:1] == ['--live']:
        return launch_gui([sys.executable, str(APP / 'main.py'), 'live', *(argv[1:] or ['0'])], env)
    if argv == ['--calibration']:
        return launch_gui([sys.executable, str(APP / 'main.py'), 'calibration'], env)
    parser = argparse.ArgumentParser(description='启动自动驾驶项目', epilog=(
        '使用 --menu 打开菜单，--calibration 离线标定，--live [相机及选项] 实时画面，'
        '--carla [仿真选项] 启动 CARLA。'))
    parser.add_argument("video", nargs="?", help="可选：要打开的视频路径")
    performance = parser.add_mutually_exclusive_group()
    performance.add_argument("--cpu", action="store_true", help="使用 CPU 降级配置")
    performance.add_argument("--fast", action="store_true", help="使用 B0 模型的 GPU 快速模式")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--info", action="store_true", help="在终端核实录像、模型和相机配置")
    modes.add_argument("--empty", action="store_true", help="只打开软件，不预选录像")
    modes.add_argument("--reproduce", action="store_true", help="用整理后的四段录像运行原项目全部实验脚本")
    modes.add_argument("--sim-vehicle", action="store_true",
                       help="启动车载服务端模拟模式（直连 TCP/UDP 8002，不依赖 yunweb 中继）")
    modes.add_argument('--video', dest='video_mode', action='store_true', help='打开首段录像，无录像时打开空窗口')
    args = parser.parse_args(argv)
    env["YOLO_CONFIG_DIR"] = str(CACHE_ROOT / "运行数据" / "ultralytics")
    LOGS.mkdir(parents=True, exist_ok=True)
    if args.reproduce:
        command = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                   str(APP / "tools" / "run_all.ps1"), "-VideoDir", str(VIDEOS)]
        return subprocess.run(command, cwd=APP, env=env).returncode
    if args.sim_vehicle:
        interpreter = Path(sys.executable)
        if interpreter.name.lower() == "pythonw.exe":
            interpreter = interpreter.with_name("python.exe")
        server = ROOT / "车载服务端"
        command = [str(interpreter), str(server / "run.py"), "--sim", "--no-browser"]
        return subprocess.run(command, cwd=server, env=env).returncode
    available = sorted(VIDEOS.glob("*.mp4"))
    video = Path(args.video).expanduser().resolve() if args.video else (available[0] if available else None)
    if args.video_mode and video is None:
        args.empty = True
    if not args.empty and (video is None or not video.is_file()):
        parser.error("找不到录像；请检查 02_原始数据/行车录像，或提供视频路径。")
    interpreter = Path(sys.executable)
    if args.info and interpreter.name.lower() == "pythonw.exe":
        interpreter = interpreter.with_name("python.exe")
    command = [str(interpreter), str(APP / "main.py"), "info" if args.info else "gui"]
    if not args.empty:
        command.append(str(video))
    if args.cpu:
        command.extend(["--config", "configs/cpu.yaml"])
    elif args.fast:
        command.extend(["--config", "configs/fast.yaml"])
    if args.info:
        print(f"Project: {APP}", flush=True)
        print(f"Video: {video}", flush=True)
        return subprocess.run(command, cwd=APP, env=env).returncode
    return launch_gui(command, env)


def launch_gui(command, env):
    LOGS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    with (LOGS / f"gui_{stamp}.log").open("w", encoding="utf-8") as log:
        subprocess.Popen(command, cwd=APP, env=env, stdout=log, stderr=subprocess.STDOUT,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
