"""Scripted GUI session: the real main window, playback worker and pipeline drive a protocol vehicle.

The window is created off-screen; the steps are the ones an operator performs: open a recording, jump,
connect, enable auto output, play, pause, play, emergency stop (Esc), reset, play, close.

  python gui_session.py udp 127.0.0.1 8002            # vehicle: python tools/sim_vehicle.py --udp 8002
  python gui_session.py http_relay 127.0.0.1 8080     # vehicle registered with a yunweb relay as AutoID:255
  optional: 录像路径 起始秒
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PROJECT = Path(__file__).resolve().parents[3]
APP = PROJECT / "01_软件" / "rural_av_sim"
sys.path.insert(0, str(APP))
os.chdir(APP)

from ruralav import pipeline  # noqa: E402,F401  (torch before Qt on Windows)
from PyQt5.QtWidgets import QApplication  # noqa: E402

from ruralav.gui.main_window import MainWindow  # noqa: E402

KIND, HOST, PORT = sys.argv[1], sys.argv[2], int(sys.argv[3])
VIDEO = sys.argv[4] if len(sys.argv) > 4 else str(PROJECT / "02_原始数据" / "行车录像" / "云E29729_1.mp4")
START_S = float(sys.argv[5]) if len(sys.argv) > 5 else 60.


def say(text):
    print(f"{time.strftime('%H:%M:%S')}  {text}", flush=True)


def spin(app, seconds=0., until=None, timeout=240., report=None):
    deadline = time.monotonic() + (timeout if until else seconds)
    last = time.monotonic()
    while time.monotonic() < deadline:
        app.processEvents()
        if until and until():
            return True
        if report and time.monotonic() - last >= 5.:
            last = time.monotonic()
            report()
        time.sleep(.01)
    return until is None


def main() -> int:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.cfg["vehicle"]["transport"].update(kind=KIND, host=HOST, port=PORT, auto_id=255, dry_run=False)
    vehicle = win.vehicle
    vehicle.set_config(win.cfg)
    win.show()
    vehicle.show()

    def status():
        say(f"  第 {win.slider.value()} 帧  画面目标：{vehicle.vals['target'].text()}  |  {win.vehicle_status.text()}")

    win.open_video(VIDEO)
    assert spin(app, until=lambda: win.meta is not None and not win._loading), "首帧未在限时内完成"
    frame = int(round(START_S * win.meta["fps"]))
    win.slider.setValue(frame)          # as the slider's own key handler does before it reports a keyboard seek
    win._seek_keyboard(frame)
    assert spin(app, until=lambda: win._seek_target is None and not win.user_seeking), "跳转未完成"
    say(f"已打开 {Path(VIDEO).name}，跳到第 {win.slider.value()} 帧（{START_S:g} s）；{vehicle.link_label.text()}")

    vehicle.connect_button.click()
    spin(app, until=lambda: vehicle.link.snapshot()["connection"] != "checking", timeout=10.)
    spin(app, .5)                       # the window enables its buttons on its refresh timer
    say(f"连接：{vehicle.state_label.text()}")
    if not vehicle.auto_button.isEnabled():
        win.close()
        spin(app, 2.)
        return 2
    vehicle.auto_button.click()
    assert vehicle.link.snapshot()["engaged"], "自动输出未开启"
    say("开启自动输出，播放 30 s")
    win._send("play")
    spin(app, 30., report=status)
    win._send("pause")
    say("暂停 3 s（预期：约 1 s 后看门狗刹车）")
    spin(app, 3.)
    say(f"  当前动作：{vehicle.vals['note'].text()}  |  {win.vehicle_status.text()}")
    win._send("play")
    say("继续播放 10 s")
    spin(app, 10., report=status)
    win.vehicle_stop_action.trigger()
    spin(app, 1.5)
    say(f"急停（Esc）后：{vehicle.vals['motion'].text()}  |  {win.vehicle_status.text()}")
    vehicle.reset_button.click()
    spin(app, .5)
    vehicle.auto_button.click()
    assert vehicle.link.snapshot()["engaged"], "解除急停后自动输出未开启"
    say("解除急停并重新开启自动输出，播放 10 s")
    spin(app, 10., report=status)
    link = vehicle.link
    win.close()
    assert spin(app, until=lambda: not win.isVisible(), timeout=30.), "窗口未在限时内关闭"
    state = link.snapshot()
    say(f"已关闭软件。已发 {state['sent']} 条，失败 {state['failed']} 条；记录：{state['log_path']}")
    for stamp, kind, command, label, detail in state["events"]:
        print("  ".join(part for part in (stamp, f"{kind:4s}", command, label, detail) if part))
    return 0


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    sys.exit(main())
