"""Picture of the main window without showing it on the screen (to check the layer options at the bottom).

  python gui_shot.py --app <source tree> --out shots\\gui.png

Writes the whole window and, next to it, <name>_layers.png: the row of layer check boxes enlarged.
No video is opened and no model is loaded.
"""
import argparse
import sys
from pathlib import Path

APP = Path(r"D:\codex_paper\自动驾驶项目\01_软件\rural_av_sim")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--app", type=Path, default=APP)
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    sys.path.insert(0, str(args.app.resolve()))
    from ruralav import pipeline  # noqa: F401  (torch DLLs before Qt on Windows)
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QApplication
    from ruralav.gui.main_window import MainWindow
    import ruralav
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.setAttribute(Qt.WA_DontShowOnScreen, True)
    window.resize(1500, 900)
    window.show()
    app.processEvents()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    picture = window.grab()
    picture.save(str(args.out))
    boxes = list(window.layer_boxes.values())
    top_left = boxes[0].mapTo(window, boxes[0].rect().topLeft())
    bottom_right = boxes[-1].mapTo(window, boxes[-1].rect().bottomRight())
    ratio = picture.devicePixelRatio()
    x, y = int((top_left.x() - 12) * ratio), int((top_left.y() - 8) * ratio)
    w, h = int((bottom_right.x() - top_left.x() + 24) * ratio), int((bottom_right.y() - top_left.y() + 16) * ratio)
    row = picture.copy(max(x, 0), max(y, 0), w, h).scaledToWidth(min(1600, 2 * w), Qt.SmoothTransformation)
    row.save(str(args.out.with_name(args.out.stem + "_layers.png")))
    print("version", ruralav.__version__, "| window", picture.width(), "x", picture.height())
    print("layer options:", " / ".join(f"{box.text()}[{'x' if box.isChecked() else ' '}]" for box in boxes))
    window.close()


if __name__ == "__main__":
    main()
