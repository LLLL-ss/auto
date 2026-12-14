"""Shared high-contrast light theme for the desktop control room."""
from __future__ import annotations

from pathlib import Path

BG = "#f2f5f7"
CARD = "#ffffff"
CARD_EDGE = "#d8e0e6"
TEXT = "#18252d"
MUTED = "#566873"
ACCENT = "#087f8c"
OK = "#14734d"
CAUTION = "#966300"
DANGER = "#b4232f"
INFO_BG = "#e7f1f4"

LEVEL_COLOR = {"ok": OK, "caution": CAUTION, "warn": DANGER, "stop": DANGER}
GRADE_COLOR = {"straight": OK, "slight": "#4c7a24", "gentle": ACCENT,
               "turn": CAUTION, "sharp": DANGER}
FONT = "Microsoft YaHei"
CHECK_ICON = (Path(__file__).with_name("icons") / "checkbox-checked.svg").resolve().as_posix()

PANEL_QSS = f"""
QWidget#informationPanel {{ background:{BG}; }}
QLabel {{ color:{TEXT}; background:transparent; font-family:"Microsoft YaHei UI","{FONT}"; font-size:12px; }}
QFrame#card, QFrame#tipCard {{ background:{CARD}; border:1px solid {CARD_EDGE}; border-radius:6px; }}
QLabel#fieldLabel {{ color:{MUTED}; font-size:11px; }}
QLabel#dirLabel {{ font-size:26px; font-weight:bold; }}
QLabel#turnValue {{ font-size:22px; font-weight:bold; }}
QLabel#sectionTitle {{ color:{MUTED}; font-size:11px; font-weight:bold; }}
QLabel#hint {{ color:{MUTED}; font-size:12px; }}
QLabel#tipHeadline {{ font-size:17px; font-weight:bold; }}
QLabel#tipDetail {{ color:{MUTED}; font-size:11px; }}
QProgressBar {{ background:{BG}; border:1px solid {CARD_EDGE}; border-radius:4px; height:12px;
               text-align:center; color:{TEXT}; font-size:11px; }}
QProgressBar::chunk {{ background:{ACCENT}; border-radius:3px; }}
"""

WINDOW_QSS = f"""
QMainWindow, QWidget#centralArea {{ background:{BG}; color:{TEXT}; }}
QWidget {{ color:{TEXT}; font-family:"Microsoft YaHei UI","{FONT}"; font-size:12px; }}
QToolBar, QMenuBar {{ background:{CARD}; border:0; border-bottom:1px solid {CARD_EDGE}; spacing:4px; padding:4px; }}
QToolButton, QPushButton {{ color:{TEXT}; background:{CARD}; border:1px solid {CARD_EDGE}; border-radius:5px;
                            padding:4px 9px; min-height:19px; }}
QToolButton:hover, QPushButton:hover {{ background:#e8f2f3; border-color:{ACCENT}; }}
QToolButton:pressed, QPushButton:pressed {{ background:#d7e9eb; }}
QToolButton:checked {{ background:#d9eff0; border-color:{ACCENT}; }}
QToolButton:disabled, QPushButton:disabled {{ color:#77858d; background:#edf0f2; }}
QSlider::groove:horizontal {{ height:6px; background:#dbe3e7; border-radius:3px; }}
QSlider::sub-page:horizontal {{ background:{ACCENT}; border-radius:3px; }}
QSlider::handle:horizontal {{ background:{CARD}; border:2px solid {ACCENT}; width:14px; margin:-5px 0; border-radius:7px; }}
QStatusBar {{ background:{CARD}; color:{MUTED}; border-top:1px solid {CARD_EDGE}; }}
QMenuBar::item:selected, QMenu::item:selected {{ background:#e8f2f3; }}
QMenu {{ background:{CARD}; color:{TEXT}; border:1px solid {CARD_EDGE}; }}
QScrollArea {{ border:0; background:{BG}; }}
QScrollBar:vertical {{ background:{BG}; width:10px; }}
QScrollBar::handle:vertical {{ background:#b9c7cd; border-radius:4px; min-height:24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height:0; }}
QToolTip {{ color:{TEXT}; background:{CARD}; border:1px solid {CARD_EDGE}; padding:5px; }}
QCheckBox::indicator {{ width:14px; height:14px; border:1px solid #9eacb4; border-radius:3px; background:{CARD}; }}
QCheckBox::indicator:checked {{ background:{ACCENT}; border-color:{ACCENT}; image:url("{CHECK_ICON}"); }}
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{
  color:{TEXT}; background:{CARD}; border:1px solid {CARD_EDGE}; border-radius:4px; padding:4px 7px;
  selection-background-color:{ACCENT}; selection-color:#ffffff;
}}
QComboBox QAbstractItemView {{ color:{TEXT}; background:{CARD}; selection-background-color:#d9eff0; }}
QTabWidget::pane {{ border:1px solid {CARD_EDGE}; border-radius:5px; background:{CARD}; }}
QTabBar::tab {{ color:{MUTED}; background:transparent; padding:6px 14px; border:0; }}
QTabBar::tab:selected {{ color:{TEXT}; border-bottom:2px solid {ACCENT}; }}
QSplitter::handle {{ background:{CARD_EDGE}; }}
QSplitter::handle:hover {{ background:{ACCENT}; }}
QPushButton#primaryButton {{ background:{ACCENT}; color:#ffffff; border-color:{ACCENT}; font-weight:bold; }}
QPushButton#primaryButton:hover {{ background:#076d78; }}
QPushButton#emergencyButton {{ background:{DANGER}; color:#ffffff; border-color:{DANGER}; font-weight:bold; }}
QPushButton#emergencyButton:disabled {{ background:#eedfe0; color:#80545a; }}
"""
