"""界面配色与样式（v0.33.0）：深色卡片式布局，统一主窗口与信息栏的颜色、字号和圆角。"""
from __future__ import annotations

BG = "#14171c"          # window background
CARD = "#1d2229"        # card background
CARD_EDGE = "#2a313b"
TEXT = "#e6e9ee"
MUTED = "#8b95a3"
ACCENT = "#36c5f0"      # turn / interactive
OK = "#3ddc84"
CAUTION = "#ffb020"
DANGER = "#ff5c5c"
INFO_BG = "#1f3447"

LEVEL_COLOR = {"ok": OK, "caution": CAUTION, "warn": DANGER, "stop": DANGER}
GRADE_COLOR = {"straight": OK, "slight": "#9fe870", "gentle": ACCENT, "turn": CAUTION, "sharp": DANGER}
FONT = "Microsoft YaHei"

PANEL_QSS = f"""
QWidget#informationPanel {{ background:{BG}; }}
QLabel {{ color:{TEXT}; background:transparent; font-family:"Microsoft YaHei UI","{FONT}"; font-size:13px; }}
QFrame#card {{ background:{CARD}; border:1px solid {CARD_EDGE}; border-radius:10px; }}
QFrame#tipCard {{ background:{CARD}; border:1px solid {CARD_EDGE}; border-radius:10px; }}
QLabel#fieldLabel {{ color:{MUTED}; font-size:12px; }}
QLabel#dirLabel {{ font-size:30px; font-weight:bold; }}
QLabel#turnValue {{ font-size:26px; font-weight:bold; }}
QLabel#sectionTitle {{ color:{MUTED}; font-size:11px; font-weight:bold; letter-spacing:1px; }}
QLabel#hint {{ color:{MUTED}; font-size:13px; }}
QLabel#tipHeadline {{ font-size:20px; font-weight:bold; }}
QLabel#tipDetail {{ color:{MUTED}; font-size:12px; }}
QProgressBar {{ background:{BG}; border:1px solid {CARD_EDGE}; border-radius:5px; height:12px;
               text-align:center; color:{TEXT}; font-size:11px; }}
QProgressBar::chunk {{ background:{ACCENT}; border-radius:4px; }}
"""

WINDOW_QSS = f"""
QMainWindow, QWidget#centralArea {{ background:{BG}; }}
QWidget {{ font-family:"Microsoft YaHei UI","{FONT}"; }}
QToolBar {{ background:{CARD}; border:0; border-bottom:1px solid {CARD_EDGE}; spacing:4px; padding:4px; }}
QToolButton, QPushButton {{ color:{TEXT}; background:#262c35; border:1px solid {CARD_EDGE}; border-radius:6px;
                            padding:5px 12px; }}
QToolButton:hover, QPushButton:hover {{ background:#2f3743; border-color:{ACCENT}; }}
QToolButton:pressed, QPushButton:pressed {{ background:#1a2028; }}
QToolButton:checked {{ background:#1e3a4a; border-color:{ACCENT}; }}
QToolButton:disabled, QPushButton:disabled {{ color:#5b636e; }}
QSlider::groove:horizontal {{ height:6px; background:#2a313b; border-radius:3px; }}
QSlider::sub-page:horizontal {{ background:{ACCENT}; border-radius:3px; }}
QSlider::handle:horizontal {{ background:{TEXT}; width:14px; margin:-5px 0; border-radius:7px; }}
QStatusBar {{ background:{CARD}; color:{MUTED}; border-top:1px solid {CARD_EDGE}; }}
QStatusBar QLabel {{ color:{MUTED}; }}
QMenuBar {{ background:{CARD}; color:{TEXT}; }}
QMenuBar::item:selected {{ background:#2f3743; }}
QMenu {{ background:{CARD}; color:{TEXT}; border:1px solid {CARD_EDGE}; }}
QMenu::item:selected {{ background:#1e3a4a; }}
QScrollArea {{ border:0; background:{BG}; }}
QScrollBar:vertical {{ background:{BG}; width:10px; }}
QScrollBar::handle:vertical {{ background:#2f3743; border-radius:5px; min-height:24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height:0; }}
QToolTip {{ color:{TEXT}; background:{CARD}; border:1px solid {CARD_EDGE}; padding:4px; }}
QWidget#centralArea QLabel, QCheckBox {{ color:{TEXT}; }}
QCheckBox::indicator {{ width:14px; height:14px; border:1px solid {CARD_EDGE}; border-radius:3px; background:#262c35; }}
QCheckBox::indicator:checked {{ background:{ACCENT}; border-color:{ACCENT}; }}
QComboBox {{ color:{TEXT}; background:#262c35; border:1px solid {CARD_EDGE}; border-radius:6px; padding:3px 8px; }}
QComboBox QAbstractItemView {{ color:{TEXT}; background:{CARD}; selection-background-color:#1e3a4a; }}
QTabWidget::pane {{ border:1px solid {CARD_EDGE}; border-radius:8px; background:{CARD}; }}
QTabBar::tab {{ color:{MUTED}; background:transparent; padding:5px 14px; border:0; }}
QTabBar::tab:selected {{ color:{TEXT}; border-bottom:2px solid {ACCENT}; }}
QSplitter::handle {{ background:{BG}; }}
QSplitter::handle:hover {{ background:{CARD_EDGE}; }}
QPushButton#primaryButton {{ background:#1e4d63; border-color:{ACCENT}; font-weight:bold; }}
QPushButton#primaryButton:hover {{ background:#256079; }}
"""
