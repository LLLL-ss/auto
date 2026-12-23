"""Controls for the simulated camera supplied by the managed CARLA launcher."""
from __future__ import annotations

from PyQt5.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QWidget

from ..carla_session import MapSession


SCENERY = {
    'Town01': '小镇、河流、桥梁',
    'Town02': '居民区、小型城镇',
    'Town03': '环岛、大型交叉路口',
    'Town04': '山区、高速公路',
    'Town05': '多车道、桥梁、十字路口',
    'Town06': '多车道高速、出入口',
    'Town07': '乡村窄路、农田、无标线道路',
    'Town10HD': '城市高清道路',
}


class CarlaMaps(QWidget):
    def __init__(self):
        super().__init__()
        self.session = MapSession.from_launcher()
        self.current = None
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        row.addWidget(QLabel('仿真地图'))
        self.towns = QComboBox()
        self.towns.setAccessibleName('仿真地图')
        self.towns.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.towns.setMaxVisibleItems(18)
        self.mode = QComboBox()
        self.mode.setAccessibleName('驾驶模式')
        self.mode.addItem('路线导航', False)
        self.mode.addItem('无导航跟线', True)
        self.mode.addItem('实时画面视觉', 'vision')
        self.apply = QPushButton('切换')
        self.apply.setToolTip('停车并重新加载场景。画面恢复后，需手动开启自动输出。')
        for widget in (self.towns, self.mode, self.apply):
            row.addWidget(widget)
        self.towns.currentIndexChanged.connect(self._changed)
        self.mode.currentIndexChanged.connect(self._changed)
        self.hide()

    def selection(self):
        return self.towns.currentData(), self.mode.currentData()

    def _changed(self):
        self.apply.setEnabled(self.selection() != self.current and self.towns.currentData() is not None)

    def show_scene(self, state):
        self.current = state['map_name'], 'vision' if state.get('live_vision') else state['local_lane']
        self.towns.clear()
        for name in state['maps']:
            description = SCENERY.get(name.removesuffix('_Opt'), '')
            self.towns.addItem(f'{name}  ·  {description}' if description else name, name)
        self.towns.setCurrentIndex(self.towns.findData(state['map_name']))
        self.mode.setCurrentIndex(2 if state.get('live_vision') else int(state['local_lane']))
        self._changed()
        self.towns.setToolTip(f"当前地图 {state['map_name']}，背景车辆 {state['vehicles']} 辆，"
                              f"行人 {state['walkers']} 名。_Opt 是同一城镇的分层版。")
        self.show()
