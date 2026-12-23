"""Real-camera profile only. Observations never become commands or speed inputs."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from statistics import median

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout,
                             QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QScrollArea, QShortcut,
                             QSizePolicy, QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget,
                             QVBoxLayout, QWidget)

from .. import config
from ..vehicle import protocol
from ..vehicle.live_samples import (Draft, Sample, draft_update, export_csv, load_draft,
                                    load_samples, profile_key, save_samples)
from . import theme


def label(text='', color=theme.TEXT):
    out = QLabel(text)
    out.setTextFormat(Qt.PlainText)
    out.setWordWrap(True)
    out.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Minimum)
    out.setStyleSheet(f'color:{color};')
    return out


def spin(low, high, value):
    box = QSpinBox()
    box.setRange(low, high)
    box.setValue(value)
    return box


def direction(n):
    return ('左转 ' if n > 0 else '右转 ') + str(abs(n)) if n else '回正'


def summary(rows, kind, command):
    values = [x.value for x in rows if x.kind == kind and x.command == command]
    if not values:
        return '未实测'
    unit = '°' if kind == 'steer' else ' km/h'
    if len(values) == 1:
        return f'{values[0]:g}{unit}（1 次）'
    return f'中位 {median(values):g}{unit} · {len(values)} 次 · 范围 {min(values):g} 至 {max(values):g}'


class CalibrationWindow(QWidget):
    def __init__(self, owner):
        super().__init__(owner, Qt.Window)
        self.owner = owner
        self.path = config.vehicle_settings_path().parent / 'live_samples' / 'measurements.json'
        self.draft_path = self.path.with_name('draft.json')
        self._loading = True
        self._pending = False
        self._editing_context = False
        self._active = {}
        self._timer = QTimer(self, singleShot=True, interval=550)
        self._timer.timeout.connect(lambda: self._flush(idle=True))
        self.samples = []
        self.previous = self.baseline = None
        self._confirmed_link = self._last_trace = None
        self.ready = False
        self.setWindowTitle('实车标定 · 实时画面')
        self.setObjectName('centralArea')
        self.setStyleSheet(theme.WINDOW_QSS)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        head = QHBoxLayout()
        title = QLabel('实车标定')
        title.setStyleSheet('font-size:18px;font-weight:bold;')
        head.addWidget(title)
        head.addStretch()
        self.stop = QPushButton('急停 AT+B1 (Esc)')
        self.stop.setObjectName('emergencyButton')
        self.stop.clicked.connect(lambda: owner.emergency_stop())
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=lambda: owner.emergency_stop())
        head.addWidget(self.stop)
        layout.addLayout(head)
        self.live = label()
        self.live.setStyleSheet(f'background:{theme.INFO_BG};padding:8px;border-radius:4px;')
        self.live.setMinimumHeight(56)
        layout.addWidget(self.live)
        fields = QHBoxLayout()
        self.vehicle_name, self.condition = QComboBox(), QComboBox()
        for name, box, hint in [('车辆', self.vehicle_name, '车辆名称或编号'),
                                ('工况', self.condition, '例如 空载 / 平路 / 左弯')]:
            box.setEditable(True)
            box.setInsertPolicy(QComboBox.NoInsert)
            box.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
            box.lineEdit().setPlaceholderText(hint)
            box.lineEdit().setMaxLength(80)
            fields.addWidget(QLabel(name))
            fields.addWidget(box, 1 if box is self.vehicle_name else 2)
        layout.addLayout(fields)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        self._observations(self._page('实测对照'))
        self._tuning(self._page('参数微调'))
        self._history(self._page('历史记录'))
        log = self._page('弯道回看')
        log.addWidget(label('窗口打开期间每约 150 毫秒查看一次指令，保留最近 300 条变化。转向左正右负。'
                            '这里没有实测车速。完整指令请查车辆日志。'))
        self.trace = QPlainTextEdit()
        self.trace.setReadOnly(True)
        self.trace.setMaximumBlockCount(300)
        log.addWidget(self.trace)
        self.save_state = label('自动保存已开启', theme.MUTED)
        save_row = QHBoxLayout()
        save_row.addWidget(self.save_state, 1)
        self.retry = QPushButton('重试保存')
        self.discard = QPushButton('放弃未保存并关闭')
        self.retry.clicked.connect(self._flush)
        self.discard.clicked.connect(self._discard)
        for button in (self.retry, self.discard):
            button.hide()
            save_row.addWidget(button)
        layout.addLayout(save_row)
        self.message = label()
        self.message.setMinimumHeight(36)
        self.message.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.message)
        for box in (self.vehicle_name, self.condition):
            box.currentTextChanged.connect(self._context_changed)
            box.lineEdit().editingFinished.connect(self._finish_context)
        self.inputs = {'steer': (self.steer_command, self.angle), 'speed': (self.speed_command, self.speed)}
        for kind, (box, field) in self.inputs.items():
            box.valueChanged.connect(self._context_changed)
            field.setMaxLength(64)
            field.textChanged.connect(self._reading_changed)
            field.returnPressed.connect(lambda k=kind: self._record(k))
        self.note.textChanged.connect(self._schedule)
        self.tabs.currentChanged.connect(self._flush)
        self.resize(740, min(686, self.screen().availableGeometry().height() - 52))

    def _page(self, title):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        body.setStyleSheet('QWidget#body{background:white;}')
        body.setObjectName('body')
        scroll.setWidget(body)
        self.tabs.addTab(scroll, title)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(7)
        return layout

    def _observations(self, layout):
        layout.addWidget(label('填好车辆和工况后，读数自动记录。改写会更新当前记录，清空会撤回。按回车或点按钮保留本条并开始下一次。'))
        grid = QGridLayout()
        self.steer_command = spin(-protocol.STEER_MAX, protocol.STEER_MAX, 1)
        self.speed_command = spin(protocol.LIVE_THROTTLE_MIN, protocol.VALUE_MAX, 170)
        self.angle, self.speed, self.note = QLineEdit(), QLineEdit(), QLineEdit()
        self.angle.setPlaceholderText('前轮角 °（左正右负）')
        self.speed.setPlaceholderText('车速 km/h')
        self.note.setPlaceholderText('测量来源、载重、坡度、入弯或弯中表现等（选填）')
        self.note.setMaxLength(240)
        self.record_steer, self.record_speed = QPushButton('记录并清空'), QPushButton('记录并清空')
        self.record_steer.clicked.connect(lambda: self._record('steer'))
        self.record_speed.clicked.connect(lambda: self._record('speed'))
        self.steer_result, self.speed_result = label('', theme.ACCENT), label('', theme.ACCENT)
        self.preview = label('', theme.MUTED)
        for col, name in enumerate(('项目', '协议值', '独立实测', '')):
            grid.addWidget(QLabel(name), 0, col)
        for i, row in enumerate(((QLabel('转向 TL+ / TR−'), self.steer_command, self.angle, self.record_steer),
                                 (QLabel('油门 AT+Y'), self.speed_command, self.speed, self.record_speed))):
            line = 1 + i * 2
            for col, widget in enumerate(row):
                grid.addWidget(widget, line, col)
            grid.addWidget((self.steer_result, self.speed_result)[i], line + 1, 0, 1, 4)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 2)
        layout.addLayout(grid)
        layout.addWidget(self.note)
        layout.addWidget(self.preview)
        self.fit = label('', theme.ACCENT)
        layout.addWidget(self.fit)
        layout.addWidget(label('油门 254 表示松开。相同油门在不同工况下车速会变。记录不会改设定车速或发送指令。', theme.CAUTION))
        layout.addStretch()

    def _tuning(self, layout):
        self.floor = spin(self.owner.options['throttle']['active_min'], protocol.THROTTLE_START, 170)
        self.cruise, self.slow = [spin(protocol.LIVE_THROTTLE_MIN, protocol.THROTTLE_ACTIVE_MAX, 170)
                                  for _ in range(2)]
        self.units = QDoubleSpinBox()
        self.units.setDecimals(6)
        self.units.setRange(.01, 30.)
        self.units.setSingleStep(.01)
        self.limit = spin(1, protocol.STEER_MAX, 15)
        self.fields = [('最低油门值', 'throttle', 'floor', self.floor), ('巡航', 'throttle', 'cruise', self.cruise),
                       ('减速（含弯道）', 'throttle', 'slow', self.slow),
                       ('每度前轮角的协议单位', 'steering', 'units_per_front_wheel_deg', self.units),
                       ('转向上限', 'steering', 'max_units', self.limit)]
        grid = QGridLayout()
        self.saved_labels = []
        for col, name in enumerate(('控制参数', '当前', '草稿', '同工况历史实测')):
            grid.addWidget(QLabel(name), 0, col)
        for i, (name, _, _, box) in enumerate(self.fields, 1):
            grid.addWidget(QLabel(name), i, 0)
            self.saved_labels.append(QLabel())
            grid.addWidget(self.saved_labels[-1], i, 1)
            grid.addWidget(box, i, 2)
            box.setAccessibleName(name)
            box.valueChanged.connect(self._edited)
        self.references = [label('', theme.ACCENT) for _ in range(3)]
        for i, out in enumerate(self.references, 1):
            grid.addWidget(out, i, 3)
        self.unit_hint = label('', theme.MUTED)
        grid.addWidget(self.unit_hint, 4, 3, 2, 1)
        grid.setColumnStretch(3, 1)
        layout.addLayout(grid)
        layout.addWidget(label('油门值越小驱动力越强。最低值 ≤ 巡航 ≤ 减速 ≤ 253。减速影响全部减速场景，含非弯道。', theme.CAUTION))
        self.permission = label()
        layout.addWidget(self.permission)
        self.confirm = QCheckBox('已确认车辆停稳、参数和适用工况')
        self.confirm.toggled.connect(self._confirm)
        layout.addWidget(self.confirm)
        row = QHBoxLayout()
        self.reset = QPushButton('重读当前值')
        self.reset.clicked.connect(self._reset_and_discard)
        self.restore = QPushButton('填入上次保存前的值')
        self.restore.clicked.connect(lambda: self._fill(self.previous))
        self.apply = QPushButton('保存控制参数')
        self.apply.setStyleSheet(f'QPushButton:enabled {{background:{theme.ACCENT};color:white;font-weight:bold;}}')
        self.apply.clicked.connect(self.commit)
        for widget in (self.reset, self.restore, self.apply):
            row.addWidget(widget)
        layout.addLayout(row)
        layout.addWidget(label('草稿自动保存在本机。只有确认并点击“保存控制参数”才会更新共用的实车配置。', theme.MUTED))
        layout.addStretch()

    def _history(self, layout):
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(('记录时间', '车辆', '工况', '指令', '实测', '备注'))
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.verticalHeader().hide()
        self.table.setAlternatingRowColors(True)
        for i, width in enumerate((139, 84, 106, 84, 92, 140)):
            self.table.setColumnWidth(i, width)
        self.table.cellDoubleClicked.connect(self._lookup)
        layout.addWidget(self.table)
        layout.addWidget(label('显示全部车辆，双击一行回到相应工况和指令。导出包含所有记录。'))
        row = QHBoxLayout()
        self.undo = QPushButton('撤销本次最近一条')
        self.undo.clicked.connect(self._undo)
        self.export = QPushButton('导出全部 CSV')
        self.export.clicked.connect(self._export)
        for widget in (self.undo, self.export):
            row.addWidget(widget)
        layout.addLayout(row)

    def _notify(self, text, error=False):
        self.message.setText(text)
        self.message.setToolTip(text)
        self.message.setStyleSheet(f'color:{theme.DANGER if error else theme.OK};')

    def reload(self):
        self._loading = True
        self._timer.stop()
        self._editing_context = False
        self._active.clear()
        self._pending = False
        self._reset()
        self._notify('请停车后操作。实测车速与主界面设定车速分开。')
        try:
            self.samples = load_samples(self.path)
        except (ValueError, OSError) as exc:
            self.samples = []
            self.record_speed.setEnabled(False)
            self.record_steer.setEnabled(False)
            self._notify(str(exc), True)
        else:
            self.record_speed.setEnabled(True)
            self.record_steer.setEnabled(True)
        self.start_count = len(self.samples)
        self._draft = None
        self._status('自动保存已开启')
        try:
            self._draft = load_draft(self.draft_path)
        except (OSError, ValueError) as exc:
            self._status(str(exc), True)
        d = self._draft
        last = self.samples[-1] if self.samples else None
        source = d or last
        self.vehicle_name.setEditText(source.vehicle if source else '')
        self.condition.setEditText(source.condition if source else '')
        self.note.setText(d.note if d else '')
        for kind, (box, field) in self.inputs.items():
            default = 1 if kind == 'steer' else 170
            recent = next((s.command for s in reversed(self.samples) if s.kind == kind and
                           (s.vehicle, s.condition) == self._context()), default)
            box.setValue(getattr(d, kind + '_command', recent))
            field.setText((d.angle if kind == 'steer' else d.speed) if d else '')
        if d:
            if d.profile == self._profile and d.floor >= self.floor.minimum():
                self._fill({'throttle': dict(floor=d.floor, cruise=d.cruise, slow=d.slow),
                            'steering': dict(units_per_front_wheel_deg=d.units, max_units=d.limit)})
                self._status('已恢复上次输入' + (' · 参数草稿未应用' if self._changes() else ''))
            else:
                self._status('车辆配置已变化，未载入旧的微调参数。', True)
        self._remember_context()
        self._populate()
        self._loading = False

    def _populate(self):
        for field, key in ((self.vehicle_name, 'vehicle'), (self.condition, 'condition')):
            current = field.currentText()
            cursor = field.lineEdit().cursorPosition()
            field.blockSignals(True)
            field.clear()
            field.addItems(list(dict.fromkeys(getattr(x, key) for x in reversed(self.samples))))
            field.setEditText(current)
            field.lineEdit().setCursorPosition(cursor)
            field.blockSignals(False)
        self.table.setRowCount(len(self.samples))
        for row, s in enumerate(reversed(self.samples)):
            steer = s.kind == 'steer'
            cells = (s.at[:19].replace('T', ' '), s.vehicle, s.condition,
                     direction(s.command) if steer else f'Y{s.command}',
                     f'{s.value:g}°' if steer else f'{s.value:g} km/h', s.note)
            for col, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(s.at if col == 0 else text)
                self.table.setItem(row, col, item)
        self.export.setEnabled(bool(self.samples))
        self.undo.setEnabled(len(self.samples) > self.start_count)
        self._show_samples()

    def _lookup(self, row, col):
        s = self.samples[-1-row]
        self.vehicle_name.setEditText(s.vehicle)
        self.condition.setEditText(s.condition)
        (self.steer_command if s.kind == 'steer' else self.speed_command).setValue(s.command)
        self.tabs.setCurrentIndex(0)

    def _context(self):
        return self.vehicle_name.currentText().strip(), self.condition.currentText().strip()

    def _remember_context(self):
        self._key = self._context()
        self._commands = {k: box.value() for k, (box, _) in self.inputs.items()}

    def _reading_changed(self):
        if not self._loading:
            self._editing_context = False
            self._schedule()

    def _finish_context(self):
        if self._editing_context:
            self._editing_context = False
            self._schedule()

    def _context_changed(self):
        if self._loading:
            return
        # A measurement entered before its vehicle/condition belongs to the
        # completed text, not the first character typed into the final box.
        editing = self._key != self._context()
        changed = editing and all(self._key) and not self._editing_context
        leaving = [k for k, (box, _) in self.inputs.items() if changed or box.value() != self._commands[k]]
        if leaving and (self._pending or self._editing_context) and not self._flush():
            # Keep failed observations attached to their original vehicle and command.
            self._loading = True
            self.vehicle_name.setEditText(self._key[0])
            self.condition.setEditText(self._key[1])
            for k in leaving:
                self.inputs[k][0].setValue(self._commands[k])
            self._loading = False
            return
        for k in leaving:
            self._active.pop(k, None)
            self.inputs[k][1].clear()
        if changed:
            self.note.clear()
        self._remember_context()
        if editing:
            self._editing_context = any(field.text() for _, field in self.inputs.values())
        self.confirm.setChecked(False)
        self._show_samples()
        self._schedule()

    def _fit_text(self, rows):
        samples = [x for x in rows if x.kind == 'steer']
        distinct = {x.command for x in samples}
        left = sum(n > 0 for n in distinct)
        right = sum(n < 0 for n in distinct)
        if min(left, right) < 3:
            return f'转向拟合需左右各 3 个不同的非零指令。已记录左 {left} 个、右 {right} 个。'
        try:
            from tools.calibrate_steering_units import fit_units
            result = fit_units([x.command for x in samples], [x.value for x in samples])
        except ImportError:
            return '未安装转向拟合工具，仍可查阅原始记录。'
        except (ValueError, ArithmeticError):
            return '无法拟合，请核对左右符号、前轮角和零位。'
        if min(result['deg_per_unit_left'], result['deg_per_unit_right']) <= 0:
            return '左右斜率异常，请核对左右符号和前轮角。'
        return (f"拟合参考 · 左 {result['deg_per_unit_left']:.4g}°/单位，右 {result['deg_per_unit_right']:.4g}°/单位，"
                f"综合换算 {result['units_per_front_wheel_deg']:.6g} 单位/°，零偏 {result['zero_offset_deg']:+.2f}°，"
                f"最大残差 {result['residual_max_deg']:.2f}°。未应用。")

    def _show_samples(self):
        key = self._context()
        rows = [x for x in self.samples if (x.vehicle, x.condition) == key]
        self.fit.setText(self._fit_text(rows))
        n, y = self.steer_command.value(), self.speed_command.value()
        self.steer_result.setText(f'历史实测 · {direction(n)}    ' + summary(rows, 'steer', n))
        self.speed_result.setText(f'历史实测 · Y{y}    ' + summary(rows, 'speed', y))
        steering = self.owner.options['steering']
        angle = (-n if steering.get('invert') else n) / steering['units_per_front_wheel_deg']
        self.preview.setText(f'按当前配置推算 · {direction(n)} 对应前轮 {angle:+.3f}°。实际角度以独立测量为准。')
        for out, box in zip(self.references, (self.floor, self.cruise, self.slow)):
            out.setText(summary(rows, 'speed', box.value()))
        sign = -1 if steering.get('invert') else 1
        self.unit_hint.setText(f'按草稿推算\n左转 1 ≈ {sign / self.units.value():+.3f}°')

    def _status(self, text, error=False):
        self.retry.hide()
        self.discard.hide()
        self.save_state.setText(text)
        self.save_state.setToolTip(text)
        self.save_state.setStyleSheet(f'color:{theme.DANGER if error else theme.OK};')

    def _schedule(self):
        if not self._loading:
            self._pending = True
            self._timer.start()
            self._status('正在等待自动保存…')

    def _sample(self, kind):
        text = self.inputs[kind][1].text().strip()
        try:
            value = float(text)
        except ValueError:
            raise ValueError('请填写实际测量的数字。未测请留空。') from None
        index = self._active.get(kind)
        at = (self.samples[index].at if index is not None else
              datetime.now().astimezone().isoformat(timespec='seconds'))
        return Sample(at, *self._key, kind, self._commands[kind], value, self.note.text().strip())

    def _flush(self, *, idle=False):
        if not idle and self._editing_context:
            self._editing_context = False
            self._pending = True
        if self._loading or not self._pending:
            return True
        self._timer.stop()
        rows, active = self.samples.copy(), self._active.copy()
        incomplete, problems = {}, []
        for kind, (_, field) in self.inputs.items():
            sample = None
            text = field.text().strip()
            if text and self._editing_context:
                incomplete[kind] = text
            elif text:
                try:
                    sample = self._sample(kind)
                except ValueError as exc:
                    incomplete[kind] = field.text()
                    problems.append(str(exc))
            if sample is None:
                # Only unfinished entries have indices. Finalized rows are immutable.
                if kind in active:
                    index = active.pop(kind)
                    rows.pop(index)
                    active = {k: i - (i > index) for k, i in active.items()}
                continue
            if kind in active:
                rows[active[kind]] = sample
            else:
                active[kind] = len(rows)
                rows.append(sample)
        try:
            # Completed observations live only in history, so reopening never replays them.
            draft = Draft(*self._key, self._commands['steer'], self._commands['speed'],
                          incomplete.get('steer', ''), incomplete.get('speed', ''), self.note.text(),
                          self._profile, self.floor.value(), self.cruise.value(), self.slow.value(),
                          self.units.value(), self.limit.value())
            if rows != self.samples or draft != self._draft:
                with draft_update(self.draft_path, draft, expected=self._draft):
                    if rows != self.samples:
                        self._replace(rows)
                        self._active = active
                self._draft = draft
        except (ValueError, OSError) as exc:
            self._status(f'自动保存未完成，请保留当前输入。{exc}', True)
            self.retry.show()
            self.discard.show()
            return False
        self._pending = False
        status = '实测已自动记录' if active else '草稿已自动保存'
        if self._editing_context:
            status += ' · 填完车辆和工况后按回车或移出输入框，读数将记入历史'
        if self._changes():
            status += ' · 微调草稿未应用'
        if problems:
            status += ' · 部分读数仅存草稿。' + problems[0]
        self._status(status, bool(problems))
        return True

    def _discard(self):
        self._timer.stop()
        self._editing_context = False
        self._pending = False
        self.close()

    def closeEvent(self, event):
        self.confirm.setChecked(False)
        if not self._flush():
            event.ignore()
            return
        super().closeEvent(event)

    def _record(self, kind):
        if not all(self._context()):
            self._notify('请先填写车辆和工况。', True)
            return
        try:
            self._sample(kind)
        except ValueError as exc:
            self._notify(str(exc), True)
            return
        if not self._flush():
            return
        self._active.pop(kind, None)
        self.inputs[kind][1].clear()
        self._flush()
        self._notify('已保存实测记录。控制参数未变。')

    def _replace(self, rows):
        save_samples(self.path, rows, expected=self.samples)
        self.samples = rows
        self._populate()

    def _undo(self):
        if not self._flush():
            return
        if len(self.samples) > self.start_count:
            kind = self.samples[-1].kind
            try:
                self._replace(self.samples[:-1])
            except (ValueError, OSError) as exc:
                self._notify(str(exc), True)
                return
            if self._active.get(kind) == len(self.samples):
                self._active.pop(kind)
                self.inputs[kind][1].clear()
                self._flush()
            self._notify('已撤销本次最近一条记录。')

    def _export(self):
        if not self._flush():
            return
        dest = self.path.with_name(datetime.now().strftime('measurements-%Y%m%d-%H%M%S-%f.csv'))
        try:
            export_csv(dest, self.samples)
        except (ValueError, OSError) as exc:
            self._notify(str(exc), True)
            return
        self._notify(f'已导出 {dest}')

    def _reset(self):
        if self.baseline != self.owner.options:
            self.previous = None
        self.baseline = deepcopy(self.owner.options)
        self._profile = profile_key(self.baseline)
        self.floor.setMinimum(self.baseline['throttle']['active_min'])
        for out, (_, section, key, _) in zip(self.saved_labels, self.fields):
            out.setText(f'{self.baseline[section][key]:g}')
        self.restore.setEnabled(self.previous is not None)
        self._fill(self.baseline)

    def _reset_and_discard(self):
        self._reset()
        self._flush()

    def _fill(self, values):
        for _, section, key, box in self.fields:
            box.blockSignals(True)
            box.setValue(values[section][key])
            box.blockSignals(False)
        # Qt rounds the displayed factor. Keep the exact saved value until explicitly edited.
        if values is self.baseline:
            self.displayed_units = self.units.value()
        self._edited()

    def _edited(self):
        self.confirm.setChecked(False)
        self._show_samples()
        self.update_snapshot(self.owner.link.snapshot() if self.owner.link else None)
        self._schedule()

    def _changes(self):
        changes = {}
        for _, section, key, box in self.fields:
            if box is self.units and box.value() == self.displayed_units:
                continue
            if box.value() != self.baseline[section][key]:
                changes.setdefault(section, {})[key] = box.value()
        if 'throttle' in changes:
            changes['throttle'] = dict(floor=self.floor.value(), cruise=self.cruise.value(), slow=self.slow.value())
        return changes

    def _blocked(self, snapshot, changes):
        v = self.owner
        if not v.calibration_available() or v.save_settings is None or v._closing_deadline is not None:
            return '当前无法保存实车参数。'
        if v.options != self.baseline or (v.link and v.link.options != v.options):
            return '车辆设置已变化，请重读当前值并核对连接。'
        if not self.floor.value() <= self.cruise.value() <= self.slow.value():
            return '请检查数值顺序，最低值 ≤ 巡航 ≤ 减速。'
        if snapshot is not None:
            if 'steering' in changes:
                return '转向参数需停车并断开连接后保存。'
            if not snapshot['can_adjust_throttle']:
                return '请先关闭自动输出，等待停车挂空挡或断开连接。'
        return ''

    def update_snapshot(self, s):
        if self._confirmed_link is not self.owner.link:
            self.confirm.setChecked(False)
        self.stop.setEnabled(s is not None)
        entry = None
        if s is None:
            text = '未连接 · 可离线记录与调参。保存不会连接车辆。'
            if self._last_trace is not None:
                self.trace.appendPlainText('—— 连接结束 ——')
        elif not s['usable'] or self.owner.link.options != self.owner.options:
            text = '连接不可用或配置不一致，已隐藏指令。'
        else:
            def val(key):
                return '—' if s[key] is None else f'{s[key]:g}'
            target = self.owner.options['throttle'].get(s['mode']) if s['engaged'] else None
            mode = s['mode_text'] if s['engaged'] else '自动输出关闭'
            if s['dry_run']:
                mode = '演练 · ' + mode
            entry = (f"{mode}  挡 {s['gear']}  油门 {target or '—'} → {val('throttle')}  "
                     f"转向 {val('steer_goal')} → {val('steer')}  刹车 {val('brake')}  {s['reason']}")
            if entry != self._last_trace:
                now = datetime.now().strftime('%H:%M:%S.%f')[:-3]
                self.trace.appendPlainText(f'{now}  {entry}')
            text = (f"{mode}  ·  挡位 {s['gear']}  ·  油门目标 {target or '—'} / 指令 {val('throttle')}  ·  刹车 {val('brake')}\n"
                    f"方向盘建议 {val('steer_wheel_deg')}°  ·  转向目标 {val('steer_goal')} / 指令 {val('steer')}"
                    f"  ·  限幅 ±{val('steer_limit')}（均非实测）")
        self._last_trace = entry
        self.live.setText(text)
        changes = self._changes()
        blocked = self._blocked(s, changes)
        self.ready = bool(changes) and not blocked
        self.permission.setText(blocked or ('仅油门可在停稳后保存并应用，转向须断开。' if s else
                                           '保存后下次连接生效。起步固定 200，254 松油门。'))
        self.confirm.setEnabled(self.ready)
        if not self.ready:
            self.confirm.setChecked(False)
        self._enable()

    def _confirm(self, checked):
        self._confirmed_link = self.owner.link if checked else None
        self._enable()

    def _enable(self):
        self.apply.setEnabled(self.ready and self.confirm.isChecked())

    def commit(self):
        v = self.owner
        changes = self._changes()
        blocked = self._blocked(v.link.snapshot() if v.link else None, changes)
        if self._confirmed_link is not v.link:
            blocked = '连接状态已经改变，请重新确认。'
        if blocked or not changes or not self.confirm.isChecked():
            self.confirm.setChecked(False)
            self._notify(blocked or '请先修改并确认参数。', True)
            return
        self.confirm.setChecked(False)
        try:
            config.validate_vehicle({'vehicle': config.deep_merge(v.options, changes)})
            if v.calibration_check:
                v.calibration_check()
            v.save_settings(changes)
        except (ValueError, RuntimeError, OSError) as exc:
            self._notify(str(exc), True)
            return
        previous = self.baseline
        self._reset()
        self.previous = previous
        self._flush()
        self.restore.setEnabled(True)
        self._notify('油门已保存并应用。' if v.link else '控制参数已保存，下次连接时生效。')
