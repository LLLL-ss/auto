"""No hardware, no operator settings and no camera needed."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from ruralav import pipeline, config  # torch before Qt
from ruralav.gui.main_window import MainWindow
from ruralav.vehicle.live_samples import load_draft, load_samples
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
import pytest


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(app, tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'vehicle_settings_path', lambda: tmp_path / 'vehicle_adjustment.json')
    w = MainWindow(str(config.LIVE_VEHICLE_CONFIG))
    w.vehicle.calibration_action.trigger()
    app.processEvents()
    yield w
    w.close()
    app.processEvents()


def test_entry_only_on_live_profile(win, app):
    v = win.vehicle
    p = v.calibration
    assert p.isVisible() and not p.isModal() and v.link is None
    assert win.live_calibration.defaultAction() is v.calibration_action
    assert not p.path.exists() and '未连接' in p.live.text()
    v.set_config(config.load_config())
    assert not v.calibration_action.isVisible() and not p.isVisible()
    for flag in ('carla_navigation', 'carla_local_lane'):
        cfg = config.load_config(config.LIVE_VEHICLE_CONFIG)
        cfg['vehicle'][flag] = True
        v.set_config(cfg)
        assert not v.calibration_action.isVisible()


def test_measurements_are_not_control_settings(win, tmp_path):
    p = win.vehicle.calibration
    assert '未实测' in p.steer_result.text() and '未实测' in p.speed_result.text()
    p.vehicle_name.setEditText('A')
    p.condition.setEditText('平路')
    p.record_steer.click()
    assert not p.path.exists()
    p.angle.setText('0.68')
    p.record_steer.click()
    assert '0.68' in p.steer_result.text() and not p.angle.text()
    p.speed.setText('0')
    p.record_speed.click()
    assert '0 km/h' in p.speed_result.text()
    assert [(s.command, s.value) for s in load_samples(p.path)] == [(1, .68), (170, 0)]
    p.condition.setEditText('坡道')
    assert '未实测' in p.speed_result.text()
    p.condition.setEditText('平路')
    p.steer_command.setValue(-1)
    assert '未实测' in p.steer_result.text()
    p.vehicle_name.setEditText('B')
    assert '未实测' in p.speed_result.text()
    assert not (tmp_path / 'vehicle_live_adjustment.json').exists() and win.vehicle.link is None


def test_tuning_only_after_explicit_commit_and_restore(win, tmp_path):
    p = win.vehicle.calibration
    path = tmp_path / 'vehicle_live_adjustment.json'
    before = config.load_config(config.LIVE_VEHICLE_CONFIG)['vehicle']
    p.slow.setValue(179)
    p.confirm.setChecked(True)
    p.apply.click()
    assert not path.exists()  # below cruise
    p.slow.setValue(190)
    p.units.setValue(1.25)
    p.apply.click()
    assert not path.exists() and not p.confirm.isChecked()
    p.confirm.setChecked(True)
    p.apply.click()
    updated = config.load_config(config.LIVE_VEHICLE_CONFIG)['vehicle']
    assert updated['throttle']['slow'] == 190 and updated['steering']['units_per_front_wheel_deg'] == 1.25
    assert not (tmp_path / 'vehicle_adjustment.json').exists() and not p.path.exists()
    p.restore.click()
    assert not p.confirm.isChecked() and p.slow.value() == before['throttle']['slow']
    assert config.load_config(config.LIVE_VEHICLE_CONFIG)['vehicle'] == updated
    p.confirm.setChecked(True)
    p.apply.click()
    assert config.load_config(config.LIVE_VEHICLE_CONFIG)['vehicle'] == before


def test_stale_settings_and_write_failure_do_not_apply(win, monkeypatch):
    p = win.vehicle.calibration
    p.slow.setValue(199)
    p.confirm.setChecked(True)
    win.vehicle.options['throttle']['cruise'] += 1
    p.commit()
    assert not config.vehicle_settings_path_for_config(win.cfg_path).exists()
    assert '已变化' in p.message.text()
    p.reset.click()
    p.slow.setValue(199)
    p.confirm.setChecked(True)
    p.commit()
    assert '重新加载实车配置' in p.message.text()


def test_failed_save_preserves_active_settings(win, monkeypatch):
    p = win.vehicle.calibration
    p.slow.setValue(199)
    p.confirm.setChecked(True)
    def fail(values):
        raise OSError('write failed')
    monkeypatch.setattr(win.vehicle, 'save_settings', fail)
    p.commit()
    assert 'write failed' in p.message.text() and not p.restore.isEnabled()
    assert win.vehicle.options['throttle']['slow'] != 199


def test_esc_even_inside_spin_box(win, app, monkeypatch):
    p = win.vehicle.calibration
    calls = []
    monkeypatch.setattr(win.vehicle, 'emergency_stop', lambda: calls.append(1))
    p.activateWindow()
    p.steer_command.setFocus()
    app.processEvents()
    QTest.keyClick(p.steer_command, Qt.Key_Escape)
    assert calls == [1] and p.isVisible()


def test_connected_interlocks_and_disconnect(win):
    from ruralav.vehicle.link import VehicleLink
    from ruralav.vehicle.transport import DryRunTransport
    v = win.vehicle
    p = v.calibration
    link = v.link = VehicleLink(win.cfg, transport=DryRunTransport())
    link.connection = 'dry_run'
    v.refresh()
    assert p.stop.isEnabled()
    p.limit.setValue(9)
    assert not p.confirm.isEnabled() and '断开' in p.permission.text()
    p.reset.click()
    p.slow.setValue(192)
    p.confirm.setChecked(True)
    link.controller.engaged = True  # connection state changed before the next GUI tick
    p.apply.click()
    assert not config.vehicle_settings_path_for_config(win.cfg_path).exists()
    v.refresh()
    assert not p.apply.isEnabled() and not p.confirm.isChecked()
    link.controller.engaged = False
    v.refresh()
    p.confirm.setChecked(True)
    p.apply.click()
    assert link.controller.throttle_for['slow'] == 192 and not link.transport.sent
    assert config.load_config(win.cfg_path)['vehicle']['throttle']['slow'] == 192
    v.link = None
    v.refresh()
    assert '未连接' in p.live.text() and not p.stop.isEnabled()


def test_fit_and_context_isolation(win):
    p = win.vehicle.calibration
    p.vehicle_name.setEditText('甲车')
    p.condition.setEditText('静态')
    for units in [1, 2, 3, -1, -2, -3]:
        p.steer_command.setValue(units)
        p.angle.setText(str(units * .8))
        p.record_steer.click()
    assert '1.25' in p.fit.text() and '0.8' in p.fit.text()
    assert p.units.value() == win.vehicle.options['steering']['units_per_front_wheel_deg']
    p.condition.setEditText('空载')
    assert '1.25' not in p.fit.text()
    p.export.click()
    assert len(list(p.path.parent.glob('*.csv'))) == 1
    p.undo.click()
    assert len(load_samples(p.path)) == 5
    p._lookup(0, 0)
    assert p.condition.currentText() == '静态' and p.steer_command.value() == -2
    assert '1.25' not in p.fit.text()


def test_measurement_bounds_and_context_clear(win):
    p = win.vehicle.calibration
    p.vehicle_name.setEditText('A')
    p.condition.setEditText('静态')
    p.angle.setText('1234')
    p.record_steer.click()
    assert not p.path.exists()
    p.speed.setText('10')
    p.condition.setEditText('空载')
    assert not p.speed.text() and not p.angle.text()
    p.slow.setValue(199)
    p.confirm.setChecked(True)
    p.vehicle_name.setEditText('B')
    assert not p.confirm.isChecked()


def test_offline_launcher(monkeypatch):
    import main
    from ruralav.gui import app as gui_app
    calls = []
    monkeypatch.setattr(gui_app, 'run_gui', lambda *args, **kw: calls.append((args, kw)) or 0)
    assert main.main(['calibration']) == 0
    assert calls == [((None, str(config.LIVE_VEHICLE_CONFIG)), {'calibration': True})]


def test_confirmation_expires_on_connect_and_changes_in_control_state(win):
    from ruralav.vehicle.link import VehicleLink
    from ruralav.vehicle.transport import DryRunTransport
    v = win.vehicle
    p = v.calibration
    p.slow.setValue(191)
    p.confirm.setChecked(True)
    link = v.link = VehicleLink(win.cfg, transport=DryRunTransport())
    link.connection = 'dry_run'
    v.refresh()
    assert not p.confirm.isChecked()
    p.confirm.setChecked(True)
    v.link = None
    p.commit()
    assert not config.vehicle_settings_path_for_config(win.cfg_path).exists()


def test_command_trace_cannot_be_confused_with_measurements(win):
    from ruralav.vehicle.link import VehicleLink
    from ruralav.vehicle.controller import DriveTarget
    from ruralav.vehicle.transport import DryRunTransport
    p = win.vehicle.calibration
    link = win.vehicle.link = VehicleLink(win.cfg, transport=DryRunTransport())
    link.connection = 'dry_run'
    link.target = DriveTarget('slow', 4, '测试弯道减速')
    link.controller.engaged = True
    link.controller.throttle = 178
    link.controller.steer = 2
    win.vehicle.refresh()
    win.vehicle.refresh()
    assert '演练' in p.live.text() and '178' in p.live.text()
    assert p.trace.toPlainText().count('测试弯道减速') == 1
    assert not p.path.exists() and not link.transport.sent
    win.vehicle.link = None
    win.vehicle.refresh()
    assert '178' not in p.live.text() and '178' in p.trace.toPlainText()


def test_zero_and_nonzero_speed_are_both_retained(win):
    p = win.vehicle.calibration
    p.vehicle_name.setEditText('车1')
    p.condition.setEditText('空载')
    for value in ('0', '3.5', '2'):
        p.speed.setText(value)
        p.record_speed.click()
    assert '中位 2 km/h' in p.speed_result.text() and '0 至 3.5' in p.speed_result.text()
    p.close()
    win.vehicle.show_calibration()
    assert '3 次' in p.speed_result.text() and not p.undo.isEnabled()


def test_high_precision_factor_is_not_silently_rewritten_by_throttle_edit(win):
    p = win.vehicle.calibration
    win.vehicle.options['steering']['units_per_front_wheel_deg'] = 1.23456789
    p.reset.click()
    assert not p._changes()
    p.slow.setValue(198)
    assert set(p._changes()) == {'throttle'}


def test_bad_archive_shows_unavailable_preserves_data_and_disables_input(win):
    p = win.vehicle.calibration
    p.path.parent.mkdir(parents=True, exist_ok=True)
    p.path.write_bytes(b'broken')
    p.reload()
    assert not p.record_speed.isEnabled() and not p.record_steer.isEnabled()
    assert '损坏' in p.message.text() and p.path.read_bytes() == b'broken'


def test_camera_profile_change_does_not_apply_old_values(win):
    p = win.vehicle.calibration
    p.units.setValue(1.15)
    p.confirm.setChecked(True)
    win.cfg_path = None
    p.commit()
    assert '重新加载实车配置' in p.message.text()
    assert not config.vehicle_settings_path().exists()


def test_new_setting_reaches_controller_and_mapping_without_io(win):
    from ruralav.vehicle.mapping import steer_units
    from ruralav.vehicle.link import VehicleLink
    from ruralav.vehicle.transport import DryRunTransport
    from ruralav.types import VehicleTurn
    from types import SimpleNamespace
    p = win.vehicle.calibration
    p.units.setValue(1.25)
    p.limit.setValue(12)
    p.slow.setValue(193)
    p.confirm.setChecked(True)
    p.apply.click()
    after = config.load_config(win.cfg_path)
    frame = SimpleNamespace(steering_wheel_turn=VehicleTurn(valid=True, angle_deg=30.,
                            measurement_kind='suggested', steering_ratio=15.))
    assert steer_units(frame, after['vehicle'], 15.) == pytest.approx(2.5)
    link = VehicleLink(after, transport=DryRunTransport())
    assert link.controller.steer_limit == 12 and link.controller.throttle_for['slow'] == 193
    assert not link.transport.sent


def test_autosave_idle_edit_manual_and_next_sample(win):
    p = win.vehicle.calibration
    p.vehicle_name.setEditText('A')
    p.condition.setEditText('直道')
    p.speed.setText('3')
    QTest.qWait(900)
    assert [s.value for s in load_samples(p.path)] == [3]
    p.speed.setText('3.25')
    p.note.setText('仪表')
    QTest.qWait(900)
    p.record_speed.click()
    assert not p.speed.text()
    assert [(s.value, s.note) for s in load_samples(p.path)] == [(3.25, '仪表')]
    p.speed.setText('3.25')
    QTest.keyClick(p.speed, Qt.Key_Return)
    assert [s.value for s in load_samples(p.path)] == [3.25, 3.25]


def test_immediate_close_and_fresh_window_restore(win, tmp_path):
    p = win.vehicle.calibration
    p.vehicle_name.setEditText('车2')
    p.condition.setEditText('坡道')
    p.steer_command.setValue(-3)
    p.angle.setText('-')
    p.speed_command.setValue(201)
    p.speed.setText('0')
    p.note.setText('载重')
    p.slow.setValue(201)
    p.limit.setValue(9)
    p.confirm.setChecked(True)
    win.close()
    assert [(s.command, s.value) for s in load_samples(p.path)] == [(201, 0)]
    other = MainWindow(str(config.LIVE_VEHICLE_CONFIG))
    try:
        other.vehicle.show_calibration()
        q = other.vehicle.calibration
        assert q._context() == ('车2', '坡道') and q.note.text() == '载重'
        assert q.angle.text() == '-' and q.steer_command.value() == -3
        assert q.speed_command.value() == 201 and '0 km/h' in q.speed_result.text()
        assert q.slow.value() == 201 and q.limit.value() == 9
        assert not q.apply.isEnabled() and not q.confirm.isChecked()
        assert other.vehicle.options['throttle']['slow'] != 201
        assert not list(tmp_path.glob('vehicle*json'))
    finally:
        other.close()
    assert len(load_samples(p.path)) == 1


def test_autosave_switch_keeps_original_commands_and_context(win):
    p = win.vehicle.calibration
    p.vehicle_name.setEditText('A')
    p.condition.setEditText('空载')
    p.angle.setText('0.68')
    p.steer_command.setValue(2)
    p.speed.setText('8.2')
    p.condition.setEditText('负载')
    p.speed.setText('6')
    p.tabs.setCurrentIndex(2)
    assert [(s.condition, s.command, s.value) for s in load_samples(p.path)] == [
        ('空载', 1, .68), ('空载', 170, 8.2), ('负载', 170, 6)]
    p.undo.click()
    p.close()
    assert len(load_samples(p.path)) == 2


def test_draft_without_context_and_baseline_change(win):
    p = win.vehicle.calibration
    p.angle.setText('-.3')
    p.speed.setText('-2')
    p.units.setValue(1.75)
    p.close()
    assert not p.path.exists()
    win.vehicle.options['throttle']['slow'] = 199
    win.vehicle.show_calibration()
    assert p.angle.text() == '-.3' and p.speed.text() == '-2'
    assert not p._changes() and not p.apply.isEnabled()
    p.vehicle_name.setEditText('A')
    p.condition.setEditText('弯道')
    p.close()
    assert [s.value for s in load_samples(p.path)] == [-.3]


def test_reset_clears_saved_tuning_draft(win):
    p = win.vehicle.calibration
    p.slow.setValue(199)
    QTest.qWait(900)
    assert p.path.with_name('draft.json').exists()
    p.reset.click()
    p.close()
    win.vehicle.show_calibration()
    assert not p._changes() and not p.confirm.isChecked()


def test_reset_and_commit_discard_only_stale_tuning_draft(win):
    p = win.vehicle.calibration
    p.vehicle_name.setEditText('A')
    p.condition.setEditText('路面')
    p.speed.setText('2.5')
    p.slow.setValue(199)
    QTest.qWait(900)
    p.reset.click()
    p.close()
    win.vehicle.show_calibration()
    assert not p._changes() and p._context() == ('A', '路面')
    assert not p.speed.text() and [s.value for s in load_samples(p.path)] == [2.5]
    p.slow.setValue(199)
    p.confirm.setChecked(True)
    p.apply.click()
    assert not p._changes() and not p.speed.text()
    p.close()
    win.vehicle.show_calibration()
    assert not p.speed.text() and not p._changes()


def test_late_context_is_not_saved_after_first_character(win):
    p = win.vehicle.calibration
    p.speed.setText('5')
    p.note.setText('仪表')
    QTest.keyClicks(p.vehicle_name.lineEdit(), 'Van')
    QTest.keyClicks(p.condition.lineEdit(), 'bend')
    assert p.close()
    row, = load_samples(p.path)
    assert (row.vehicle, row.condition, row.note) == ('Van', 'bend', '仪表')


def test_context_typing_pause_never_records_a_partial_condition(win):
    p = win.vehicle.calibration
    p.vehicle_name.setEditText('Van')
    p.speed.setText('5')
    QTest.keyClick(p.condition.lineEdit(), Qt.Key_B)
    QTest.qWait(750)
    assert not p.path.exists() and load_draft(p.draft_path).condition == 'b'
    QTest.keyClicks(p.condition.lineEdit(), 'end')
    QTest.keyClick(p.condition.lineEdit(), Qt.Key_Return)
    QTest.qWait(800)
    row, = load_samples(p.path)
    assert (row.vehicle, row.condition) == ('Van', 'bend')


def test_context_focus_change_and_legacy_history(win, app):
    p = win.vehicle.calibration
    p.speed.setText('6.8')
    p.vehicle_name.setEditText('A')
    p.condition.setFocus()
    app.processEvents()
    QTest.keyClicks(p.condition.lineEdit(), 'curve')
    p.note.setFocus()
    QTest.qWait(800)
    row, = load_samples(p.path)
    assert (row.vehicle, row.condition, row.value) == ('A', 'curve', 6.8)
    p.steer_command.setValue(-3)
    p.angle.setText('-1.5')
    assert p.close()
    p.draft_path.unlink()  # first release only wrote measurements.json
    win.vehicle.show_calibration()
    assert p._context() == ('A', 'curve') and p.steer_command.value() == -3
    assert '6.8 km/h' in p.speed_result.text() and not p.speed.text()
    assert not p.angle.text() and len(p.samples) == 2


def test_two_windows_preserve_first_draft(win):
    first = win.vehicle.calibration
    other = MainWindow(str(config.LIVE_VEHICLE_CONFIG))
    try:
        other.vehicle.show_calibration()
        second = other.vehicle.calibration
        first.note.setText('第一份')
        assert first.close()
        second.vehicle_name.setEditText('车2')
        second.condition.setEditText('空载')
        second.speed.setText('1.5')
        assert not second.close() and second.speed.text() == '1.5'
        assert load_draft(first.draft_path).note == '第一份' and not first.path.exists()
        second.discard.click()
    finally:
        other.close()


def test_invalid_edit_retracts_only_unfinished_sample(win):
    p = win.vehicle.calibration
    p.vehicle_name.setEditText('A')
    p.condition.setEditText('平路')
    p.angle.setText('1')
    p.speed.setText('2')
    assert p._flush()
    p.angle.setText('1x')
    p.note.setText('修正')
    assert p._flush()
    assert [(s.kind, s.note) for s in load_samples(p.path)] == [('speed', '修正')]
    assert load_draft(p.draft_path).angle == '1x'
    p.speed.setText('2.3')
    p.angle.setText('1.2')
    p.record_speed.click()
    p.angle.clear()
    p.note.clear()
    assert p.close()
    assert [(s.value, s.note) for s in load_samples(p.path)] == [(2.3, '修正')]


def test_draft_write_failure_retries_without_duplicate_or_reassignment(win):
    p = win.vehicle.calibration
    p.vehicle_name.setEditText('A')
    p.condition.setEditText('平路')
    p.speed.setText('2.3')
    p.draft_path.parent.mkdir(exist_ok=True)
    lock = p.draft_path.with_suffix('.json.lock')
    lock.touch()
    try:
        p.speed_command.setValue(200)
        assert p.speed_command.value() == 170 and p.speed.text() == '2.3'
        assert not p.close() and '未完成' in p.save_state.text()
        assert not p.path.exists()
    finally:
        lock.unlink()
    p.retry.click()
    assert p.close() and load_draft(p.draft_path).speed == ''
    assert [(s.value, s.command) for s in load_samples(p.path)] == [(2.3, 170)]


def test_main_close_preserves_conflicting_draft_until_discard(win):
    p = win.vehicle.calibration
    p.units.setValue(1.58)
    p.draft_path.parent.mkdir(exist_ok=True)
    p.draft_path.write_bytes(b'broken')
    assert not win.close()
    assert p.isVisible() and p.units.value() == 1.58 and p.discard.isVisible()
    p.discard.click()
    assert not p.isVisible() and win.close()
    assert p.draft_path.read_bytes() == b'broken'


def test_reset_flushes_pending_observations_immediately(win):
    p = win.vehicle.calibration
    p.slow.setValue(199)
    p.speed.setText('2.')
    p.reset.click()
    d = load_draft(p.draft_path)
    assert d.speed == '2.' and d.slow == win.vehicle.options['throttle']['slow']


def test_failed_draft_replace_retries_saved_history_once(win, monkeypatch):
    p = win.vehicle.calibration
    p.vehicle_name.setEditText('A')
    p.condition.setEditText('平路')
    p.speed.setText('3.4')
    replace = os.replace

    def fail_draft(src, dst):
        if dst == p.draft_path:
            raise OSError('写入失败')
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, 'replace', fail_draft)
        assert not p.close() and p.speed.text() == '3.4'
    p.retry.click()
    assert p.close()
    assert [s.value for s in load_samples(p.path)] == [3.4]
    assert load_draft(p.draft_path).condition == '平路'
