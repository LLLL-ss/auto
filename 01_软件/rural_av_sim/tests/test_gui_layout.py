"""Regression: large panel content must not push playback controls off screen."""
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Windows needs torch DLLs loaded before Qt.
from ruralav import pipeline  # noqa: F401,E402
import pytest  # noqa: E402
import numpy as np  # noqa: E402
from PyQt5.QtCore import QPoint  # noqa: E402
from PyQt5.QtGui import QImage, QPixmap  # noqa: E402
from PyQt5.QtWidgets import QApplication, QCheckBox  # noqa: E402
from ruralav.gui.main_window import MainWindow  # noqa: E402
from ruralav.gui.widgets import VideoView  # noqa: E402
from ruralav.gui.theme import CHECK_ICON, WINDOW_QSS  # noqa: E402
from ruralav.types import FrameResult, RoadGeometry, SteeringOutput  # noqa: E402
from ruralav.types import Obstacle, PredictionOutput, VehicleTurn, VisualMotion  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("size", [(960, 640), (1280, 720), (1600, 900)])
def test_controls_and_long_panel_content_fit(app, size):
    window = MainWindow()
    window.resize(*size)
    window.panel.set_info({
        "calibrated": False, "camera_note": "未标定，参考值。" * 12,
        "horizon_v_px": 202.3, "pitch_deg": 3.99, "yaw_deg": 0.01,
        "segmenter": "SegFormer(segformer-b0-finetuned-cityscapes-1024-1024)",
        "device": "cuda", "profile": "云E29415",
    })
    result = FrameResult(42, 2.6, RoadGeometry(), SteeringOutput(),
                         motion=VisualMotion(note="连续画面纹理不足，等待跟踪恢复。" * 4))
    image = QImage(300, 300, QImage.Format_RGB32)
    image.fill(0)
    window.panel.update_result({"result": result, "bev": image, "proc_ms": 42, "fps": 16})
    window.show()
    for _ in range(4):
        app.processEvents()
    try:
        assert window.height() == size[1]
        root = window.centralWidget()
        for widget in [window.controls, window.slider, window.btn_play, *window.layer_boxes.values()]:
            top_left = widget.mapTo(root, QPoint(0, 0))
            assert top_left.y() >= 0
            assert top_left.y() + widget.height() <= root.height()
            assert top_left.x() + widget.width() <= root.width()
        assert window.panel_scroll.horizontalScrollBar().maximum() == 0
        assert window.panel.vals["reason"].height() >= window.panel.vals["reason"].heightForWidth(window.panel.vals["reason"].width())
        if size[1] == 640:
            assert window.panel_scroll.verticalScrollBar().maximum() > 0
    finally:
        window.close()


def test_video_view_scales_camera_image_to_fill_the_available_window(app):
    view = VideoView()
    view.resize(1400, 670)
    image = QImage(640, 480, QImage.Format_RGB32)
    image.fill(0)

    view.set_image(image)

    displayed = view.pixmap()
    assert displayed.width() == view.width()
    assert displayed.height() == view.height()


@pytest.mark.parametrize("aspect", [16/9, 4/3, 2.0])
def test_live_camera_uses_recording_scale_and_keeps_annotations_inside_view(aspect):
    from ruralav.config import load_config
    from ruralav.viz.render import Renderer

    renderer = Renderer(load_config())
    rects = []
    renderer.tp.panel = lambda image, rect, items, **kwargs: rects.append(rect)
    raw = np.zeros((480, 640, 3), np.uint8)
    box = (40, 165, 130, 220)
    car = Obstacle(1, "car", .9, box, distance_m=5.)
    result = FrameResult(0, 0., RoadGeometry(), SteeringOutput(), [car])
    view = renderer.draw(raw, result, view_aspect=aspect)

    h, w = view.shape[:2]
    assert w == 1280 and h == pytest.approx(w/aspect, abs=1)
    hud, banner, label = rects
    assert (hud[2] - hud[0]) / w == pytest.approx(.3125)
    assert banner[3] < hud[1] and label[1] >= hud[3]
    assert all(0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h for x1,y1,x2,y2 in rects)
    assert np.any(view[h//2-60, 80])  # x=40, y=210 in source pixels
    assert car.box == box and not raw.any()


def test_banner_keeps_offline_layout_and_uses_top_layout_only_for_live_view():
    from ruralav.config import load_config
    from ruralav.viz.render import Renderer

    renderer = Renderer(load_config())
    panels = []
    renderer.tp.panel = lambda image, rect, items, **kwargs: panels.append((rect, items))
    image = np.zeros((720, 1280, 3), np.uint8)
    result = FrameResult(0, 0., RoadGeometry(), SteeringOutput())
    layers = {"hud": False, "bev": False, "obstacles": False, "edges": False,
              "centerline": False, "corridor": False}

    renderer.draw(image, result, layers)
    offline_banner, offline_items = panels[-1]
    text = offline_items[0][2]
    offline_width = renderer.tp.text_width(text, 22) + 24
    assert offline_banner == (min(480, max(8, 1280 - offline_width - 8)),
                              70, min(480, max(8, 1280 - offline_width - 8)) + offline_width, 106)
    assert offline_items[0][3] == 22

    panels.clear()
    renderer.draw(image, result, layers, view_aspect=16 / 9)
    live_banner, live_items = panels[-1]
    live_width = min(renderer.tp.text_width(text, 16) + 20, 1280 - 16)
    assert live_banner == ((1280 - live_width) // 2, 6,
                           (1280 - live_width) // 2 + live_width, 34)
    assert live_items[0][3] == 16


def test_checked_boxes_use_a_loadable_white_checkmark_icon(app):
    icon = Path(__file__).resolve().parents[1] / "ruralav" / "gui" / "icons" / "checkbox-checked.svg"
    assert icon.is_file()
    assert CHECK_ICON == icon.resolve().as_posix()
    assert not QPixmap(CHECK_ICON).isNull()
    assert f'image:url("{CHECK_ICON}")' in WINDOW_QSS


def test_checked_information_panel_box_renders_a_visible_checkmark(app):
    checkbox = QCheckBox("信息面板")
    checkbox.setStyleSheet(WINDOW_QSS)
    checkbox.setChecked(True)
    checkbox.show()
    app.processEvents()
    try:
        image = checkbox.grab().toImage()
        white_pixels = sum(
            image.pixelColor(x, y).red() > 225
            and image.pixelColor(x, y).green() > 225
            and image.pixelColor(x, y).blue() > 225
            for y in range(image.height() // 2 - 5, image.height() // 2 + 5)
            for x in range(3, 13)
        )
        assert white_pixels >= 4
    finally:
        checkbox.close()


def test_panel_describes_effective_vehicle_parameters_over_nominal_defaults(app):
    window = MainWindow()
    try:
        window.panel.set_info({"segmenter": "test", "device": "cpu", "profile": "car",
            "displayed_turn": {
                "config": {"wheelbase_m": 2.7, "steering_ratio": 15., "parameters_estimated": True},
                "effective_parameters": {"wheelbase_m": 3., "steering_ratio": 18., "parameters_estimated": False}}})
        text = window.panel.calib.text()
        assert "轴距3米、转向比18:1" in text
        assert "轴距2.7" not in text
    finally:
        window.close()


def test_lost_road_keeps_vehicle_turn_angle_in_panel_dial_and_default_plot(app):
    window=MainWindow()
    motion=VisualMotion(valid=True,direction="right",yaw_rate_deg_s=-12.,turn_angle_deg=-45.,
                        local_turn_angle_deg=-4.5,local_turn_window_s=.75,confidence=.9)
    result=FrameResult(256,16.,RoadGeometry(status="fail",reason="边界出画"),
                       SteeringOutput(direction="right",direction_source="visual_motion"),motion=motion)
    image=QImage(300,300,QImage.Format_RGB32);image.fill(0)
    try:
        window.panel.update_result({"result":result,"bev":image,"proc_ms":50.,"fps":16.})
        window.plot.add(result)
        assert window.panel.dir_label.text()=="右转"
        assert window.panel.vals["turn"].text()=="-4.50°"
        assert not {"cumulative_turn", "path_reference", "front_reference"}.intersection(window.panel.vals)
        assert window.panel.labels["turn"].text()=="近1秒车头偏转角"
        assert "0.75秒" in window.panel.vals["turn"].toolTip()
        assert "跟踪中" in window.panel.vals["status"].text()
        assert window.panel.dial.angle == -4.5
        assert "yaw_rate" not in window.panel.vals
        assert window.angle_tabs.currentWidget() is window.plot
        assert window.angle_tabs.tabText(0) == "方向盘转角"
        assert window.angle_tabs.count() == 1
        assert window.panel.conf.value()==90
        assert all('累计' not in label.text() for label in window.panel.labels.values())
        assert not {"heading", "bearing", "front", "motion"}.intersection(window.panel.vals)
        assert len(window.plot.SERIES)==1
        assert window.plot.data[256][1]==-4.5
    finally:window.close()


def test_video_hud_only_shows_short_time_angle():
    from ruralav.config import load_config
    from ruralav.viz.render import Renderer
    renderer=Renderer(load_config())
    captured=[]
    panels=[]
    def capture(image, rect, items, **kwargs):
        panels.append((rect, items))
        captured.extend(item[2] for item in items)
    renderer.tp.panel=capture
    motion=VisualMotion(valid=True,direction='right',turn_angle_deg=-70.8,
                        local_turn_angle_deg=-5.7,local_turn_window_s=1.,confidence=.9)
    r=FrameResult(7724,482.9,RoadGeometry(),SteeringOutput(),motion=motion)
    renderer._hud(np.zeros((720,1280,3),np.uint8),r,40.)
    assert any('近1秒车头偏转角 -5.70°' in text for text in captured)
    assert not any('累计' in text or '-70.8' in text for text in captured)
    assert panels[0][0] == (8, 68, 408, 194)
    assert max(item[3] for item in panels[0][1]) <= 22


def test_low_speed_spatial_preview_keeps_time_displacement_and_angle_definition(app):
    window = MainWindow()
    predicted = PredictionOutput(valid=True, source="constant_speed_yaw", horizon_s=3.,
        speed_mps=1.4, displacement_forward_m=4.2, displacement_left_m=.1, confidence=.9,
        corridor_preview_source="low_speed_curvature_preview", corridor_preview_distance_m=7.2,
        corridor_preview_horizon_s=7.2/1.4, corridor_preview_reason="低速空间曲率预览，非3秒位移",
        corridor_preview_px=np.array([[300., 600.], [900., 600.], [1100., 719.], [100., 719.]]))
    turn = VehicleTurn(valid=True, angle_deg=35., direction="left", confidence=.9,
        source="steering_wheel_corridor", measurement_kind="suggested", status="low_speed_tracking",
        wheelbase_m=2.7, steering_ratio=15., uncertainty_deg=3.)
    result = FrameResult(4814, 300.96, RoadGeometry(), SteeringOutput(), prediction=predicted,
                         steering_wheel_turn=turn)
    image = QImage(300, 300, QImage.Format_RGB32)
    image.fill(0)
    try:
        window.panel.update_result({"result": result, "bev": image, "proc_ms": 40., "fps": 16.})
        window.plot.add(result)
        assert window.panel.vals["turn"].text() == "+35.00°"
        assert window.plot.data[4814][1] == 35.
        assert "低速多帧确认" in window.panel.vals["status"].text()
        assert "未来 3.00 秒" in window.panel.vals["path"].text()
        assert "预览带非3秒位移" in window.panel.vals["path"].text()
        assert "4.20 m" in window.panel.vals["displacement"].text()
        assert "7.2 m" in window.panel.vals["path"].text()
        assert "不是方向盘实测" in window.panel.vals["turn"].toolTip()
    finally:
        window.close()


@pytest.mark.parametrize("source,kind,label", [
    ("steering_wheel_corridor", "suggested", "方向盘建议转角"),
    ("steering_wheel_kinematic", "estimated", "方向盘转角估计"),
    ("steering_wheel_sensor", "measured", "方向盘转角（传感器）"),
])
def test_current_steering_wheel_survives_lost_road_and_missing_sensor_stays_empty(app, source, kind, label):
    from dataclasses import replace
    import math

    window = MainWindow()
    turn = VehicleTurn(valid=True, angle_deg=85., direction="left", confidence=.8,
                       source=source, measurement_kind=kind, status="tracking",
                       note=("当前视觉偏航＋观测车速的低侧滑运动模型；家用车参考参数；不确定度为启发式估计"
                             if kind == "estimated" else "当前传感器转角"), uncertainty_deg=1.5,
                       wheelbase_m=2.7, steering_ratio=15.)
    result = FrameResult(544, 34., RoadGeometry(status="fail"), SteeringOutput(),
                         motion=VisualMotion(valid=True, local_turn_angle_deg=-8., confidence=.9),
                         steering_wheel_turn=turn)
    image = QImage(300, 300, QImage.Format_RGB32)
    image.fill(0)
    try:
        window.panel.update_result({"result": result, "bev": image, "proc_ms": 40., "fps": 16.})
        window.plot.add(result)
        assert window.panel.labels["turn"].text() == window.plot.SERIES[0][1] == label
        assert window.panel.vals["turn"].text() == "+85.00°"
        assert window.panel.dial.angle == window.plot.data[544][1] == 85.
        assert "不是经真值验证的精度" in window.panel.vals["turn"].toolTip()
        assert "道路" not in window.panel.vals["status"].text()
        assert "低侧滑" not in window.panel.vals["status"].text() + window.panel.vals["reason"].text()
        assert turn.note in window.panel.vals["status"].toolTip()
        if kind == "suggested":
            assert "走廊引导建议 · 车辆参数" in window.panel.vals["status"].text()
            assert "建议不是方向盘实测" in window.panel.vals["turn"].toolTip()
        elif kind == "estimated":
            assert "运动估计 · 家用车参考参数" in window.panel.vals["status"].text()
            assert "轴距 2.7 m · 转向比 15:1" in window.panel.vals["status"].text()
        else:
            assert "传感器观测" in window.panel.vals["status"].text()
        result.steering_wheel_turn = replace(turn, status="filtered", confidence=.4)
        window.panel.update_result({"result": result, "bev": image, "proc_ms": 40., "fps": 16.})
        assert "突变待确认" in window.panel.vals["status"].text()
        assert "#ffc800" in window.panel.vals["status"].text()
        assert window.panel.banner.text() == "方向盘角突变待确认"
        assert window.panel.vals["reason"].text() == "方向盘角突变，等待连续观测确认"
        result.steering_wheel_turn = replace(turn, valid=False, angle_deg=math.nan, direction="unknown",
                                             measurement_kind="unavailable", status="unavailable", note="当前观测过期")
        window.panel.update_result({"result": result, "bev": image, "proc_ms": 40., "fps": 16.})
        window.plot.add(result)
        assert window.panel.vals["turn"].text() == "—"
        assert math.isnan(window.panel.dial.angle)
        assert not window.plot.data[544][3]
        assert "三帧" not in window.panel.vals["status"].text()
        if source == "steering_wheel_sensor":
            assert "等待方向盘传感器观测" in window.panel.vals["status"].text()
            assert "缺样不回退模型" in window.panel.vals["turn"].toolTip()
    finally:
        window.close()


def test_steering_setting_change_stops_worker_and_clears_old_angles(app, monkeypatch):
    import copy
    import ruralav.gui.main_window as module

    class Worker:
        stopped = False

        def stop(self):
            self.stopped = True

        def isRunning(self):
            return True

    window = MainWindow()
    worker = Worker()
    window.worker = worker
    window.meta = {"path": "current.mp4"}
    result = FrameResult(1, 1., RoadGeometry(), SteeringOutput(),
                         motion=VisualMotion(valid=True, local_turn_angle_deg=12.))
    window.plot.add(result)
    saved = []
    updated = copy.deepcopy(window.cfg)
    updated["steering_wheel"]["wheelbase_m"] = 2.8
    monkeypatch.setattr(module, "save_steering_wheel_settings", lambda options: saved.append(options))
    monkeypatch.setattr(module, "load_config", lambda path: updated)
    try:
        assert window._save_steering_options(updated["steering_wheel"])
        assert saved and worker.stopped
        assert window.cfg["steering_wheel"]["wheelbase_m"] == 2.8
        assert not window.plot.data and window.plot.cur is None
        assert window._pending_path == "current.mp4"
        assert window.panel.vals["turn"].text() == "—"
    finally:
        window.worker = None
        window._pending_path = None
        window.close()


def test_csv_import_checks_all_rows_before_persisting(app, monkeypatch, tmp_path):
    import ruralav.gui.main_window as module

    path = tmp_path / "wheel.csv"
    path.write_text("t_s,steering_wheel_deg\n0,10\n1,nan\n", encoding="utf-8")
    monkeypatch.setattr(module.QFileDialog, "getOpenFileName", lambda *args: (str(path), "CSV"))
    errors, saved = [], []
    monkeypatch.setattr(module.QMessageBox, "critical", lambda *args: errors.append(args))
    window = MainWindow()
    window.meta = {"path": "current-video.mp4"}
    monkeypatch.setattr(window, "_save_steering_options", lambda options: saved.append(options) or True)
    try:
        window.choose_steering_csv()
        assert errors and not saved
        path.write_text("t_s,steering_wheel_deg\n0,10\n1,20\n", encoding="utf-8")
        window.choose_steering_csv()
        assert saved[-1]["sensor_csv"] == str(path.resolve())
        assert saved[-1]["sensor_video_stem"] == "current-video"
        window.cfg["steering_wheel"]["sensor_csv"] = str(path)
        window.clear_steering_csv()
        assert saved[-1]["sensor_csv"] is None
        assert saved[-1]["sensor_video_stem"] is None
    finally:
        window.close()


def test_csv_import_needs_video_to_bind_log(app, monkeypatch):
    import ruralav.gui.main_window as module

    messages = []
    monkeypatch.setattr(module.QMessageBox, "information", lambda *args: messages.append(args))
    monkeypatch.setattr(module.QFileDialog, "getOpenFileName", lambda *args: pytest.fail("No unbound log import"))
    window = MainWindow()
    try:
        window.choose_steering_csv()
        assert messages
    finally:
        window.close()


@pytest.mark.parametrize('valid,confidence,status', [(True,.8,'tracking'), (True,.35,'low'), (False,0.,'unavailable')])
def test_road_preview_matches_panel_plot_hud_and_csv_without_falling_back_to_yaw(app, tmp_path, valid, confidence, status):
    import csv
    import math
    from ruralav.config import load_config
    from ruralav.export import FrameCSV, SteeringCSV
    from ruralav.viz.render import Renderer

    window = MainWindow()
    motion = VisualMotion(valid=True, direction='right', yaw_rate_deg_s=-5.2, turn_angle_deg=-70.,
                          local_turn_angle_deg=-5.2, local_turn_window_s=1., confidence=.95)
    turn = VehicleTurn(valid=valid, angle_deg=42.25 if valid else math.nan,
                       direction='left' if valid else 'unknown', confidence=confidence,
                       note='可见路缘推算' if valid else '当前道路依据不足', source='road_preview_heading',
                       raw_angle_deg=43., preview_distance_h=12., preview_point_px=(450.,400.),
                       preview_bearing_deg=21.5, status=status)
    result = FrameResult(7711,482.09,RoadGeometry(status='low'),SteeringOutput(),motion=motion,road_turn=turn)
    renderer = Renderer(load_config())
    captured = []
    renderer.tp.panel = lambda image,rect,items,**kw: captured.extend(item[2] for item in items)
    image = QImage(300,300,QImage.Format_RGB32)
    image.fill(0)
    try:
        window.panel.update_result({'result':result,'bev':image,'proc_ms':40.,'fps':16.})
        window.plot.add(result)
        renderer._hud(np.zeros((720,1280,3),np.uint8),result,40.)
        assert window.panel.labels['turn'].text() == window.plot.SERIES[0][1] == '道路预瞄转向角'
        assert '切线相对当前车头' in window.panel.vals['turn'].toolTip()
        assert any('道路预瞄转向角' in text for text in captured)
        assert not any('近1秒' in text or '-5.20' in text for text in captured)
        assert window.plot.data[7711][3] is valid
        if valid:
            assert window.panel.vals['turn'].text() == '+42.25°'
            assert window.panel.dir_label.text() == '左转'
            assert window.panel.dial.angle == window.plot.data[7711][1] == 42.25
            expected_status = '低置信度' if status == 'low' else '道路参考'
            assert expected_status in window.panel.vals['status'].text()
            assert any('道路预瞄转向角 +42.25°' in text for text in captured)
        else:
            assert window.panel.vals['turn'].text() == '—'
            assert math.isnan(window.panel.dial.angle)
            assert '等待道路参考' in window.panel.vals['status'].text()
        primary = SteeringCSV(tmp_path/'steering.csv')
        details = FrameCSV(tmp_path/'frames.csv',12)
        primary.write(result)
        details.write(result,{})
        primary.close()
        details.close()
        records = []
        for name in ['steering.csv','frames.csv']:
            with (tmp_path/name).open(encoding='utf-8-sig',newline='') as stream:
                records.append(next(csv.DictReader(stream)))
        for record in records:
            assert record['vehicle_turn_angle_deg'] == ('42.25' if valid else '')
            assert record['recent_yaw_angle_deg'] == '-5.2'
            assert record['cumulative_yaw_angle_deg'] == '-70.0'
            assert record['turn_angle_definition'] == turn.definition
            assert record['turn_angle_source'] == turn.source
            assert record['turn_reference_status'] == status
            assert record['turn_preview_distance_h'] == '12.0'
            assert record['turn_preview_u_px'] == '450.0'
        assert records[0]['vehicle_turn_angle_deg'] == records[1]['vehicle_turn_angle_deg']
    finally:
        window.close()


def test_distances_are_sorted_and_cleared_on_loading(app):
    window = MainWindow()
    unknown = Obstacle(1, "car", .9, (0, 0, 1, 1))
    near = Obstacle(2, "person", .9, (0, 0, 1, 1), distance_m=4.2, distance_source="ground_selfcal")
    r = FrameResult(0, 0., RoadGeometry(), SteeringOutput(), [unknown, near])
    image = QImage(300, 300, QImage.Format_RGB32)
    image.fill(0)
    try:
        window.panel.update_result({"result": r, "bev": image, "proc_ms": 50., "fps": 16.})
        text = window.panel.vals["distances"].text()
        assert text.startswith("行人 #2  约 4.2 m") and "汽车 #1  距离未知" in text
        assert "自标定估算" in window.panel.vals["distances"].toolTip()
        window.panel.reset_for_loading()
        assert window.panel.vals["distances"].text() == "—"
        assert not window.panel.vals["distances"].toolTip()
    finally:
        window.close()


@pytest.mark.parametrize("yaw_rate,side,direction", [(10., "左向", "left"), (-10., "右向", "right")])
def test_prediction_is_visible_without_road_geometry_and_has_own_confidence(app, yaw_rate, side, direction):
    window=MainWindow()
    road=RoadGeometry(status="fail",reason="近处边界出画")
    motion=VisualMotion(valid=True,direction=direction,yaw_rate_deg_s=yaw_rate,turn_angle_deg=yaw_rate*6,
                        local_turn_angle_deg=yaw_rate,local_turn_window_s=1.,confidence=.9)
    result=FrameResult(8293,518.,road,SteeringOutput(),motion=motion)
    result.prediction = PredictionOutput(
        valid=True, horizon_s=2., confidence=.3, displacement_forward_m=9.25,
        displacement_left_m=np.sign(yaw_rate)*1.25, speed_mps=5., heading_change_deg=yaw_rate*2,
        yaw_rate_deg_s=yaw_rate, source="constant_speed_yaw",
        reason="当前运动和速度的短时外推")
    image=QImage(300,300,QImage.Format_RGB32);image.fill(0)
    try:
        window.panel.update_result({"result":result,"bev":image,"proc_ms":50.,"fps":16.})
        assert "未来 2.00 秒" in window.panel.vals["path"].text()
        assert "%" not in window.panel.vals["path"].text()
        assert window.panel.conf.value()==90
        assert window.panel.labels["path"].text() == "走廊预测"
        assert "当前运动和速度的短时外推" in window.panel.vals["path"].toolTip()
        assert "当前运动观测置信度 30%" in window.panel.vals["path"].toolTip()
        assert "不是未来位移预测准确率" in window.panel.vals["path"].toolTip()
        assert not result.road.usable
        assert window.panel.vals["displacement"].text() == f"前向约 9.25 m\n{side}约 1.25 m"
        assert f"{yaw_rate*2:+.2f}°" in window.panel.vals["displacement"].toolTip()
        assert "中线" not in window.panel.vals["reason"].text()
        result.prediction.valid = False
        result.prediction.reason = "速度观测不可用"
        window.panel.update_result({"result":result,"bev":image,"proc_ms":50.,"fps":16.})
        assert "暂不可用" in window.panel.vals["path"].text()
        assert window.panel.vals["displacement"].text() == "—"
        assert window.panel.vals["path"].toolTip() == "速度观测不可用"
        window.panel.reset_for_loading()
        assert window.panel.vals["path"].text()=="—"
    finally:
        window.close()


def test_dynamic_corridor_layer_is_visible_by_default():
    from ruralav.viz.render import DEFAULT_LAYERS, LAYERS

    assert DEFAULT_LAYERS["corridor"] is True
    assert DEFAULT_LAYERS["bev"] is False
    assert DEFAULT_LAYERS["mask"] and DEFAULT_LAYERS["edges"]
    assert not {"center", "reference", "raw_points"}.intersection(LAYERS)
    assert not {"center", "reference", "raw_points"}.intersection(DEFAULT_LAYERS)


def test_removed_path_layers_cannot_be_reenabled_by_legacy_settings():
    from ruralav.config import load_config
    from ruralav.viz.render import DEFAULT_LAYERS, Renderer
    road = RoadGeometry(center_px=np.array([[100., 200.], [200., 300.]]),
                        ref_px=np.array([[200., 200.], [300., 300.]]),
                        rows_v=np.array([250.]), mid_u=np.array([150.]), row_w=np.array([1.]))
    result = FrameResult(0, 0., road, SteeringOutput(preview_point_px=(250, 250)))
    renderer = Renderer(load_config())
    renderer.tp.panel = lambda *args, **kwargs: None
    layers = {key: False for key in DEFAULT_LAYERS}
    layers.update(center=True, reference=True, raw_points=True)
    image = np.full((720, 1280, 3), 100, np.uint8)
    assert np.array_equal(renderer.draw(image, result, layers), image)


@pytest.mark.parametrize("show_bev", [False, True])
def test_export_respects_selected_layers(app, monkeypatch, show_bev):
    import ruralav.gui.main_window as module

    class Signal:
        def connect(self, callback):
            pass

    class Dialog:
        Accepted = 1

        def __init__(self, *args):
            pass

        def exec_(self):
            return self.Accepted

        def values(self):
            return 0., 1., True, "unused-test-output"

    class Worker:
        def __init__(self, cfg, path, output, start, end, write_video, layers):
            self.layers = layers
            self.progress = Signal()
            self.done = Signal()
            self.failed = Signal()
            self.started = False

        def stop(self):
            pass

        def start(self):
            self.started = True

        def isRunning(self):
            return False

    class Progress:
        def __init__(self, *args):
            self.canceled = Signal()

        def setWindowModality(self, value):
            pass

        def setMinimumDuration(self, value):
            pass

    monkeypatch.setattr(module, "ExportDialog", Dialog)
    monkeypatch.setattr(module, "ExportWorker", Worker)
    monkeypatch.setattr(module, "QProgressDialog", Progress)
    window = MainWindow()
    window.meta = {"frames": 160, "fps": 16., "path": "unused-test-video.mp4"}
    window.layer_boxes["bev"].setChecked(show_bev)
    window.layer_boxes["hud"].setChecked(False)
    expected = {key: box.isChecked() for key, box in window.layer_boxes.items()}
    try:
        window.export()
        assert window.exporter.started
        assert window.exporter.layers == expected
        assert window.exporter.layers["bev"] is show_bev
        assert window.exporter.layers["hud"] is False
        assert not {"center", "reference"}.intersection(window.exporter.layers)
    finally:
        window.close()
