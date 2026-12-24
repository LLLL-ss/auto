"""Exercise the actual GUI source switch and VehicleLink with no socket or camera."""
from dataclasses import replace
from pathlib import Path
import time

import pytest

from ruralav import config, live, pipeline  # noqa: F401  Load PyTorch before Qt on Windows.
from ruralav.carla_session import CAMERA_URL
from ruralav.gui import main_window, worker
from ruralav.speed import SpeedSource
from ruralav.types import (Advisory, FrameResult, PredictionOutput, RoadGeometry,
                           RoadGuidanceOutput, SteeringOutput, VehicleTurn)
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.transport import DryRunTransport
from test_live_mode_gui import FakePipe, app, fakes, until


CARLA = Path(__file__).resolve().parents[3] / 'CARLA'
ROUTE = CARLA / 'client_carla.yaml'
VISION = CARLA / 'client_vision.yaml'
LANE = CARLA / 'client_lane.yaml'
CAMERA = config.LIVE_VEHICLE_CONFIG
SIM_REPLY = ('STA G=N Y=254 X=200 T=M V=7 SER=SIM UPPER=1 CTRL=NET '
             'CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none FRAME=81 VTL=14')
REAL_REPLY = 'STA G=N Y=254 X=200 T=M SER=OK UPPER=1 CTRL=NET HUMAN=0'


class ClearRoad(FakePipe):
    """A movable frame makes accidental forwarding visible even in file mode."""

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.speed = SpeedSource(cfg)

    def process(self, idx, t, img, lookahead=None):
        speed, source = self.speed.observed_at(t) if self.speed.live else (2., 'osd_csv_causal')
        return FrameResult(idx, t, RoadGeometry(status='ok'), SteeringOutput(),
                           advisory=Advisory('CRUISE'),
                           prediction=PredictionOutput(raw_speed_mps=speed, speed_source=source),
                           road_guidance=RoadGuidanceOutput(valid=True, vehicle_anchored=True),
                           steering_wheel_turn=VehicleTurn(valid=True, source='steering_wheel_corridor',
                                                           angle_deg=0., steering_ratio=15.,
                                                           measurement_kind='suggested'))


@pytest.fixture
def opened(app, fakes, tmp_path, monkeypatch):
    monkeypatch.setattr(worker, 'Pipeline', ClearRoad)
    windows = []

    def make(path, profile=None, *, dry=False, reply=None):
        win = main_window.MainWindow(profile)
        windows.append(win)
        win.cfg['vehicle']['transport'].update(dry_run=dry, control_api_host='')
        win._live_overrides.update(record=False, pipelined=False, speed_kmh=7.)
        win._rebuild_live_options()
        transport = DryRunTransport()
        if not dry:
            transport.kind = 'tcp'  # exercise real-output checks, never create a socket
        link = win.vehicle.link = VehicleLink(win.cfg, transport, log_dir=tmp_path)
        simulated = config.carla_live_vehicle(link.options)
        link._consume_reply(reply or (SIM_REPLY if simulated else REAL_REPLY), visible=False)
        win.show()
        win.open_video(path)
        assert until(app, lambda: win.meta and not win._loading)
        win.vehicle.refresh()
        return win, link

    yield make
    for win in windows:
        win._pending_path = None
        win.close()
        assert until(app, lambda: win.worker is None and not win.isVisible())


@pytest.mark.parametrize('profile,path,reply', [
    (None, 'recording.mp4', None),
    (CAMERA, 'recording.mp4', None),
    (CAMERA, 'live:recording.mp4', None),
    (CAMERA, 'live:file:///recording.mp4', None),
    (None, 'live:https://example.invalid/file.mp4?offset=5', None),
    (CAMERA, live.live_path(CAMERA_URL), None),
    (None, 'live:http://localhost:18080/video', None),
    (CAMERA, 'live:0', SIM_REPLY),
    (ROUTE, 'live:0', None),
    (VISION, 'recording.mp4', None),
])
def test_playing_is_insufficient_to_arm_or_feed_an_unpaired_vehicle(app, opened, profile, path, reply):
    win, link = opened(path, profile, reply=reply)
    assert not win.vehicle.auto_button.isEnabled()
    win.vehicle._toggle_auto(True)  # exercise the slot independently of button state
    assert not link.snapshot()['engaged']
    win._send('play')
    assert until(app, lambda: win.worker.playing and win.worker.cur >= 2)
    assert link.frame[0] is None and link.target.mode == 'hold'
    if profile == ROUTE:
        assert win.worker.pipe.speed.observed_at(0.)[1] == 'unavailable'


@pytest.mark.parametrize('profile,path', [
    (None, 'live:0'), (CAMERA, 'live:0'),
    (None, 'live:rtsp://example.invalid/camera'), (None, 'live:https://example.invalid/mjpeg'),
    *[(profile, live.live_path(CAMERA_URL)) for profile in (ROUTE, LANE, VISION)],
])
def test_matching_live_source_uses_fresh_observations_and_disarms_before_switching(app, opened, profile, path):
    win, link = opened(path, profile)
    assert win.worker.preview_active and win.raw_camera.isVisible()
    if config.carla_live_vehicle(link.options):
        link._consume_reply(SIM_REPLY.replace('FRAME=81', 'FRAME=82'), visible=False)
    win.vehicle.auto_button.click()
    assert link.snapshot()['engaged']
    win._send('play')
    assert until(app, lambda: link.target.mode == 'cruise')
    assert link.target.valid_until is not None
    old = win.worker
    win.open_video('recording.mp4')
    assert not link.snapshot()['engaged'] and link.target.mode == 'hold'
    # Late signals from the old worker must be rejected before looking inside the packet.
    old.frame_ready.emit({})
    assert until(app, lambda: win.meta and not win._loading and win.worker is not old)
    assert not win.vehicle.auto_button.isEnabled()
    assert win._live_preview is None and not win.raw_camera.isVisible()
    assert link.target.mode == 'hold'


def test_file_playback_still_reaches_a_dry_run_and_end_holds_immediately(app, opened):
    win, link = opened('recording.mp4', dry=True)
    win.vehicle.auto_button.click()
    win._send('play')
    assert until(app, lambda: link.target.mode == 'cruise')
    win.worker.ended.emit()
    assert link.target.mode == 'hold'


def test_missing_or_old_capture_time_never_moves_a_connected_gui_camera(opened):
    win, link = opened('live:0')
    win.vehicle.auto_button.click()
    assert link.snapshot()['engaged']
    for idx, captured in enumerate((None, float('nan'), time.monotonic() - 2.), 10):
        result = win.worker.pipe.process(idx, idx / 20., None)
        result.lane_capture_time = captured
        win.vehicle.on_frame(result, live=True)
        assert link.target.mode == 'hold'
    stop = replace(result, frame_idx=20, advisory=Advisory('STOP'), lane_capture_time=None)
    win.vehicle.on_frame(stop)
    assert link.target.mode == 'estop'


def test_late_running_frame_cannot_cancel_pause_in_the_default_gui(app, opened):
    win, link = opened('live:0')
    from ruralav.gui.carla_preview import CameraPreview
    assert isinstance(win._live_preview, CameraPreview)
    assert win.worker.preview_active and win.raw_camera.isVisible()
    frames = []
    win.worker.frame_ready.connect(frames.append)
    win.vehicle.auto_button.click()
    win._send('play')
    assert until(app, lambda: link.target.mode == 'cruise' and frames)
    win._send('pause')
    data = frames[-1]
    result = data['result']
    late = replace(result, frame_idx=result.frame_idx + 1, t_s=result.t_s + .02,
                   lane_capture_time=time.monotonic())
    win.worker.frame_ready.emit(dict(data, result=late, playing=True))
    assert link.target.mode == 'hold'
    assert until(app, lambda: not win.worker.playing)
    win._send('play')
    assert until(app, lambda: link.target.mode == 'cruise')


def test_worker_failure_and_mismatched_replies_revoke_automatic_output(opened, monkeypatch):
    monkeypatch.setattr(main_window.QMessageBox, 'critical', lambda *args: None)
    for cause in ('worker', 'reply'):
        win, link = opened('live:0')
        win.vehicle.auto_button.click()
        assert link.snapshot()['engaged']
        if cause == 'worker':
            win.worker.failed.emit('test: failed to read source')
        else:
            link._consume_reply(SIM_REPLY, visible=False)
            frame = win.worker.pipe.process(11, .2, None)
            frame.lane_capture_time = time.monotonic()
            win.vehicle.on_frame(frame)
        assert not link.snapshot()['engaged'] and link.target.mode == 'hold'
        assert not win.vehicle.auto_button.isEnabled()


def test_config_change_rejects_delayed_frames_even_when_parking_fails(opened, monkeypatch):
    win, link = opened('live:0')
    win.vehicle.auto_button.click()
    assert link.snapshot()['engaged']
    frame = win.worker.pipe.process(11, .2, None)
    frame.lane_capture_time = time.monotonic()
    win.vehicle.on_frame(frame)
    assert link.target.mode == 'cruise'

    def failed_park(enabled):
        assert not enabled and link.target.mode == 'hold'
        raise RuntimeError('test: parking unavailable')

    monkeypatch.setattr(link, 'set_auto', failed_park)
    win.vehicle.set_config(config.load_config(VISION))
    assert not win.vehicle.auto_button.isEnabled()
    assert '未确认停车' in win.vehicle.log.toPlainText()
    frame.frame_idx += 1
    win.vehicle.on_frame(frame)
    assert link.target.mode == 'hold'
    assert win.vehicle.link is None or win.vehicle._closing_deadline is not None
