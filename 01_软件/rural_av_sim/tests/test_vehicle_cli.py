"""Command-line vehicle access: dry run by default, protocol timing kept, exact bytes on the wire when live."""
import json
import socket
import time

import main as entry
from ruralav import config
from ruralav.vehicle import cli
from ruralav.vehicle.transport import SendResult


def test_recorded_video_never_inherits_a_live_vehicle(monkeypatch, capsys):
    from ruralav import video
    from types import SimpleNamespace

    config.save_vehicle_settings({'transport': {'dry_run': False}})
    assert not config.load_config()['vehicle']['transport']['dry_run']
    opts = SimpleNamespace(action='run', config=None, auto_id=None, transport=None,
                           host=None, port=None, live=False, dry_run=False)
    assert cli._config(opts)['vehicle']['transport']['dry_run']
    assert not config.load_config()['vehicle']['transport']['dry_run']
    # No camera was opened or AT link created before rejecting a file as live input.
    monkeypatch.setattr(video, 'VideoSource', lambda *_: (_ for _ in ()).throw(AssertionError('opened video')))
    assert entry.main(['vehicle', 'run', 'test.mp4', '--live']) == 2
    assert '录像' in capsys.readouterr().err


def test_check_is_a_dry_run_unless_live_is_requested(capsys, monkeypatch):
    monkeypatch.setattr(socket, "socket", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network")))
    assert entry.main(["vehicle", "check"]) == 0
    out = capsys.readouterr().out
    assert "演练" in out and "AT+STA" in out and "192.168.1.9:8002" in out


def test_send_puts_exact_cr_terminated_commands_on_the_wire_and_spaces_gear_changes(capsys):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as receiver:
        receiver.bind(("127.0.0.1", 0))
        receiver.settimeout(3)
        port = str(receiver.getsockname()[1])
        code = entry.main(["vehicle", "send", "b249", "D249", "AT+C200", "tl5", "--transport", "udp",
                           "--host", "127.0.0.1", "--port", port, "--live"])
        received = []
        for _ in range(4):
            data, _ = receiver.recvfrom(64)
            received.append((time.monotonic(), data))
    assert code == 0
    assert [data for _, data in received] == [b"AT+B249\r", b"AT+D249\r", b"AT+C200\r", b"AT+TL5\r"]
    assert "实际发送" in capsys.readouterr().out


def test_send_waits_the_gear_interval_and_rejects_bad_input(capsys, monkeypatch):
    from ruralav.vehicle import cli
    from ruralav.vehicle.transport import DryRunTransport

    sent = []
    clock = [0.]

    def advance(seconds):
        clock[0] += seconds

    class TimedDryRunTransport(DryRunTransport):
        def send(self, command):
            sent.append((clock[0], command.text))
            return super().send(command)

    monkeypatch.setattr(cli.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(cli.time, 'sleep', advance)
    monkeypatch.setattr(cli, 'create_transport', lambda options: TimedDryRunTransport(options))
    assert entry.main(["vehicle", "send", "B249", "D249", "--dry-run"]) == 0
    assert [command for _, command in sent] == ["AT+B249", "AT+D249"]
    assert sent[1][0] - sent[0][0] >= .6
    capsys.readouterr()
    # A throttle value outside the protocol range is refused before anything is sent, the commands before it included.
    assert entry.main(["vehicle", "send", "TM", "Y300", "--dry-run"]) == 2
    refused = capsys.readouterr()
    assert "超出协议范围" in refused.err and "AT+TM" not in refused.out
    assert entry.main(["vehicle", "send", "!Y300", "MAN", "--dry-run"]) == 0     # asked for explicitly; not a protocol command
    assert "AT+Y300" in capsys.readouterr().out
    assert entry.main(["vehicle", "send", "AT+TL5;B1", "--dry-run"]) == 2
    assert "指令格式无效" in capsys.readouterr().err


def test_manual_throttle_uses_the_active_min_of_the_selected_vehicle_profile(capsys):
    profile = config.PROJECT_ROOT.parents[1] / "CARLA" / "client_carla.yaml"
    args = ["vehicle", "send", "--dry-run"]
    assert entry.main(args + ["Y150"]) == 2
    assert "下限 170" in capsys.readouterr().err
    args.extend(["--config", str(profile)])
    assert entry.main(args + ["Y169"]) == 2
    assert "下限 170" in capsys.readouterr().err
    assert entry.main(args + ["Y170", "Y180"]) == 0
    out = capsys.readouterr().out
    assert "AT+Y170" in out and "AT+Y180" in out
    assert entry.main(args + ["Y140"]) == 2
    assert "下限 170" in capsys.readouterr().err
    assert entry.main(args + ["--host", "192.168.1.9", "Y141"]) == 2
    assert "127.0.0.1:28002" in capsys.readouterr().err


def test_explicit_live_profile_does_not_weaken_command_line_manual_limits(capsys, tmp_path):
    live = tmp_path / 'live.yaml'
    live.write_text('vehicle: {live_camera: true, throttle: {active_min: 120}}', encoding='utf8')
    args = ['vehicle', 'send', '--dry-run', '--config', str(live)]
    assert entry.main(args + ['Y170']) == 0
    assert entry.main(args + ['Y120']) == 2
    assert '下限 170' in capsys.readouterr().err


def test_demo_follows_the_protocol_and_reports_the_self_check(capsys, monkeypatch):
    monkeypatch.setattr(cli, "DEMO", ((1.6, "cruise", 2.), (.3, "hold", None)))
    assert entry.main(["vehicle", "demo", "--dry-run"]) == 0
    out = capsys.readouterr().out
    sent = [line.split()[1] for line in out.splitlines() if "AT+" in line]
    # The steering is set while the gears are selected (set_before_start), before the start command.
    assert sent[:7] == ["AT+Y254", "AT+B200", "AT+B249", "AT+TM", "AT+TL2", "AT+D249", "AT+C200"]
    assert sent[-1] == "AT+B249" and "AT+TM" in sent
    assert "0 项违规，0 项提醒" in out


def test_demo_that_cannot_finish_sends_an_emergency_stop(capsys, monkeypatch):
    class Flaky:
        """One send fails after the vehicle has started; the link itself still works."""
        kind, confirms_delivery = "tcp", True

        def __init__(self):
            self.sent, self.calls = [], 0

        def send(self, command):
            self.calls += 1
            if self.calls == 8:
                return SendResult(False, error="测试：链路断开")
            self.sent.append(command.text)
            return SendResult(True)

        def close(self):
            pass

    link = Flaky()
    monkeypatch.setattr(cli, "DEMO", ((3., "cruise", 2.), (.3, "hold", None)))
    monkeypatch.setattr(cli, "create_transport", lambda options: link)
    assert entry.main(["vehicle", "demo", "--dry-run"]) == 2
    assert link.sent[:7] == ["AT+Y254", "AT+B200", "AT+B249", "AT+TM", "AT+TL2", "AT+D249", "AT+C200"]
    assert len(link.sent) == 8
    assert link.sent[-1] == "AT+B1"                  # the vehicle was rolling when the demo gave up
    assert "演示没有走完" in capsys.readouterr().out
    unreachable = Flaky()
    unreachable.calls = 7                            # the very first command fails: nothing was ever sent
    monkeypatch.setattr(cli, "create_transport", lambda options: unreachable)
    assert entry.main(["vehicle", "demo", "--dry-run"]) == 2
    assert unreachable.sent == []


def test_setup_saves_the_link_for_later_sessions(capsys):
    assert entry.main(["vehicle", "setup", "--transport", "http_relay", "--host", "127.0.0.1", "--port", "8080",
                       "--auto-id", "255", "--live", "--show-panel", "on"]) == 0
    saved = json.loads(config.vehicle_settings_path().read_text("utf-8"))
    assert saved == {"transport": {"kind": "http_relay", "host": "127.0.0.1", "port": 8080, "auto_id": 255,
                                   "dry_run": False}, "enabled": True}
    assert "yunweb 中继 http://127.0.0.1:8080/AutoID:255 · 实际发送" in capsys.readouterr().out
    assert entry.main(["vehicle", "setup", "--port", "70000"]) == 2
    assert entry.main(["vehicle", "setup"]) == 2
    assert json.loads(config.vehicle_settings_path().read_text("utf-8")) == saved      # failed calls change nothing
    assert entry.main(["vehicle", "setup", "--show-panel", "off"]) == 0
    assert json.loads(config.vehicle_settings_path().read_text("utf-8")) == {**saved, "enabled": False}


def test_setup_keeps_carla_profile_settings_in_their_own_file(capsys):
    profile = config.PROJECT_ROOT.parents[1] / "CARLA" / "client_carla.yaml"
    assert entry.main(["vehicle", "setup", "--config", str(profile), "--show-panel", "off"]) == 0

    assert config.carla_vehicle_settings_path().exists()
    assert not config.vehicle_settings_path().exists()
    assert "vehicle_carla_adjustment.json" in capsys.readouterr().out
