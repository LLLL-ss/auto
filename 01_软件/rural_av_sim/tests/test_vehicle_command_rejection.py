"""An accepted network write can still be rejected by the vehicle server."""
import pytest

from ruralav.config import load_config
from ruralav.vehicle import protocol
from ruralav.vehicle.controller import DriveTarget
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.transport import DryRunTransport


ONLINE = 'STA G=N Y=254 X=200 T=M SER=OK UPPER=1 CTRL=NET HUMAN=0 MOTION=braked QUEUED=0 STAMP=10'


def automatic_link(tmp_path):
    cfg = load_config()
    cfg['vehicle']['transport'].update(kind='udp', dry_run=False)
    link = VehicleLink(cfg, DryRunTransport(), log_dir=tmp_path, clock=lambda: 0.)
    link._consume_reply(ONLINE, False)
    link.set_auto(True)
    return link


def drive(controller, first, last, mode='cruise'):
    commands = []
    for tick in range(first, last):
        now = tick / 50.
        controller.set_target(DriveTarget(mode, 0.), now)
        if command := controller.poll(now):
            controller.sent(now)
            if command.kind != 'status':
                commands.append(command.text)
    return commands


@pytest.mark.parametrize('reason', ['空挡下起步：先挂前进挡或倒挡', '串口未连接（断线），指令无法送到车辆'])
def test_rejected_restart_stops_output_even_if_status_and_guidance_recover(tmp_path, reason):
    link = automatic_link(tmp_path)
    c = link.controller
    assert 'AT+C200' in drive(c, 0, 140)
    assert drive(c, 140, 200, 'hold') == ['AT+Y254', 'AT+B200']
    assert drive(c, 200, 220) == ['AT+C200']
    assert c.motion == 'rolling'
    rejection = f'ERR AT+C200 {reason}'
    link._consume_reply(rejection + '\r\n' + ONLINE, visible=False, query_completed=True)
    assert not c.engaged and link.server_control is True
    assert any(event == 'ERR' and 'AT+C200' in detail for _, event, _, _, detail in link.events)
    after = drive(c, 220, 600)
    assert after == ['AT+Y254', 'AT+B200', 'AT+TM', 'AT+B249']
    assert c.motion != 'rolling' and not c.engaged


@pytest.mark.parametrize('text', ['AT+D249', 'AT+Y190', 'AT+Y254', 'AT+B200', 'AT+TM', 'AT+TR4', 'AT+TL2'])
def test_rejected_actuator_command_never_relies_on_the_rejected_brake(tmp_path, text):
    link = automatic_link(tmp_path)
    c = link.controller
    drive(c, 0, 140)
    drive(c, 140, 200, 'hold')
    link._consume_reply(f'ERR {text} 串口未连接（断线），指令无法送到车辆', False)
    assert not c.engaged
    after = drive(c, 200, 450)
    assert after == ['AT+Y254', 'AT+B200', 'AT+TM', 'AT+B249']


@pytest.mark.parametrize('line', ['ERR AT+STA 无法读取车辆状态', 'ERR 控制器温度高', 'ERR 未知 AT+C200',
                                  'ERR AT+C200', 'ERR AT+C200x 未知指令', 'ERR AT+TL300 转向越界'])
def test_status_or_unrelated_error_does_not_change_control(tmp_path, line):
    link = automatic_link(tmp_path)
    link._consume_reply(line, False)
    assert link.controller.engaged
    assert 'AT+C200' in drive(link.controller, 0, 140)


def test_rejection_cannot_override_operator_or_pending_emergency_stop(tmp_path):
    link = automatic_link(tmp_path)
    c = link.controller
    c.take_over(0.)
    link._consume_reply('ERR AT+C200 空挡下起步', False)
    assert c.remote and not c.busy
    c.emergency_stop(.1)
    link._consume_reply('ERR AT+C200 空挡下起步', False)
    assert c.estop_latched and c.poll(.1) is protocol.EMERGENCY_STOP


def test_authority_rejection_respects_stamps_and_yields_to_the_driver(tmp_path):
    link = automatic_link(tmp_path)
    link._consume_reply('ERR AT+TL2 本机遥控中 STAMP=9', False)
    assert link.controller.engaged
    link._consume_reply('ERR AT+TL2 本机遥控中 STAMP=11', False)
    assert not link.controller.engaged and link.server_control is False
    assert drive(link.controller, 0, 150) == []


def test_delayed_rejection_during_an_automatic_stop_does_not_reduce_braking(tmp_path):
    link = automatic_link(tmp_path)
    c = link.controller
    drive(c, 0, 140)
    assert 'AT+B1' in drive(c, 140, 170, 'estop')
    link._consume_reply('ERR AT+TL2 串口未连接', False)
    assert not c.engaged
    assert drive(c, 170, 400) == ['AT+TM', 'AT+B249']
    assert c.motion == 'estop'
