from types import SimpleNamespace as NS

import pytest

from vserver.carla_adapter import ProtocolState, control_values


@pytest.mark.parametrize('sign', [-1, 1])
def test_camera_plan_limits_speed_and_brakes_through_a_curve(sign):
    from vserver.carla_curves import BendLimit
    plan = [(NS(transform=NS(rotation=NS(yaw=(178+sign*4*i) % 360))), None) for i in range(18)]
    bend = BendLimit()
    assert bend.target(32., plan, 27.) < 18.
    control = NS(throttle=.7, steer=sign*.23, brake=0.)
    bend.apply(control, 20.)
    assert control.throttle == 0. and control.brake > 0.
    control.brake = .9
    bend.apply(control, 9.)
    assert control.brake == .9 and control.throttle == 0.
    straight = [plan[0]]*18
    assert bend.target(32., straight, 9.) < 32.
    for _ in range(14):
        bend.apply(NS(steer=.005, throttle=.4, brake=0.), 9.)
        target = bend.target(32., straight, 9.)
    assert target == 32.
    for speed in (6., 10., 16.):
        state = ProtocolState(gear='D', steer=sign*4, brake=0, throttle=200, vision_tl14=True)
        values = control_values(state, 0., local_lane=True, speed_kmh=speed)
        if speed == 6.:
            assert values['throttle'] > 0. and values['brake'] == 0.
            slow = values['throttle']
        elif speed == 10.:
            assert 0. < values['throttle'] < slow and values['brake'] == 0.
        else:
            assert values['throttle'] == 0. and values['brake'] > 0.
        state.brake = 254
        assert control_values(state, 0., local_lane=True, speed_kmh=speed)['brake'] == 1.
