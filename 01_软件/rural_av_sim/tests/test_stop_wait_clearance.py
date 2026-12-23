"""A lower severity while waiting for a blocker does not establish clearance."""
import pytest

from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import Obstacle, RoadGeometry, TrafficSignal
from test_camera_stop_stability import PROFILES, profile


@pytest.mark.parametrize('path', PROFILES)
@pytest.mark.parametrize('blocker,color', [('person', 'none'), ('truck', 'red'), ('opening', 'yellow')])
@pytest.mark.parametrize('held,after', [(3, 'SLOW'), (7, 'CRUISE'), (8, 'CRUISE')])
def test_emergency_downgrade_requires_eight_clear_frames(path, blocker, color, held, after):
    fsm = AdvisoryFSM(profile(path))
    road = RoadGeometry(status='ok')
    emergency = Obstacle(1, 'person', .94, (300., 190., 360., 479.), in_corridor=True, zone='truncated')
    opening = '左' if blocker == 'opening' else ''
    waiting = [] if opening else [Obstacle(
        2, blocker, .92, (300., 212., 353., 285.), distance_m=3.6, distance_forward_m=3.5,
        distance_lateral_m=.25, distance_source='ground_depth_fused', distance_status='measured')]
    distant = Obstacle(3, 'car', .9, (320., 231., 350., 257.), in_corridor=True, zone='mid', x_m=15.)
    signal = TrafficSignal(state=color, raw_state=color)
    clear = TrafficSignal(state='green', raw_state='green') if color != 'none' else TrafficSignal()

    def observe(i, objects, light, opening=''):
        return fsm.update(road, objects, i*.15, True, light, 0., corridor_verified=True, opening=opening).state

    assert observe(0, [emergency], signal) == 'STOP'
    for i in range(1, held+1):
        state = observe(i, waiting, signal, opening)
        assert state == ('STOP' if i < 8 else 'WAIT')
    # Eight less severe observations allow STOP to become WAIT. The first
    # green or a duplicate image must not spend the occupied frames again.
    remaining = [distant] if after == 'SLOW' else []
    for i in range(held+1, held+8):
        assert observe(i, remaining, clear) == ('STOP' if i < 8 else 'WAIT')
    assert observe(held+7, remaining, clear) == 'WAIT'
    assert observe(held+8, remaining, clear) == after
