"""信号灯暂时量不到时的远近判断：沿用此前的灯径估算并扣除已行驶距离，不把“距离未知”当成“已到路口”。

识别器的灯径距离只保留到最后一次看到亮灯之后的保持时间，而灯色状态从最后一次确认算起保持同样长的时间，
所以每次灯消失前都有一小段“状态还在、距离已无”的帧。原来这些帧按“已到路口”给出停车等待。
"""
import math

from ruralav.config import load_config
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import RoadGeometry, StopTarget, TrafficSignal

FPS = 16.


def fsm():
    return AdvisoryFSM(load_config(None))


def road():
    return RoadGeometry(status="ok", confidence=.9)


def light(distance=math.nan, state="red", stop=None):
    return TrafficSignal(state=state, light_distance_m=distance, stop=stop or StopTarget("none"))


def step(f, i, signal, speed=5., **more):
    return f.update(road(), [], i/FPS, True, signal=signal, speed_mps=speed, **more)


def test_far_lights_stay_far_while_their_size_cannot_be_measured():
    f = fsm()
    assert step(f, 0, light(120.), speed=8.).state == "SLOW"
    for i in range(1, 9):
        adv = step(f, i, light(), speed=8.)
        assert adv.state == "SLOW", i
    assert "按此前的灯径估算和已行驶距离推算" in adv.reason and "信号灯约 116 m" in adv.reason      # 120 m less 8 frames at 8 m/s
    # Measured again: the measurement is used and named as such.
    adv = step(f, 9, light(99.))
    assert adv.state == "SLOW" and "信号灯约 99 m（按灯径估算）" in adv.reason


def test_yellow_lights_are_treated_the_same_way():
    f = fsm()
    assert step(f, 0, light(169., "yellow")).state == "SLOW"
    assert all(step(f, i, light(state="yellow")).state == "SLOW" for i in range(1, 8))


def test_the_carried_distance_shrinks_with_the_distance_driven():
    f = fsm()
    assert step(f, 0, light(70.), speed=10.).state == "SLOW"
    states = [step(f, i, light(), speed=10.).state for i in range(1, 20)]
    # 10 m/s: the 60 m limit is reached after 16 frames (1 s).
    assert states[:15] == ["SLOW"]*15 and states[16:] == ["WAIT"]*3


def test_lights_whose_distance_was_never_estimated_are_still_taken_as_reached():
    adv = step(fsm(), 0, light())
    assert adv.state == "WAIT" and "停车等待" in adv.reason


def test_the_distance_is_forgotten_when_the_light_state_ends():
    f = fsm()
    assert step(f, 0, light(116.)).state == "SLOW"
    for i in range(1, 12):
        step(f, i, TrafficSignal(state="none"))
    assert f.state == "CRUISE"
    assert step(f, 12, light()).state == "WAIT"            # other lights: nothing is known about their distance
    f = fsm()
    step(f, 0, light(116.))
    for i in range(1, 12):
        step(f, i, TrafficSignal(state="green", light_distance_m=math.nan))
    assert step(f, 12, light()).state == "WAIT"


def test_frames_far_apart_and_a_reset_drop_the_distance():
    f = fsm()
    assert step(f, 0, light(116.)).state == "SLOW"
    assert step(f, 16, light()).state == "WAIT"             # one second later: not the same approach
    f = fsm()
    step(f, 0, light(116.))
    f.reset()
    assert f.light_memory is None and step(f, 1, light()).state == "WAIT"


def test_a_located_stop_position_decides_before_the_carried_distance():
    f = fsm()
    assert step(f, 0, light(116.)).state == "SLOW"
    adv = step(f, 1, light(stop=StopTarget("crosswalk", 12., note="")))
    assert adv.state == "WAIT" and "人行横道前" in adv.reason


def test_standing_still_keeps_the_distance_for_the_moment_the_vehicle_moves_again():
    f = fsm()
    assert step(f, 0, light(116.), speed=0.).state == "WAIT"
    for i in range(1, 6):
        assert step(f, i, light(), speed=0.).state == "WAIT"
    assert f.light_memory[1] == 116.


def test_right_turn_at_the_junction_continues_while_the_lamps_are_out_of_view():
    f = fsm()
    near = TrafficSignal(state="red", light_distance_m=25., stop=StopTarget("none"), right_turn="allowed")
    gone = TrafficSignal(state="red", light_distance_m=math.nan, stop=StopTarget("none"), right_turn="allowed")
    for i in range(8):
        step(f, i, near, speed=6., yaw_rate_deg_s=0.)
    for i in range(8, 26):
        adv = step(f, i, near, speed=6., yaw_rate_deg_s=-8.)
    assert adv.state == "SLOW" and "红灯右转" in adv.reason
    for i in range(26, 32):
        adv = step(f, i, gone, speed=6., yaw_rate_deg_s=-8.)
        assert adv.state == "SLOW" and "红灯右转" in adv.reason, i
