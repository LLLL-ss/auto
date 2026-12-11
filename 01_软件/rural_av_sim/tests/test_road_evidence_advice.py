"""行为建议中的道路依据：路况清晰时不再因“道路几何置信度低”提示减速。

原规则：道路状态为 low / hold 的每一帧都提示减速。状态 low 同时表示“路径中有补全的部分”（路缘在画面外、
近车段延伸等），这类帧的置信度被限制在上限以下，即使路面看得很清楚。新规则看本帧实测的几何质量、
行驶走廊是否经本帧路面核对，并要求没有道路依据的状态持续一段时间。
"""
import copy

import pytest

from ruralav.config import load_config
from ruralav.planning.advisory import AdvisoryFSM
from ruralav.types import ROAD_CONFIDENCE_WEIGHTS, RoadGeometry

FPS = 16.


def fsm(**evidence):
    cfg = copy.deepcopy(load_config(None))
    cfg["advisory"]["road_evidence"].update(evidence)
    return AdvisoryFSM(cfg)


def clear_but_completed():
    """The frame of the report: status low, confidence 0.55 - a path with completed parts on a clearly seen road."""
    return RoadGeometry(status="low", confidence=.55)


def poorly_seen(status="low"):
    return RoadGeometry(status=status, confidence=.30, reason="有效扫描行过少")


def well_seen():
    return RoadGeometry(status="ok", confidence=.9)


def run(f, roads, start=0, speed=8., **more):
    return [f.update(road, [], (start+k)/FPS, True, speed_mps=speed, **more) for k, road in enumerate(roads)]


def test_a_clearly_seen_road_with_a_completed_path_gives_no_slow_advice():
    rows = run(fsm(), [clear_but_completed()]*48)
    assert {row.state for row in rows} == {"CRUISE"}
    # The old rule, still available: every such frame asks to slow down.
    old = run(fsm(enabled=False), [clear_but_completed()]*3)
    assert all(row.state == "SLOW" and row.reason == "道路几何置信度低（0.55）" for row in old)


def test_the_measured_quality_counts_not_the_limit_put_on_a_completed_path():
    good_parts = {name: .9 for name in ROAD_CONFIDENCE_WEIGHTS}
    limited = RoadGeometry(status="low", confidence=.40, conf_parts=good_parts)        # limited to 0.40 by how it was built
    assert limited.measured_confidence > .45 > limited.confidence
    assert {row.state for row in run(fsm(), [limited]*32)} == {"CRUISE"}
    bad_parts = {name: .2 for name in ROAD_CONFIDENCE_WEIGHTS}
    unseen = RoadGeometry(status="low", confidence=.40, conf_parts=bad_parts)
    assert run(fsm(), [unseen]*32)[-1].state == "SLOW"


def test_a_poorly_seen_road_slows_only_after_it_has_lasted():
    rows = run(fsm(), [poorly_seen()]*20)
    states = [row.state for row in rows]
    assert states[:12] == ["CRUISE"]*12 and states[12:] == ["SLOW"]*8          # 0.75 s of the 1 s window
    assert rows[12].reason == "道路几何置信度低（0.30）"


def test_poor_frames_in_a_minority_of_the_window_do_not_slow():
    pattern = ([poorly_seen()]*8+[well_seen()]*8)*4                             # half of every second
    assert {row.state for row in run(fsm(), pattern)} == {"CRUISE"}
    mostly = ([poorly_seen()]*14+[well_seen()]*2)*4
    assert "SLOW" in {row.state for row in run(fsm(), mostly)}


def test_a_corridor_checked_on_this_frames_pavement_is_road_evidence():
    rows = run(fsm(), [poorly_seen()]*32, corridor_verified=True)
    assert {row.state for row in rows} == {"CRUISE"}
    failed = run(fsm(), [poorly_seen("fail")]*32, corridor_verified=True)
    assert {row.state for row in failed} == {"CRUISE"}


def test_standing_still_is_not_a_reason_to_slow_down_or_to_report_missing_road_evidence():
    assert {row.state for row in run(fsm(), [poorly_seen()]*32, speed=0.)} == {"CRUISE"}
    assert {row.state for row in run(fsm(), [poorly_seen("fail")]*32, speed=0.)} == {"CRUISE"}


def test_failed_recognition_without_a_checked_corridor_reports_missing_road_evidence_after_half_a_second():
    rows = run(fsm(), [poorly_seen("fail")]*12)
    states = [row.state for row in rows]
    assert states[:8] == ["CRUISE"]*8 and states[8:] == ["LOST"]*4               # lost_stop_s = 0.5
    assert rows[8].reason == "已持续 0.5 s：有效扫描行过少"
    # One recognised frame in between: the time starts again.
    f = fsm()
    states = [row.state for row in run(f, [poorly_seen("fail")]*6+[well_seen()]+[poorly_seen("fail")]*9)]
    assert "LOST" not in states[:15] and states[15] == "LOST"


def test_frames_far_apart_are_not_one_sequence():
    f = fsm()
    assert {row.state for row in run(f, [poorly_seen()]*11)} == {"CRUISE"}
    later = run(f, [poorly_seen()]*11, start=40)                               # after a jump in the video
    assert {row.state for row in later} == {"CRUISE"}
    assert run(f, [poorly_seen()]*2, start=51)[-1].state == "SLOW"


def test_the_slow_advice_ends_after_the_usual_quiet_period():
    f = fsm()
    assert run(f, [poorly_seen()]*16)[-1].state == "SLOW"
    states = [row.state for row in run(f, [well_seen()]*16, start=16)]
    assert "CRUISE" in states and states[-1] == "CRUISE"
    first = states.index("CRUISE")
    assert all(state == "SLOW" for state in states[:first]) and first >= 8      # release_frames


@pytest.mark.parametrize("status", ["low", "hold"])
def test_low_and_hold_follow_the_same_rule(status):
    road = RoadGeometry(status=status, confidence=.30)
    states = [row.state for row in run(fsm(), [road]*16)]
    assert states[11] == "CRUISE" and states[12] == "SLOW"
