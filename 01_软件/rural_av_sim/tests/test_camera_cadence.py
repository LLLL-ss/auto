import pytest

from tools.compare_camera_cadence import latest_frames, score


def test_latest_capture_skips_busy_frames_and_waits_for_real_new_frames():
    rows = list(latest_frames([0., .125, .25, .375, .5, .625], 0., .625, [300., 25., 25., 200.]))
    assert [x[0] for x in rows] == [0, 2, 3, 4]
    assert rows[1][1:] == pytest.approx((.3, .325))
    assert rows[2][1:] == pytest.approx((.375, .4))
    assert list(latest_frames([0., .5], .2, .4, [100.])) == []


def test_measured_delay_includes_processing_and_requires_captured_green():
    truth = [{"state": "Red", "wall": 10.}, {"state": "Green", "wall": 14.},
             {"state": "Green", "wall": 15.}]
    trace = [dict(captured=13.8, ready=14.1, light="red", advice="WAIT"),
             dict(captured=14.1, ready=14.4, light="green", advice="WAIT")]
    result = score(trace, truth)
    assert result["green_ready_s"] == pytest.approx(.4)
    assert result["red_seen"] and result["green_motion_s"] is None
    trace[0]["light"] = "green"
    assert score(trace, truth)["green_on_red"] == 1
