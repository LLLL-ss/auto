"""v0.34.0: the vehicle log and window show the continuous steering goal next to the integer actually sent.

The steering protocol only takes whole units (1 unit is about 15 deg at the steering wheel with the assumed
conversion), so the value sent differs from the continuous suggestion by up to half a unit, more while the hysteresis
holds or the rate limit catches up. These columns make that difference visible in every row of the CSV, and
vehicle.log.precision_columns / frame_rows set to false give the v0.33.0 file back.
"""
import csv
import math
import time

import pytest

from ruralav.vehicle.link import LOG_COLUMNS, PRECISION_COLUMNS, VehicleLink
from ruralav.vehicle.mapping import steer_basis, steer_units
from ruralav.gui.vehicle_panel import steer_detail

from test_vehicle_link import Recorder, fast_config, feed, frame, wait_for

V0330_COLUMNS = ("wall_time", "elapsed_s", "event", "command", "label", "ok", "detail", "frame_idx", "video_t_s",
                 "advisory", "mode", "steer_target_units", "controller_note")


def drive(cfg, tmp_path, angle, seconds=2.5):
    transport = Recorder()
    link = VehicleLink(cfg, transport, log_dir=tmp_path)
    link.connect()
    try:
        assert wait_for(lambda: link.snapshot()["usable"])
        link.set_auto(True)
        feed(link, seconds, angle=angle)
        state = link.snapshot()
    finally:
        link.close()
    with link.log_path.open(encoding="utf-8-sig") as stream:
        header = next(csv.reader(stream))
    rows = list(csv.DictReader(link.log_path.open(encoding="utf-8-sig")))
    return header, rows, state, transport


def test_each_frame_row_shows_the_continuous_goal_the_integer_goal_and_what_was_sent(tmp_path):
    header, rows, state, transport = drive(fast_config(), tmp_path, angle=34.5)      # 34.5 / 15 = 2.3 units
    assert tuple(header) == LOG_COLUMNS + PRECISION_COLUMNS and tuple(header[:13]) == V0330_COLUMNS
    frames = [row for row in rows if row["event"] == "FRAME"]
    assert len(frames) == 50                                       # one per new picture (2.5 s at 20 frames/s)
    last = frames[-1]
    assert last["steer_wheel_deg"] == "34.50" and last["steer_ratio"] == "15.00"
    assert last["steer_units_exact"] == "2.3000" and last["steer_units_limited"] == "2.3000"
    assert last["steer_goal_units"] == "2" and last["steer_sent_units"] == "2"
    assert float(last["steer_round_err"]) == pytest.approx(.3) and float(last["steer_track_err"]) == pytest.approx(.3)
    assert last["steer_target_units"] == "2.30"                   # the old column, as before
    # the commands in the file are still exactly the ones that went out
    sent = [row["command"] for row in rows if row["event"] == "TX" and row["label"] != "定时查询状态"]
    assert sent == transport.texts() and "AT+TL2" in sent
    tl2 = next(row for row in rows if row["command"] == "AT+TL2")
    assert tl2["steer_sent_units"] == "2" and tl2["steer_goal_units"] == "2"
    # frame rows are file-only: the window's record does not list them
    assert not any(kind == "FRAME" for _, kind, _, _, _ in state["events"])
    assert state["steer_goal"] == 2 and state["steer_wheel_deg"] == pytest.approx(34.5)
    assert state["steer_ratio"] == pytest.approx(15.)


def test_a_suggestion_past_the_limit_is_logged_before_and_after_the_limit(tmp_path):
    header, rows, state, _ = drive(fast_config(), tmp_path, angle=300., seconds=3.)   # 20 units, limit 15
    last = [row for row in rows if row["event"] == "FRAME"][-1]
    assert last["steer_units_exact"] == "20.0000" and last["steer_units_limited"] == "15.0000"
    assert last["steer_goal_units"] == "15" and float(last["steer_round_err"]) == 0.


def test_both_switches_off_give_the_v0330_file(tmp_path):
    cfg = fast_config()
    cfg["vehicle"]["log"].update(precision_columns=False, frame_rows=False)
    header, rows, _, transport = drive(cfg, tmp_path, angle=34.5)
    assert tuple(header) == V0330_COLUMNS
    assert not any(row["event"] == "FRAME" for row in rows)
    assert all(len(row) == len(V0330_COLUMNS) and None not in row for row in rows)
    sent = [row["command"] for row in rows if row["event"] == "TX" and row["label"] != "定时查询状态"]
    assert sent == transport.texts()


def test_the_angle_basis_is_the_one_converted_into_protocol_units():
    from ruralav.config import load_config
    vehicle = load_config()["vehicle"]
    shown_and_filtered = frame(0, 0., angle=45., filtered=30.)
    assert steer_basis(shown_and_filtered, vehicle, 15.) == (30., 15.)        # the vehicle follows the filter target
    assert steer_units(shown_and_filtered, vehicle, 15.) == 30. / 15.
    assert steer_basis(frame(0, 0., angle=30., ratio=float("nan")), vehicle, 10.) == (30., 10.)
    assert steer_basis(frame(0, 0., angle=30., valid=False), vehicle, 15.) is None
    vehicle["steering"]["angle"] = "shown"
    assert steer_basis(shown_and_filtered, vehicle, 15.) == (45., 15.)
    vehicle["steering"].update(units_per_front_wheel_deg=2., invert=True)
    assert steer_basis(shown_and_filtered, vehicle, 15.) == (45., 15.)        # before conversion and sign
    assert steer_units(shown_and_filtered, vehicle, 15.) == pytest.approx(-6.)


def test_the_window_line_shows_goal_sent_and_difference():
    s = dict(steer_target=2.37, steer_goal=2, steer=1, steer_limit=15, steer_wheel_deg=35.55)
    assert steer_detail(s) == "+2.37 → 目标 +2 / 已发 +1（差 +1.37）；方向盘 +35.5°" or \
        steer_detail(s) == "+2.37 → 目标 +2 / 已发 +1（差 +1.37）；方向盘 +35.6°"
    assert steer_detail(dict(steer_target=-20., steer_goal=-15, steer=-15, steer_limit=15, steer_wheel_deg=None)) == \
        "-20.00 → 目标 -15 / 已发 -15（差 +0.00）"
    assert steer_detail(dict(steer_target=.3)) == "+0.30"
