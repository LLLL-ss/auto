"""The command state machine must keep every protocol rule on a virtual clock, with no network involved."""
import random

import pytest

from ruralav.config import load_config
from ruralav.vehicle import protocol
from ruralav.vehicle.controller import DriveTarget, VehicleController
from ruralav.vehicle.simulator import SimulatedVehicle

STEP = .01


class Bench:
    """Run the controller on a virtual clock and feed every command to the protocol simulator.

    The shipped configuration is used as it is, so the periodic status query (AT+STA every second when there
    is nothing else to send) runs in every test. Those queries reach the simulated vehicle like any command;
    they are listed in `polls`, apart from the commands in `sent` that the tests are about.
    """

    def __init__(self, **overrides):
        options = load_config()["vehicle"]
        for dotted, value in overrides.items():
            section, key = dotted.split("__")
            (options if section == "vehicle" else options[section])[key] = value
        self.controller, self.vehicle = VehicleController(options), SimulatedVehicle()
        self.t, self.sent, self.polls = 0., [], []

    def run(self, seconds, target=None, fail=False):
        end = self.t + seconds
        while self.t < end - 1e-9:
            if target is not None:
                self.controller.set_target(target, self.t)
            command = self.controller.poll(self.t)
            if command is not None:
                if fail:
                    self.controller.failed(self.t)
                else:
                    (self.polls if command is protocol.STATUS_POLL else self.sent).append((round(self.t, 3), command.text))
                    self.vehicle.handle(command.text, self.t)
                    self.controller.sent(self.t)
            self.t = round(self.t + STEP, 6)
        return self

    def texts(self, since=0):
        return [text for _, text in self.sent[since:]]

    def time_of(self, text, nth=0):
        return [t for t, sent in self.sent if sent == text][nth]


CRUISE = DriveTarget("cruise", 0., "正常")


def test_real_start_spaces_acceleration_after_delayed_release():
    bench = Bench(transport__dry_run=False, transport__kind="tcp", throttle__cruise=170, throttle__step=10)
    bench.controller.engage(0.)
    bench.run(7., CRUISE)
    start = bench.time_of("AT+C200")
    assert bench.time_of("AT+Y190") - start >= 3.5
    assert bench.texts()[-3:] == ["AT+Y190", "AT+Y180", "AT+Y170"]
    assert any(start < t < start + 3.5 for t, _ in bench.polls)


@pytest.mark.parametrize("mode", ["hold", "estop", "timeout"])
def test_real_start_wait_can_be_interrupted(mode):
    bench = Bench(transport__dry_run=False, transport__kind="tcp")
    bench.controller.engage(0.)
    bench.run(2., CRUISE)
    assert "AT+C200" in bench.texts()
    bench.run(4., None if mode == "timeout" else DriveTarget(mode, 0., "停车"))
    after = bench.texts()[bench.texts().index("AT+C200") + 1:]
    assert any(cmd.startswith("AT+B") for cmd in after)
    assert all(cmd == "AT+Y254" for cmd in after if cmd.startswith("AT+Y"))


def started(**overrides):
    bench = Bench(**overrides)
    bench.controller.engage(0.)
    return bench.run(5., CRUISE)


def test_nothing_is_sent_before_auto_output_is_enabled():
    bench = Bench().run(3., CRUISE)
    assert bench.sent == []
    assert not bench.controller.engaged and bench.controller.gear == "?"


def test_start_sequence_brakes_then_shifts_through_neutral_with_gear_spacing():
    bench = started()
    # The steering, unknown once auto output is enabled, is centred while the gear spacing runs (set_before_start).
    assert bench.texts()[:6] == ["AT+Y254", "AT+B200", "AT+B249", "AT+TM", "AT+D249", "AT+C200"]
    neutral, drive, start = (bench.time_of(text) for text in ("AT+B249", "AT+D249", "AT+C200"))
    assert drive - neutral >= .6 - 1e-9          # configured spacing, above the protocol's 0.5 s
    assert start - drive >= .6 - 1e-9
    assert bench.controller.gear == "D" and bench.controller.motion == "rolling"
    assert bench.vehicle.violations == [] and bench.vehicle.gear == "D" and bench.vehicle.brake == 0


def test_the_steering_is_set_while_the_gears_are_selected_and_the_start_waits_for_it():
    """set_before_start: the waits of the start sequence are used to steer to the suggestion, so the vehicle moves off
    on it. No steering command goes out where it would hold up a gear command (one command interval before it)."""
    on, off = Bench(), Bench(steering__set_before_start=False)
    for bench in (on, off):
        bench.controller.engage(0.)
        bench.run(5., DriveTarget("cruise", 3., "正常"))
        assert bench.vehicle.violations == [] and bench.controller.steer == 3
    assert on.texts()[:8] == ["AT+Y254", "AT+B200", "AT+B249", "AT+TM", "AT+TL2", "AT+D249", "AT+TL3", "AT+C200"]
    assert off.texts()[:6] == ["AT+Y254", "AT+B200", "AT+B249", "AT+D249", "AT+C200", "AT+TM"]     # v0.32.4
    for text in ("AT+B249", "AT+D249", "AT+C200"):
        assert on.time_of(text) == off.time_of(text)        # the gears and the start go out at the same moments
    assert on.time_of("AT+TL3") < on.time_of("AT+C200") < off.time_of("AT+TL3")


def test_a_vehicle_braked_in_gear_is_steered_to_the_suggestion_before_it_moves_off():
    """Restarting in drive gear there is no wait to use: the start command waits until the steering is there."""
    on, off = started(), started(steering__set_before_start=False)
    marks = []
    for bench in (on, off):
        bench.run(1., DriveTarget("hold", None, "停车等待"))     # braked in drive gear, steering straight
        assert bench.controller.motion == "braked" and bench.controller.gear == "D"
        marks.append(len(bench.sent))
        bench.run(2., DriveTarget("cruise", 5., "正常"))
        assert bench.controller.motion == "rolling" and bench.controller.steer == 5
        assert bench.vehicle.violations == []
    moves = [[text for text in bench.texts(mark) if text.startswith("AT+T") or text == "AT+C200"][:4]
             for bench, mark in zip((on, off), marks)]
    assert moves == [["AT+TL2", "AT+TL4", "AT+TL5", "AT+C200"],
                     ["AT+C200", "AT+TL2", "AT+TL4", "AT+TL5"]]          # v0.32.4: moved off, then steered
    # The start comes about 0.5 s later here; in exchange the vehicle moves off on the suggestion.
    assert on.time_of("AT+C200", 1) - off.time_of("AT+C200", 1) == pytest.approx(.5, abs=.02)


def test_throttle_ramps_from_the_start_value_and_never_passes_the_floor():
    bench = started()
    values = [int(text[4:]) for text in bench.texts() if text.startswith("AT+Y")]
    assert values == [254, 195, 190, 185, 180]     # release first; stronger drive steps down from C200
    assert bench.controller.throttle == 180
    low = Bench(throttle__cruise=160, throttle__floor=150, throttle__slow=180)
    low.controller.engage(0.)
    low.run(12., CRUISE)
    assert min(int(text[4:]) for text in low.texts() if text.startswith("AT+Y")) == 170
    times = [t for t, text in low.sent if text.startswith("AT+Y") and text != "AT+Y254"]
    assert all(b - a >= .3 - 1e-9 for a, b in zip(times, times[1:]))


def test_route_profile_uses_the_shared_camera_throttle_curve():
    from pathlib import Path
    profile = Path(__file__).resolve().parents[3] / "CARLA" / "client_carla.yaml"
    options = load_config(profile)["vehicle"]
    controller = VehicleController(options)
    assert options["throttle"]["active_min"] == controller.active_min == 170
    assert options["throttle"]["floor"] == controller.floor == 170
    assert options["throttle"]["cruise"] == controller.throttle_for["cruise"] == 170
    assert options["throttle"]["slow"] == controller.throttle_for["slow"] == 180


def test_simulator_throttle_floor_and_curve_match_camera_profiles():
    bench = Bench(throttle__active_min=170, throttle__floor=195,
                  throttle__cruise=200, throttle__slow=216,
                  vehicle__carla_navigation=True)

    assert bench.controller.active_min == 170
    assert bench.controller.floor == 195


def test_configured_limits_cannot_undercut_the_protocol():
    options = load_config()["vehicle"]
    options["timing"]["gear_interval_s"] = .1
    options["timing"]["start_delay_s"] = 0.
    options["throttle"]["floor"] = 100
    options["throttle"]["cruise"] = 100
    options["steering"]["max_units"] = 99
    controller = VehicleController(options)
    assert controller.gear_interval == protocol.GEAR_INTERVAL_S and controller.start_delay == protocol.GEAR_INTERVAL_S
    assert controller.floor == 170 and controller.throttle_for["cruise"] == 170
    assert controller.steer_limit == protocol.STEER_MAX


def test_simulated_vehicle_lower_throttle_values_produce_more_drive():
    def speed_at(throttle):
        vehicle = SimulatedVehicle()
        vehicle.gear, vehicle.brake, vehicle.throttle = "D", 0, throttle
        vehicle._t = 1.
        vehicle.advance(2.)
        return vehicle.speed_mps

    assert speed_at(160) > speed_at(170) > speed_at(190) > 0.


def test_slowing_is_immediate_and_speeding_up_is_gradual():
    bench = started()
    mark = len(bench.sent)
    bench.run(1., DriveTarget("slow", 0., "减速"))
    assert bench.texts(mark) == ["AT+Y185"]
    mark = len(bench.sent)
    bench.run(3., CRUISE)
    assert bench.texts(mark) == ["AT+Y180"]


def test_tap_brake_is_optional_and_followed_by_an_explicit_throttle():
    bench = Bench(throttle__tap_brake_on_slow=True)
    bench.controller.engage(0.)
    bench.run(5., CRUISE)
    mark = len(bench.sent)
    bench.run(2., DriveTarget("slow", 0., "减速"))
    assert bench.texts(mark) == ["AT+B250", "AT+Y185"]
    assert "AT+B250" not in started().run(2., DriveTarget("slow", 0., "减速")).texts()


def test_steering_is_centred_first_then_stepped_clamped_and_left_positive():
    bench = Bench()
    bench.controller.engage(0.)
    bench.run(6., DriveTarget("cruise", 40., "正常"))
    steering = [text for text in bench.texts() if text.startswith("AT+T")]
    assert steering == ["AT+TM"] + [f"AT+TL{n}" for n in (2, 4, 6, 8, 10, 12, 14, 15)]
    times = [t for t, text in bench.sent if text.startswith("AT+TL")]
    assert all(b - a >= .2 - 1e-9 for a, b in zip(times, times[1:]))
    mark = len(bench.sent)
    bench.run(6., DriveTarget("cruise", -3., "正常"))
    assert [t for t in bench.texts(mark) if t.startswith("AT+T")][-3:] == ["AT+TL1", "AT+TR1", "AT+TR3"]
    assert "AT+TM" not in bench.texts(mark)        # passing through zero is not a separate centring command
    assert bench.vehicle.violations == [] and bench.vehicle.warnings == []


def test_rounding_hysteresis_stops_chatter_between_neighbouring_values():
    bench = started()
    mark = len(bench.sent)
    for units in (.45, .55, .45, .6, .7, .52, .74):
        bench.run(.4, DriveTarget("cruise", units, "正常"))
    # 0.55 rounds to 1 and goes out as it arrives; back to 0 would take less than 0.25: one command for all of it.
    assert [t for t in bench.texts(mark) if t.startswith("AT+T")] == ["AT+TL1"]
    assert bench.time_of("AT+TL1") <= 5.4 + .1 + STEP       # 0.55 arrived at 5.4 s; a status query at most before it
    mark = len(bench.sent)
    for units in (.6, .4, .3, .55):
        bench.run(.4, DriveTarget("cruise", units, "正常"))
    assert bench.texts(mark) == []
    bench.run(.5, DriveTarget("cruise", .2, "正常"))
    assert bench.texts(mark) == ["AT+TM"]
    # v0.32.4: the hysteresis in both directions (and no centre band, v0.32.6)
    old = started(steering__hysteresis_reversal_only=False, steering__center_band_units=None)
    mark = len(old.sent)
    for units in (.45, .55, .45, .6, .7, .52, .74):
        old.run(.4, DriveTarget("cruise", units, "正常"))
    assert [t for t in old.texts(mark) if t.startswith("AT+T")] == []
    old.run(.5, DriveTarget("cruise", .8, "正常"))
    assert old.texts(mark)[-1] == "AT+TL1"


def test_the_hysteresis_holds_back_reversals_only():
    """Into a bend each further unit goes out at the rounding boundary (0.5), and so does each unit on the way back
    once the suggestion has turned; only the first step against the last change waits for the hysteresis."""
    steering = {}
    # The rounding rule on its own (centre band off); the centre band of v0.32.6 takes over between 0 and ±1.
    for name, bench in (("new", started(steering__center_band_units=None)),
                        ("old", started(steering__hysteresis_reversal_only=False, steering__center_band_units=None)),
                        ("band", started())):
        mark = len(bench.sent)
        for units in (.55, 1.55, 2.55, 2.3, 2.2, 1.45, .45):
            bench.run(.4, DriveTarget("cruise", units, "正常"))
        steering[name] = [t for t in bench.texts(mark) if t.startswith("AT+T")]
        assert bench.vehicle.violations == []
    assert steering["new"] == ["AT+TL1", "AT+TL2", "AT+TL3", "AT+TL2", "AT+TL1", "AT+TM"]
    assert steering["old"] == ["AT+TL2", "AT+TM"]          # v0.32.4: 0.75 past a value, in either direction
    # The same above 1; at 0.45 the vehicle keeps AT+TL1: back to the centre below 0.25 only.
    assert steering["band"] == ["AT+TL1", "AT+TL2", "AT+TL3", "AT+TL2", "AT+TL1"]


def test_after_a_bend_a_gentle_bend_on_the_same_side_is_steered_at_once():
    """Centre band (v0.32.6): back at the centre after a left bend, the next gentle left bend (0.6 units, about 9 deg
    at the steering wheel) goes out as AT+TL1. v0.32.5 took it for a reversal of the last change (the way back to
    the centre) and waited for 0.75, however long ago that change was."""
    sent = {}
    for name, bench in (("band", started()), ("v0.32.5", started(steering__center_band_units=None))):
        bench.run(1., DriveTarget("cruise", 1.6, "正常"))       # a left bend
        bench.run(1., DriveTarget("cruise", .1, "正常"))        # back to straight
        bench.run(5., DriveTarget("cruise", 0., "正常"))        # straight on for a while
        mark = len(bench.sent)
        bench.run(1., DriveTarget("cruise", .6, "正常"))        # a gentle left bend
        sent[name] = [t for t in bench.texts(mark) if t.startswith("AT+T")]
        assert bench.vehicle.violations == []
    assert sent == {"band": ["AT+TL1"], "v0.32.5": []}


def test_the_centre_band_engages_above_its_upper_edge_and_releases_below_its_lower_edge():
    """0.45 / 0.25 by default: a suggestion that stays inside the band changes nothing, whichever way it came in."""
    bench = started()
    mark = len(bench.sent)
    bench.run(1., DriveTarget("cruise", .45, "正常"))
    assert bench.texts(mark) == []
    bench.run(1., DriveTarget("cruise", .47, "正常"))
    assert bench.texts(mark) == ["AT+TL1"]
    assert bench.time_of("AT+TL1") <= 6. + .1 + STEP        # 0.47 arrived at 6 s; a status query at most before it
    for units in (.3, .26, .25, .4):
        bench.run(.5, DriveTarget("cruise", units, "正常"))
    assert bench.texts(mark) == ["AT+TL1"]
    bench.run(.5, DriveTarget("cruise", .24, "正常"))
    assert bench.texts(mark) == ["AT+TL1", "AT+TM"]
    bench.run(1., DriveTarget("cruise", .44, "正常"))
    assert bench.texts(mark) == ["AT+TL1", "AT+TM"]
    bench.run(1., DriveTarget("cruise", -.47, "正常"))
    assert bench.texts(mark) == ["AT+TL1", "AT+TM", "AT+TR1"]
    bench.run(1., DriveTarget("cruise", .6, "正常"))       # straight across to the other side: plain rounding
    assert bench.texts(mark)[-1] == "AT+TL1" and "AT+TM" not in bench.texts(mark)[3:]
    assert bench.vehicle.violations == []
    narrow = started(steering__center_band_units=[.6, .4])
    mark = len(narrow.sent)
    narrow.run(1., DriveTarget("cruise", .55, "正常"))
    assert narrow.texts(mark) == []


def test_briefly_unavailable_steering_keeps_the_last_command():
    bench = Bench()
    bench.controller.engage(0.)
    bench.run(5., DriveTarget("cruise", 4., "正常"))
    mark = len(bench.sent)
    bench.run(.9, DriveTarget("cruise", None, "正常"))
    assert bench.texts(mark) == [] and bench.controller.steer == 4 and not bench.controller.steer_missing
    bench.run(2., DriveTarget("cruise", 4., "正常"))           # the suggestion is back within the time-out
    assert bench.texts(mark) == [] and bench.controller.motion == "rolling"


@pytest.mark.parametrize("mode, advice", [("cruise", "正常"), ("slow", "减速")])
def test_driving_on_without_a_steering_suggestion_ends_after_the_time_out(mode, advice):
    """The picture says "drive" but not where to steer: the last steering command is not followed under throttle."""
    bench = Bench()
    bench.controller.engage(0.)
    bench.run(5., DriveTarget(mode, 4., advice))
    assert bench.controller.motion == "rolling"
    mark, last = len(bench.sent), bench.t - STEP                # the last frame that carried a suggestion
    bench.run(4., DriveTarget(mode, None, advice))
    assert bench.texts(mark) == ["AT+Y254", "AT+B200"]
    # steer_timeout_s after that frame; a status query just before can hold the command up by one interval
    assert 1. - 1e-6 <= bench.sent[mark][0] - last <= 1. + .1 + 2 * STEP
    controller = bench.controller
    assert controller.steer_missing and controller.motion == "braked" and controller.steer == 4
    assert controller.note == f"没有转向建议：松油门并刹车（行驶建议：{advice}）" and controller.engaged
    mark = len(bench.sent)
    bench.run(2., DriveTarget(mode, 4., advice))
    assert bench.texts(mark)[0] == "AT+C200" and not controller.steer_missing and controller.motion == "rolling"
    assert bench.vehicle.violations == []


def test_the_vehicle_is_not_started_while_the_picture_gives_no_steering_suggestion():
    """The recorded car is parked, or its speed cannot be read: the advice is "正常" and there is no suggestion."""
    bench = Bench()
    bench.controller.engage(0.)
    bench.run(8., DriveTarget("cruise", None, "正常"))
    assert bench.texts() == ["AT+Y254", "AT+B200"]              # the initial braked state and nothing more
    assert bench.controller.steer_missing and bench.controller.gear == "?" and bench.vehicle.speed_mps == 0.
    bench.run(4., CRUISE)
    assert bench.texts()[2:6] == ["AT+B249", "AT+TM", "AT+D249", "AT+C200"]
    # One suggestion a while ago is not enough to start on: the start command comes over a second later.
    stale = Bench()
    stale.controller.engage(0.)
    stale.run(.3, CRUISE)
    stale.run(6., DriveTarget("cruise", None, "正常"))
    assert "AT+C200" not in stale.texts() and stale.controller.motion == "braked"


def test_a_braked_vehicle_is_not_started_on_a_suggestion_from_a_moment_ago():
    """While rolling a short gap in the suggestions is bridged. Standing still it is not: with the gear engaged the
    start command would go out at once, and be followed by "release the throttle" when the gap lasts a second."""
    bench = started()
    bench.run(.5, DriveTarget("hold", 0., "停车等待"))          # braked, in gear; the suggestion was there to the end
    assert bench.controller.motion == "braked" and bench.controller.gear == "D"
    mark = len(bench.sent)
    bench.run(.9, DriveTarget("cruise", None, "正常"))           # "drive" again, the suggestion not yet back
    assert bench.texts(mark) == [] and bench.controller.motion == "braked"
    assert bench.controller.steer_missing
    assert bench.controller.note == "没有转向建议：松油门并刹车（行驶建议：正常）"
    bench.run(.5, DriveTarget("cruise", None, "正常"))           # and still nothing once it is over a second old
    assert bench.texts(mark) == []
    bench.run(1., CRUISE)
    assert bench.texts(mark)[0] == "AT+C200" and not bench.controller.steer_missing
    assert bench.controller.motion == "rolling" and bench.vehicle.violations == []


def test_releasing_the_throttle_and_waiting_do_not_need_a_steering_suggestion():
    bench = started()
    mark = len(bench.sent)
    bench.run(3., DriveTarget("coast", None, "道路依据不足"))
    assert bench.texts(mark) == ["AT+Y254"] and bench.controller.motion == "rolling"
    assert not bench.controller.steer_missing
    bench.run(3., DriveTarget("hold", None, "停车等待"))
    assert bench.texts(mark) == ["AT+Y254", "AT+B200"] and bench.controller.note == "刹车等待：停车等待"


def test_the_steering_time_out_can_be_switched_off():
    bench = Bench(timing__steer_timeout_s=0.)
    bench.controller.engage(0.)
    bench.run(8., DriveTarget("cruise", None, "正常"))
    # No suggestion at all: the steering, unknown after enabling, is centred before the start.
    assert bench.texts()[:6] == ["AT+Y254", "AT+B200", "AT+B249", "AT+TM", "AT+D249", "AT+C200"]
    assert bench.controller.throttle == 180 and not bench.controller.steer_missing


def test_hold_releases_throttle_before_braking_and_restart_needs_no_gear_change():
    bench = started()
    mark = len(bench.sent)
    bench.run(1., DriveTarget("hold", None, "停车等待"))
    assert bench.texts(mark) == ["AT+Y254", "AT+B200"]
    assert bench.controller.motion == "braked" and bench.controller.gear == "D"
    mark = len(bench.sent)
    bench.run(2., CRUISE)
    assert bench.texts(mark)[0] == "AT+C200" and "AT+B249" not in bench.texts(mark)


def test_coast_releases_throttle_without_braking_or_starting():
    bench = started()
    mark = len(bench.sent)
    bench.run(1., DriveTarget("coast", 0., "道路依据不足"))
    assert bench.texts(mark) == ["AT+Y254"] and bench.controller.motion == "rolling"
    waiting = Bench()
    waiting.controller.engage(0.)
    waiting.run(3., DriveTarget("coast", 0., "道路依据不足"))
    assert waiting.texts() == ["AT+Y254", "AT+B200"]      # only the initial braked state, no start


def test_watchdog_brakes_when_frames_stop_and_recovers_when_they_resume():
    bench = started()
    mark = len(bench.sent)
    bench.run(.9)
    assert bench.texts(mark) == []
    bench.run(.5)
    assert bench.texts(mark) == ["AT+Y254", "AT+B200"] and bench.controller.watchdog_active
    assert "超时" in bench.controller.note
    mark = len(bench.sent)
    bench.run(1., CRUISE)
    assert bench.texts(mark)[0] == "AT+C200" and not bench.controller.watchdog_active


def test_advisory_stop_sends_b1_at_once_and_restarts_only_after_the_delay_through_neutral():
    bench = started()
    mark, t0 = len(bench.sent), bench.t
    bench.run(.5, DriveTarget("estop", 0., "停车"))
    assert bench.sent[mark] == (round(t0, 3), "AT+B1") and bench.texts(mark) == ["AT+B1"]
    assert bench.controller.motion == "estop" and bench.controller.gear == "?"
    clear = bench.t
    bench.run(1.9, CRUISE)
    assert bench.texts(mark) == ["AT+B1"]
    bench.run(3., CRUISE)
    assert bench.texts(mark)[1:4] == ["AT+B249", "AT+D249", "AT+C200"]
    assert bench.time_of("AT+B249", 1) - clear >= 2. - 1e-9
    assert bench.vehicle.violations == []


def test_a_flickering_stop_advisory_restarts_the_delay():
    bench = started()
    bench.run(.2, DriveTarget("estop", 0., "停车"))
    mark = len(bench.sent)
    for _ in range(4):
        bench.run(1.5, CRUISE)
        bench.run(.1, DriveTarget("estop", 0., "停车"))
    assert bench.texts(mark) == []


def test_manual_emergency_stop_bypasses_pacing_latches_and_blocks_re_engaging():
    bench = started()
    bench.run(.3, DriveTarget("cruise", 5., "正常"))
    mark = len(bench.sent)
    bench.controller.emergency_stop(bench.t)
    bench.run(2., CRUISE)
    assert bench.texts(mark) == ["AT+B1"]
    assert not bench.controller.engaged and bench.controller.estop_latched
    with pytest.raises(RuntimeError):
        bench.controller.engage(bench.t)
    bench.controller.reset_emergency()
    bench.controller.engage(bench.t)
    bench.run(4., CRUISE)
    # After AT+B1 no weaker brake command is sent; only the gears are selected again (and the steering, unknown
    # after enabling, centred) before starting.
    assert bench.texts(mark)[1:5] == ["AT+B249", "AT+TM", "AT+D249", "AT+C200"]
    assert bench.vehicle.violations == []


def test_emergency_stop_works_without_auto_output_and_ignores_the_command_interval():
    bench = Bench()
    bench.controller.send_manual(protocol.throttle(200))
    bench.run(.02)
    bench.controller.emergency_stop(bench.t)
    bench.run(.02)
    assert bench.texts() == ["AT+Y200", "AT+B1"]
    assert bench.sent[1][0] - bench.sent[0][0] < .1


def test_disengage_parks_releases_centres_and_selects_neutral():
    bench = Bench()
    bench.controller.engage(0.)
    bench.run(5., DriveTarget("cruise", 3., "正常"))
    mark = len(bench.sent)
    bench.controller.disengage(bench.t)
    assert bench.controller.busy
    bench.run(3., DriveTarget("cruise", 3., "正常"))      # frames may keep arriving; they are ignored
    assert bench.texts(mark) == ["AT+Y254", "AT+B200", "AT+TM", "AT+B249"]
    assert not bench.controller.busy and bench.controller.gear == "N" and bench.controller.motion == "braked"
    assert bench.vehicle.violations == []
    mark = len(bench.sent)
    bench.controller.engage(bench.t)
    bench.run(4., CRUISE)
    # Another controller may have touched the vehicle meanwhile: the whole start sequence runs again.
    assert bench.texts(mark)[:6] == ["AT+Y254", "AT+B200", "AT+B249", "AT+TM", "AT+D249", "AT+C200"]
    assert bench.vehicle.violations == []


def test_disengage_without_ever_engaging_sends_nothing():
    bench = Bench()
    bench.controller.disengage(0.)
    bench.run(3.)
    assert bench.sent == [] and not bench.controller.busy


def test_manual_commands_wait_for_gear_spacing_and_are_refused_during_auto_output():
    bench = Bench()
    for command in (protocol.GEAR_NEUTRAL, protocol.GEAR_DRIVE, protocol.START, protocol.steer(-4)):
        bench.controller.send_manual(command)
    bench.run(3.)
    assert bench.texts() == ["AT+B249", "AT+D249", "AT+C200", "AT+TR4"]
    assert bench.time_of("AT+D249") - bench.time_of("AT+B249") >= .6 - 1e-9
    assert (bench.controller.gear, bench.controller.motion, bench.controller.steer) == ("D", "rolling", -4)
    assert bench.vehicle.violations == []
    bench.controller.engage(bench.t)
    with pytest.raises(RuntimeError):
        bench.controller.send_manual(protocol.STATUS)


def test_an_emergency_stop_while_a_manual_command_is_on_its_way_is_still_sent():
    """The queue is emptied while its first command is in flight; completing that send must not raise."""
    controller = Bench().controller
    controller.send_manual(protocol.START)
    assert controller.poll(0.) is protocol.START
    controller.emergency_stop(.01)                 # the datagram / HTTP request has not returned yet
    controller.sent(.02)
    # AT+C200 did go out, outside what is planned from here on: nothing is assumed about the vehicle.
    assert (controller.gear, controller.motion, controller.throttle) == ("?", "unknown", None)
    assert controller.busy and controller.in_control and controller.note == "人工急停"
    assert controller.poll(.03) is protocol.EMERGENCY_STOP        # at once, inside the command interval
    controller.sent(.04)
    assert controller.motion == "estop" and controller.estop_latched and not controller.busy
    assert "AT+B1" in controller.note


def test_enabling_auto_output_while_a_manual_start_is_on_its_way_does_not_continue_that_drive():
    """The operator had selected reverse by hand; auto output must not carry on in that gear."""
    bench = Bench()
    controller = bench.controller
    controller.send_manual(protocol.GEAR_REVERSE)
    bench.run(.2)
    assert controller.gear == "R"
    bench.run(controller.start_delay - .2)          # a manual start also waits after the gear change
    controller.send_manual(protocol.START)
    command = controller.poll(bench.t)
    assert command is protocol.START
    controller.engage(bench.t)                     # enabled while AT+C200 has not returned
    bench.vehicle.handle(command.text, bench.t)
    controller.sent(bench.t)
    assert controller.engaged and controller.note == "等待画面结果"
    assert (controller.gear, controller.motion, controller.throttle) == ("?", "unknown", None)
    bench.run(4., CRUISE)
    # Brake first, then the usual sequence through neutral, although the frames already say "drive". Neutral is due
    # at least 0.6 s after AT+R249; no steering command is slipped in that would hold it up (it follows the neutral gear).
    assert bench.texts()[:7] == ["AT+R249", "AT+Y254", "AT+B200", "AT+B249", "AT+TM", "AT+D249", "AT+C200"]
    assert bench.time_of("AT+B249") - bench.time_of("AT+R249") >= .6
    assert bench.vehicle.gear == "D" and bench.vehicle.violations == []


def test_a_command_typed_after_the_stop_is_not_taken_for_the_one_that_was_in_flight():
    controller = Bench().controller
    controller.send_manual(protocol.STEER_CENTER)
    assert controller.poll(0.) is protocol.STEER_CENTER
    controller.emergency_stop(.01)
    controller.send_manual(protocol.STEER_CENTER)                  # the same command again, after the stop
    controller.sent(.02)
    assert list(controller._manual) == [protocol.STEER_CENTER]
    assert controller.poll(.03) is protocol.EMERGENCY_STOP
    controller.sent(.04)
    assert controller.poll(.2) is protocol.STEER_CENTER
    controller.sent(.2)
    assert not controller.busy and controller.steer == 0


def test_only_a_status_query_does_not_count_as_commanding_the_vehicle():
    controller = Bench().controller
    assert not controller.in_control
    controller.request_status()
    assert controller.poll(0.) is protocol.STATUS and not controller.in_control
    controller.sent(0.)
    assert not controller.in_control
    controller.send_manual(protocol.throttle(200))
    assert controller.in_control                   # queued
    assert controller.poll(.2).text == "AT+Y200"
    controller.sent(.2)
    assert controller.in_control                   # a driving command has gone out on this connection
    controller.link_lost()
    assert controller.in_control                   # ... and it may still be in effect
    waiting = Bench().controller
    waiting.engage(0.)
    assert waiting.in_control                      # nothing sent yet, but about to be


def test_failed_sends_do_not_change_state_and_are_retried():
    bench = Bench()
    bench.controller.engage(0.)
    bench.run(2., CRUISE, fail=True)
    assert bench.sent == [] and bench.controller.throttle is None and bench.controller.failures >= 3
    bench.run(5., CRUISE)
    assert bench.texts()[:6] == ["AT+Y254", "AT+B200", "AT+B249", "AT+TM", "AT+D249", "AT+C200"]
    assert bench.controller.failures == 0


def test_link_loss_stops_auto_output_and_forgets_the_assumed_state():
    bench = started()
    bench.controller.link_lost()
    mark = len(bench.sent)
    bench.run(3., CRUISE)
    assert bench.texts(mark) == [] and not bench.controller.engaged
    assert (bench.controller.gear, bench.controller.motion, bench.controller.throttle) == ("?", "unknown", None)


def test_when_the_link_returns_a_vehicle_that_was_being_driven_is_parked():
    """During the outage it kept following its last command (drive gear, throttle) with nobody in control."""
    bench = started()
    controller = bench.controller
    controller.link_lost()
    mark = len(bench.sent)
    bench.run(2., CRUISE)                          # the link is down: frames keep arriving, nothing is planned
    assert bench.texts(mark) == [] and not controller.busy
    assert controller.link_restored() is True
    assert controller.busy and controller.note == "链路已恢复：正在停车并挂空挡"
    bench.run(3., CRUISE)
    assert bench.texts(mark) == ["AT+Y254", "AT+B200", "AT+TM", "AT+B249"]
    assert not controller.engaged and not controller.busy and controller.note == "已停车并挂空挡"
    assert (controller.gear, controller.motion) == ("N", "braked") and bench.vehicle.violations == []
    assert bench.vehicle.gear == "N" and bench.vehicle.brake == 200 and bench.vehicle.throttle == 254
    assert controller.link_restored() is False     # once per outage
    bench.run(2., CRUISE)
    assert bench.texts(mark) == ["AT+Y254", "AT+B200", "AT+TM", "AT+B249"]


def test_a_vehicle_started_by_hand_is_parked_too_and_one_that_was_never_driven_is_left_alone():
    bench = Bench()
    for command in (protocol.GEAR_NEUTRAL, protocol.GEAR_DRIVE, protocol.START):
        bench.controller.send_manual(command)
    bench.run(3.)
    assert bench.controller.motion == "rolling"
    bench.controller.link_lost()
    assert bench.controller.link_restored() is True
    mark = len(bench.sent)
    bench.run(3.)
    assert bench.texts(mark) == ["AT+Y254", "AT+B200", "AT+TM", "AT+B249"]
    idle = Bench()                                 # connected, a status query, never a driving command
    idle.controller.request_status()
    idle.run(.5)
    idle.controller.link_lost()
    assert idle.controller.link_restored() is False
    idle.run(3.)
    assert idle.texts() == ["AT+STA"] and idle.controller.note == "链路已恢复；自动输出未开启，车辆状态未知"


def test_an_outage_that_interrupts_parking_is_followed_by_parking_again():
    bench = started()
    bench.controller.disengage(bench.t)
    mark = len(bench.sent)
    while len(bench.sent) == mark:                 # until the throttle is released; the brake is not yet applied
        bench.run(STEP)
    assert bench.texts(mark) == ["AT+Y254"] and bench.controller.busy
    bench.controller.link_lost()
    assert not bench.controller.busy
    assert bench.controller.link_restored() is True
    mark = len(bench.sent)
    bench.run(3.)
    assert bench.texts(mark) == ["AT+Y254", "AT+B200", "AT+TM", "AT+B249"] and bench.vehicle.violations == []


def test_the_emergency_stop_not_the_parking_sequence_follows_an_outage_while_the_stop_is_latched():
    bench = started()
    controller = bench.controller
    controller.emergency_stop(bench.t)
    assert controller.poll(bench.t) is protocol.EMERGENCY_STOP
    controller.failed(bench.t)
    controller.link_lost()                         # the stop was pressed as the link went
    assert controller.link_restored() is False and controller.estop_pending
    mark = len(bench.sent)
    bench.run(3.)
    assert bench.texts(mark) == ["AT+B1"] and controller.motion == "estop"
    delivered = started()                          # the stop went out, then the link dropped
    delivered.controller.emergency_stop(delivered.t)
    delivered.run(.2)
    delivered.controller.link_lost()
    mark = len(delivered.sent)
    assert delivered.controller.link_restored() is False
    delivered.run(3.)
    assert delivered.texts(mark) == []


def test_parking_after_an_outage_can_be_switched_off_and_enabling_auto_output_takes_over():
    off = Bench(timing__park_on_link_restore=False)
    off.controller.engage(0.)
    off.run(5., CRUISE)
    off.controller.link_lost()
    assert off.controller.link_restored() is False
    mark = len(off.sent)
    off.run(3., CRUISE)
    assert off.texts(mark) == [] and off.controller.note == "链路已恢复；自动输出未开启，车辆状态未知"
    bench = started()
    bench.controller.link_lost()
    bench.controller.link_restored()
    mark = len(bench.sent)
    bench.controller.engage(bench.t)               # the operator switches auto output back on at once
    bench.run(4., CRUISE)
    # The start sequence, not the parking one (that centres before selecting neutral, and ends there).
    assert bench.texts(mark)[:6] == ["AT+Y254", "AT+B200", "AT+B249", "AT+TM", "AT+D249", "AT+C200"]
    assert bench.vehicle.violations == []


def test_without_delivery_confirmation_every_emergency_stop_goes_out_several_times():
    """UDP: a datagram that is lost is lost silently. The link sets estop_repeat for such a transport."""
    bench = started()
    controller = bench.controller
    controller.estop_repeat = 3
    mark, pressed = len(bench.sent), bench.t
    controller.emergency_stop(bench.t)
    bench.run(.05, CRUISE)
    assert bench.texts(mark) == ["AT+B1"] and not controller.estop_pending and controller.busy
    bench.run(2., CRUISE)
    stops = [t for t, text in bench.sent[mark:] if text == "AT+B1"]
    assert bench.texts(mark) == ["AT+B1"] * 3 and stops[0] == round(pressed, 3)
    assert all(.1 - 1e-9 <= b - a <= .1 + STEP + 1e-9 for a, b in zip(stops, stops[1:]))     # command_interval_s
    assert not controller.busy and controller.motion == "estop" and controller.estop_latched
    automatic = started()                          # the advice "停车" as well
    automatic.controller.estop_repeat = 3
    mark = len(automatic.sent)
    automatic.run(1., DriveTarget("estop", 0., "停车"))
    assert automatic.texts(mark) == ["AT+B1"] * 3
    automatic.run(4., CRUISE)                      # lifted: the usual restart, no further stop
    assert automatic.texts(mark)[3:6] == ["AT+B249", "AT+D249", "AT+C200"] and automatic.vehicle.violations == []
    assert automatic.texts(mark).count("AT+B1") == 3


def test_no_repeat_of_the_stop_follows_once_auto_output_is_enabled_again():
    bench = started()
    controller = bench.controller
    controller.estop_repeat = 3
    mark = len(bench.sent)
    controller.emergency_stop(bench.t)
    assert controller.poll(bench.t) is protocol.EMERGENCY_STOP
    controller.sent(bench.t)
    bench.sent.append((round(bench.t, 3), "AT+B1"))
    bench.vehicle.handle("AT+B1", bench.t)
    controller.reset_emergency()                   # released and enabled again within the command interval
    controller.engage(bench.t)
    bench.run(4., CRUISE)
    assert bench.texts(mark)[:5] == ["AT+B1", "AT+B249", "AT+TM", "AT+D249", "AT+C200"]
    assert bench.texts(mark).count("AT+B1") == 1
    late = started()                               # ... also when the repeat was on its way at that moment
    late.controller.estop_repeat = 2
    late.controller.emergency_stop(late.t)
    assert late.controller.poll(late.t) is protocol.EMERGENCY_STOP
    late.controller.sent(late.t)
    assert late.controller.poll(late.t + .1) is protocol.EMERGENCY_STOP
    late.controller.reset_emergency()
    late.controller.engage(late.t + .1)
    late.controller.sent(late.t + .1)
    late.t = round(late.t + .11, 6)
    mark = len(late.sent)
    late.run(4., CRUISE)
    assert "AT+B1" not in late.texts(mark) and "AT+C200" in late.texts(mark)


def test_a_repeat_that_is_refused_makes_the_manual_stop_undelivered_again():
    """UDP: the repeat finds the earlier datagram rejected. Whether the first stop arrived is then in doubt."""
    controller = Bench().controller
    controller.estop_repeat = 3
    controller.emergency_stop(0.)
    assert controller.poll(0.) is protocol.EMERGENCY_STOP
    controller.sent(0.)
    assert not controller.estop_pending and controller.poll(.05) is None
    assert controller.poll(.1) is protocol.EMERGENCY_STOP
    controller.failed(.1)
    controller.link_lost()                         # what the link does when the port refuses
    assert controller.estop_pending and controller.estop_latched and "尚未送达" in controller.note
    assert controller.poll(.3) is None             # at the retry interval from here on
    assert controller.poll(.6) is protocol.EMERGENCY_STOP
    controller.sent(.6)
    assert not controller.estop_pending
    assert controller.poll(.7) is protocol.EMERGENCY_STOP and controller.sent(.7) is None
    assert controller.poll(.8) is protocol.EMERGENCY_STOP and controller.sent(.8) is None
    assert not controller.busy and controller.poll(.85) is None
    assert controller.poll(5.) is protocol.STATUS_POLL


def test_an_emergency_stop_that_cannot_be_sent_outlives_the_lost_link_and_is_retried_until_it_goes_out():
    bench = started()
    controller, t = bench.controller, bench.t
    controller.emergency_stop(t)
    for _ in range(3):                             # refused three times in a row, without waiting in between
        assert controller.poll(t) is protocol.EMERGENCY_STOP
        controller.failed(t)
    controller.link_lost()                         # what the link does after the third failure
    assert controller.busy and controller.estop_pending and controller.estop_latched
    assert not controller.engaged and controller.motion == "unknown" and "尚未送达" in controller.note
    assert controller.poll(t) is None and controller.poll(t + .49) is None      # now at the retry interval
    assert controller.poll(t + .5) is protocol.EMERGENCY_STOP
    controller.failed(t + .5)
    controller.link_lost()
    assert controller.poll(t + .6) is None
    controller.emergency_stop(t + .6)              # pressed again: tried at once
    assert controller.poll(t + .6) is protocol.EMERGENCY_STOP
    controller.failed(t + .6)
    controller.link_lost()
    assert controller.poll(t + 1.) is None
    assert controller.poll(t + 1.2) is protocol.EMERGENCY_STOP
    controller.sent(t + 1.2)                       # the link is back
    assert not controller.estop_pending and not controller.busy and not controller.link_down
    assert controller.motion == "estop" and controller.estop_latched and controller.note == "人工急停：已发送 AT+B1"
    assert controller.poll(t + 9.) is protocol.STATUS_POLL        # the stop, and after it only the periodic query


def test_an_undelivered_emergency_stop_is_still_sent_after_the_latch_is_released():
    controller = Bench().controller
    controller.emergency_stop(0.)
    assert controller.poll(0.) is protocol.EMERGENCY_STOP
    controller.failed(0.)
    controller.link_lost()
    controller.reset_emergency()                   # "解除急停" while AT+B1 never reached the vehicle
    assert controller.busy and controller.estop_pending and not controller.estop_latched
    assert controller.poll(.5) is protocol.EMERGENCY_STOP
    controller.sent(.5)
    assert controller.motion == "estop" and controller.note == "人工急停：已发送 AT+B1"


def test_a_typed_emergency_stop_discards_the_manual_commands_still_waiting():
    """AT+B1 from the manual box is the emergency stop: what was queued before it must not follow it."""
    bench = Bench()
    for command in (protocol.GEAR_DRIVE, protocol.START, protocol.raw("b1")):
        bench.controller.send_manual(command)
    bench.run(3.)
    assert bench.texts() == ["AT+B1"]
    assert bench.controller.estop_latched and not bench.controller.busy and bench.controller.motion == "estop"
    assert bench.vehicle.gear == "N" and bench.vehicle.estopped


def test_a_stop_advisory_followed_by_a_pause_is_not_reported_as_lifted():
    bench = started()
    bench.run(.3, DriveTarget("estop", 0., "停车"))
    assert bench.controller.motion == "estop"
    mark = len(bench.sent)
    bench.run(4.)                                  # paused on a frame that says "stop": no new results
    assert bench.texts(mark) == [] and bench.controller.watchdog_active
    assert bench.controller.note == "急停保持：等待新的画面结果"
    clear = bench.t
    bench.run(1.9, CRUISE)                         # the delay starts with the first frame that lifts the advice
    assert bench.texts(mark) == [] and "后重新起步" in bench.controller.note
    bench.run(3., CRUISE)
    assert bench.texts(mark)[:3] == ["AT+B249", "AT+D249", "AT+C200"]
    assert bench.time_of("AT+B249", 1) - clear >= 2. - 1e-9 and bench.vehicle.violations == []


def test_the_status_query_goes_out_every_second_while_there_is_nothing_else_to_send():
    """Cruising steadily needs no commands; without a query nobody would notice that the link is gone."""
    bench = started()
    bench.run(5., CRUISE)
    cruising = [t for t, _ in bench.polls if t > 5.]
    assert len(cruising) == 5 and all(abs(b - a - 1.) < .02 for a, b in zip(cruising, cruising[1:]))
    assert {text for _, text in bench.polls} == {"AT+STA"} and "AT+STA" not in bench.texts()
    assert bench.texts()[:2] == ["AT+Y254", "AT+B200"]              # the first commands are not held up by it
    off = Bench(timing__status_interval_s=0.)
    off.controller.engage(0.)
    off.run(10., CRUISE)
    assert off.polls == [] and off.texts() == bench.texts()         # the driving commands are the same


def test_the_status_query_keeps_out_of_gear_changes_starting_and_parking():
    bench = Bench(timing__status_interval_s=.2)     # far more often than shipped, to make the point
    bench.controller.engage(0.)
    while "AT+D249" not in bench.texts():
        bench.run(STEP, CRUISE)
    first_gear = bench.time_of("AT+B249")
    assert not [t for t, _ in bench.polls if t >= first_gear]       # waiting 0.6 s between the two gear commands
    mark = len(bench.sent)
    bench.controller.disengage(bench.t)             # parks at once: neutral has to wait for the gear spacing
    bench.run(2.)
    assert bench.texts(mark) == ["AT+B249"]         # centred before the drive gear already (set_before_start)
    assert bench.time_of("AT+B249", 1) - bench.time_of("AT+D249") >= .6 - 1e-9
    assert not [t for t, _ in bench.polls if first_gear <= t <= bench.time_of("AT+B249", 1)]
    assert len([t for t, _ in bench.polls if t > bench.time_of("AT+B249", 1)]) >= 5      # parked: queries resume
    assert bench.vehicle.violations == []


def test_the_status_query_never_holds_up_an_emergency_stop_and_other_commands_by_one_interval_at_most():
    bench = started()
    seen = len(bench.polls)
    while len(bench.polls) == seen:                 # until the instant after a query went out
        bench.run(STEP, CRUISE)
    queried = bench.polls[-1][0]
    bench.run(.3, DriveTarget("slow", 0., "减速"))
    assert bench.time_of("AT+Y180") - queried <= .1 + STEP + 1e-9   # command_interval_s, as after any command
    seen = len(bench.polls)
    while len(bench.polls) == seen:
        bench.run(STEP, DriveTarget("slow", 0., "减速"))
    bench.controller.emergency_stop(bench.t)
    assert bench.controller.poll(bench.t) is protocol.EMERGENCY_STOP


def test_after_the_link_is_lost_the_status_query_goes_on_at_its_own_interval():
    bench = started()
    controller, t, attempts = bench.controller, bench.t, []
    while t < bench.t + 8.:
        controller.set_target(CRUISE, t)            # frames keep arriving
        command = controller.poll(t)
        if command is not None:
            assert command is protocol.STATUS_POLL  # cruising: nothing else is sent
            attempts.append(t)
            controller.failed(t)
            if controller.failures >= 3:            # what the link does
                controller.link_lost()
        t = round(t + STEP, 6)
    gaps = [round(b - a, 2) for a, b in zip(attempts, attempts[1:])]
    # Retried quickly until the link is given up, then once a second: to notice when it is back.
    assert gaps[:3] == [.5, .5, .5] and len(gaps) >= 7
    assert all(abs(gap - 1.) <= STEP + 1e-9 for gap in gaps[3:])
    assert not controller.engaged and controller.link_down


@pytest.mark.parametrize("seed", range(12))
def test_random_targets_never_break_the_protocol(seed):
    """Whatever the frames ask for, the emitted commands satisfy the protocol checker."""
    rng = random.Random(seed)
    bench = Bench(throttle__tap_brake_on_slow=bool(seed % 2))
    bench.controller.engage(0.)
    for _ in range(60):
        action = rng.random()
        if action < .05:
            bench.controller.disengage(bench.t)
            bench.run(rng.uniform(0., 2.))
            if not bench.controller.estop_latched:
                bench.controller.engage(bench.t)
        elif action < .08:
            bench.controller.emergency_stop(bench.t)
            bench.run(rng.uniform(0., 1.))
            bench.controller.reset_emergency()
            bench.controller.engage(bench.t)
        elif action < .15:
            bench.run(rng.uniform(0., 2.5))            # frames stop: watchdog
        else:
            mode = rng.choice(["cruise", "cruise", "slow", "coast", "hold", "estop"])
            units = rng.choice([None, rng.uniform(-40., 40.), rng.uniform(-2., 2.)])
            bench.run(rng.uniform(.05, 3.), DriveTarget(mode, units, "随机"))
    assert bench.vehicle.violations == [] and bench.vehicle.warnings == []
    values = [int(text[4:]) for text in bench.texts() if text.startswith("AT+Y")]
    assert all(170 <= value <= 254 for value in values)
    assert all(abs(protocol.parse(text).value) <= 15 for text in bench.texts() if text.startswith("AT+T"))
    assert all(b - a >= .1 - 1e-9 or text == "AT+B1"
               for (a, _), (b, text) in zip(bench.sent, bench.sent[1:]))
