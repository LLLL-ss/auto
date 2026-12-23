"""Finite-domain properties for historic vehicle-control regressions.

These exercise the real command encoder, steering/speed mapper, link control API and protocol simulator. They do
not open a vehicle, socket, USB device or live settings file. See the v0.32.4 and 2026-12-12 access notes.
"""
import math

from ruralav.config import load_config
from ruralav.types import Advisory, FrameResult, PredictionOutput, RoadGeometry, SteeringOutput
from ruralav.vehicle import protocol
from ruralav.vehicle.link import VehicleLink
from ruralav.vehicle.mapping import target_from_result
from ruralav.vehicle.simulator import SimulatedVehicle
from ruralav.vehicle.transport import DryRunTransport


def test_all_numeric_vehicle_commands_obey_protocol_ranges_and_manual_throttle_floor():
    """v0.32.4: a mistyped TL45/Y300/X999 must not escape as an untyped command; Y15/Y160 stay guarded."""
    for value in range(256):
        throttle_text = f"Y{value}"
        if value <= protocol.VALUE_MAX:
            assert protocol.parse("AT+" + throttle_text) == protocol.throttle(value)
            if value == protocol.VALUE_MAX or value >= protocol.THROTTLE_ACTIVE_MIN:
                assert protocol.raw(throttle_text) == protocol.throttle(value)
            else:
                try:
                    protocol.raw(throttle_text)
                except ValueError as exc:
                    assert "下限 170" in str(exc)
                else:
                    raise AssertionError(f"unmarked {throttle_text} bypassed the active throttle floor")
            assert protocol.raw("!" + throttle_text) == protocol.throttle(value)
        else:
            assert protocol.parse("AT+" + throttle_text) is None
            try:
                protocol.raw(throttle_text)
            except ValueError:
                pass
            else:
                raise AssertionError(f"out-of-range {throttle_text} was accepted")
            # The protocol's explicit ! override intentionally preserves a caller-requested raw value.
            assert protocol.raw("!" + throttle_text).text == "AT+Y255"

    for value in range(256):
        for prefix, build, sign in (
            ("B", protocol.brake, 1), ("X", None, 1),
            ("TL", protocol.steer, 1), ("TR", protocol.steer, -1),
        ):
            valid = value <= (protocol.VALUE_MAX if prefix in ("B", "X") else protocol.STEER_MAX)
            parsed = protocol.parse(f"AT+{prefix}{value}")
            if valid:
                if prefix == "X":
                    assert parsed.text == f"AT+X{value}" and parsed.kind == "brake" and parsed.value == value
                elif prefix == "B" and value in (249, 250):
                    assert parsed == (protocol.GEAR_NEUTRAL if value == 249 else protocol.TAP_BRAKE)
                else:
                    assert parsed == build(sign * value)
                assert protocol.raw(f"{prefix}{value}") == parsed
            else:
                assert parsed is None
                try:
                    protocol.raw(f"{prefix}{value}")
                except ValueError:
                    pass
                else:
                    raise AssertionError(f"out-of-range {prefix}{value} was accepted")


def test_every_protected_active_throttle_level_preserves_the_inverse_protocol_direction():
    """Dec 12 access correction: a lower Y value has greater simulated drive; 170 is the software floor."""
    speeds = []
    for value in range(protocol.THROTTLE_ACTIVE_MIN, protocol.THROTTLE_ACTIVE_MAX + 1):
        vehicle = SimulatedVehicle()
        vehicle.gear, vehicle.brake, vehicle.throttle = "D", 0, value
        vehicle.advance(0.)
        vehicle.advance(10.)
        speeds.append((value, vehicle.speed_mps))

    assert all(speeds[index][1] >= speeds[index + 1][1]
               for index in range(len(speeds) - 1))
    assert speeds[0][1] > speeds[-1][1] > 0.


def test_recorded_stop_boundary_and_unknown_speed_cannot_turn_hold_into_drive():
    """v0.32.4: preserve brake-wait at a stopped source, including the exact rounded-speed boundary."""
    options = load_config()["vehicle"]
    speeds_kmh = (0., 0.1, math.nextafter(.5, 0.), .5, math.nextafter(.5, math.inf), 1., 2., 30.)

    for state, moving_mode in (("CRUISE", "cruise"), ("SLOW", "slow")):
        for speed_kmh in speeds_kmh:
            result = FrameResult(
                frame_idx=0,
                t_s=0.,
                road=RoadGeometry(),
                steer=SteeringOutput(),
                advisory=Advisory(state=state),
                prediction=PredictionOutput(raw_speed_mps=speed_kmh / 3.6, speed_source="osd_csv_causal"),
            )
            target = target_from_result(result, options, 15.)
            assert target.mode == ("hold" if speed_kmh < .5 else moving_mode)

        # Missing, infinite, and NaN readings must not masquerade as a measured stop.
        for speed in (math.nan, math.inf, -math.inf):
            result = FrameResult(0, 0., RoadGeometry(), SteeringOutput(), advisory=Advisory(state=state),
                                 prediction=PredictionOutput(raw_speed_mps=speed / 3.6))
            assert target_from_result(result, options, 15.).mode == moving_mode

    # A configured software stop remains a stop at every source speed.
    for speed_kmh in (0., .49, .5, 1., 30.):
        result = FrameResult(0, 0., RoadGeometry(), SteeringOutput(), advisory=Advisory(state="PASS"),
                             prediction=PredictionOutput(raw_speed_mps=speed_kmh / 3.6))
        assert target_from_result(result, options, 15.).mode == "hold"


def test_repeated_remote_throttle_adjustments_never_cross_the_floor_or_reverse_drive_semantics():
    """Dec 12 client/web-remote correction: faster steps lower Y, slower steps raise it, 254 always means release."""
    link = VehicleLink(load_config(), DryRunTransport())
    link.connection = "dry_run"

    faster = [link.remote("faster") for _ in range(7)]
    faster_values = [int(commands[0][4:]) for commands in faster if commands]
    assert faster_values == [190, 180, 170]
    assert all(protocol.THROTTLE_ACTIVE_MIN <= value <= protocol.THROTTLE_ACTIVE_MAX for value in faster_values)
    assert faster[-4:] == [[], [], [], []]

    slower = [link.remote("slower") for _ in range(12)]
    slower_values = [int(commands[0][4:]) for commands in slower if commands]
    assert slower_values == [180, 190, 200, 210, 220, 230, 240, 250, 253]
    assert all(a < b for a, b in zip(slower_values, slower_values[1:]))
    assert slower[-4:] == [["AT+Y253"], [], [], []]

    assert link.remote("release") == ["AT+Y254"]
    assert link.remote("faster") == ["AT+Y190"]
