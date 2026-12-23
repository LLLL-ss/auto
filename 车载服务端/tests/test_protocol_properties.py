"""Generated protocol regressions for the AT boundary and TCP framing fixes."""

from itertools import product

import pytest

from vserver import rules


@pytest.mark.parametrize("value", [value for value in range(255) if value not in (1, 249, 250)])
def test_throttle_and_brake_commands_round_trip_every_unreserved_wire_value(value):
    """Protocol bounds: Y and B accept values 0..254 except reserved B command codes."""
    for command, kind in ((rules.throttle(value), "throttle"), (rules.brake(value), "brake")):
        parsed = rules.parse(command.text)
        assert (parsed.text, parsed.kind, parsed.value) == (command.text, kind, value)


@pytest.mark.parametrize("value", range(rules.START_FLOOR + 1, rules.VALUE_MAX + 1))
def test_start_commands_round_trip_only_values_above_protocol_floor(value):
    command = rules.parse(f"AT+C{value}")
    assert (command.kind, command.value) == ("start", value)


@pytest.mark.parametrize("letter", ["C", "Y", "X", "B"])
@pytest.mark.parametrize("value", [-1, 255, 256, 999])
def test_numeric_commands_reject_values_outside_wire_domain(letter, value):
    with pytest.raises(ValueError):
        rules.parse(f"AT+{letter}{value}")


@pytest.mark.parametrize("side,sign", [("L", 1), ("R", -1)])
@pytest.mark.parametrize("value", range(31))
def test_steering_wire_values_round_trip_with_protocol_sign(side, sign, value):
    command = rules.parse(f"AT+T{side}{value}")
    assert command.kind == "steer"
    assert command.value == sign * value
    assert rules.parse(command.text).value == command.value


@pytest.mark.parametrize("side", ["L", "R"])
def test_steering_rejects_the_first_value_above_protocol_limit(side):
    with pytest.raises(ValueError, match="0–30"):
        rules.parse(f"AT+T{side}31")


def _feed_chunks(payload, cuts):
    """Mirror NetServer's TCP buffer loop while allowing a split at any byte."""
    buffer = b""
    lines = []
    starts = (0, *cuts, len(payload))
    for begin, end in zip(starts, starts[1:]):
        completed, buffer = rules.split_lines(buffer + payload[begin:end])
        lines.extend(completed)
    return lines, buffer


@pytest.mark.parametrize("payload", [
    b"AT+STA\r\nAT+TM\nAT+TL15\rAT+C200",
    "STA G=D Y=170 注释\r\nAT+TR30\rAT+Y254\n".encode("utf-8"),
])
def test_tcp_framing_is_invariant_to_every_single_byte_split(payload):
    """A packet boundary may split CRLF, a command, or a multibyte UTF-8 status line."""
    expected = rules.split_lines(payload)
    for cut in range(len(payload) + 1):
        assert _feed_chunks(payload, [cut]) == expected


def test_tcp_framing_is_invariant_to_exhaustive_three_chunk_splits():
    payload = b"AT+STA\r\nAT+TM\nAT+TL15\rAT+C200"
    expected = rules.split_lines(payload)
    for first, second in product(range(len(payload) + 1), repeat=2):
        if first <= second:
            assert _feed_chunks(payload, [first, second]) == expected
