"""AT command encoding must match the vehicle protocol document byte for byte."""
import pytest

from ruralav.vehicle import protocol


def test_fixed_commands_match_the_protocol_document():
    assert protocol.GEAR_DRIVE.wire == b"AT+D249\r"
    assert protocol.GEAR_NEUTRAL.wire == b"AT+B249\r"
    assert protocol.GEAR_REVERSE.wire == b"AT+R249\r"
    assert protocol.START.wire == b"AT+C200\r"
    assert protocol.TAP_BRAKE.wire == b"AT+B250\r"
    assert protocol.EMERGENCY_STOP.wire == b"AT+B1\r"
    assert protocol.STEER_CENTER.wire == b"AT+TM\r"
    assert protocol.STATUS.wire == b"AT+STA\r"
    assert protocol.STATUS.encode("crlf") == b"AT+STA\r\n"


def test_values_and_left_positive_steering():
    assert protocol.throttle(0).wire == b"AT+Y0\r" and protocol.throttle(254).wire == b"AT+Y254\r"
    assert protocol.brake(200).wire == b"AT+B200\r"
    assert protocol.steer(5).wire == b"AT+TL5\r"
    assert protocol.steer(-12).wire == b"AT+TR12\r"
    assert protocol.steer(0) is protocol.STEER_CENTER
    assert protocol.steer(30).text == "AT+TL30" and protocol.steer(-30).text == "AT+TR30"


@pytest.mark.parametrize("build, value", [
    (protocol.throttle, -1), (protocol.throttle, 255), (protocol.brake, 255), (protocol.brake, -3),
    (protocol.steer, 31), (protocol.steer, -31), (protocol.throttle, 200.0), (protocol.steer, True),
    (protocol.brake, "10")])
def test_out_of_range_values_are_rejected_not_clipped(build, value):
    with pytest.raises(ValueError):
        build(value)


def test_relay_suffix_drops_the_prefix_the_relay_adds_back():
    assert protocol.GEAR_DRIVE.suffix == "D249"
    assert protocol.steer(-3).suffix == "TR3"
    assert protocol.STATUS.suffix == "STA"


def test_parse_round_trip_and_rejections():
    for command in (protocol.GEAR_DRIVE, protocol.GEAR_NEUTRAL, protocol.GEAR_REVERSE, protocol.START,
                    protocol.TAP_BRAKE, protocol.EMERGENCY_STOP, protocol.STEER_CENTER, protocol.STATUS,
                    protocol.throttle(185), protocol.brake(0), protocol.steer(7), protocol.steer(-15)):
        assert protocol.parse(command.wire) == command
        assert protocol.parse(command.text + "\r\n") == command
    for text in ("AT+Y255", "AT+TL31", "AT+B999", "AT+X999", "AT+Q1", "D249", "", "AT+Y", "AT+TL-3"):
        assert protocol.parse(text) is None


def test_manual_input_accepts_a_missing_prefix_and_checks_known_commands():
    assert protocol.raw("sta") == protocol.STATUS
    assert protocol.raw(" at+tl5 ") == protocol.steer(5)
    assert protocol.raw("Y200") == protocol.throttle(200)
    custom = protocol.raw("AT+MAN")
    assert custom.kind == "raw" and custom.wire == b"AT+MAN\r"
    for bad in ("AT+", "AT+TL5\rAT+B1", "AT+ Y200", "AT+" + "A" * 40):
        with pytest.raises(ValueError):
            protocol.raw(bad)


@pytest.mark.parametrize("typed", ["TL45", "tr31", "Y300", "AT+X999", "y255", "TL100", "Y0300"])
def test_a_typed_protocol_command_with_a_value_out_of_range_is_refused_not_sent_as_typed(typed):
    """A slip of the hand such as TL45 for TL4 must not reach the vehicle as an "other" command."""
    with pytest.raises(ValueError, match="超出协议范围"):
        protocol.raw(typed)


def test_values_in_range_and_other_commands_are_typed_as_before_and_a_mark_sends_as_typed():
    assert protocol.raw("TL30") == protocol.steer(30) and protocol.raw("tr030") == protocol.steer(-30)
    assert protocol.raw("Y254") == protocol.throttle(254) and protocol.raw("B254") == protocol.brake(254)
    assert protocol.raw("X254").text == "AT+X254" and protocol.raw("X0").text == "AT+X0"
    assert protocol.raw("TL0") == protocol.STEER_CENTER
    for other in ("D100", "R100", "MAN", "TL", "Y2.5"):        # not the four numeric protocol commands
        assert protocol.raw(other).kind == "raw"
    forced = protocol.raw(" !y300 ")                            # the peer uses another scale: asked for explicitly
    assert forced.kind == "raw" and forced.wire == b"AT+Y300\r"
    assert protocol.raw("!TL5") == protocol.steer(5)            # in range: the ordinary command, checked as usual
    with pytest.raises(ValueError):
        protocol.raw("!TL5;B1")                                 # the mark does not lift the format check


@pytest.mark.parametrize("typed", ["Y15", "y1", "AT+Y0", "Y140", "Y160", "Y169", "Y015"])
def test_a_typed_throttle_value_below_software_floor_needs_the_mark(typed):
    """Values below the software safety floor need an explicit override mark."""
    with pytest.raises(ValueError, match="软件保护下限 170"):
        protocol.raw(typed)
    forced = protocol.raw("!" + typed)                          # asked for explicitly: the protocol's own command
    assert forced == protocol.throttle(int(typed.upper().removeprefix("AT+")[1:]))
    assert protocol.raw("Y170") == protocol.throttle(170)       # the smallest unforced active value


def test_manual_throttle_can_use_a_validated_carla_activity_floor():
    assert protocol.raw("Y141", active_min=141) == protocol.throttle(141)
    with pytest.raises(ValueError, match="软件保护下限 141"):
        protocol.raw("Y140", active_min=141)
    with pytest.raises(ValueError, match="170"):
        protocol.raw("Y141")
    for invalid in (140, 171, True, 141.0):
        with pytest.raises(ValueError, match="活动油门下限"):
            protocol.raw("Y141", active_min=invalid)
