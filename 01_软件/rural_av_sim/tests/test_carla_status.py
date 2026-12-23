import pytest


@pytest.mark.parametrize('command,guide', [('L31', '31'), ('R99', '-31'), ('L123', '3.0')])
def test_carla_status_rejects_invalid_steering_commands(command, guide):
    from ruralav.vehicle.carla_status import parse_carla_status
    status = parse_carla_status(f'STA CARLA=1 T={command} GUIDE={guide}')
    assert status.protocol_steer is None and status.steer_at is None


def test_parses_carla_measurements_without_confusing_last_steer_command_with_wheel_angle():
    from ruralav.vehicle.carla_status import parse_carla_status

    status = parse_carla_status(
        "STA G=D Y=182 X=0 T=M V=6.2 SER=SIM UPPER=1 CTRL=NET "
        "CARLA=1 NAV=1 WH=6.4 HD=8.7 LAT=0.32 YAW=-66.3 HIT=0 FRAME=120 GUIDE=-8 BLOCK=none"
    )

    assert status is not None
    assert status.nav is True
    assert status.hits == 0
    assert status.wheel_deg == pytest.approx(6.4)
    assert status.heading_deg == pytest.approx(8.7)
    assert status.lateral_m == pytest.approx(0.32)
    assert status.yaw_deg == pytest.approx(-66.3)
    assert status.speed_kmh == pytest.approx(6.2)
    assert status.frame == 120
    assert status.protocol_steer == 0
    assert status.steer_at == -8
    assert status.block is None


def test_missing_and_invalid_carla_measurements_remain_unknown():
    from ruralav.vehicle.carla_status import parse_carla_status

    status = parse_carla_status(
        "STA G=D Y=182 X=0 T=R3 V=nan CARLA=1 NAV=0 WH=unknown HD=inf LAT= YAW=bad HIT=? FRAME=- GUIDE=bad "
        "BLOCK=obstacle"
    )

    assert status is not None
    assert status.nav is False
    assert status.hits is None
    assert status.wheel_deg is None
    assert status.heading_deg is None
    assert status.lateral_m is None
    assert status.yaw_deg is None
    assert status.speed_kmh is None
    assert status.frame is None
    assert status.protocol_steer == -3
    assert status.steer_at is None
    assert status.block == "obstacle"


@pytest.mark.parametrize("reply", [
    "STA G=D Y=182 X=0 T=M V=6.2 SER=SIM UPPER=1 CTRL=NET",
    "STA G=D Y=182 X=0 T=M V=6.2 CARLA=0 NAV=1 WH=6.4",
    "", "not a vehicle status",
])
def test_non_carla_status_has_no_carla_telemetry(reply):
    from ruralav.vehicle.carla_status import parse_carla_status

    assert parse_carla_status(reply) is None


def test_carla_reply_distinguishes_protocol_steer_from_route_guidance():
    from ruralav.vehicle.carla_status import parse_carla_status

    status = parse_carla_status("STA G=D Y=182 X=0 T=L4 V=6.2 CARLA=1 NAV=1 GUIDE=-8")

    assert status is not None
    assert status.protocol_steer == 4
    assert status.steer_at == -8


def test_legacy_navigation_profile_requires_the_camera_only_vtl14_handshake():
    from pathlib import Path
    from ruralav import config
    from ruralav.vehicle.carla_status import parse_carla_status
    from ruralav.vehicle.link import VehicleLink
    from ruralav.vehicle.transport import DryRunTransport

    profile = Path(__file__).resolve().parents[3] / "CARLA" / "client_carla.yaml"
    link = VehicleLink(config.load_config(profile), DryRunTransport())
    try:
        old = parse_carla_status(
            "STA G=N Y=254 X=200 T=M V=0 SER=SIM UPPER=1 CTRL=NET CARLA=1 NAV=1 HIT=0 BLOCK=none FRAME=1 VTL=14")
        camera_only = parse_carla_status(
            "STA G=N Y=254 X=200 T=M V=0 SER=SIM UPPER=1 CTRL=NET CARLA=1 NAV=0 LANE=1 HIT=0 BLOCK=none FRAME=2 VTL=14")
        assert not link._camera_status_ready(old)
        assert link._camera_status_ready(camera_only)
    finally:
        link.close()
