"""Keep actor state live while reusing the ego cuboid in BasicAgent."""
import sys
from types import SimpleNamespace as NS

import pytest

from vserver import carla_adapter


class SimulatedVehicle:
    id = 27
    x = 0.
    velocity = 0.

    def get_location(self):
        return NS(x=self.x)

    def get_velocity(self):
        return NS(x=self.velocity)

    @property
    def bounding_box(self):
        raise AssertionError('the immutable ego box is already available from the camera setup')


@pytest.fixture
def device(monkeypatch):
    class Agent:
        def __init__(self, vehicle, **options):
            self._vehicle = vehicle
            self.planner = NS(vehicle=vehicle, controller=NS(vehicle=vehicle))

    monkeypatch.setitem(sys.modules, 'agents.navigation.basic_agent', NS(BasicAgent=Agent))
    monkeypatch.setattr(carla_adapter, 'LaneRoute', lambda *args: object())
    result = object.__new__(carla_adapter.CarlaSerialDevice)
    result.vehicle = SimulatedVehicle()
    result.map = NS(get_waypoint=lambda location: None)
    result.carla = object()
    result._route_error = ''
    result._select_next_route = lambda: None
    return result


def test_only_agent_geometry_uses_the_cached_ego_dimensions(device):
    vehicle = device.vehicle
    device._ego_shape = NS(id=vehicle.id, bounding_box=NS(extent=NS(x=2.44, y=.918)))
    device._configure_navigation()
    seen = device._agent._vehicle
    for x, speed in [(0., 4.), (1.5, 2.), (1.9, 0.)]:
        vehicle.x, vehicle.velocity = x, speed
        assert seen.get_location().x + seen.bounding_box.extent.x == pytest.approx(x + 2.44)
        assert seen.get_velocity().x == speed
        assert seen.id == vehicle.id
        assert seen.bounding_box.extent.y == .918
    assert device.vehicle is vehicle
    assert device._agent.planner.vehicle is device._agent.planner.controller.vehicle is vehicle


@pytest.mark.parametrize('other_actor', [False, True])
def test_missing_or_unrelated_cuboid_leaves_the_native_actor_in_place(device, other_actor):
    if other_actor:
        device._ego_shape = NS(id=53, bounding_box=NS(extent=NS(x=10.)))
    device._configure_navigation()
    assert device._agent._vehicle is device.vehicle
