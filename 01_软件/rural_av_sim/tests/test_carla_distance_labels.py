from ruralav.types import DISTANCE_ORIGIN_TEXT, DISTANCE_SOURCE_TEXT


def test_carla_actor_distance_is_explained_as_same_frame_simulation_geometry():
    assert DISTANCE_SOURCE_TEXT['carla_actor'] == 'CARLA 同帧仿真包围盒'
    assert DISTANCE_ORIGIN_TEXT['ego_body'] == '自车外包围盒'
    assert DISTANCE_ORIGIN_TEXT['actor_envelope'] == '障碍物外包围盒'
