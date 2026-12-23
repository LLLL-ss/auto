"""Attach the active CARLA route in the coordinates of this exact RGB exposure."""
from itertools import islice
import math
import struct


def annotate_path(vehicle, image, jpeg, fov, plan):
    """Keep the JPEG and existing comments intact when a route cannot be projected."""
    try:
        if not jpeg.startswith(b'\xff\xd8') or not 1 < fov < 179:
            return jpeg
        width = 2. * vehicle.bounding_box.extent.y
        if not 1. <= width <= 4.:
            return jpeg
        # Reading a fresh vehicle transform here would offset the line by the
        # distance travelled while the camera was rendering the previous tick.
        matrix = image.transform.get_inverse_matrix()
        comment = bytearray(struct.pack('>12sHHff', b'CARLA-PATH-1', image.width, image.height, fov, width))
        count = 0
        for waypoint, _ in islice(plan, 64):
            p = waypoint.transform.location
            if not all(math.isfinite(v) for v in (p.x, p.y, p.z)):
                return jpeg
            xyz = tuple(row[0]*p.x + row[1]*p.y + row[2]*p.z + row[3] for row in matrix[:3])
            if not all(math.isfinite(value) for value in xyz):
                return jpeg
            comment.extend(struct.pack('>3f', *xyz))
            count += 1
        if count < 3:
            return jpeg
        return jpeg[:2] + b'\xff\xfe' + struct.pack('>H', len(comment)+2) + comment + jpeg[2:]
    except (AttributeError, IndexError, TypeError, ValueError, RuntimeError, OverflowError, struct.error):
        return jpeg
