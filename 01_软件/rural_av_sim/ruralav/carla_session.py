"""Small per-launch mailbox shared by the two Python environments. No RPC port."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time
import uuid


SESSION_ENV = 'RURALAV_CARLA_SESSION'
CAMERA_URL = 'http://127.0.0.1:18080/video'
DEFAULT_MAP = 'Town10HD_Opt'
TOWN = re.compile(r'Town[0-9]{2}(?:HD)?(?:_Opt)?')


def client_profile(local_lane, live_vision=False):
    if type(local_lane) is not bool or type(live_vision) is not bool or (live_vision and not local_lane):
        raise ValueError('仿真驾驶模式无效')
    if live_vision:
        return 'client_vision.yaml'
    return 'client_lane.yaml' if local_lane else 'client_carla.yaml'


def available_towns(paths):
    names = {path.rsplit('/', 1)[-1] for path in paths}
    return sorted(name for name in names if TOWN.fullmatch(name))


class MapSession:
    """One GUI issues one request at a time. Ignore replies to earlier requests."""

    def __init__(self, folder):
        self.folder = Path(folder)

    @classmethod
    def from_launcher(cls):
        folder = os.environ.get(SESSION_ENV)
        return cls(folder) if folder else None

    def _write(self, name, obj):
        path = self.folder / name
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding='utf-8')
        # A concurrent Windows reader can briefly prevent atomic replacement.
        for attempt in range(5):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(.01)

    def publish(self, **state):
        self._write('state.json', state)

    def read_state(self):
        return json.loads((self.folder / 'state.json').read_text(encoding='utf-8'))

    def request(self, map_name, local_lane):
        request_id = uuid.uuid4().hex
        vision = local_lane == 'vision' or local_lane is True
        self._write('request.json', dict(id=request_id, map_name=map_name,
                                         local_lane=vision, live_vision=vision))
        return request_id

    def take_request(self):
        path = self.folder / 'request.json'
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            if isinstance(data, dict) and isinstance(data.get('id'), str):
                return data
        except ValueError:
            return None
        finally:
            path.unlink(missing_ok=True)
