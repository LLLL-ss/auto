import struct

import pytest

from ruralav.gui.camera_cpu import _performance_sets


def cpu(identifier, level, flags=0, group=0):
    return struct.pack('<IIIH4xBB12x', 32, 0, identifier, group, level, flags)


def test_worker_uses_available_fast_cpu_set_ids_only():
    data = cpu(17, 2) + cpu(2, 0) + struct.pack('<II', 8, 1) + cpu(4, 2)
    for i, flag in enumerate([1, 2, 8]):
        data += cpu(80+i, 2, flags=flag)
    assert _performance_sets(data) == (17, 4)


@pytest.mark.parametrize('extra', [b'', b'x', bytes(8), cpu(1, 0)[:-1], cpu(1, 0, group=1)])
def test_leave_scheduler_alone_for_uniform_or_unknown_cpu_layout(extra):
    assert not _performance_sets(cpu(17, 2) + cpu(4, 2) + extra)
