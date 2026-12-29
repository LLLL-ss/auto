"""Best-effort Windows CPU Set preference for a live playback worker."""
import ctypes
import struct
import sys


def _performance_sets(data):
    # SYSTEM_CPU_SET_INFORMATION uses variable-sized records. IDs are
    # opaque, even on machines with only one processor group.
    offset, by_class = 0, {}
    while offset < len(data):
        if len(data)-offset < 8:
            return ()
        size, kind = struct.unpack_from('<II', data, offset)
        if size < 8 or size > len(data)-offset:
            return ()
        if kind == 0:
            if size < 20:
                return ()
            identifier, group, level, flags = struct.unpack_from('<IH4xBB', data, offset+8)
            if group:
                return ()
            if not flags & 0x0b:  # parked, reserved or realtime
                by_class.setdefault(level, []).append(identifier)
        offset += size
    if len(by_class) < 2:
        return ()
    ids = by_class[max(by_class)]
    return tuple(ids) if len(ids) >= 2 else ()


def prefer_performance_cores():
    """Only the calling QThread, and only if it has no existing assignment."""
    if sys.platform != 'win32':
        return False
    try:
        api = ctypes.WinDLL('kernel32')
        api.GetCurrentProcess.restype = api.GetCurrentThread.restype = ctypes.c_void_p
        process = ctypes.c_void_p(api.GetCurrentProcess())
        thread = ctypes.c_void_p(api.GetCurrentThread())
        count = ctypes.c_ulong()
        for get, handle in ((api.GetProcessDefaultCpuSets, process), (api.GetThreadSelectedCpuSets, thread)):
            if not get(handle, None, 0, ctypes.byref(count)) or count.value:
                return False
        query = api.GetSystemCpuSetInformation
        query(None, 0, ctypes.byref(count), process, 0)
        if not 0 < count.value <= 1024*1024:
            return False
        data = ctypes.create_string_buffer(count.value)
        if not query(data, len(data), ctypes.byref(count), process, 0):
            return False
        ids = _performance_sets(data.raw[:count.value])
        if ids:
            array = (ctypes.c_ulong*len(ids))(*ids)
            return bool(api.SetThreadSelectedCpuSets(thread, array, len(ids)))
    except (AttributeError, OSError):
        pass
    return False
