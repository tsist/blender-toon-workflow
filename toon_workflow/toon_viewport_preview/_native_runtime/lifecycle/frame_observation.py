"""Sample the DLL's published coverage buffers at existing probe boundaries."""

import ctypes as ct


def retained_coverage(session):
    if session is None:
        return None
    observe = getattr(session.dll, 'toon_object_frame_retained', None)
    if observe is None:
        return None
    frames = ct.c_uint64()
    capacity = ct.c_uint64()
    observe.argtypes = [ct.POINTER(ct.c_uint64), ct.POINTER(ct.c_uint64)]
    observe.restype = None
    observe(ct.byref(frames), ct.byref(capacity))
    return {'frames': frames.value, 'output_capacity_bytes': capacity.value}
