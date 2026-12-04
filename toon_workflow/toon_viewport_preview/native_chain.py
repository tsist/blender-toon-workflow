# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional bundled Windows x64 backend for declared boundary chain topology."""

import ctypes
from functools import lru_cache
from pathlib import Path
import sys
import sysconfig

import numpy as np


_DLL_NAME = 'native_chain_win_amd64.dll'
_ABI_VERSION = 1
_LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x00000800
_INDEX = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags=('C_CONTIGUOUS', 'ALIGNED'))
_CHECKPOINT = ctypes.CFUNCTYPE(ctypes.c_int)


@lru_cache(maxsize=1)
def operation():
    if sys.platform != 'win32' or sysconfig.get_platform() != 'win-amd64' or ctypes.sizeof(ctypes.c_void_p) != 8:
        return None
    library = None
    bound = False
    try:
        path = Path(__file__).resolve(strict=True).with_name(_DLL_NAME)
        if path.resolve(strict=True) != path or not path.is_file():
            return None
        library = ctypes.CDLL(str(path), winmode=_LOAD_LIBRARY_SEARCH_SYSTEM32)
        library.native_chain_abi.argtypes = []
        library.native_chain_abi.restype = ctypes.c_uint32
        if library.native_chain_abi() != _ABI_VERSION:
            return None
        walk = library.walk_boundary
        walk.argtypes = [_INDEX, _INDEX, ctypes.c_int32, ctypes.c_int32,
                         _INDEX, _INDEX, _INDEX, _INDEX, _CHECKPOINT]
        walk.restype = ctypes.c_int32
        bound = True
        return walk
    except (AttributeError, OSError, RuntimeError):
        return None
    finally:
        if library is not None and not bound:
            from _ctypes import FreeLibrary
            FreeLibrary(library._handle)


def packed_walk(walk, source_ids, endpoint_keys, geometry_keys, checkpoint, *, stable_ties=False):
    """Return the native traversal in full, or decline before publication."""
    checkpoint()
    vertices = sorted(geometry_keys)
    checkpoint()
    vertex_codes = {vertex: index for index, vertex in enumerate(vertices)}
    ends = np.fromiter(map(vertex_codes.__getitem__, endpoint_keys), dtype=np.int32, count=len(endpoint_keys))
    checkpoint()
    source_order = sorted(range(len(source_ids)), key=source_ids.__getitem__)
    checkpoint()
    count_sources, count_vertices = len(source_ids), len(vertices)
    rank = np.arange(count_sources, dtype=np.int32)
    if not stable_ties:
        rank[source_order] = rank.copy()
    steps = np.empty(count_sources, np.int32)
    offsets = np.empty(count_sources + 1, np.int32)
    terminals = np.empty(len(ends), np.int32)
    degrees = np.empty(count_vertices, np.int32)
    failure = None

    @_CHECKPOINT
    def check_native():
        nonlocal failure
        try:
            checkpoint()
        except BaseException as error:
            failure = error
            return 1
        return 0

    count = walk(ends, rank, count_sources, count_vertices, steps, offsets, terminals, degrees, check_native)
    if failure is not None:
        raise failure
    checkpoint()
    if not 0 < count <= count_sources:
        return None
    offsets = offsets[:count + 1]
    terminals = terminals[:count * 2]
    if (offsets[0] != 0 or offsets[-1] != count_sources or not (offsets[:-1] < offsets[1:]).all()
            or steps.min() < 0 or steps.max() >= len(ends)
            or terminals.min() < 0 or terminals.max() >= count_vertices
            or degrees.min() < 1 or degrees.sum(dtype=np.int64) != len(ends)):
        return None
    return source_order, vertices, steps.tolist(), offsets.tolist(), terminals.tolist(), degrees.tolist()
