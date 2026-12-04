# SPDX-License-Identifier: GPL-3.0-or-later
"""Reduce immutable Object incidence ranks once when culling is disabled."""

from functools import lru_cache

import numpy as np

from .compact_projected import _CHECKPOINT, _EXPECTED_ERRORS, _F64, _I64, _POINTER, _array, cooperative, library


@lru_cache(maxsize=1)
def _operation():
    dll = library()
    fn = getattr(dll, 'compact_source_support', None)
    if fn is not None:
        import ctypes

        fn.argtypes = [_I64, _I64, _F64] + [_POINTER] * 5 + [_CHECKPOINT]
        fn.restype = ctypes.c_int
    return fn


def reduce_incidence(topology, facing, epsilon, checkpoint):
    """Return exact counts, or decline without affecting the original arrays."""
    if np.geterr() != _EXPECTED_ERRORS:
        return None
    fn = _operation()
    if fn is None:
        return None
    edges, triangles = len(topology['counts']), len(facing)
    if not triangles or not edges or 5 * edges * 8 > 64 * 1024**2:
        return None
    valid, ranks, direction = topology['valid'], topology['inverse'], topology['direction_sign']
    if (not _array(facing, np.float64, (triangles,))
            or not _array(valid, np.bool_, (triangles,))
            or not _array(ranks, np.int64, (3*triangles,))
            or not _array(direction, np.int8, (3*triangles,))):
        return None
    counts = np.zeros((5, edges), np.int64)
    with cooperative(checkpoint) as stop:
        status = fn(triangles, edges, epsilon, *(column.ctypes.data for column in
                                               (facing, valid, ranks, direction, counts)), stop)
    return counts if status == 0 else None
