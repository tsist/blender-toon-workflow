# SPDX-License-Identifier: GPL-3.0-or-later
"""Use the unified core for current detached mesh winding and degeneracy."""

import ctypes as ct
from os import environ
from threading import Lock
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ...viewport.cancel_request.ticket import native_cancel_address


class ObjectWinding:
    def __init__(self, dll, metrics, cancelled, fallback_cancel):
        self.run = dll.toon_object_winding_columns
        pointer, count, scalar = ct.c_void_p, ct.c_int64, ct.c_int
        self.run.argtypes = [pointer, count, pointer, scalar, pointer, count, scalar,
                             pointer, pointer, pointer, ct.POINTER(count), pointer]
        self.run.restype = scalar
        self.enabled = environ.get('TOON_OBJECT_NATIVE_WINDING') == '1'
        self.metrics = metrics
        self.metrics.update(object_winding_calls=0, object_winding_triangles=0,
                            object_winding_declines=0, object_winding_wall_seconds=0.)
        self.cancelled = cancelled
        self.fallback_cancel = fallback_cancel
        self.lock = Lock()

    def __call__(self, vertices, triangles):
        if not self.enabled or not self.supported(vertices, triangles):
            return None
        begun = perf_counter()
        count = len(triangles)
        normals = np.empty((count, 3), np.float32)
        valid = np.empty(count, np.bool_)
        zeros = np.empty(count, np.int32)
        zero_count = ct.c_int64()
        status = self.run(vertices.ctypes.data, len(vertices), triangles.ctypes.data, triangles.dtype.itemsize,
                          None, count, 1, normals.ctypes.data, valid.ctypes.data, zeros.ctypes.data,
                          ct.byref(zero_count), native_cancel_address(self.fallback_cancel))
        if status == 3:
            raise self.cancelled('Object winding preparation cancelled')
        with self.lock:
            if status:
                self.metrics['object_winding_declines'] += 1
                return None
            self.metrics['object_winding_calls'] += 1
            self.metrics['object_winding_triangles'] += count
            self.metrics['object_winding_wall_seconds'] += perf_counter() - begun
        return dict(normals=normals, valid=valid, zero_area_triangle_ids=zeros[:zero_count.value].tolist())

    @staticmethod
    def supported(vertices, triangles):
        expected_errors = {'divide': 'warn', 'over': 'warn', 'under': 'ignore', 'invalid': 'warn'}
        return (type(vertices) is np.ndarray and type(triangles) is np.ndarray
                and vertices.dtype == np.dtype(np.float32)
                and triangles.dtype in (np.dtype(np.int32), np.dtype(np.int64))
                and vertices.ndim == triangles.ndim == 2 and vertices.shape[1] == triangles.shape[1] == 3
                and vertices.flags.c_contiguous and vertices.flags.aligned
                and triangles.flags.c_contiguous and triangles.flags.aligned
                and 0 < len(triangles) <= 1_048_576 and np.geterr() == expected_errors)


def install(pencil, dll, stack, metrics, cancel_address):
    owner = ObjectWinding(dll, metrics, pencil('phase_jobs').PhaseCancelled, cancel_address)
    stack.enter_context(patch.object(pencil('_object_core.geometry'), '_native_winding', owner))
    return owner
