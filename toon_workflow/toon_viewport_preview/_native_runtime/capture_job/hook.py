# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture the same Blender mesh topology through the prototype DLL."""

from collections import deque
from contextlib import ExitStack, contextmanager
import ctypes as ct
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np


_INPUT_NAMES = ('edges', 'loop_edge', 'loop_vertex', 'face_start', 'face_total',
                'triangles', 'triangle_loops', 'triangle_polygons')
_OUTPUT_NAMES = ('edges', 'counts32', 'counts64', 'faces0', 'faces1', 'corners0', 'corners1',
                 'triangle_supports', 'triangle_edge_count', 'virtual_edges', 'loop_faces',
                 'face_records', 'extra_faces', 'triangle_records', 'extra_triangles')
_SHAPES = ((2,), (), (), (), (), (3,), (3,), ())
_PTR, _I32 = ct.c_void_p, ct.c_int32


class _Input(ct.Structure):
    _fields_ = [*[(key, _PTR) for key in _INPUT_NAMES],
                *[(key, _I32) for key in ('edge_count', 'loop_count', 'face_count', 'triangle_count')]]


class _Sizes(ct.Structure):
    _fields_ = [(key, _I32) for key in ('edges', 'extra_faces', 'face_indices',
                                       'extra_triangles', 'triangle_indices')]


class _Output(ct.Structure):
    _fields_ = [(key, _PTR) for key in _OUTPUT_NAMES]


def _array(shape, dtype=np.int32):
    return np.empty(shape, dtype=dtype)


def _extras(records, values):
    return [(int(edge), values[first:first+count].copy()) for edge, first, count in records]


def _admitted(inputs):
    if len(inputs) != len(_SHAPES) or np.dtype(np.intp).itemsize != 8:
        return False
    for column, shape in zip(inputs, _SHAPES, strict=True):
        if (not isinstance(column, np.ndarray) or column.dtype != np.int32 or
                column.ndim != len(shape)+1 or column.shape[1:] != shape or
                not column.flags.c_contiguous or not column.flags.aligned):
            return False
    _, edges, vertices, starts, totals, triangles, triangle_loops, triangle_faces = inputs
    return len(edges) == len(vertices) and len(starts) == len(totals) and (
        len(triangles) == len(triangle_loops) == len(triangle_faces))


class TopologyBuilder:
    def __init__(self, dll, fallback):
        if isinstance(dll, (str, Path)):
            dll = ct.CDLL(str(Path(dll).resolve(strict=True)))
        self._dll = dll
        self._build = dll.toon_outline_topology_build
        self._build.argtypes = [ct.POINTER(_Input), ct.POINTER(_Sizes), ct.POINTER(_I32)]
        self._build.restype = _PTR
        self._copy = dll.toon_outline_topology_copy
        self._copy.argtypes = [_PTR, ct.POINTER(_Output)]
        self._copy.restype = None
        self._free = dll.toon_outline_topology_free
        self._free.argtypes = [_PTR]
        self._free.restype = None
        self._fallback = fallback
        self._log = deque(maxlen=512)

    @property
    def receipts(self):
        return list(self._log)

    def build(self, edges, loop_edge, loop_vertex, face_start, face_total, triangles,
              triangle_loops, triangle_polygons):
        columns = (edges, loop_edge, loop_vertex, face_start, face_total, triangles,
                   triangle_loops, triangle_polygons)
        begin = perf_counter()
        if _admitted(columns):
            result = self._native(columns)
            if result is not None:
                return result
        result = self._fallback(*columns)
        self._log.append(dict(path='frozen_fallback', real_edges=len(edges), triangles=len(triangles),
                              seconds=perf_counter()-begin))
        return result

    def _native(self, columns):
        start = perf_counter()
        edges, loop_edges, _, faces, _, triangles, _, _ = columns
        source = _Input(*(array.ctypes.data for array in columns),
                        len(edges), len(loop_edges), len(faces), len(triangles))
        sizes = _Sizes()
        error = _I32()
        state = self._build(ct.byref(source), ct.byref(sizes), ct.byref(error))
        built = perf_counter()
        if not state:
            if error.value == 1:
                return None
            if error.value == 2:
                raise MemoryError('Native topology build could not allocate its work arrays')
            raise RuntimeError(f'Native topology failed with status {error.value}')
        try:
            added = sizes.edges - len(edges)
            count = sizes.edges
            ptr = lambda a: a.ctypes.data
            new_edges = _array((count, 2)) if added else edges
            counts = _array(count, np.int64 if added else np.int32)
            faces0, faces1 = _array(count), _array(count)
            corners0, corners1, supports = (_array((count, 2)) for _ in range(3))
            triangle_edge_count = _array(count, np.int64)
            virtual = _array(count, np.bool_)
            loop_faces = _array(len(loop_edges))
            face_records, face_indices = _array((sizes.extra_faces, 3)), _array(sizes.face_indices)
            triangle_records = _array((sizes.extra_triangles, 3))
            triangle_indices = _array(sizes.triangle_indices, np.int64)
            target = _Output(ptr(new_edges) if added else None,
                             None if added else ptr(counts), ptr(counts) if added else None,
                             ptr(faces0), ptr(faces1), ptr(corners0), ptr(corners1), ptr(supports),
                             ptr(triangle_edge_count), ptr(virtual), ptr(loop_faces),
                             ptr(face_records), ptr(face_indices), ptr(triangle_records), ptr(triangle_indices))
            self._copy(state, ct.byref(target))
            topology = dict(counts=counts, faces0=faces0, faces1=faces1,
                            extra_faces=_extras(face_records, face_indices), corners0=corners0,
                            corners1=corners1, edges=new_edges, original_edge_count=len(edges),
                            triangle_supports=supports, triangle_edge_count=triangle_edge_count,
                            extra_triangles=_extras(triangle_records, triangle_indices), virtual_edges=virtual)
        finally:
            self._free(state)
        finished = perf_counter()
        self._log.append(dict(path='native', real_edges=len(edges), virtual_edges=added,
                              triangles=len(triangles), loops=len(loop_edges), native_build_seconds=built-start,
                              output_seconds=finished-built, seconds=finished-start))
        return topology, loop_faces


@contextmanager
def installed(dll, pencil):
    topology = pencil('_mesh_topology')
    geometry = pencil('geometry')
    builder = TopologyBuilder(dll, topology.build_topology)
    with ExitStack() as stack:
        stack.enter_context(patch.object(topology, 'build_topology', builder.build))
        stack.enter_context(patch.object(geometry, 'build_topology', builder.build))
        yield builder
