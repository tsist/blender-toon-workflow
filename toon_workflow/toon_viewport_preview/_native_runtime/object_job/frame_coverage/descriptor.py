# SPDX-License-Identifier: GPL-3.0-or-later
"""Bind exact NumPy storage contracts before submitting frame coverage to C++."""

import ctypes as ct
from dataclasses import dataclass

import numpy as np


class _Block(ct.Structure):
    _fields_ = [(key, ct.c_void_p) for key in ('xy', 'pairs', 'depth', 'window', 'clip_w', 'local')]
    _fields_ += [(key, ct.c_int64) for key in ('count', 'offset', 'domain')]


class _Scene(ct.Structure):
    _fields_ = [(key, ct.c_void_p) for key in ('grid_starts', 'grid_items', 'grid_support', 'grid_bounds',
                'triangle_xy', 'triangle_depth', 'triangle_vertices', 'domain', 'triangle_object',
                'triangle_source', 'object_triangles', 'object_has_polygon')]
    _fields_ += [(key, ct.c_int64) for key in ('grid_x', 'grid_y', 'item_count', 'triangle_count', 'object_count',
                 'cache_entries', 'cache_bytes', 'pair_limit', 'piece_limit', 'byte_limit', 'workers')]
    _fields_ += [(key, ct.c_double) for key in ('xmin', 'ymin', 'grid_px', 'width', 'height', 'margin', 'near_plane',
                 'far_plane')]


@dataclass(frozen=True, slots=True)
class _Submission:
    scene: _Scene
    blocks: ct.Array
    storage: tuple

    def call(self, function, cancel, output):
        # The synchronous export drains all native workers before returning.
        # Retain the source arrays, including promotions, for that entire call.
        return function(ct.byref(self.scene), self.blocks, len(self.blocks), cancel, ct.byref(output))


def _column(value, dtype, shape):
    if (type(value) is not np.ndarray or value.shape != shape or not value.flags.c_contiguous
            or not value.flags.aligned):
        return None
    if value.dtype == dtype:
        return value
    if dtype is np.int64 and value.dtype == np.int32:
        # Stock orthographic projected indices preserve the original signed
        # int32 width. Native grid and geometry rows read and step in int64.
        return value.astype(np.int64)
    if dtype is np.uint8 and value.dtype == np.bool_:
        return value.view(np.uint8)
    return None


def _read_columns(specifications):
    columns = []
    for value, dtype, shape in specifications:
        column = _column(value, dtype, shape)
        if column is None:
            return None
        columns.append(column)
    return tuple(columns)


def prepare_index_columns(objects, index):
    if (not objects or type(index.items) is not np.ndarray or index.items.ndim != 1
            or type(index.domain) is not np.ndarray or index.domain.ndim != 1):
        return None
    nx, ny = index.nx, index.ny
    if not 0 < nx <= 20_000_000 or not 0 < ny <= 20_000_000 or nx*ny > 20_000_000:
        return None
    item_count, triangles, object_count = len(index.items), len(index.domain), len(objects)
    object_sizes = np.asarray([len(obj['arrays']['triangles']) for obj in objects], np.int64)
    object_faces = np.asarray([obj['arrays'].get('triangle_polygon') is not None for obj in objects], np.uint8)
    return _read_columns((
        (index.starts, np.int64, (nx*ny+1,)), (index.items, np.int64, (item_count,)),
        (index.support_vertices, np.int64, (triangles, 3)), (index.bounds, np.float64, (triangles, 4)),
        (index.xy, np.float64, (triangles, 3, 2)), (index.depth, np.float64, (triangles, 3)),
        (index.vertices, np.int64, (triangles, 3)), (index.domain, np.int32, (triangles,)),
        (index.source_object_index, np.int32, (triangles,)), (index.source_triangle_index, np.int32, (triangles,)),
        (object_sizes, np.int64, (object_count,)), (object_faces, np.uint8, (object_count,)),
    ))


def prepare_source_columns(block):
    if type(block.pairs) is not np.ndarray or block.pairs.ndim != 2:
        return None
    rows = len(block.pairs)
    source = block.columns
    return _read_columns((
        (source.xy, np.float64, (rows, 2, 2)), (block.pairs, np.int64, (rows, 2)),
        (source.depth, np.float64, (rows, 2)), (source.interval, np.float64, (rows, 2)),
        (source.clip_w, np.float64, (rows, 2)), (block.local, np.uint8, (rows,)),
    ))


def build_submission(objects, index, records, cp, margin, *, max_pairs, max_pieces, byte_limit, workers):
    if not records.blocks:
        return None
    index_columns = prepare_index_columns(objects, index)
    if index_columns is None:
        return None
    blocks = (_Block*len(records.blocks))()
    owned = [index_columns]
    for i, block in enumerate(records.blocks):
        arrays = prepare_source_columns(block)
        if arrays is None:
            return None
        if block.object_id not in index.offsets or block.object_id not in index.domains:
            return None
        blocks[i] = _Block(*(array.ctypes.data for array in arrays), len(arrays[0]), index.offsets[block.object_id],
                           index.domains[block.object_id])
        owned.append(arrays)
    scene = _Scene(*(array.ctypes.data for array in index_columns), index.nx, index.ny, len(index.items),
                   len(index.domain), len(objects),
                   index._query_cache_entry_limit, index._query_cache_limit, max_pairs, max_pieces, byte_limit,
                   workers, index.xmin, index.ymin, index.grid_px, cp['width'], cp['height'], margin, cp['near'], cp['far'])
    return _Submission(scene, blocks, tuple(owned))
