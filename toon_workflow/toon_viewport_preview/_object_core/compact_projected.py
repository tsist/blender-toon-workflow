# SPDX-License-Identifier: GPL-3.0-or-later
"""Build indexed affine perspective columns and their exact ordered grid."""

from contextlib import contextmanager
import ctypes
from functools import lru_cache
from pathlib import Path
import sys
import sysconfig

import numpy as np


_POINTER = ctypes.c_void_p
_I64 = ctypes.c_int64
_F64 = ctypes.c_double
_CHECKPOINT = ctypes.CFUNCTYPE(ctypes.c_int)
_EXPECTED_ERRORS = dict(divide='warn', over='warn', under='ignore', invalid='warn')
_ALLOCATION_LIMIT = 256 * 1024**2
_BYTES_PER_TRIANGLE = 164


@lru_cache(maxsize=1)
def library():
    if sys.platform != 'win32' or sysconfig.get_platform() != 'win-amd64':
        return None
    dll = None
    bound = False
    try:
        path = Path(__file__).resolve(strict=True).with_name('compact_projected.dll')
        if path.resolve(strict=True) != path or not path.is_file():
            return None
        dll = ctypes.CDLL(str(path), winmode=0x800)
        abi = dll.compact_projected_abi
        abi.argtypes = []
        abi.restype = ctypes.c_uint32
        if abi() != 1:
            return None
        dll.compact_projected_object.argtypes = [_I64] * 6 + [_F64] * 2 + [_POINTER] * 11 + [_CHECKPOINT]
        dll.compact_projected_object.restype = _I64
        dll.compact_grid_csr.argtypes = [_I64] * 4 + [_POINTER] * 8 + [_CHECKPOINT]
        dll.compact_grid_csr.restype = _I64
        bound = True
        return dll
    except (AttributeError, OSError):
        return None
    finally:
        if dll is not None and not bound:
            from _ctypes import FreeLibrary
            FreeLibrary(dll._handle)


@contextmanager
def cooperative(checkpoint):
    failure = None

    @_CHECKPOINT
    def callback():
        nonlocal failure
        try:
            if checkpoint is not None:
                checkpoint()
        except BaseException as error:
            failure = error
            return 1
        return 0

    yield callback
    if failure is not None:
        raise failure


def _array(value, dtype, shape):
    return (type(value) is np.ndarray and value.dtype == dtype and value.shape == shape
            and value.flags.c_contiguous and value.flags.aligned)


def _eligible(objects, cp, checkpoint):
    if not objects or not all(obj.get('_indexed_affine_f64') is True for obj in objects):
        return False
    identity = np.eye(4)
    if not np.array_equal(cp['view'], identity) or not np.array_equal(cp['view_projection'], identity):
        return False
    for obj in objects:
        if checkpoint is not None:
            checkpoint()
        world, triangles = obj['world_vertices'], obj['arrays']['triangles']
        if (not _array(world, np.float64, (len(world), 3))
                or not _array(triangles, np.int64, (len(triangles), 3))
                or not _array(obj.get('index_source_triangles'), np.int64, (len(triangles),))
                or obj.get('fan_vertex_base') != len(world)
                or obj.get('material_culling') != [False]
                or 'index_support_vertices' in obj
                or not np.isfinite(world).all()
                or max(world.max(initial=0), -world.min(initial=0)) > 1e70):
            return False
    return True


def _build_columns(dll, objects, cp, merge, size, checkpoint):
    result = {
        'xy': np.empty((size, 3, 2), np.float64),
        'depth': np.empty((size, 3), np.float64),
        'bounds': np.empty((size, 4), np.float64),
        'vertices': np.empty((size, 3), np.int64),
        'support_vertices': np.empty((size, 3), np.int64),
        'domain': np.empty(size, np.int32),
        'source_object_index': np.empty(size, np.int32),
        'source_triangle_index': np.empty(size, np.int32),
    }
    offset, start = 0, 0
    offsets, domains, domain_ids = {}, {}, {}
    for i, obj in enumerate(objects):
        oid = obj['id']
        if checkpoint is not None:
            checkpoint()
        if oid in offsets:
            return None
        key = ('group', obj['outline_group']) if merge and obj.get('outline_group') else ('object', oid)
        domain = domain_ids.setdefault(key, len(domain_ids))
        offsets[oid] = offset
        domains[oid] = domain
        points, triangles = obj['world_vertices'], obj['arrays']['triangles']
        with cooperative(checkpoint) as stop:
            written = dll.compact_projected_object(
                len(points), len(triangles), offset, obj['fan_vertex_base'], domain, i,
                cp['width'] / 2., cp['height'] / 2.,
                points.ctypes.data, triangles.ctypes.data, obj['index_source_triangles'].ctypes.data,
                *(value[start:].ctypes.data for value in result.values()), stop)
        if not 0 <= written <= len(triangles):
            return None
        start += written
        offset += len(points) + 3 * len(triangles)
    columns = {key: value[:start] for key, value in result.items()}
    return dict(columns, offsets=offsets, domains=domains)


def _build_grid(dll, index, bounds, max_refs, remaining_bytes, checkpoint):
    cell_count = index.nx * index.ny
    if not len(bounds):
        if (cell_count+1) * 8 > remaining_bytes:
            return None
        return np.zeros(cell_count+1, np.int64), np.empty(0, np.int64)
    lower, upper = bounds[:, :2], bounds[:, 2:]
    selected = np.flatnonzero((upper[:, 0] >= index.xmin) & (lower[:, 0] <= index.xmax)
                              & (upper[:, 1] >= index.ymin) & (lower[:, 1] <= index.ymax))
    if checkpoint is not None:
        checkpoint()
    px = index.grid_px
    x0 = np.clip(np.floor((lower[selected, 0]-index.xmin)/px), 0, index.nx-1).astype(np.int64)
    x1 = np.clip(np.floor((upper[selected, 0]-index.xmin)/px), 0, index.nx-1).astype(np.int64)
    y0 = np.clip(np.floor((lower[selected, 1]-index.ymin)/px), 0, index.ny-1).astype(np.int64)
    y1 = np.clip(np.floor((upper[selected, 1]-index.ymin)/px), 0, index.ny-1).astype(np.int64)
    total = int(((x1-x0+1)*(y1-y0+1)).sum())
    if not 0 <= total <= max_refs or (total+2*cell_count+1) * 8 > remaining_bytes:
        return None
    starts = np.empty(cell_count+1, np.int64)
    cursor = np.empty(cell_count, np.int64)
    items = np.empty(total, np.int64)
    with cooperative(checkpoint) as stop:
        written = dll.compact_grid_csr(
            len(selected), index.nx, index.ny, total,
            *(array.ctypes.data for array in (selected, x0, x1, y0, y1, starts, cursor, items)), stop)
    if written != total:
        return None
    return starts, items


def prepare_index(index, objects, cp, merge, max_refs, stats, checkpoint):
    """Return false without publishing columns when the optional kernel declines."""
    if np.geterr() != _EXPECTED_ERRORS:
        return False
    dll = library()
    if dll is None or not _eligible(objects, cp, checkpoint):
        return False
    size = sum(len(obj['arrays']['triangles']) for obj in objects)
    column_bytes = size * _BYTES_PER_TRIANGLE
    if column_bytes > _ALLOCATION_LIMIT:
        return False
    columns = _build_columns(dll, objects, cp, merge, size, checkpoint)
    if columns is None:
        return False
    grid = _build_grid(dll, index, columns['bounds'], max_refs, _ALLOCATION_LIMIT-column_bytes, checkpoint)
    if grid is None:
        return False
    for key, value in columns.items():
        setattr(index, key, value)
    index.starts, index.items = grid
    stats['triangle_count'] = len(index.xy)
    stats['world_degenerate_triangles'] += size - len(index.xy)
    if len(index.xy):
        stats['grid_references'] = len(index.items)
        stats['grid_bytes'] = index.items.nbytes + index.starts.nbytes
    return True
