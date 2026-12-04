# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional Windows x64 binary64 interval kernels bundled beside this module."""

import ctypes
from functools import lru_cache
from pathlib import Path
import sys
import sysconfig
from typing import NamedTuple

import numpy as np


_DLL_NAME = 'native_intervals_win_amd64.dll'
_ABI_VERSION = 1
_LOAD_LIBRARY_SEARCH_SYSTEM32 = 0x00000800
_PAIR_CHUNK = 8192
_MAX_BATCH_PAIRS = 250_000
_MAX_BATCH_EDGES = 256
_DEFAULT_NUMPY_ERRORS = dict(divide='warn', over='warn', under='ignore', invalid='warn')


@lru_cache(maxsize=1)
def _load_library():
    if sys.platform != 'win32' or sysconfig.get_platform() != 'win-amd64' or ctypes.sizeof(ctypes.c_void_p) != 8:
        return None
    library = None
    bound = False
    try:
        path = Path(__file__).resolve(strict=True).with_name(_DLL_NAME)
        if path.resolve(strict=True) != path or not path.is_file():
            return None
        library = ctypes.CDLL(str(path), winmode=_LOAD_LIBRARY_SEARCH_SYSTEM32)
        library.native_intervals_abi.argtypes = []
        library.native_intervals_abi.restype = ctypes.c_uint32
        if library.native_intervals_abi() != _ABI_VERSION:
            return None
        integer, pointer, scalar = ctypes.c_int64, ctypes.c_void_p, ctypes.c_double
        library.clip_pairs.argtypes = [integer] * 3 + [pointer] * 8 + [scalar] * 2 + [pointer] * 3
        library.clip_pairs.restype = ctypes.c_int
        library.merge_edges.argtypes = [integer] * 2 + [pointer] * 5 + [integer] * 3 + [pointer] * 5
        library.merge_edges.restype = ctypes.c_int
        library.clip_back_edges.argtypes = [integer] * 3 + [pointer] * 11
        library.clip_back_edges.restype = ctypes.c_int
        visible = getattr(library, 'certify_visible_domains', None)
        if visible is not None:
            visible.argtypes = [integer] * 5 + [pointer] * 17
            visible.restype = ctypes.c_int
        hidden = getattr(library, 'compact_hidden', None)
        if hidden is not None:
            hidden.argtypes = [integer] * 6 + [pointer] * 20
            hidden.restype = ctypes.c_int
        from .native_grid import bind_grid_api
        library.projected_grid_available = bind_grid_api(library)
        bound = True
    except (AttributeError, OSError, RuntimeError):
        return None
    finally:
        if library is not None and not bound:
            # CDLL retains its OS handle even when the Python object is collected.
            from _ctypes import FreeLibrary
            FreeLibrary(library._handle)
    return library


def library_for_batches():
    # NumPy callers can select exception/callback handling for FP events.
    # Only use the native filter with the default handling.
    return _load_library() if np.geterr() == _DEFAULT_NUMPY_ERRORS else None


def _array(value, dtype, shape):
    return (type(value) is np.ndarray and value.dtype == dtype and value.shape == shape
            and value.flags.c_contiguous and value.flags.aligned)


def _pointer(array):
    return array.ctypes.data


def clip_pairs(library, index, ids, owners, xy, depths, intervals, checkpoint=None):
    """Return row state and columns, or decline the batch before publication."""
    count, edges, triangles = len(ids), len(xy), len(index.xy)
    near, far = index.cp['near'], index.cp['far']
    if (not 0 < count <= _MAX_BATCH_PAIRS or not 0 < edges <= _MAX_BATCH_PAIRS
            or not 0 < triangles <= sys.maxsize // 6
            or not _array(ids, np.int64, (count,))
            or not _array(owners, np.int64, (count,))
            or not _array(xy, np.float64, (edges, 2, 2))
            or not _array(depths, np.float64, (edges, 2))
            or not _array(intervals, np.float64, (edges, 2))
            or not _array(index.xy, np.float64, (triangles, 3, 2))
            or not _array(index.vertices, np.int64, (triangles, 3))
            or not _array(index.depth, np.float64, (triangles, 3))
            or not (np.isfinite(near) and np.isfinite(far))
            or not np.isfinite(xy).all() or not np.isfinite(depths).all() or not np.isfinite(intervals).all()
            or np.any(intervals[:, 1] < intervals[:, 0])):
        return None

    state = np.empty(count, dtype=np.uint8)
    exact_zeros = np.empty(count, dtype=np.uint8)
    columns = np.empty((count, 4), dtype=np.float64)
    index_data = tuple(map(_pointer, (index.xy, index.vertices, index.depth, xy, depths, intervals)))
    for start in range(0, count, _PAIR_CHUNK):
        if checkpoint is not None:
            checkpoint()
        stop = min(count, start + _PAIR_CHUNK)
        rows = slice(start, stop)
        ok = library.clip_pairs(
            stop - start, triangles, edges, _pointer(ids[rows]), _pointer(owners[rows]),
            *index_data, near, far, _pointer(state[rows]), _pointer(exact_zeros[rows]),
            _pointer(columns[rows]),
        )
        if not ok:
            return None
    if state.max() > 2 or exact_zeros.max() > 6:
        return None
    return state, exact_zeros, columns


def _valid_offsets(offsets, end):
    return offsets[0] == 0 and offsets[-1] == end and np.all(offsets[:-1] <= offsets[1:])


def merge_edges(library, starts, lo, hi, front, intervals, limit, back_inputs, checkpoint=None, *, domain_inputs=None):
    """Resolve independent rows, yielding None for edges needing exact replay."""
    pairs, edges = len(front), len(intervals)
    if (not 0 < edges <= _MAX_BATCH_EDGES or pairs > _MAX_BATCH_PAIRS
            or not 0 < limit <= sys.maxsize
            or not _array(starts, np.int64, (edges + 1,))
            or not _valid_offsets(starts, pairs)
            or not _array(lo, np.float64, (pairs,)) or not _array(hi, np.float64, (pairs,))
            or not _array(front, np.bool_, (pairs,))
            or not _array(intervals, np.float64, (edges, 2))
            or not np.isfinite(intervals).all() or np.any(intervals[:, 0] > intervals[:, 1])):
        return None

    blocked = np.empty((pairs, 2), dtype=np.float64)
    visible = np.empty((pairs + edges, 2), dtype=np.float64)
    blocked_offsets = np.empty(edges + 1, dtype=np.int64)
    visible_offsets = np.empty(edges + 1, dtype=np.int64)
    failed = np.empty(edges, dtype=np.uint8)
    if checkpoint is not None:
        checkpoint()
    ok = library.merge_edges(
        edges, pairs, *map(_pointer, (starts, lo, hi, front, intervals)),
        limit, len(blocked), len(visible),
        *map(_pointer, (blocked_offsets, visible_offsets, blocked, visible, failed)),
    )
    if (not ok or failed.max() > 1
            or not 0 <= blocked_offsets[-1] <= len(blocked) or not 0 <= visible_offsets[-1] <= len(visible)
            or not _valid_offsets(blocked_offsets, blocked_offsets[-1])
            or not _valid_offsets(visible_offsets, visible_offsets[-1])):
        return None

    back_data = None
    certified = None
    if back_inputs is not None:
        inputs = tuple(np.ascontiguousarray(array) for array in back_inputs)
        if len(inputs) == 4 and all(_array(array, np.float64, (pairs,)) for array in inputs):
            back_lo = np.empty(pairs, dtype=np.float64)
            back_hi = np.empty(pairs, dtype=np.float64)
            back = np.empty(pairs, dtype=np.bool_)
            back_failed = np.empty(edges, dtype=np.uint8)
            if checkpoint is not None:
                checkpoint()
            ok = library.clip_back_edges(
                edges, pairs, int(visible_offsets[-1]), *map(_pointer, (starts, visible_offsets, failed)),
                *map(_pointer, inputs), *map(_pointer, (back_lo, back_hi, back, back_failed)),
            )
            if ok and back_failed.max() <= 1:
                back_data = (back_lo, back_hi, back, back_failed)
                if domain_inputs is not None:
                    certified = _certify_visible(library, starts, visible_offsets, visible, back_data,
                                                 inputs[2], inputs[3], domain_inputs, limit, checkpoint)

    results = []
    for row in range(edges):
        if failed[row]:
            results.append(None)
            continue
        first, stop = blocked_offsets[row:row + 2]
        blocked_row = list(map(tuple, blocked[first:stop].tolist()))
        first, stop = visible_offsets[row:row + 2]
        visible_row = list(map(tuple, visible[first:stop].tolist()))
        back_row = None
        if certified is not None and certified[row] is not None:
            back_row = certified[row]
        elif back_data is not None and not back_data[3][row]:
            selection = slice(starts[row], starts[row + 1])
            back_row = tuple(array[selection] for array in back_data[:3])
        results.append((blocked_row, visible_row, back_row))
    return results


class HiddenBatch(NamedTuple):
    offsets: np.ndarray
    counts: np.ndarray
    failed: np.ndarray
    intervals: np.ndarray
    categories: np.ndarray


def compact_hidden(library, index, object_metadata, edges, starts, intervals, ids, lo, hi, flo, fhi, front,
                   limit, checkpoint=None):
    """Classify the compact hidden coverage using the already certified CSR batch."""
    solve = getattr(library, 'compact_hidden', None)
    count, pairs = len(edges), len(ids)
    triangles = len(index.domain)
    object_triangles, object_has_polygon = object_metadata
    objects = len(object_triangles)
    if (solve is None or not 0 < count <= _MAX_BATCH_EDGES or not 0 <= pairs <= _MAX_BATCH_PAIRS
            or not 0 < limit <= 100_000 or not objects
            or not _array(starts, np.int64, (count + 1,)) or not _valid_offsets(starts, pairs)
            or not _array(intervals, np.float64, (count, 2))
            or not _array(ids, np.int64, (pairs,)) or not _array(front, np.bool_, (pairs,))
            or not all(type(value) is np.ndarray and value.dtype == np.float64 and value.shape == (pairs,)
                       for value in (lo, hi, flo, fhi))
            or not all(_array(value, np.int32, (triangles,)) for value in
                       (index.domain, index.source_object_index, index.source_triangle_index))
            or not _array(object_triangles, np.int64, (objects,))
            or not _array(object_has_polygon, np.uint8, (objects,))):
        return None

    # Native pair clipping returns strided views of its four-column buffer.
    # Normalize only the endpoint columns that need packing, without rebuilding CSR.
    lo, hi, flo, fhi = (np.require(value, requirements=('C', 'A')) for value in (lo, hi, flo, fhi))
    source_u = np.asarray([(edge['u0'], edge['u1']) for edge in edges], np.float64)
    edge_data = np.column_stack((intervals, source_u))
    domains = np.asarray([index.domains[edge['object_id']] for edge in edges], np.int32)
    local = np.asarray([edge['local_surface_domain_both_sides'] for edge in edges], np.uint8)
    data = (starts, ids, lo, hi, flo, fhi, front, edge_data, domains, local, index.domain,
            index.source_object_index, index.source_triangle_index, object_triangles, object_has_polygon)

    # H has at most one interval per pair, and each O interval adds at most
    # two splits to H. Across the whole scene the budget is smaller still.
    capacity = min(limit, 3 * pairs)
    result = HiddenBatch(np.empty(count + 1, np.int64), np.empty((count, 5), np.int64),
                         np.empty(count, np.uint8), np.empty((capacity, 2), np.float64),
                         np.empty(capacity, np.uint8))
    if checkpoint is not None:
        checkpoint()
    ok = solve(count, pairs, triangles, objects, limit, capacity, *map(_pointer, data + result))
    if not ok:
        return None
    offsets, counts, failed, output, categories = result
    end = offsets[-1]
    if (not 0 <= end <= capacity or not _valid_offsets(offsets, end) or failed.max() > 1
            or (counts < 0).any()
            or not np.array_equal(np.diff(offsets), counts[:, 1] + counts[:, 2])
            or (end and not (categories[:end].min() >= 1 and categories[:end].max() <= 2))):
        return None
    return HiddenBatch(offsets, counts, failed, output[:end], categories[:end])

class CertifiedVisible(NamedTuple):
    regions: list
    single_domain_unions: int


def _certify_visible(library, starts, vis_offsets, visible, back_data, g0, g1, info, limit, checkpoint):
    solve = getattr(library, 'certify_visible_domains', None)
    if solve is None:
        return None
    count, pairs = len(starts) - 1, len(g0)
    domains, source, local = info
    if (not _array(domains, np.int32, (pairs,)) or not _array(source, np.int32, (count,))
            or not _array(local, np.uint8, (count,))):
        return None
    if checkpoint is not None:
        checkpoint()
    visible_count = int(vis_offsets[-1])
    capacity = 2 * pairs + visible_count
    begin, end, back, failed = back_data
    offsets = np.empty(count + 1, np.int64)
    unions = np.empty(count, np.int64)
    accepted = np.empty(count, np.uint8)
    spans = np.empty((capacity, 2), np.float64)
    categories = np.empty(capacity, np.uint8)
    inputs = (starts, vis_offsets, visible, failed, begin, end, back, g0, g1, domains, source, local)
    if not solve(count, pairs, visible_count, limit, capacity,
                 *map(_pointer, (*inputs, offsets, unions, accepted, spans, categories))):
        return None
    stop = int(offsets[-1])
    if (not 0 <= stop <= capacity or not _valid_offsets(offsets, stop) or accepted.max() > 1
            or np.any(unions < 0) or np.any(unions > np.diff(vis_offsets))
            or (stop and categories[:stop].max() > 1)):
        return None
    output = [None] * count
    labels = ('outline','object')
    for row in np.flatnonzero(accepted):
        first, last = offsets[row:row+2]
        pieces = [(a,b,labels[k]) for (a,b),k in zip(spans[first:last].tolist(), categories[first:last].tolist())]
        output[row] = CertifiedVisible(pieces, int(unions[row]))
    return output

