# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded batch queries over the existing projected-grid CSR."""

import ctypes
from itertools import islice

import numpy as np

from .source_records import _PackedSource


_BATCH = 128
_DEFAULT_NUMPY_ERRORS = dict(divide='warn', over='warn', under='ignore', invalid='warn')
_BUDGET_ERROR = 'Analytic pair budget exceeded; no partial result accepted'


def bind_grid_api(dll):
    """Bind the optional projected-grid extension of the existing ABI."""
    try:
        create, close, query, results, entry = (
            dll.grid_create, dll.grid_close, dll.grid_query, dll.grid_results, dll.grid_cache_entry)
    except AttributeError:
        return False
    pointer, integer = ctypes.c_void_p, ctypes.c_int64
    integer_pointer = ctypes.POINTER(integer)
    create.argtypes = [integer] * 6 + [ctypes.c_double] * 3 + [pointer] * 4
    create.restype = pointer
    close.argtypes = [pointer]
    close.restype = None
    query.argtypes = [pointer, integer, pointer, pointer, integer, integer] + [pointer] * 4
    query.restype = integer
    results.argtypes = [pointer, integer]
    results.restype = integer_pointer
    entry.argtypes = [pointer, integer, pointer]
    entry.restype = integer_pointer
    return True


def _array(value, dtype, shape):
    return (type(value) is np.ndarray and value.dtype == dtype and value.shape == shape
            and value.flags.c_contiguous and value.flags.aligned)


def _read(pointer, count):
    return (np.ctypeslib.as_array(pointer, shape=(count,)).copy()
            if count else np.empty(0, np.int64))


class _Grid:
    def __init__(self, index, dll):
        self.index, self.dll = index, dll
        self.context = None
        triangles, items = len(index.bounds), len(index.items)
        if (index._query_cache or index._query_cache_bytes
                or not _array(index.starts, np.int64, (index.nx * index.ny + 1,))
                or not _array(index.items, np.int64, (items,))
                or not _array(index.support_vertices, np.int64, (triangles, 3))
                or not _array(index.bounds, np.float64, (triangles, 4))):
            return
        columns = (index.starts, index.items, index.support_vertices, index.bounds)
        self.context = dll.grid_create(index.nx, index.ny, items, triangles,
            index._query_cache_entry_limit, index._query_cache_limit, index.xmin, index.ymin,
            index.grid_px, *(value.ctypes.data for value in columns))

    def restore(self):
        """Transfer the actual FIFO back only when an unprocessed suffix needs scalar query."""
        index = self.index
        entry = np.empty(5, np.int64)
        for row in range(index._query_cache_entry_limit + 1):
            pointer = self.dll.grid_cache_entry(self.context, row, entry.ctypes.data)
            count = int(entry[4])
            if count < 0:
                break
            values = _read(pointer, count)
            index._query_cache[tuple(entry[:4].tolist())] = values
            index._query_cache_bytes += values.nbytes

    def query(self, coords, supports, remaining):
        count = len(coords)
        offsets = np.empty(count + 1, np.int64)
        ignored_offsets = np.empty_like(offsets)
        metrics = np.empty((count, 4), np.int64)
        status = np.empty(1, np.int64)
        ready = self.dll.grid_query(self.context, count, coords.ctypes.data, supports.ctypes.data,
            remaining, 0, offsets.ctypes.data, ignored_offsets.ctypes.data, metrics.ctypes.data, status.ctypes.data)
        # Later pair batches retain slices after the next native query.
        ids = _read(self.dll.grid_results(self.context, 0), int(offsets[ready]))
        return ready, int(status[0]), metrics[:ready], offsets[:ready+1], ids


def _scalar(index, edge_records, cp, margin, max_pairs, stats, checkpoint, *, first=0,
            first_checkpoint_done=False):
    from .analytic_visibility import _require, _screen_interval
    for ordinal, edge in islice(enumerate(edge_records), first, None):
        if checkpoint is not None and ordinal % 128 == 0 and not (ordinal == first and first_checkpoint_done):
            checkpoint()
        xy = np.asarray(edge['xy'], dtype=np.float64)
        interval = _screen_interval(xy, cp['width'], cp['height'], margin)
        if interval is None or interval[1] <= interval[0]:
            stats['offscreen_rejected'] += 1
            continue
        clipped = xy[0] + np.asarray(interval)[:, None] * (xy[1] - xy[0])
        ids = index.query(clipped)
        stats['pairs'] += len(ids)
        _require(stats['pairs'] <= max_pairs, _BUDGET_ERROR)
        offset = index.offsets[edge['object_id']]
        first_vertex, second_vertex = edge['vertex_ids']
        first_vertex, second_vertex = int(first_vertex) + offset, int(second_vertex) + offset
        a, b, c = index.support_vertices[ids].T
        adjacent = ((a == first_vertex) | (b == first_vertex) | (c == first_vertex)) & (
                     (a == second_vertex) | (b == second_vertex) | (c == second_vertex))
        stats['support_pairs_excluded'] += int(adjacent.sum())
        yield edge, xy, interval, ids[~adjacent]


def _projection_pages(chunk):
    """Borrow contiguous rows of immutable projection columns owned by the adapter."""
    pages = []
    current = None
    for edge in chunk:
        if type(edge._row) is not int:
            return None
        if current is None or edge._columns is not current:
            if current is not None:
                pages.append(current.xy[start:stop])
            current = edge.geometry_block()
            if current is None or current.xy.dtype != np.float64 or not current.geometry_is_certified():
                return None
            start = stop = edge._row
        if edge._row != stop or stop >= current.row_count:
            return None
        stop += 1
    pages.append(current.xy[start:stop])
    return pages[0] if len(pages) == 1 else np.concatenate(pages, axis=0)


def _prepare_packed(index, chunk, cp, margin):
    """Clip ordinary detached source rows in one bounded query page."""
    from .analytic_visibility import _screen_interval
    if not chunk or any(type(edge) is not _PackedSource for edge in chunk):
        return None
    ends = _projection_pages(chunk)
    coordinates, supports = [], []
    for edge in chunk:
        pair = edge.vertex_ids
        if (type(pair) is not tuple or len(pair) != 2 or type(edge.object_id) is not str
                or edge.object_id not in index.offsets or any(type(v) is not int for v in pair)):
            return None
        if ends is None:
            xy = edge.xy
            if type(xy) is not np.ndarray or xy.shape != (2, 2) or xy.dtype != np.float64:
                return None
            coordinates.append(xy)
        offset = index.offsets[edge.object_id]
        if type(offset) is not int:
            return None
        supports.append((offset + pair[0], offset + pair[1]))
    try:
        supports = np.asarray(supports, np.int64)
        if ends is None:
            ends = np.asarray(coordinates)
        limits = (cp['width'] + margin, cp['height'] + margin)
        inside = ((ends >= -margin) & (ends <= limits)).all(axis=(1, 2))
        windows = [(0., 1.)] * len(chunk)
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            # The scalar clipper divides the distance to both screen boundaries
            # by each nonzero component. Preserve its overflow replay boundary.
            deltas = np.abs(ends[:, 1] - ends[:, 0])
            boundary_scale = np.maximum(np.abs(ends[:, 0]), np.maximum(np.abs(limits), abs(margin)))
            if np.any((deltas != 0.) & (deltas < boundary_scale * (4. / np.finfo(np.float64).max))):
                return None
            for i in np.flatnonzero(~inside):
                windows[i] = _screen_interval(ends[i], cp['width'], cp['height'], margin)
            keep = [i for i, span in enumerate(windows) if span is not None and span[1] > span[0]]
            rows = [None] * len(chunk)
            for i in keep:
                rows[i] = (chunk[i], ends[i], windows[i])
            if not keep:
                return rows, np.empty(0, np.float64), np.empty(0, np.int64)
            selected = ends[keep]
            bounds = np.asarray([windows[i] for i in keep], dtype=np.float64).reshape(-1, 2, 1)
            projected = selected[:, :1] + bounds * (selected[:, 1:2] - selected[:, :1])
        return rows, projected, supports[keep]
    except (ArithmeticError, ValueError, TypeError):
        return None


def _prepare(index, chunk, cp, margin):
    packed = _prepare_packed(index, chunk, cp, margin)
    if packed is not None:
        return packed
    from .analytic_visibility import _screen_interval
    rows, projected, supports = [], [], []
    try:
        # Replay any numerical warning at its original source boundary.
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            for edge in chunk:
                if type(edge) not in (dict, _PackedSource):
                    break
                xy = edge.get('xy')
                if type(xy) is not np.ndarray or xy.dtype != np.float64 or xy.shape != (2, 2):
                    break
                interval = _screen_interval(xy, cp['width'], cp['height'], margin)
                if interval is None or interval[1] <= interval[0]:
                    rows.append(None)
                    continue
                source, pair = edge.get('object_id'), edge.get('vertex_ids')
                if (type(source) is not str or source not in index.offsets or type(pair) is not tuple
                        or len(pair) != 2 or any(type(v) not in (int, np.int64, np.int32) for v in pair)):
                    break
                offset = index.offsets[source]
                a, b = int(pair[0]) + offset, int(pair[1]) + offset
                if not (-2**63 <= a < 2**63 and -2**63 <= b < 2**63):
                    break
                projected.append(xy[0] + np.asarray(interval)[:, None] * (xy[1] - xy[0]))
                supports.append((a, b))
                rows.append((edge, xy, interval))
    except (ArithmeticError, ValueError, TypeError):
        pass
    return rows, np.asarray(projected, np.float64), np.asarray(supports, np.int64)


def _results(grid, projected, supports, max_pairs, stats):
    start = 0
    while start < len(projected):
        ready, status, metrics, offsets, ids = grid.query(
            projected[start:], supports[start:], max_pairs - stats['pairs'])
        indices = offsets.tolist()
        for row, values in enumerate(metrics.tolist()):
            yield ids[indices[row]:indices[row+1]], values
        start += ready
        if status in (2, 3):
            return


def discover(library, index, edge_records, cp, margin, max_pairs, stats, checkpoint):
    """Yield exactly the scalar solver's sequence of admitted candidates."""
    from .analytic_visibility import _ProjectedIndex, _require
    run_scalar = type(max_pairs) is not int or not 0 <= max_pairs <= 10_000_000
    if (run_scalar or not getattr(library, 'projected_grid_available', False)
            or np.geterr() != _DEFAULT_NUMPY_ERRORS or type(edge_records) not in (list, tuple)
            or type(index) is not _ProjectedIndex):
        yield from _scalar(index, edge_records, cp, margin, max_pairs, stats, checkpoint)
        return
    grid = _Grid(index, library)
    if grid.context is None:
        yield from _scalar(index, edge_records, cp, margin, max_pairs, stats, checkpoint)
        return
    try:
        for first in range(0, len(edge_records), _BATCH):
            if checkpoint is not None:
                checkpoint()
            if np.geterr() != _DEFAULT_NUMPY_ERRORS:
                grid.restore()
                yield from _scalar(index, edge_records, cp, margin, max_pairs, stats, checkpoint,
                                   first=first, first_checkpoint_done=True)
                return
            chunk = edge_records[first:first+_BATCH]
            rows, projected, supports = _prepare(index, chunk, cp, margin)
            results = _results(grid, projected, supports, max_pairs, stats)
            for relative, row in enumerate(rows):
                if row is None:
                    stats['offscreen_rejected'] += 1
                    continue
                result = next(results, None)
                if result is None:
                    break
                ids, (raw_count, hit, peak_bytes, peak_entries) = result
                cache = index._stats
                cache['query_cache_hits' if hit else 'query_cache_misses'] += 1
                cache['query_cache_peak_array_bytes'] = max(cache['query_cache_peak_array_bytes'], peak_bytes)
                cache['query_cache_peak_entries'] = max(cache['query_cache_peak_entries'], peak_entries)
                stats['pairs'] += raw_count
                _require(stats['pairs'] <= max_pairs, _BUDGET_ERROR)
                stats['support_pairs_excluded'] += raw_count - len(ids)
                yield (*row, ids)
            else:
                relative = len(rows)
            if relative < len(chunk):
                grid.restore()
                offset = first + relative
                yield from _scalar(index, edge_records, cp, margin, max_pairs, stats, checkpoint,
                                   first=offset, first_checkpoint_done=offset == first)
                return
    finally:
        library.grid_close(grid.context)
