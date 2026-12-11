# SPDX-License-Identifier: GPL-3.0-or-later
"""Owned ordered mesh topology, independent of deformation and author data."""
from collections import OrderedDict

import numpy as np


def _validate_smoothing_topology(edges, loop_edge, loop_vertex, face_start, face_total,
                                 triangles, triangle_loops, triangle_polygons):
    # Same structural admission as the embedded smoothing-flags builder. The
    # capture path does not need that builder's triangle/eligible flag outputs.
    from .dependencies import load
    limits = load('smoothing_flags')
    ne, nf, nl, nt = len(edges), len(face_start), len(loop_vertex), len(triangles)
    if ne > limits.MAX_EDGES or nl > limits.MAX_LOOPS or nt > limits.MAX_TRIANGLES or nf > nl:
        raise ValueError('Smoothing array budget exceeded')
    for name, value in zip(('edges', 'face_start', 'face_total', 'loop_vertex', 'loop_edge',
                            'triangles', 'triangle_loop', 'triangle_polygon'),
                           (edges, face_start, face_total, loop_vertex, loop_edge,
                            triangles, triangle_loops, triangle_polygons)):
        if np.any(value < 0):
            raise ValueError(name + ' requires nonnegative indices')
    if np.any(face_start > nl) or np.any((face_total < 3) | (face_total > nl)):
        raise ValueError('Polygon loop range')
    if int(face_total.sum(dtype=np.uint64)) != nl:
        raise ValueError('Polygon loops must cover input exactly')
    original_starts = np.cumsum(np.r_[np.int64(0), face_total[:-1]], dtype=np.int64)
    if not np.array_equal(face_start, original_starts):
        raise ValueError('Polygon loops must be contiguous')
    if np.any(loop_edge >= ne) or np.any(triangle_loops >= nl) or np.any(triangle_polygons >= nf):
        raise ValueError('Smoothing indices out of range')
    for begin in range(0, nt, 65536):
        section = slice(begin, begin + 65536)
        loops = triangle_loops[section]
        if not np.array_equal(loop_vertex[loops], triangles[section]):
            raise ValueError('Triangle corner/vertex mismatch')
        polygons = triangle_polygons[section]
        lo = face_start[polygons, None]
        hi = lo + face_total[polygons, None]
        if np.any((loops < lo) | (loops >= hi)):
            raise ValueError('Triangle corner outside polygon')


def _real_edges(edges, loop_edge, loop_vertex, face_start, face_total, loop_faces):
    following = np.arange(len(loop_edge), dtype=np.int32) + 1
    if len(face_total):
        following[face_start + face_total - 1] = face_start
    order = np.argsort(loop_edge, kind='stable')
    unique, first, occurrences = np.unique(loop_edge[order], return_index=True, return_counts=True)
    counts = np.zeros(len(edges), dtype=np.int32)
    faces0, faces1 = counts.copy(), counts.copy()
    counts[unique] = occurrences
    first_loops, last_loops = order[first], order[first + occurrences - 1]
    faces0[unique], faces1[unique] = loop_faces[first_loops], loop_faces[last_loops]
    extra_faces = [(int(unique[i]), loop_faces[order[first[i]:first[i] + occurrences[i]]])
                   for i in np.flatnonzero(occurrences > 2)]
    corners0 = np.full((len(edges), 2), -1, dtype=np.int32)
    corners1 = corners0.copy()
    for target, locations in ((corners0, first_loops), (corners1, last_loops)):
        pairs = np.stack((locations, following[locations]), axis=1)
        flip = loop_vertex[locations] != edges[unique, 0]
        pairs[flip] = pairs[flip, ::-1]
        target[unique] = pairs
    return dict(counts=counts, faces0=faces0, faces1=faces1, extra_faces=extra_faces,
                corners0=corners0, corners1=corners1)


def _packed_edges(a, b):
    # Input Blender vertex IDs are nonnegative int32. The packed sort is the
    # same lexicographic order as the old sorted endpoint pairs.
    return (np.minimum(a, b).astype(np.uint64) << 32) | np.maximum(a, b).astype(np.uint64)


def _triangle_incidence(keys, original_count):
    """One stable key sort groups real edges then their triangle corners in input order."""
    order = np.argsort(keys, kind='stable')
    ordered = keys[order]
    starts = np.empty(len(order), np.bool_)
    starts[:1] = True
    starts[1:] = ordered[1:] != ordered[:-1]
    first = np.flatnonzero(starts)
    end = np.r_[first[1:], len(order)] if len(first) else first
    packed = ordered[first]
    original_slots = order < original_count
    original = np.empty(original_count, np.intp)
    original[order[original_slots]] = np.cumsum(starts)[original_slots] - 1
    originals_per_group = np.bincount(original, minlength=len(first))
    first_triangle = first + originals_per_group
    count = end - first_triangle
    virtual = np.flatnonzero(originals_per_group == 0)
    all_edges = np.concatenate((original, virtual))
    live = count != 0
    first_corner = np.full(len(first), -1, np.int32)
    last_corner = first_corner.copy()
    first_corner[live] = order[first_triangle[live]] - original_count
    last_corner[live] = order[end[live] - 1] - original_count
    extra = []
    for group in np.flatnonzero(count > 2):
        real = order[first[group]:first_triangle[group]]
        edges = real if len(real) else (original_count + np.searchsorted(virtual, group),)
        for edge in edges:
            corners = order[first_triangle[group]:end[group]]
            extra.append((int(edge), (corners - original_count) // 3))
    return packed, all_edges, virtual, count, first_corner, last_corner, extra


def build_topology(edges, loop_edge, loop_vertex, face_start, face_total, triangles,
                   triangle_loops, triangle_polygons):
    if len(face_start):
        _validate_smoothing_topology(edges, loop_edge, loop_vertex, face_start, face_total,
                                    triangles, triangle_loops, triangle_polygons)
    loop_faces = np.repeat(np.arange(len(face_start), dtype=np.int32), face_total)
    topology = _real_edges(edges, loop_edge, loop_vertex, face_start, face_total, loop_faces)
    topology.update(edges=edges, original_edge_count=len(edges))
    triangle_corners = triangle_loops[:, ((0, 1), (1, 2), (2, 0))].reshape((-1, 2))
    start, end = triangles.ravel(), triangles[:, (1, 2, 0)].ravel()
    keys = np.concatenate((_packed_edges(edges[:, 0], edges[:, 1]), _packed_edges(start, end)))
    packed, all_edges, virtual, count, first_corner, last_corner, extra = _triangle_incidence(keys, len(edges))
    first_triangle, last_triangle = first_corner // 3, last_corner // 3
    topology['triangle_supports'] = np.stack((first_triangle[all_edges], last_triangle[all_edges]), axis=1)
    topology['triangle_edge_count'] = count[all_edges]
    topology['extra_triangles'] = extra
    topology['virtual_edges'] = np.concatenate((np.zeros(len(edges), bool), np.ones(len(virtual), bool)))
    if len(virtual):
        vertex_pairs = packed[virtual]
        added = np.column_stack((vertex_pairs >> 32, vertex_pairs & 0xffffffff)).astype(np.int32)
        topology['edges'] = np.concatenate((edges, added))
        topology['counts'] = np.concatenate((topology['counts'], count[virtual]))
        topology['faces0'] = np.concatenate((topology['faces0'], triangle_polygons[first_triangle[virtual]]))
        topology['faces1'] = np.concatenate((topology['faces1'], triangle_polygons[last_triangle[virtual]]))
        for attr, source in (('corners0', first_corner), ('corners1', last_corner)):
            support = triangle_corners[source[virtual]].copy()
            flip = loop_vertex[support[:, 0]] != added[:, 0]
            support[flip] = support[flip, ::-1]
            topology[attr] = np.concatenate((topology[attr], support))
    return topology, loop_faces


def smoothing_flags(sharp, smooth, loop_edge, loop_faces, counts):
    result = sharp.copy()
    if len(smooth):
        if not smooth.all():
            has_flat_loop = np.zeros(len(sharp), dtype=bool)
            has_flat_loop[loop_edge[~smooth[loop_faces]]] = True
            # The old first-loop rule sets a flag iff there is a second loop and
            # at least one flat polygon. Repeated loops in one face count here.
            result |= (counts > 1) & has_flat_loop
        result.flags.writeable = False
    return result


def _copy_fields(fields, *, read_only=False):
    result = {}
    for name, value in fields.items():
        if isinstance(value, np.ndarray):
            value = value.copy()
            if read_only:
                value.flags.writeable = False
        elif isinstance(value, list):
            value = [(index, rows.copy()) for index, rows in value]
            if read_only:
                for _, rows in value:
                    rows.flags.writeable = False
        result[name] = value
    return result


def _field_bytes(fields):
    return sum(value.nbytes if isinstance(value, np.ndarray) else
               sum(rows.nbytes for _, rows in value) if isinstance(value, list) else 0
               for value in fields.values())


class ConnectivityCache:
    """Bounded array snapshots owned by one caller job or viewport State.

    Keys locate eligible entries. Eight ordered topology arrays plus counts
    still determine every hit. Retained arrays never appear in output Meshes.
    """

    def __init__(self, *, max_bytes=32 * 1024 * 1024, max_entries=32):
        if type(max_bytes) is not int or max_bytes < 0 or type(max_entries) is not int or max_entries < 0:
            raise ValueError('Connectivity budgets must be nonnegative integers')
        self.max_bytes, self.max_entries = max_bytes, max_entries
        self.entries = OrderedDict()
        self.stored_bytes = 0
        self.hits, self.misses = 0, 0
        self.object_incidence_cache = None
        self.visibility_refit_cache = None

    @classmethod
    def for_render_sequence(cls):
        """Bound a job's retained CPU topology independently of its image budget."""
        from os import environ

        cache = cls(max_bytes=96 * 1024 * 1024)
        if environ.get('TOON_RENDER_REFIT_VISIBILITY') == '1':
            from .visibility_refit import RefitCache
            cache.visibility_refit_cache = RefitCache()
        if environ.get('TOON_OBJECT_PARENT_INCIDENCE_CACHE') == '1':
            from .resident_parent.incidence_cache import IncidenceCache

            cache.object_incidence_cache = IncidenceCache(max_bytes=64 * 1024 * 1024)
        return cache

    def get(self, key, counts, inputs):
        entry = self.entries.get(key)
        if entry is not None and entry[0] == counts and all(
                old.shape == new.shape and old.dtype == new.dtype and np.array_equal(old, new)
                for old, new in zip(entry[1], inputs)):
            self.entries.move_to_end(key)
            self.hits += 1
            return _copy_fields(entry[2]), entry[3]
        self.misses += 1
        return None

    def put(self, key, counts, inputs, topology, loop_faces):
        cost = sum(value.nbytes for value in inputs) + _field_bytes(topology) + loop_faces.nbytes
        if cost > self.max_bytes or not self.max_entries or not self.max_bytes:
            return
        previous = self.entries.pop(key, None)
        if previous is not None:
            self.stored_bytes -= previous[4]
        while self.entries and (self.stored_bytes + cost > self.max_bytes or len(self.entries) == self.max_entries):
            _, old = self.entries.popitem(last=False)
            self.stored_bytes -= old[4]
        original = tuple(value.copy() for value in inputs)
        stored_loops = loop_faces.copy()
        for array in (*original, stored_loops):
            array.flags.writeable = False
        self.entries[key] = counts, original, _copy_fields(topology, read_only=True), stored_loops, cost
        self.stored_bytes += cost

    def clear(self):
        self.entries.clear()
        self.stored_bytes = 0
        if self.visibility_refit_cache is not None:
            self.visibility_refit_cache.clear()
        if self.object_incidence_cache is not None:
            self.object_incidence_cache.clear()
