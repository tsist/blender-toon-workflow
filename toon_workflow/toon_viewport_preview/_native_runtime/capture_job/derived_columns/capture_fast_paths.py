# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional ordered topology fast paths for the private RENDER capture trial."""

from contextvars import ContextVar
from os import environ
from time import perf_counter

import numpy as np


_TRIANGLE_READ = "        self.triangles = _array(mesh.loop_triangles, 'vertices', 3, np.int32)\n"
_TOPOLOGY_START = '        topology_inputs = (self.edges, loop_edges, self.loop_vertex, self.face_start,'


def _gather_vertices(loop_vertex, triangle_loops, vertex_count, loop_count, triangle_count):
    if (not isinstance(loop_vertex, np.ndarray) or not isinstance(triangle_loops, np.ndarray)
            or loop_vertex.dtype != np.int32 or not loop_vertex.flags.c_contiguous
            or loop_vertex.shape != (loop_count,) or triangle_loops.dtype != np.int32
            or not triangle_loops.flags.c_contiguous or triangle_loops.shape != (triangle_count, 3)):
        return None
    if loop_count and (loop_vertex.min() < 0 or loop_vertex.max() >= vertex_count):
        return None
    if triangle_count and (triangle_loops.min() < 0 or triangle_loops.max() >= loop_count):
        return None
    # Frozen 57 build_topology checks precisely this relation for every batch.
    # The current tessellation still determines corner order, including ngons.
    return loop_vertex[triangle_loops]


def _triangle_reader(array, metrics, witness):
    def read(mesh, loop_vertex, triangle_loops, vertex_count, use_corner_mapping):
        started = perf_counter()
        try:
            triangles = mesh.loop_triangles
            if use_corner_mapping:
                gathered = _gather_vertices(loop_vertex, triangle_loops, vertex_count,
                                           len(mesh.loops), len(triangles))
                if gathered is not None:
                    if not witness:
                        metrics['capture_corner_triangle_gathers'] += 1
                        return gathered
                    rna = array(triangles, 'vertices', 3, np.int32)
                    if np.array_equal(gathered, rna):
                        metrics['capture_corner_triangle_witness_matches'] += 1
                        return gathered
                    metrics['capture_corner_triangle_witness_mismatches'] += 1
                    return rna
            metrics['capture_corner_triangle_fallbacks'] += 1
            return array(triangles, 'vertices', 3, np.int32)
        finally:
            metrics['capture_corner_triangle_seconds'] += perf_counter() - started

    return read


class _ProofConnectivity:
    """Use a detached topology only when every ordered input matches exactly."""

    def __init__(self, cache, copy_fields, metrics):
        self._cache = cache
        self._copy_fields = copy_fields
        self._metrics = metrics

    def get(self, key, counts, inputs):
        started = perf_counter()
        try:
            entry = self._cache.entries.get(key)
            if entry is not None and counts == entry[0] and len(inputs) == len(entry[1]) and all(
                    old.dtype == new.dtype and old.shape == new.shape and np.array_equal(old, new)
                    for old, new in zip(entry[1], inputs, strict=True)):
                self._metrics['capture_proof_connectivity_hits'] += 1
                return self._copy_fields(entry[2]), entry[3]
            self._metrics['capture_proof_connectivity_misses'] += 1
            return None
        finally:
            self._metrics['capture_proof_connectivity_seconds'] += perf_counter() - started

    def put(self, key, counts, inputs, topology, loop_faces):
        # Provisional Meshes can rebuild on a mismatch. Only the copy may publish.
        return None


def _with_proof_connectivity(authority, constructor, topology, metrics):
    candidate_cache = ContextVar('toon_trial_connectivity_cache', default=None)

    def capture(row, obj, graph, **options):
        cache = candidate_cache.get()
        if cache is not None and options.get('connectivity_cache') is None and authority.borrow.get():
            options['connectivity_cache'] = _ProofConnectivity(cache, topology._copy_fields, metrics)
        constructor(row, obj, graph, **options)

    guarded = authority.wrap(capture)

    def capture_with_cache(row, obj, graph, **options):
        cache = options.get('connectivity_cache')
        # The frozen cache layout is private. Custom caches retain their normal route.
        token = candidate_cache.set(cache if type(cache) is topology.ConnectivityCache else None)
        try:
            return guarded(row, obj, graph, **options)
        finally:
            candidate_cache.reset(token)

    return capture_with_cache


def compile_capture(body, namespace, authority, pencil, metrics):
    """Compile the derived-column hook and scope optional RENDER experiments."""
    mapping = environ.get('TOON_AUDIT_CORNER_TRIANGLES', '0')
    if mapping not in ('0', '1', 'witness'):
        raise ValueError('Unknown corner triangle policy: '+mapping)
    if mapping != '0':
        if body.count(_TRIANGLE_READ) != 1 or body.count(_TOPOLOGY_START) != 1:
            raise ValueError('Frozen Mesh triangle capture anchors changed')
        body = body.replace(_TRIANGLE_READ, '').replace(
            _TOPOLOGY_START,
            '        self.triangles = _capture_triangle_vertices(mesh, self.loop_vertex, triangle_loops,\n'
            '            len(local), native and graph.mode == "RENDER")\n' + _TOPOLOGY_START)
        metrics.update(capture_corner_triangle_gathers=0, capture_corner_triangle_fallbacks=0,
                       capture_corner_triangle_witness_matches=0, capture_corner_triangle_witness_mismatches=0,
                       capture_corner_triangle_seconds=0.)
        namespace['_capture_triangle_vertices'] = _triangle_reader(namespace['_array'], metrics, mapping == 'witness')
    exec(compile(body, '<prototype Mesh derived columns>', 'exec'), namespace)
    constructor = namespace['__init__']
    if authority is None:
        return constructor
    if environ.get('TOON_AUDIT_PROOF_CONNECTIVITY') != '1':
        return authority.wrap(constructor)
    metrics.update(capture_proof_connectivity_hits=0, capture_proof_connectivity_misses=0,
                   capture_proof_connectivity_seconds=0.)
    return _with_proof_connectivity(authority, constructor, pencil('_mesh_topology'), metrics)
