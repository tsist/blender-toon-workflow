# SPDX-License-Identifier: GPL-3.0-or-later
"""Certify borrowed RNA columns before deriving one authoritative Mesh."""

from time import perf_counter

import numpy as np

from .equality import equal
from .reader import read


_HOST_READ_ERRORS = (AttributeError, ReferenceError, TypeError, ValueError, RuntimeError)


def _materialize(row, raw, obj, options, namespace, pencil, *, cache, detached=None, spatial=None):
    """Build the existing Mesh columns from detached, authoritative RNA data."""
    starts, totals = raw.starts, raw.totals
    inputs = (raw.edges, raw.loop_edges, raw.loop_vertex, starts, totals,
              raw.triangles, raw.triangle_loops, raw.triangle_polygons)
    counts = (len(raw.local), len(raw.edges), len(raw.loop_edges), len(totals), len(raw.triangles))
    key = raw.name, raw.instance_key
    cached = cache.get(key, counts, inputs) if cache is not None else None
    topology, loop_faces = cached if cached is not None else namespace['build_topology'](*inputs)
    row.__dict__.update(holdout=False, name=raw.name, pointer=raw.pointer, instance_key=raw.instance_key,
                        triangles=raw.triangles, triangle_loops=raw.triangle_loops,
                        triangle_polygons=raw.triangle_polygons, loop_edge=raw.loop_edges,
                        loop_vertex=raw.loop_vertex, face_start=starts, **topology)
    material = row.face_material = raw.materials
    if detached is None:
        row.material_names = list(options['material_names'])
        selectors = options['selector_context']
        row.selector_meta = selectors.metadata(obj, options['material_blocks'], material,
                                               parent=options.get('selector_parent'))
    else:
        row.selector_meta, names = detached
        row.material_names = list(names)
    pencil('material_arrays').assign_captured_materials(row, row.material_names, material)
    namespace['_derive_apply'](row, raw.local, raw.world, raw.normals, raw.centers, material, totals, raw.name if detached is not None else obj.name)
    if spatial is not None:
        spatial(row)

    layers = []
    for name, domain, _kind, linear, srgb in raw.colors:
        if srgb is None:
            srgb = linear.copy()
            rgb = srgb[:, :3]
            rgb[:] = np.where(rgb <= 0.0031308, 12.92*rgb, 1.055*np.maximum(rgb, 0)**(1/2.4)-0.055)
        layers.append(dict(name=name, domain=domain, linear_rgba=linear, srgb_rgba=srgb))
    row.layers = pencil('style').PreparedLayers(layers)
    row.uv_layers = [dict(name=name, uv=values) for name, values in raw.uvs]
    row.marks = raw.marks
    row.smoothing = namespace['smoothing_flags'](raw.sharp, raw.smooth, raw.loop_edges, loop_faces,
                                                   row.counts[:row.original_edge_count])
    virtual = len(row.edges) - row.original_edge_count
    if virtual:
        suffix = np.zeros(virtual, dtype=np.bool_)
        for name in ('marks', 'smoothing', 'material_boundary'):
            setattr(row, name, np.concatenate((getattr(row, name), suffix)))
    row.depth_batch = None
    row.nonmanifold_count = int(np.count_nonzero(row.counts > 2))
    if cache is not None and cached is None:
        cache.put(key, counts, inputs, topology, loop_faces)


class ColdProof:
    def __init__(self, pencil, namespace, metrics, mode):
        self.pencil = pencil
        self.geometry = pencil('geometry')
        self.selector_context = pencil('selector_capture').Context
        self.connectivity_cache = pencil('_mesh_topology').ConnectivityCache
        self.namespace = namespace
        self.metrics = metrics
        self.witness = mode == 'witness'
        metrics.update(capture_raw_cold_mode=mode, capture_raw_cold_attempts=0,
                       capture_raw_cold_matches=0, capture_raw_cold_declines=0,
                       capture_raw_cold_read_errors=0, capture_raw_cold_adopted=0,
                       capture_raw_cold_shadow_agreement=0, capture_raw_cold_shadow_mismatch=0,
                       capture_raw_cold_compare_seconds=0., capture_raw_cold_materialize_seconds=0.)

    def _eligible(self, graph, options):
        cache = options.get('connectivity_cache')
        return (graph.mode == 'RENDER' and self.geometry._use_native_attributes(graph)
                and options.get('matrix_world') is not None and options.get('material_blocks') is not None
                and options.get('material_names') is not None and options.get('selector_object') is None
                and type(options.get('selector_context')) is self.selector_context
                and (cache is None or type(cache) is self.connectivity_cache))

    def capture(self, row, obj, graph, options, audit):
        if not self._eligible(graph, options):
            return None
        self.metrics['capture_raw_cold_attempts'] += 1
        positions = self.namespace['_stream_positions']
        triangles = self.namespace['_stream_triangles']

        def collect(borrowed):
            label = 'borrowed_seconds' if borrowed else 'copied_seconds'
            started = perf_counter()
            try:
                return read(self.geometry, obj, graph, options, borrowed=borrowed, positions=positions,
                            triangles=triangles, audit=self.metrics)
            finally:
                audit[label] = audit.get(label, 0.)+perf_counter()-started

        try:
            authoritative = collect(False)
            borrowed = collect(True)
        except _HOST_READ_ERRORS:
            self.metrics['capture_raw_cold_read_errors'] += 1
            return None
        started = perf_counter()
        matches = equal(authoritative, borrowed)
        self.metrics['capture_raw_cold_compare_seconds'] += perf_counter()-started
        del borrowed
        if not matches:
            self.metrics['capture_raw_cold_declines'] += 1
            return None
        self.metrics['capture_raw_cold_matches'] += 1
        target = object.__new__(type(row))
        cache = None if self.witness else options.get('connectivity_cache')
        started = perf_counter()
        try:
            _materialize(target, authoritative, obj, options, self.namespace, self.pencil, cache=cache)
        except _HOST_READ_ERRORS:
            self.metrics['capture_raw_cold_read_errors'] += 1
            return None
        finally:
            self.metrics['capture_raw_cold_materialize_seconds'] += perf_counter()-started
        if not self.witness:
            self.metrics['capture_raw_cold_adopted'] += 1
        return target

    def check_witness(self, row, candidate, legacy_matches, compare):
        agrees = legacy_matches and compare(vars(row), vars(candidate))
        key = 'agreement' if agrees else 'mismatch'
        self.metrics['capture_raw_cold_shadow_' + key] += 1
        if not agrees:
            raise RuntimeError('Detached RENDER Mesh raw proof differs from the ordinary authority')
