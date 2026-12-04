# SPDX-License-Identifier: GPL-3.0-or-later
"""Reuse the current detached RNA corner columns in the deformation capture."""

import ctypes as ct
from os import environ
from threading import current_thread, main_thread
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ...capture_job.derived_columns import capture_fast_paths


_VERTICES = "        self.triangles = _array(mesh.loop_triangles, 'vertices', 3, np.int32)\n"
_POLYGONS = "        self.triangle_polygons = _array(mesh.loop_triangles, 'polygon_index', 1, np.int32)\n"
_TOPOLOGY = "        topology_inputs = (self.edges, loop_edges, self.loop_vertex, self.face_start,"
_CORNERS = "        self.loop_edge = loop_edges.copy()\n"
_POSITION = "        local = _array(mesh.vertices, 'co', 3, np.float32)\n"


def _bind(dll, name, result, *parameters):
    function = getattr(dll, name)
    function.restype = result
    function.argtypes = list(parameters)
    return function


def _valid(array, shape):
    return (type(array) is np.ndarray and array.dtype == np.int32 and array.shape == shape
            and array.flags.c_contiguous and array.flags.aligned)


def _render_bulk(native, graph):
    return native and getattr(graph, 'mode', None) == 'RENDER' and current_thread() is main_thread()


class TriangleColumns:
    def __init__(self, dll):
        if _bind(dll, 'toon_capture_triangle_columns_abi', ct.c_uint32)() != 1:
            raise RuntimeError('Unexpected deformation triangle-column ABI')
        ptr, count = ct.c_void_p, ct.c_int64
        self._run = _bind(dll, 'toon_capture_triangle_columns', ct.c_int, ptr, ptr, ptr, ptr,
                          count, count, count, count, ptr, ptr)

    def project(self, loop_vertex, triangle_loops, starts, totals, vertex_count, triangle_count):
        if (not _valid(loop_vertex, (len(loop_vertex),)) or not _valid(triangle_loops, (triangle_count, 3))
                or not _valid(starts, (len(starts),)) or not _valid(totals, (len(starts),))):
            return None
        triangles = np.empty((triangle_count, 3), np.int32)
        polygons = np.empty(triangle_count, np.int32)
        lengths = vertex_count, len(loop_vertex), triangle_count, len(starts)
        source = (loop_vertex, triangle_loops, starts, totals)
        if self._run(*(column.ctypes.data for column in source), *lengths, triangles.ctypes.data, polygons.ctypes.data) != 1:
            return None
        return triangles, polygons


def _replace(body, anchor, replacement):
    if body.count(anchor) != 1:
        raise ValueError(f'Frozen deformation capture anchor changed: {anchor}')
    return body.replace(anchor, replacement, 1)


def _rewrite(body):
    body = _replace(body, _POSITION, '        local = _stream_positions(mesh, native, graph)\n')
    body = _replace(body, _VERTICES, '')
    body = _replace(body, _POLYGONS, '')
    body = _replace(body, _CORNERS, '        self.loop_edge = _stream_loop_edges(loop_edges, native, graph)\n')
    return _replace(body, _TOPOLOGY,
        '        self.triangles, self.triangle_polygons = _stream_triangles(\n'
        '            mesh, self.loop_vertex, triangle_loops, self.face_start, totals, len(local), native, graph)\n'
        + _TOPOLOGY)


def _readers(array, columns, metrics, positions, viewport='0'):
    def rna_triangles(mesh):
        return (array(mesh.loop_triangles, 'vertices', 3, np.int32),
                array(mesh.loop_triangles, 'polygon_index', 1, np.int32))

    def triangles(mesh, verts, loops, starts, totals, vertex_count, native, graph):
        count = len(mesh.loop_triangles)
        live = native and getattr(graph, 'mode', None) == 'VIEWPORT' and current_thread() is main_thread()
        use_viewport = live and viewport != '0'
        if _render_bulk(native, graph) or use_viewport:
            started = perf_counter()
            result = columns.project(verts, loops, starts, totals, vertex_count, count)
            duration = perf_counter() - started
            metrics['capture_stream_triangle_seconds'] += duration
            if use_viewport:
                metrics['capture_viewport_triangle_seconds'] += duration
            if result is not None:
                if use_viewport and viewport == 'witness':
                    reference = rna_triangles(mesh)
                    matches = all(np.array_equal(a,b) for a,b in zip(result,reference))
                    suffix = 'matched' if matches else 'mismatched'
                    metrics['capture_viewport_triangle_' + suffix] += 1
                    return reference
                metrics['capture_stream_triangle_batches'] += 1
                metrics['capture_stream_polygons_rna_avoided'] += count
                metrics['capture_stream_numpy_gather_avoided'] += count
                if use_viewport:
                    metrics['capture_viewport_triangle_batches'] += 1
                    metrics['capture_viewport_triangle_rows'] += count
                return result
            if use_viewport:
                metrics['capture_viewport_triangle_declined'] += 1
        metrics['capture_stream_triangle_rna_fallbacks'] += 1
        return rna_triangles(mesh)

    def loop_edges(edges, native, graph):
        if _render_bulk(native, graph):
            metrics['capture_stream_loop_edge_copied_bytes_avoided'] += edges.nbytes
            return edges
        return edges.copy()

    def load_positions(mesh, native, graph):
        if positions == 'rna' or not _render_bulk(native, graph):
            return array(mesh.vertices, 'co', 3, np.float32)
        candidate = None
        started = perf_counter()
        try:
            attr = mesh.attributes.get('position')
            if (attr is not None and attr.domain == 'POINT' and attr.data_type == 'FLOAT_VECTOR'
                    and len(attr.data) == len(mesh.vertices)):
                candidate = array(attr.data, 'vector', 3, np.float32)
        except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
            pass
        finally:
            metrics['capture_stream_position_seconds'] += perf_counter()-started
        if candidate is not None and positions == 'attribute':
            metrics['capture_stream_position_attribute_reads'] += 1
            return candidate
        authoritative = array(mesh.vertices, 'co', 3, np.float32)
        if candidate is None:
            metrics['capture_stream_position_fallbacks'] += 1
        elif np.array_equal(candidate.view(np.uint32), authoritative.view(np.uint32)):
            metrics['capture_stream_position_witness_matches'] += 1
        else:
            metrics['capture_stream_position_witness_mismatches'] += 1
        return authoritative

    return dict(_stream_triangles=triangles, _stream_loop_edges=loop_edges, _stream_positions=load_positions)


def install(dll, stack, metrics, *, positions='rna'):
    """Install before derived capture. RNA access and verified borrowing stay in their original owner."""
    if positions not in ('rna', 'witness', 'attribute'):
        raise ValueError('Unsupported deformation position policy')
    viewport = environ.get('TOON_VIEWPORT_TRIANGLE_COLUMNS','0')
    if viewport not in ('0','1','witness'):
        raise ValueError('Unsupported viewport triangle policy')
    columns = TriangleColumns(dll)
    legacy = capture_fast_paths.compile_capture
    metrics.update(capture_stream_triangle_seconds=0., capture_stream_triangle_batches=0,
                   capture_stream_polygons_rna_avoided=0, capture_stream_numpy_gather_avoided=0,
                   capture_stream_triangle_rna_fallbacks=0, capture_stream_loop_edge_copied_bytes_avoided=0,
                   capture_stream_position_seconds=0., capture_stream_position_attribute_reads=0,
                   capture_stream_position_fallbacks=0, capture_stream_position_witness_matches=0,
                   capture_stream_position_witness_mismatches=0, capture_viewport_triangle_seconds=0.,
                   capture_viewport_triangle_batches=0, capture_viewport_triangle_rows=0,
                   capture_viewport_triangle_declined=0, capture_viewport_triangle_matched=0,
                   capture_viewport_triangle_mismatched=0)

    def compile_capture(body, namespace, authority, pencil, active_metrics):
        # Preserve the independent frozen triangle witness experiment on request.
        if environ.get('TOON_AUDIT_CORNER_TRIANGLES', '0') not in ('0', '1'):
            return legacy(body, namespace, authority, pencil, active_metrics)
        namespace.update(_readers(namespace['_array'], columns, metrics, positions, viewport))
        exec(compile(_rewrite(body), '<Toon deformation stream Mesh capture>', 'exec'), namespace)
        constructor = namespace['__init__']
        if authority is None:
            return constructor
        cold_capture = environ.get('TOON_AUDIT_RAW_COLD_CAPTURE', '0')
        if cold_capture not in ('0', '1', 'witness'):
            raise ValueError('Unsupported cold RENDER capture policy')
        if cold_capture != '0':
            from ...capture_job.raw_mesh.cold_proof import ColdProof
            authority.cold_capture = ColdProof(pencil, namespace, active_metrics, cold_capture)
        if environ.get('TOON_AUDIT_PROOF_CONNECTIVITY') != '1':
            return authority.wrap(constructor)
        metrics.update(capture_proof_connectivity_hits=0, capture_proof_connectivity_misses=0,
                       capture_proof_connectivity_seconds=0.)
        return capture_fast_paths._with_proof_connectivity(authority, constructor, pencil('_mesh_topology'), metrics)

    stack.enter_context(patch.object(capture_fast_paths, 'compile_capture', compile_capture))
    return columns
