# SPDX-License-Identifier: GPL-3.0-or-later
"""Scope an array-only capture calculation around the frozen Blender Mesh constructor."""

import ctypes as ct
from inspect import getsource
from pathlib import Path
from textwrap import dedent
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ..mesh_seam import publish_spatial


_PTR = ct.c_void_p
_I32 = ct.c_int32
_SOURCE_POINTERS = ('local_vertices', 'local_normals', 'local_centers', 'world_matrix', 'normal_matrix',
                    'triangles', 'edge_face0', 'edge_face1', 'edge_counts', 'face_material')
_SOURCE_COUNTS = ('vertices', 'faces', 'triangle_count', 'real_edges', 'all_edges',
                  'count_bytes', 'threads', 'already_transformed')
_TARGET_NAMES = ('vertices', 'normals', 'centers', 'triangle_normals', 'triangle_centers',
                 'normal_dot', 'material_boundary')


class _Input(ct.Structure):
    _fields_ = [(name, _PTR) for name in _SOURCE_POINTERS] + [(name, _I32) for name in _SOURCE_COUNTS]


class _Output(ct.Structure):
    _fields_ = [(name, _PTR) for name in _TARGET_NAMES]


def _ptr(array):
    return None if array is None else array.ctypes.data


def _has(array, dtype, shape):
    return (isinstance(array, np.ndarray) and array.dtype == dtype and array.shape == shape
            and array.flags.c_contiguous and array.flags.aligned)


def source_transform(world):
    """Use the reference inverse. Keep singular and strongly ill-conditioned work in Python."""
    if not _has(world, np.dtype('float64'), (4, 4)) or not np.isfinite(world).all():
        return None
    linear = world[:3, :3]
    try:
        inverse = np.linalg.inv(linear)
    except np.linalg.LinAlgError:
        return None
    with np.errstate(over='ignore', invalid='ignore'):
        condition_estimate = np.abs(linear).max() * np.abs(inverse).max()
    if not np.isfinite(condition_estimate) or condition_estimate > 2.**30:
        return None
    return np.ascontiguousarray(inverse.T)


class Columns:
    def __init__(self, dll, *, threads=8, metrics=None):
        if not isinstance(threads, int) or not 1 <= threads <= 64:
            raise ValueError('Native Mesh column thread count is out of range')
        if isinstance(dll, (str, Path)):
            dll = ct.CDLL(str(Path(dll).resolve(strict=True)), winmode=0x800)
        self._dll = dll
        self._run = dll.toon_outline_derived_columns
        self._run.argtypes = [ct.POINTER(_Input), ct.POINTER(_Output)]
        self._run.restype = ct.c_int
        self.threads = threads
        self.metrics = {} if metrics is None else metrics
        self.metrics.update(capture_derived_native_calls=0, capture_derived_native_seconds=0.,
                            capture_derived_native_vertices=0, capture_derived_native_triangles=0,
                            capture_derived_fallbacks=0)

    def solve(self, *, local, normals, centers, triangles, faces0, faces1, counts, materials,
              all_edges, world=None, normal_matrix=None, pretransformed=False):
        vertices, faces, tris, edges = len(local), len(normals), len(triangles), len(faces0)
        f32, f64, i32, i64 = map(np.dtype, ('float32', 'float64', 'int32', 'int64'))
        face_dtype = f64 if pretransformed else f32
        inputs = ((local, f32, (vertices, 3)), (normals, face_dtype, (faces, 3)),
                  (centers, face_dtype, (faces, 3)), (triangles, i32, (tris, 3)),
                  (faces0, i32, (edges,)), (faces1, i32, (edges,)), (materials, i32, (faces,)))
        if any(not _has(*column) for column in inputs):
            return None
        if not (_has(counts, i32, (edges,)) or _has(counts, i64, (edges,))):
            return None
        if not 0 <= edges <= all_edges < 2**31 or max(vertices, faces, tris) >= 2**31:
            return None
        if pretransformed:
            final_world, final_normals, final_centers = local, normals, centers
            transformed_inputs = None, None, None, None, None
        else:
            if not _has(world, f64, (4, 4)) or not _has(normal_matrix, f64, (3, 3)):
                return None
            final_world = np.empty((vertices, 3), f32)
            final_normals = np.empty((faces, 3), f64)
            final_centers = np.empty_like(final_normals)
            transformed_inputs = local, normals, centers, world, normal_matrix
        triangle_normals, triangle_centers = np.empty((tris, 3), f64), np.empty((tris, 3), f64)
        dot, boundary = np.empty(all_edges, f64), np.empty(edges, np.bool_)
        arrays = final_world, final_normals, final_centers, triangle_normals, triangle_centers, dot, boundary
        source = _Input(*map(_ptr, (*transformed_inputs, triangles, faces0, faces1, counts, materials)),
                        vertices, faces, tris, edges, all_edges, counts.itemsize, self.threads,
                        int(pretransformed))
        target = _Output(*map(_ptr, arrays))
        start = perf_counter()
        rc = self._run(ct.byref(source), ct.byref(target))
        self.metrics['capture_derived_native_seconds'] += perf_counter()-start
        if rc:
            return None
        self.metrics['capture_derived_native_calls'] += 1
        self.metrics['capture_derived_native_vertices'] += vertices
        self.metrics['capture_derived_native_triangles'] += tris
        return dict(zip(_TARGET_NAMES, arrays, strict=True))

    def apply(self, row, local, world, normals, centers, materials, totals, object_name):
        original = row.original_edge_count
        world = np.ascontiguousarray(world, dtype=np.float64)
        normal_matrix = source_transform(world)
        value = None
        if normal_matrix is not None:
            value = self.solve(local=local, world=world, normal_matrix=normal_matrix, normals=normals,
                               centers=centers, triangles=row.triangles, faces0=row.faces0[:original],
                               faces1=row.faces1[:original], counts=row.counts[:original], materials=materials,
                               all_edges=len(row.edges))
        if value is None:
            self.metrics['capture_derived_fallbacks'] += 1
            legacy_columns(row, local, world, normals, centers, materials, totals, object_name)
        else:
            row.__dict__.update(value, normal_policy='inverse_transpose')


def legacy_columns(row, local, world, normals, centers, materials, totals, object_name):
    """The reference operation sequence for singular and unsupported matrices."""
    row.vertices = np.asarray(local @ world[:3, :3].T + world[:3, 3], dtype=np.float32)
    if not np.isfinite(world).all() or not np.isfinite(row.vertices).all():
        raise ValueError('Non-finite evaluated transform or vertices: '+object_name)
    try:
        normal_matrix = np.linalg.inv(world[:3, :3]).T
        row.normals = normals.astype(np.float64) @ normal_matrix.T
        row.normal_policy = 'inverse_transpose'
    except np.linalg.LinAlgError:
        points = row.vertices[row.loop_vertex].astype(np.float64)
        following = np.arange(len(points)) + 1
        if len(row.face_start):
            following[row.face_start+totals-1] = row.face_start
        row.normals = (np.add.reduceat(np.cross(points, points[following]), row.face_start)
                       if len(row.face_start) else np.empty((0, 3)))
        row.normal_policy = 'world_polygon_area_for_singular'
    length = np.linalg.norm(row.normals, axis=1)
    row.normals /= np.maximum(length[:, None], np.finfo(np.float64).tiny)
    row.centers = centers.astype(np.float64) @ world[:3, :3].T + world[:3, 3]
    real = row.original_edge_count
    faces0, faces1 = row.faces0[:real], row.faces1[:real]
    row.material_boundary = ((materials[faces0] != materials[faces1]) & (row.counts[:real] == 2)
                             if len(materials) else np.zeros(real, dtype=np.bool_))
    dots = np.einsum('ij,ij->i', row.normals[faces0], row.normals[faces1]) if len(row.normals) else np.ones(real)
    row.normal_dot = np.clip(dots, -1., 1.)
    if len(row.edges) > real:
        row.normal_dot = np.concatenate((row.normal_dot, np.ones(len(row.edges)-real)))
    points = row.vertices[row.triangles].astype(np.float64)
    row.triangle_normals = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
    row.triangle_centers = points.mean(axis=1)


def install(pencil, dll, stack, metrics, *, access='copied', threads=8, animation_policy=None):
    """Install in a private process in place of the capture timing-only hook."""
    if access not in ('copied', 'evaluated', 'verified'):
        raise ValueError('Unknown evaluated Mesh access policy')
    authority = None
    if access == 'verified':
        from ...capture_job.verified_access.guard import Authority
        from uuid import uuid4
        authority = Authority(metrics, uuid4().hex, animation_policy=animation_policy)
        stack.callback(authority.clear)
    geometry = pencil('geometry')
    method = geometry.Mesh.__init__
    body = dedent(getsource(method))
    columns = Columns(dll, threads=threads, metrics=metrics)

    def replace(old, new):
        nonlocal body
        if body.count(old) != 1:
            raise ValueError('Frozen Mesh capture anchor changed: '+old)
        body = body.replace(old, new)

    def cost(label, started):
        now = perf_counter()
        key = 'capture_' + label + '_seconds'
        metrics[key] = metrics.get(key, 0.) + now - started
        return now

    replace('    evaluated = obj.evaluated_get(graph)',
            '    tick = _derive_clock()\n    evaluated = obj.evaluated_get(graph)')
    acquire = 'evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)'
    replace('    mesh = '+acquire,
            '    borrowed = _derive_borrow() and graph.mode == "RENDER" and evaluated.is_evaluated and evaluated.type == "MESH"\n'
            '    mesh = evaluated.data if borrowed else '+acquire+'\n'
            '    tick = _derive_cost("acquire", tick)')
    replace('        self.vertices = np.asarray(local @ world[:3, :3].T + world[:3, 3], dtype=np.float32)\n', '')
    normals_start = body.index('        # RNA polygon normal/center')
    normals_end = body.index('        loop_edges = _scalar_array', normals_start)
    body = (body[:normals_start]
            + "        normals = _array(mesh.polygons, 'normal', 3, np.float32)\n"
              "        centers = _array(mesh.polygons, 'center', 3, np.float32)\n"
            + body[normals_end:])
    replace('        real_faces0 = self.faces0[:real_edge_count]\n        real_faces1 = self.faces1[:real_edge_count]\n', '')
    dotted_start = body.index('        self.material_boundary = ')
    dotted_end = body.index('        self.layers=[]', dotted_start)
    body = (body[:dotted_start] + '        tick = _derive_cost("selectors_materials", tick)\n'
            '        _derive_apply(self, local, world, normals, centers, material, totals, obj.name)\n'
            '        tick = _derive_cost("derived_columns", tick)\n'
            '        _derive_spatial(self.vertices, self.triangles)\n' + body[dotted_end:])
    replace('            self.normal_dot = np.concatenate((self.normal_dot, np.ones(added)))\n', '')
    trailing_start = body.index('        points = self.vertices[self.triangles].astype(np.float64)')
    trailing_end = body.index('        self.depth_batch', trailing_start)
    body = body[:trailing_start] + body[trailing_end:]
    for anchor, label in (
        ('local = _array(mesh.vertices', 'tessellate'),
        ('normals = _array(mesh.polygons', 'positions_indices'),
        ('loop_edges = _scalar_array', 'normals_centers'),
        ('cached = connectivity_cache.get', 'corner_indices'),
        ('real_edge_count = self.original_edge_count', 'connectivity'),
        ('sharp=_scalar_array', 'color_uv'),
        ('self.depth_batch', 'smoothing'),
    ):
        replace('        '+anchor, '        tick = _derive_cost("'+label+'", tick)\n        '+anchor)
    replace('        evaluated.to_mesh_clear()', '        if not borrowed:\n            evaluated.to_mesh_clear()\n'
            '        tick = _derive_cost("release", tick)')
    body += '\n    _derive_cost("cache_put", tick)\n'
    namespace = dict(vars(geometry), _derive_clock=perf_counter, _derive_cost=cost,
                     _derive_apply=columns.apply, _derive_spatial=publish_spatial,
                     _derive_borrow=authority.borrow.get if authority is not None else lambda: access == 'evaluated')
    from .capture_fast_paths import compile_capture
    constructor = compile_capture(body, namespace, authority, pencil, metrics)
    stack.enter_context(patch.object(geometry.Mesh, '__init__', constructor))
    return columns
