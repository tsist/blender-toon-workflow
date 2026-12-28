# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare signed perspective Object inputs without revalidating arrays in Python."""

import ctypes as ct
import json
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ...geometry.geometry_hooks import _ObjectProjection, _bind
from ...viewport.cancel_request.ticket import native_cancel_address


P, I = ct.c_void_p, ct.c_int64
_ERRORS = {'divide': 'warn', 'over': 'warn', 'under': 'ignore', 'invalid': 'warn'}


class _IntegerColumn(ct.Structure):
    _fields_ = [('values', P), ('width', I)]


class _Input(ct.Structure):
    _fields_ = [(name, P) for name in ('world', 'projected', 'clips', 'raw_normals', 'face_facing',
                                      'triangles', 'starts', 'loops', 'triangle_valid')]
    _fields_ += [(name, _IntegerColumn) for name in ('edges', 'loop_edges', 'materials', 'triangle_polygons')]
    _fields_ += [(name, I) for name in ('vertices', 'edge_count', 'original', 'triangle_count', 'faces', 'loop_count')]


class _Output(ct.Structure):
    _fields_ = [(name, P) for name in ('zero_edges', 'zero_faces', 'repeated_triangles')]
    _fields_ += [(name, I) for name in ('material_max', 'fully_in_depth')]


def _near_path_matches():
    # The frozen indexed occluder uses 3-by-4 matmul blocks. Reuse the native
    # projection only when this host implements that operation in the same order.
    rng = np.random.default_rng(1557)
    points = rng.uniform(-1., 1., (2007, 4))
    points[:, 3] = 1.
    matrix = rng.uniform(-2., 2., (4, 4))
    terms = points[:, :, None]*matrix.T
    native = ((terms[:, 0]+terms[:, 1])+terms[:, 2])+terms[:, 3]
    reference = (points.reshape(-1, 3, 4)@matrix.T).reshape(-1, 4)
    return np.array_equal(native, reference)


_KEYS = ('vertices', 'triangles', 'face_start', 'loop_vertex', 'normals', 'edges', 'loop_edge',
         'face_material', 'triangle_polygons')


def _descriptors(mesh):
    original = mesh.get('original_edge_count')
    if type(original) is not int or not all(key in mesh for key in _KEYS):
        return None
    raw = tuple(np.asarray(mesh[key]) for key in _KEYS)
    xyz, triangles, starts, loops, normals, edges, loop_edges, materials, polygons = raw
    if (xyz.ndim != 2 or triangles.ndim != 2 or starts.ndim != 1 or loops.ndim != 1 or edges.ndim != 2
            or xyz.shape[1:] != (3,) or triangles.shape[1:] != (3,) or edges.shape[1:] != (2,)
            or not 0 <= original <= len(edges) or normals.shape != (len(starts), 3)
            or loop_edges.shape != (len(loops),) or materials.shape != (len(starts),)
            or polygons.shape != (len(triangles),) or xyz.dtype.kind not in 'iuf' or normals.dtype.kind not in 'iuf'
            or any(value.dtype not in (np.int32, np.int64) for value in (triangles, starts, loops, edges,
                                                                       loop_edges, materials, polygons))):
        return None
    converted = tuple(np.require(array, dtype=dtype, requirements=['C', 'A']) for array, dtype in zip(
        raw[:5], (np.float64, np.int64, np.int64, np.int64, np.float64), strict=True))
    converted_edges = tuple(np.require(array, requirements=['C', 'A']) for array in raw[5:])
    n, t, f, l = len(xyz), len(triangles), len(starts), len(loops)
    clips, projected = np.empty((n, 4)), np.empty((n, 3))
    triangle_facing, face_facing, valid = np.empty((t, 3)), np.empty((f, 3)), np.empty(t, np.bool_)
    zero_edges, zero_faces, repeats = np.empty(original, np.bool_), np.empty(f, np.bool_), np.empty(t, np.bool_)
    projection = _ObjectProjection(*(array.ctypes.data for array in (*converted, clips, projected, triangle_facing,
                                                                        face_facing, valid)), n, t, f, l)
    tri, fst, vloop = converted[1:4]
    integers = tuple(_IntegerColumn(array.ctypes.data, array.itemsize) for array in converted_edges)
    metadata = _Input(*(array.ctypes.data for array in (converted[0], projected, clips, converted[4], face_facing,
                                                         tri, fst, vloop, valid)), *integers, n, len(edges), original, t, f, l)
    diagnostics = _Output(*(array.ctypes.data for array in (zero_edges, zero_faces, repeats)), 0, 0)
    return (projection, metadata, diagnostics, (raw, converted, converted_edges, clips, projected, triangle_facing,
                                                face_facing, valid, zero_edges, zero_faces, repeats))


def _publish(adapter, meshes, frames, diagnostics, domain_keys, parameters, minimum, mvp, checkpoint, reuse):
    prepared, occluders = [], []
    reused = 0
    for i, (mesh, columns, count, group) in enumerate(zip(meshes, frames, diagnostics, domain_keys, strict=True)):
        if checkpoint is not None:
            checkpoint()
        raw, converted, _, clip, positions, facing, face_normals, valid, zero_edges, zero_faces, repeated = columns
        _, raw_tri, starts, _, _, edges, loop_edges, materials, polygons = raw
        triangles = converted[1]
        from .... import tape
        topology = tape.connectivity(i,len(positions),triangles,adapter._triangle_edge_topology)
        topology.update(normals=facing, valid=valid, zero_area_triangle_ids=np.flatnonzero(~valid).tolist())
        original = mesh['original_edge_count']
        arrays = dict(co=positions, edges=edges[:original], triangles=raw_tri, triangle_polygon=polygons,
                      face_start=starts, loop_edge=loop_edges, face_material=materials)
        key = mesh.get('instance_key')
        identity = 'mesh:'+str(i) if key is None else 'instance:'+json.dumps(key, separators=(',', ':'), allow_nan=False)
        row = dict(id=identity, arrays=arrays, world_vertices=positions, world_face_normals=face_normals,
                   _object_owned_geometry=True, material_culling=[False]*(count.material_max+1),
                   _triangle_topology=topology, _geometry_diagnostics=dict(
                       zero_length_edge_ids=np.flatnonzero(zero_edges).tolist(),
                       zero_normal_face_ids=np.flatnonzero(zero_faces).tolist(), negative_transform_determinant=False))
        if group is not None:
            row['outline_group'] = group
        prepared.append(row)
        if not reuse or not count.fully_in_depth:
            occluders.extend(adapter._perspective_index_objects((mesh,), (row,), parameters, minimum, mvp,
                                                                checkpoint, indexed=True, clips=(clip,),
                                                                _published=(positions,repeated) if reuse else None))
            continue
        if repeated.any():
            source = np.flatnonzero(~repeated)
            kept = triangles[source]
        else:
            source = np.arange(len(triangles), dtype=np.int64)
            kept = triangles
        zero = np.broadcast_to(np.int64(0), (len(kept),))
        index = dict(id=identity, arrays=dict(triangles=kept, face_material=zero, triangle_polygon=zero,
                     edges=np.asarray(edges, dtype=np.int64)), world_vertices=positions, material_culling=[False],
                     index_source_triangles=source, fan_vertex_base=len(positions), _indexed_affine_f64=True)
        if group is not None:
            index['outline_group'] = group
        occluders.append(index)
        reused += 1
    return prepared, occluders, reused


def install(pencil, dll, scope, metrics, *, threads=12, cancel_token=None):
    if type(threads) is not int or not 1 <= threads <= 24:
        raise ValueError('Unsupported perspective preparation worker count')
    adapter = pencil('object_adapter')
    fallback = adapter._perspective_prepared
    cancelled = pencil('phase_jobs').PhaseCancelled
    if _bind(dll, 'toon_perspective_metadata_abi', ct.c_uint32)() != 1:
        raise RuntimeError('Unexpected perspective metadata ABI')
    project = _bind(dll, 'toon_object_projection', ct.c_int, ct.POINTER(_ObjectProjection), ct.c_uint64,
                    P, P, ct.c_double, ct.c_uint32)
    validate = _bind(dll, 'toon_perspective_metadata', ct.c_int, ct.POINTER(_Input), ct.POINTER(_Output), I,
                     ct.c_double, ct.c_double, I, P)
    reuse = _near_path_matches()
    metrics.update(perspective_frame_calls=0, perspective_frame_validation_declines=0,
                   perspective_frame_reused_occluders=0, perspective_frame_input_seconds=0.,
                   perspective_frame_projection_seconds=0., perspective_frame_metadata_seconds=0.,
                   perspective_frame_publish_seconds=0., perspective_frame_host_projection_compatible=reuse)

    def prepare(meshes, view, mvp, width, height, domain_keys, checkpoint=None, *, parent_rows=None):
        def legacy():
            return fallback(meshes, view, mvp, width, height, domain_keys, checkpoint, parent_rows=parent_rows)

        if parent_rows is not None or not meshes or np.geterr() != _ERRORS:
            return legacy()
        started = perf_counter()
        parameters = adapter._perspective_parameters(view, mvp)
        minimum = float(parameters['w_near'])
        matrix = np.require(mvp, dtype=np.float64, requirements=['C', 'A'])
        camera_origin = parameters['camera_origin']
        frame = []
        for mesh in meshes:
            if checkpoint is not None:
                checkpoint()
            offered = _descriptors(mesh)
            if offered is None:
                return legacy()
            frame.append(offered)
        projections = (_ObjectProjection*len(frame))(*(item[0] for item in frame))
        metadata = (_Input*len(frame))(*(item[1] for item in frame))
        diagnostics = (_Output*len(frame))(*(item[2] for item in frame))
        metrics['perspective_frame_input_seconds'] += perf_counter()-started
        started = perf_counter()
        if project(projections, len(frame), matrix.ctypes.data, camera_origin.ctypes.data, minimum, threads):
            return legacy()
        metrics['perspective_frame_projection_seconds'] += perf_counter()-started
        if checkpoint is not None:
            checkpoint()
        started = perf_counter()
        status = validate(metadata, diagnostics, len(frame), minimum, float(parameters['w_far']), threads,
                          native_cancel_address(cancel_token))
        metrics['perspective_frame_metadata_seconds'] += perf_counter()-started
        if status == -1:
            raise cancelled('Perspective Object metadata cancelled')
        if status != 1:
            metrics['perspective_frame_validation_declines'] += 1
            return legacy()
        started = perf_counter()
        rows, index, reused = _publish(adapter, meshes, (item[3] for item in frame), diagnostics, domain_keys,
                                       parameters, minimum, matrix, checkpoint, reuse)
        metrics['perspective_frame_publish_seconds'] += perf_counter()-started
        metrics['perspective_frame_calls'] += 1
        metrics['perspective_frame_reused_occluders'] += reused
        camera = dict(kind='ORTHO', world=np.eye(4), projection=np.eye(4), width=width, height=height,
                      margin_px=0, clip_start=0., clip_end=3.)
        return rows, camera, parameters, minimum, index

    scope.enter_context(patch.object(adapter, '_perspective_prepared', prepare))
