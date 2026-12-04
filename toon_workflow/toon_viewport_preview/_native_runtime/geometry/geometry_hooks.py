# SPDX-License-Identifier: GPL-3.0-or-later
"""Bind the isolated worktree's real geometry capture to one core DLL."""

from concurrent.futures import ThreadPoolExecutor
from ctypes import (
    CDLL, POINTER, Structure, byref, c_double, c_int, c_int64, c_uint8,
    c_uint32, c_uint64, c_void_p, cast,
)
from pathlib import Path
from functools import lru_cache
from threading import local
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ..object_job.frame_projection.borrow import LeaseFactory
from ..viewport.mesh_stage import MeshPiece


class _Result(Structure):
    _fields_ = [
        ('pairs', c_void_p), ('segments', c_void_p), ('masks', c_void_p),
        ('ambiguous', c_void_p), ('ambiguous_axis', c_void_p),
        ('segment_count', c_uint64), ('ambiguous_count', c_uint64),
        ('nodes', c_uint64), ('leaf_tests', c_uint64), ('candidates', c_uint64),
    ]


_EXACT_BUCKETS = ('internal_inconsistency', 'collapsed_binary64', 'arithmetic_unqualified', 'invalid_input',
                  'none', 'segment', 'point', 'coplanar', 'shared_edge', 'degenerate')


class _CompletedWorld(Structure):
    _fields_ = [('endpoints', c_void_p), ('endpoint_count', c_uint64), ('topology_ready', c_uint64),
                ('topology_seconds', c_double), ('exact_worker_seconds', c_double), ('exact', c_uint64 * 10)]


class _ObjectProjection(Structure):
    _fields_ = [(name, c_void_p) for name in (
        'vertices', 'triangles', 'face_starts', 'loops', 'normals', 'clips', 'projected',
        'triangle_facing', 'face_facing', 'valid',
    )] + [(name, c_uint64) for name in ('vertex_count', 'triangle_count', 'face_count', 'loop_count')]


class _WorldInput(Structure):
    _fields_ = [('vertices', c_void_p), ('triangles', c_void_p), ('vertex_count', c_uint64),
                ('triangle_count', c_uint64), ('face_offset', c_int64), ('value_bytes', c_uint32),
                ('index_bytes', c_uint32)]


class _WorldColumns(Structure):
    _fields_ = [(name, c_void_p) for name in ('triangles', 'vertices', 'references', 'tags')]


def _bind(dll, name, result, *args):
    export = getattr(dll, name)
    export.restype = result
    export.argtypes = list(args)
    return export


def _view(address, element, dtype, shape):
    if not shape[0]:
        return np.empty(shape, dtype)
    size = int(np.prod(shape))
    return np.ctypeslib.as_array(cast(address, POINTER(element)), shape=(size,)).reshape(shape)


def _pack(meshes):
    count = sum(len(mesh.triangles) for mesh in meshes)
    if count > 1_048_576:
        raise ValueError('Viewport intersection triangle budget exceeded')
    triangles = np.empty((count, 3, 3), np.float64)
    vertices = np.empty((count, 3), np.int64)
    references = np.empty((count, 2), np.int64)
    tags = np.empty(count, np.int64)
    vertex_offset = start = 0
    for mesh_index, mesh in enumerate(meshes):
        points = np.asarray(mesh.vertices)
        indices = np.asarray(mesh.triangles)
        if (points.ndim != 2 or points.shape[1] != 3 or indices.ndim != 2 or indices.shape[1] != 3
                or indices.dtype.kind not in 'iu'):
            raise ValueError('Expected captured vertices and triangle indices')
        if len(indices) and (indices.min() < 0 or indices.max() >= len(points)):
            raise ValueError('Captured triangle index is outside its mesh')
        end = start + len(indices)
        targets = slice(start, end)
        local = np.arange(end-start, dtype=np.int64)
        references[targets, 0] = mesh_index
        references[targets, 1] = local
        tags[targets] = local + mesh.face_offset
        for begin in range(0, len(indices), 32_768):
            end_local = min(begin + 32_768, len(indices))
            block = indices[begin:end_local]
            triangles[start+begin:start+end_local] = points[block]
            vertices[start+begin:start+end_local] = block + vertex_offset
        start = end
        vertex_offset += len(points)
    return triangles, vertices, references, tags


def _world_row(mesh):
    offered_points, offered_indices = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    if (offered_points.ndim != 2 or offered_points.shape[1] != 3 or offered_points.dtype.kind not in 'fiu'
            or offered_indices.ndim != 2 or offered_indices.shape[1] != 3 or offered_indices.dtype.kind not in 'iu'):
        raise ValueError('Expected captured vertices and triangle indices')
    points = np.ascontiguousarray(offered_points, dtype=np.float32 if offered_points.dtype == np.float32 else np.float64)
    indices = np.ascontiguousarray(offered_indices, dtype=np.int32 if offered_indices.dtype == np.int32 else np.int64)

    return (_WorldInput(points.ctypes.data, indices.ctypes.data, len(points), len(indices),
                        mesh.face_offset, points.itemsize, indices.itemsize), (points, indices))


def _world_inputs(meshes):
    rows = (_WorldInput * len(meshes))()
    storage = []
    count = 0
    for i, mesh in enumerate(meshes):
        row, owned = _world_row(mesh)
        rows[i] = row
        storage.append(owned)
        count += row.triangle_count
    return rows, storage, _world_columns(count)


def _world_columns(count):
    if count > 1_048_576:
        raise ValueError('Viewport intersection triangle budget exceeded')
    arrays = (np.empty((count, 3, 3), np.float64), np.empty((count, 3), np.int64),
              np.empty((count, 2), np.int64), np.empty(count, np.int64))
    return arrays


class _Intersections:
    def __init__(self, dll, source, cancelled, threads):
        if _bind(dll, 'toon_geometry_abi', c_uint32)() != 1:
            raise RuntimeError('Unexpected geometry ABI in toon_outline_core.dll')
        self.source, self.cancelled, self.threads = source, cancelled, threads
        self.create = _bind(dll, 'toon_intersection_create', c_void_p)
        self.cancel = _bind(dll, 'toon_intersection_cancel', None, c_void_p)
        self.close = _bind(dll, 'toon_intersection_close', None, c_void_p)
        self.compute = _bind(dll, 'toon_intersection_compute', c_int, c_void_p, c_void_p, c_uint64, c_uint32)
        self.compute_meshes = (None if not hasattr(dll, 'toon_intersection_meshes') else
                               _bind(dll, 'toon_intersection_meshes', c_int, c_void_p, POINTER(_WorldInput),
                                     c_uint64, POINTER(_WorldColumns), c_uint64, c_uint32))
        self.result = _bind(dll, 'toon_intersection_result', None, c_void_p, POINTER(_Result))
        self.completed = (None if not hasattr(dll, 'toon_intersection_completed_world') else
                          _bind(dll, 'toon_intersection_completed_world', c_int, c_void_p, POINTER(_CompletedWorld)))
        self.topology = _bind(dll, 'toon_intersection_topology', c_int64, c_uint64, c_uint64,
                              c_void_p, c_void_p, c_void_p, c_void_p)

        self._piece_create = _bind(dll, 'toon_world_mesh_piece_create', c_void_p)
        self._piece_cancel = _bind(dll, 'toon_world_mesh_piece_cancel', None, c_void_p)
        self._piece_close = _bind(dll, 'toon_world_mesh_piece_close', None, c_void_p)
        self._piece_build = _bind(dll, 'toon_world_mesh_piece_build', c_int, c_void_p, POINTER(_WorldInput))
        self._scene = _bind(dll, 'toon_world_mesh_scene', c_int, c_void_p, POINTER(c_void_p), c_uint64,
                            POINTER(_WorldColumns), c_uint64, c_uint32)
        self._piece_lease = LeaseFactory(dll, 'toon_world_mesh_piece_close')

    def _new_mesh_piece(self):
        handle = self._piece_create()
        if not handle:
            raise MemoryError('Cannot allocate a native world mesh piece')
        try:
            lease = self._piece_lease(handle)
        except BaseException:
            self._piece_close(handle)
            raise
        return MeshPiece(self, handle, lease)

    def _build_mesh_piece(self, handle, mesh):
        row, owned = _world_row(mesh)
        status = self._piece_build(handle, byref(row))
        del owned
        if status == 1:
            raise self.cancelled('Native world mesh piece cancelled')
        if status:
            raise RuntimeError(f'Native world mesh piece failed with status {status}')

    def _exact(self, triangles, uncertain, axes):
        if not len(uncertain):
            return None
        pairs, world, masks = [], [], []
        source = self.source
        exact_module = source._exact_module()
        exact = exact_module.triangle_intersection_exact
        for (left, right), axis in zip(uncertain, axes, strict=True):
            a = source._exact_triangle(triangles[left])
            b = source._exact_triangle(triangles[right])
            if axis == 3:
                # The fast zero-direction test could not decide transversality.
                # Preserve the native suppression of parallel, degenerate and
                # fully shared edges before asking for the exact segment.
                if len(set(a) & set(b)) >= 2:
                    continue
                try:
                    _, left_normal = exact_module._triangle(a)
                    _, right_normal = exact_module._triangle(b)
                except ValueError as error:
                    if 'zero-area' not in str(error):
                        raise
                    continue
                if not any(exact_module._cross(left_normal, right_normal)):
                    continue
            result = exact(a, b)
            if result['kind'] != 'segment':
                continue
            vertices = result['vertices']
            if axis == 3:
                # Match the exact C++ solver called without a proven axis.
                axis = next(i for i in range(3) if vertices[0][i] != vertices[1][i])
            q = sorted(vertices, key=lambda p: p[axis])
            points = tuple(tuple(float(x) for x in point) for point in q)
            if points[0] == points[1]:
                raise ArithmeticError('Positive exact intersection collapsed in viewport float64')
            pairs.append((left, right))
            world.append(points)
            masks.append([(source._exact_mask(p, a), source._exact_mask(p, b)) for p in q])
        if pairs:
            return np.asarray(pairs, np.int64), np.asarray(world, np.float64), np.asarray(masks, np.uint8)
        return None

    def _capture(self, meshes, handle, pieces=None):
        started = perf_counter()
        if pieces is not None:
            arrays = _world_columns(sum(len(mesh.triangles) for mesh in meshes))
            triangles, vertices, references, tags = arrays
            columns = _WorldColumns(*(array.ctypes.data for array in arrays))
            handles = (c_void_p * len(pieces))(*pieces)
            built = perf_counter()
            status = self._scene(handle, handles, len(pieces), byref(columns), len(triangles), self.threads)
            native_timing = 'native_piece_scene_seconds'
        elif self.compute_meshes is None:
            triangles, vertices, references, tags = _pack(meshes)
            built = perf_counter()
            status = self.compute(handle, triangles.ctypes.data, len(triangles), self.threads)
            native_timing = 'native_lbvh_and_narrow_seconds'
        else:
            rows, storage, arrays = _world_inputs(meshes)
            triangles, vertices, references, tags = arrays
            columns = _WorldColumns(*(array.ctypes.data for array in arrays))
            built = perf_counter()
            status = self.compute_meshes(handle, rows, len(rows), byref(columns), len(triangles), self.threads)
            del storage  # Native inputs are borrowed only inside the owning call.
            native_timing = 'native_pack_lbvh_and_narrow_seconds'
        if status == 1:
            raise self.cancelled('native world intersections cancelled')
        if status:
            raise RuntimeError(f'Native world intersections failed with status {status}')
        view = _Result()
        self.result(handle, byref(view))
        computed = perf_counter()
        count = view.segment_count
        pair = _view(view.pairs, c_uint32, np.uint32, (count, 2)).astype(np.int64)
        world = _view(view.segments, c_double, np.float64, (count, 2, 3))
        masks = _view(view.masks, c_uint8, np.uint8, (count, 2, 2))
        completed = _CompletedWorld()
        if self.completed is not None and self.completed(handle, byref(completed)):
            raise RuntimeError('Could not read the completed world-intersection job')
        if completed.topology_ready:
            world, masks = world.copy(), masks.copy()
            edges = _view(completed.endpoints, c_int64, np.int64, (count, 2)).copy()
            endpoint_count = int(completed.endpoint_count)
            exact_done = computed
        else:
            uncertain = _view(view.ambiguous, c_uint32, np.uint32, (view.ambiguous_count, 2))
            axes = _view(view.ambiguous_axis, c_uint8, np.uint8, (view.ambiguous_count,))
            extra = self._exact(triangles, uncertain, axes)
            if extra is not None:
                pair, world, masks = (np.concatenate((x, y)) for x, y in zip((pair, world, masks), extra, strict=True))
            exact_done = perf_counter()
            order = np.lexsort((pair[:, 1], pair[:, 0]))
            pair, world, masks = pair[order], world[order], masks[order]
            edges = np.empty((len(pair), 2), dtype=np.int64)
            endpoint_count = self.topology(len(pair), len(triangles), vertices.ctypes.data,
                                           pair.ctypes.data, masks.ctypes.data, edges.ctypes.data)
        if endpoint_count < 0:
            raise RuntimeError('Native integer intersection topology failed')
        pair_stats = dict(backend='cpp_parallel_lbvh', completed=True, candidate_pairs=int(view.candidates),
                          leaf_pair_tests=int(view.leaf_tests), node_pair_visits=int(view.nodes))
        timing = dict(input_seconds=built-started, exact_seconds=exact_done-computed,
                      topology_seconds=perf_counter()-exact_done+completed.topology_seconds,
                      native_exact_worker_seconds=completed.exact_worker_seconds)
        timing[native_timing] = max(0., computed-built-completed.topology_seconds)
        elapsed = perf_counter()-started
        return dict(world=world, pair=pair, simplex_masks=masks, supports=tags[pair].astype(np.float32),
                    references=references[pair], edges=edges, triangles=triangles, triangle_references=references,
                    stats=dict(seconds=elapsed, wall_seconds=elapsed, triangles=len(triangles),
                               aabb_candidates=int(view.candidates), narrow_input_pairs=int(view.candidates),
                               exact_boundary_fallbacks=int(view.ambiguous_count), pair_stats=pair_stats,
                               native_exact_world={key: int(value) for key, value in zip(_EXACT_BUCKETS, completed.exact)},
                               native_topology_published=bool(completed.topology_ready),
                               segments=len(world), topology_endpoints=endpoint_count, timing=timing,
                               candidate_complete=True, numeric='finite-f64 transverse segment preview',
                               point_policy='suppress', coplanar_policy='suppress',
                               full_edge_contact_policy='suppress', exact_backend_equivalent=False))

    def capture_steps(self, meshes, *, backend='auto', worker_python=None, cooperative=False):
        if backend not in ('auto', 'cpu', 'native'):
            raise ValueError('The prototype accepts CPU world intersections only')
        meshes = tuple(meshes)
        handle = self.create()
        if not handle:
            raise MemoryError('Cannot allocate native intersection job')
        try:
            yield dict(phase='prepared', candidates=0, segments=0)
            if worker_python is None and not cooperative:
                return self._capture(meshes, handle)
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix='toon-core-world') as pool:
                future = pool.submit(self._capture, meshes, handle)
                try:
                    while not future.done():
                        yield dict(phase='intersections', candidates=0, segments=0)
                    return future.result()
                finally:
                    self.cancel(handle)
        finally:
            self.close(handle)

    def capture(self, meshes, *, backend='auto'):
        steps = self.capture_steps(meshes, backend=backend)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value


def _replace(owner, name, value, scope):
    if scope is None:  # Standalone CPU controls own their private module tree.
        setattr(owner, name, value)
    else:
        scope.enter_context(patch.object(owner, name, value))


def _use_shared_object_dll(pencil, dll, scope=None):
    intervals = pencil('_object_core.native_intervals')
    projected = pencil('_object_core.compact_projected')
    if _bind(dll, 'native_intervals_abi', c_uint32)() != 1 or _bind(dll, 'compact_projected_abi', c_uint32)() != 1:
        raise RuntimeError('Unexpected Object filter ABI in toon_outline_core.dll')
    integer, pointer, scalar = c_int64, c_void_p, c_double
    _bind(dll, 'clip_pairs', c_int, *([integer]*3 + [pointer]*8 + [scalar]*2 + [pointer]*3))
    _bind(dll, 'merge_edges', c_int, *([integer]*2 + [pointer]*5 + [integer]*3 + [pointer]*5))
    _bind(dll, 'clip_back_edges', c_int, *([integer]*3 + [pointer]*11))
    _bind(dll, 'certify_visible_domains', c_int, *([integer]*5 + [pointer]*17))
    _bind(dll, 'compact_hidden', c_int, *([integer]*6 + [pointer]*20))
    _bind(dll, 'compact_projected_object', integer,
          *([integer]*6 + [scalar]*2 + [pointer]*11 + [projected._CHECKPOINT]))
    _bind(dll, 'compact_grid_csr', integer, *([integer]*4 + [pointer]*8 + [projected._CHECKPOINT]))
    dll.projected_grid_available = pencil('_object_core.native_grid').bind_grid_api(dll)
    if not dll.projected_grid_available:
        raise RuntimeError('Missing Object CSR query exports in toon_outline_core.dll')
    def library():
        return dll

    _replace(intervals, '_load_library', library, scope)
    _replace(projected, 'library', library, scope)
    support = pencil('_object_core.source_support')
    _replace(support, 'library', library, scope)
    if scope is None:
        support._operation.cache_clear()
    else:
        _replace(support, '_operation', lru_cache(maxsize=1)(support._operation.__wrapped__), scope)


def _project_objects(pencil, dll, threads, scope=None):
    adapter = pencil('object_adapter')
    baseline = adapter._perspective_prepared
    project = _bind(dll, 'toon_object_projection', c_int, POINTER(_ObjectProjection), c_uint64,
                    c_void_p, c_void_p, c_double, c_uint32)
    timings = local()

    def prepare(meshes, view, mvp, width, height, domain_keys, checkpoint=None, *, parent_rows=None):
        if parent_rows is not None or not meshes:
            return baseline(meshes, view, mvp, width, height, domain_keys, checkpoint, parent_rows=parent_rows)
        parameters = adapter._perspective_parameters(view, mvp)
        minimum = float(parameters['w_near'])
        mvp = np.ascontiguousarray(mvp, dtype=np.float64)
        camera_origin = parameters['camera_origin']
        rows = (_ObjectProjection * len(meshes))()
        storage = []
        for index, mesh in enumerate(meshes):
            if checkpoint is not None:
                checkpoint()
            xyz = np.ascontiguousarray(mesh['vertices'], dtype=np.float64)
            triangles = np.ascontiguousarray(mesh['triangles'], dtype=np.int64)
            starts = np.ascontiguousarray(mesh['face_start'], dtype=np.int64)
            loops = np.ascontiguousarray(mesh['loop_vertex'], dtype=np.int64)
            normals = np.ascontiguousarray(mesh['normals'], dtype=np.float64)
            if (xyz.shape != (len(xyz), 3) or triangles.shape != (len(triangles), 3)
                    or starts.ndim != 1 or loops.ndim != 1 or normals.shape != (len(starts), 3)):
                return baseline(meshes, view, mvp, width, height, domain_keys, checkpoint)
            clips = np.empty((len(xyz), 4), np.float64)
            projected = np.empty((len(xyz), 3), np.float64)
            triangle_facing = np.empty((len(triangles), 3), np.float64)
            face_facing = np.empty((len(starts), 3), np.float64)
            valid = np.empty(len(triangles), np.bool_)
            columns = xyz, triangles, starts, loops, normals, clips, projected, triangle_facing, face_facing, valid
            storage.append(columns)
            rows[index] = _ObjectProjection(*(column.ctypes.data for column in columns),
                                           len(xyz), len(triangles), len(starts), len(loops))
        started = perf_counter()
        status = project(rows, len(rows), mvp.ctypes.data, camera_origin.ctypes.data, minimum, threads)
        projected_at = perf_counter()
        if status:
            return baseline(meshes, view, mvp, width, height, domain_keys, checkpoint)
        prepared, clips = [], []
        for index, (mesh, columns) in enumerate(zip(meshes, storage, strict=True)):
            if checkpoint is not None:
                checkpoint()
            _, triangles, _, _, _, clip, positions, facing, face_normals, valid = columns
            topology = adapter._triangle_edge_topology(len(positions), triangles)
            topology.update(normals=facing, valid=valid, zero_area_triangle_ids=np.flatnonzero(~valid).tolist())
            synthetic = dict(mesh, vertices=positions)
            prepared.append(adapter._prepared(synthetic, index, topology=topology, world_face_normals=face_normals,
                                             outline_group=domain_keys[index]))
            clips.append(clip)
        # The existing depth clipper, source identity and coverage certification
        # remain authoritative, including exact near/far triangle splits.
        prepared_at = perf_counter()
        index_objects = adapter._perspective_index_objects(meshes, prepared, parameters, minimum, mvp,
                                                          checkpoint, indexed=True, clips=clips)
        values = getattr(timings, 'values', None)
        if values is not None:
            for key, delta in (('object_native_projection_seconds', projected_at-started),
                               ('object_python_geometry_seconds', prepared_at-projected_at),
                               ('object_occluder_input_seconds', perf_counter()-prepared_at)):
                values[key] = values.get(key, 0.) + delta
        camera = dict(kind='ORTHO', world=np.eye(4), projection=np.eye(4), width=width, height=height,
                      margin_px=0, clip_start=0., clip_end=3.)
        return prepared, camera, parameters, minimum, index_objects

    _replace(adapter, '_perspective_prepared', prepare, scope)
    return timings


def install(pencil, dll, scope, *, threads=12):
    """Keep geometry functions and cached native operations inside the caller's scope."""
    if not isinstance(dll, CDLL):
        dll = CDLL(str(Path(dll).resolve(strict=True)), winmode=0x800)
    if not isinstance(threads, int) or not 1 <= threads <= 64:
        raise ValueError('Expected a native worker count between 1 and 64')
    source = pencil('intersection_sources')
    intersection = _Intersections(dll, source, pencil('phase_jobs').PhaseCancelled, threads)
    _replace(source, 'capture_steps', intersection.capture_steps, scope)
    _replace(source, 'capture', intersection.capture, scope)
    _replace(pencil('intersection_strokes'), 'capture', intersection.capture, scope)
    _use_shared_object_dll(pencil, dll, scope)
    projection_timing = _project_objects(pencil, dll, threads, scope)

    owner = pencil('resident_parent.owner')

    def disabled():
        return False

    _replace(owner, 'enabled', disabled, scope)
    _replace(pencil('addon'), '_object_parent_gpu_enabled', disabled, scope)
    view = pencil('object_view')

    def classify_render(payload, checkpoint, parents_ready=None):
        if payload[-1] is not None:
            raise RuntimeError('Prototype received an OpenCL Object owner')
        started = perf_counter()
        timings = projection_timing.values = {}
        try:
            result = view._classify(payload, checkpoint, parents_ready)
        finally:
            del projection_timing.values
        return result, dict(interval_backend='cpp_binary64_filter', parent_backend='cpu',
                            object_wall_seconds=perf_counter()-started, **timings)

    _replace(view, 'classify_render', classify_render, scope)
    return intersection
