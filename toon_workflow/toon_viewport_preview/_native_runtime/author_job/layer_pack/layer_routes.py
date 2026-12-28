# SPDX-License-Identifier: GPL-3.0-or-later
"""Make one native owner decision available to both phase and the paint stream."""

from contextlib import closing, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from inspect import signature
from threading import Lock
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


_GROUP_FIELDS = ('id', 'priority', 'object_ids', 'material_names', 'brush_slots', 'visible_enabled',
                 'hidden_enabled', 'silhouette_enabled', 'marked_enabled', 'smoothing_enabled',
                 'object_partition', 'selection', 'wire_sources', 'edge_sources')
_MESH_FIELDS = ('raw_kinds', 'counts', 'faces0', 'faces1', 'facing', 'virtual_edges')
_PARENT_FIELDS = {'object_parent', 'object_open'}
_MAX_ROUTES = 160
_MAX_RETAINED_ROWS = 262_144
_MAX_RETAINED_MESH_BYTES = 64 * 1024 ** 2


def plain(value):
    if isinstance(value, dict):
        return tuple((key, plain(value[key])) for key in sorted(value))
    if type(value) in (tuple, list):
        return tuple(plain(item) for item in value)
    if type(value) in (str, int, bool, float, type(None)):
        return value
    raise TypeError('No stable rule identity for this route field')


def _group_fields(group, cache):
    if cache is not None:
        item=cache.get(id(group))
        if item is not None and item[0] is group:
            return item[1]
    row=(tuple(plain(group.get(field)) for field in _GROUP_FIELDS),tuple(sorted(group['brushes'])))
    if cache is not None and len(cache)<128:
        cache[id(group)]=(group,row)
    return row


def rule_stamp(groups, actuals, runtime, kwargs, *, cache=None):
    try:
        return (tuple((*_group_fields(group, cache),
                       tuple(actuals[(group['id'], slot)] for slot in group['brush_slots']),
                       runtime.get(group['id'], True)) for group in groups),
                tuple(kwargs.get('source_categories', ('selected', 'smoothing'))), kwargs.get('include_open', True),
                kwargs.get('visibility', 'BOTH'))
    except (TypeError, KeyError):
        return None


def view_stamp(view, mvp, width, height, perspective, scale):
    return (np.asarray(view, np.float64).tobytes(), np.asarray(mvp, np.float64).tobytes(),
            width, height, bool(perspective), float(scale))


def equal_array(left, right):
    if left is right:
        return True
    if type(left) is not np.ndarray or type(right) is not np.ndarray or left.shape != right.shape:
        return False
    if left.dtype == right.dtype and left.strides == right.strides and left.ctypes.data == right.ctypes.data:
        return True
    if left.strides == right.strides == (0,) and len(left):
        return bool(left[0] == right[0])
    return np.array_equal(left, right)


def array_signature(array):
    if array is None:
        return None
    return array.ctypes.data, array.shape, array.strides, array.dtype.str


def requires_parent_masks(groups):
    return any(group.get('object_partition') or any(
        route.get('category') == 'object' and route.get('enabled') is True
        for route in group['edge_sources']['routes']) for group in groups)


@dataclass(slots=True)
class Route:
    mesh: object
    selections: tuple


class LayerJob:
    """Bounded private output for one evaluated pose and camera."""

    def __init__(self, payload, backend):
        f = payload['frame']
        self.camera = view_stamp(f['view'], f['mvp'], f['width'], f['height'], f['perspective'], payload['pixel_scale'])
        self.routes = {}
        self.rules = {}
        self.native = backend
        self.retained = 0
        self.input_bytes = 0
        self.input_meshes = set()
        self.paint_owner = Lock()
        self.disabled_names = set()
        counts = {}
        for row in payload['meshes']:
            name = row['name']
            counts[name] = counts.get(name, 0) + 1
        self.disabled_names.update(name for name, count in counts.items() if count != 1)

    def offer(self, key, mesh, selected):
        if len(self.routes) >= _MAX_ROUTES or selected is None or key in self.routes:
            return
        rows = sum(len(selection.ids) for selection in selected.selections)
        if self.retained + rows > _MAX_RETAINED_ROWS:
            return
        mesh_id = id(mesh)
        if mesh_id not in self.input_meshes:
            meta = mesh.selector_meta
            values = (*(getattr(mesh, key) for key in _MESH_FIELDS), mesh.face_material_names,
                      *(mesh.predicates or {}).values(), meta['materials'] if meta is not None else None)
            inputs = {id(value): value for value in values if isinstance(value, np.ndarray)}
            needed = sum(value.itemsize if value.strides == (0,) else value.nbytes for value in inputs.values())
            if self.input_bytes + needed > _MAX_RETAINED_MESH_BYTES:
                return
            self.input_bytes += needed
            self.input_meshes.add(mesh_id)
        for entry in selected.selections:
            for column in (entry.ids, entry.sides, entry.source_kinds, entry.category_bits):
                column.flags.writeable = False
        self.routes[key] = Route(mesh, selected.selections)
        self.retained += rows

    def retire(self):
        self.routes.clear()
        self.rules.clear()
        self.input_meshes.clear()
        self.input_bytes = 0
        self.retained = 0


class Paint:
    def __init__(self, job):
        self.job = job
        self.checked = {}
        self.proven = {}
        self.rules = {}

    def matches(self, left, right, use_plain_materials, use_parent_masks):
        identity = (id(left), id(right), use_plain_materials, use_parent_masks)
        # Repeated immutable inputs can skip signature reconstruction only
        # after this exact pair passed the ordinary checks in this job.
        if identity in self.proven:
            return True
        if left.name != right.name or left.original_edge_count != right.original_edge_count:
            return False
        a, b = left.selector_meta, right.selector_meta
        if (a is None) != (b is None):
            return False
        if a is not None and (tuple(a['objects']) != tuple(b['objects']) or tuple(a['collections']) != tuple(b['collections'])):
            return False
        left_pred, right_pred = left.predicates or {}, right.predicates or {}
        optional = set() if use_parent_masks else _PARENT_FIELDS
        keys = left_pred.keys() - optional
        if keys != right_pred.keys() - optional:
            return False
        names = sorted(keys)
        first = tuple(getattr(left, name) for name in _MESH_FIELDS) + tuple(left_pred[name] for name in names)
        second = tuple(getattr(right, name) for name in _MESH_FIELDS) + tuple(right_pred[name] for name in names)
        if use_plain_materials:
            first += (left.face_material_names,)
            second += (right.face_material_names,)
        if a is not None:
            first += (a['materials'],)
            second += (b['materials'],)
        attempt = (id(left), use_plain_materials, use_parent_masks, tuple(array_signature(value) for value in second))
        if attempt in self.checked:
            return self.checked[attempt][0]
        same = all(equal_array(x, y) for x, y in zip(first, second, strict=True))
        # Keep the painter's views alive until publication, preventing later Line
        # storage from reusing an address that already passed this check.
        self.checked[attempt] = same, second
        if same:
            self.proven[identity] = left, right
        return same


def install(pencil, stack, metrics):
    """Use the already-bound unified DLL. Install after native/style hooks."""
    chain = pencil('chain_compute')
    strokes = pencil('strokes')
    router = pencil('source_routes')
    native = pencil('native_routed')
    phase_base, paint_base, route_base = chain.compute_snapshot, strokes.build_layers_steps, router.select_plan
    active = ContextVar('author_layer_job', default=None)
    paint_signature = signature(paint_base)
    metrics.update(layer_routes_native_producers=0, layer_routes_reused=0, layer_routes_rows_reused=0,
                   layer_routes_mismatch=0, layer_routes_producer_extra_seconds=0., layer_routes_reuse_seconds=0.,
                   layer_routes_input_bytes_peak=0, layer_routes_jobs_retired=0)

    def phase(payload, checkpoint, *, _pose=None):
        if _pose is not None or not payload['meshes']:
            return phase_base(payload, checkpoint, _pose=_pose)
        backend = native.create()
        if not backend:
            return phase_base(payload, checkpoint, _pose=_pose)
        job = LayerJob(payload, backend)
        token = active.set(job)
        try:
            binder = getattr(router.select_routes, '__self__', None)
            prepared = getattr(binder, 'prepared_inputs', None)
            capture = payload.get('capture_id')
            dedicated = (prepared is not None and payload['frame'].get('perspective') is False
                         and type(capture) is str and capture.startswith('viewport-phase:'))
            with prepared.phase_scope() if dedicated else nullcontext():
                ready = phase_base(payload, checkpoint, _pose=_pose)
        finally:
            active.reset(token)
            job.native = None
        if job.routes:
            ready['_author_layer_job'] = job
            metrics['layer_routes_input_bytes_peak'] = max(metrics['layer_routes_input_bytes_peak'], job.input_bytes)
        return ready

    def retire(phase_input, job):
        if phase_input.get('_author_layer_job') is job:
            phase_input.pop('_author_layer_job')
        job.retire()
        metrics['layer_routes_jobs_retired'] += 1

    def prepare(*args, **kwargs):
        # Recursive construction of the independent Lines shares one invocation
        # context. No thread-local state remains set while Blender handles yields.
        if isinstance(active.get(), Paint):
            return (yield from paint_base(*args, **kwargs))
        bound = paint_signature.bind(*args, **kwargs)
        phase_input = bound.arguments.get('chain_phase')
        job = phase_input.get('_author_layer_job') if isinstance(phase_input, dict) else None
        view = tuple(bound.arguments[key] for key in ('view', 'projection', 'width', 'height', 'perspective', 'scale'))
        if not isinstance(job, LayerJob) or not job.paint_owner.acquire(blocking=False):
            return (yield from paint_base(*args, **kwargs))
        try:
            if not job.routes or job.camera != view_stamp(*view):
                retire(phase_input, job)
                return (yield from paint_base(*args, **kwargs))
            painting = Paint(job)
            try:
                with closing(paint_base(*args, **kwargs)) as steps:
                    while True:
                        token = active.set(painting)
                        try:
                            progress = next(steps)
                        except StopIteration as done:
                            return done.value
                        finally:
                            active.reset(token)
                        yield progress
            finally:
                retire(phase_input, job)
        finally:
            job.paint_owner.release()

    def select(mesh, groups, actuals, runtime, **kwargs):
        context = active.get()
        if context is None or not groups or not all((row.get('edge_sources') or {}).get('enabled') for row in groups):
            return route_base(mesh, groups, actuals, runtime, **kwargs)
        checked = perf_counter()
        # Two separate, short-lived owners: one for the immutable phase
        # input, another for this paint pass. All enabled-state, brush
        # mappings, clip and visibility options are read for every route.
        from ...._object_core.analytic_visibility import _live_projection
        stamp = rule_stamp(groups, actuals, runtime, kwargs,
                           cache=context.rules if _live_projection.get() else None)
        job = context.job if isinstance(context, Paint) else context
        key = mesh.name, stamp
        if stamp is None or mesh.name in job.disabled_names:
            return route_base(mesh, groups, actuals, runtime, **kwargs)
        if isinstance(context, LayerJob):
            # The same unified module used by the historical paint path produces
            # the only decision. The boundary verifier consumes its flags and ids.
            metrics['layer_routes_producer_extra_seconds'] += perf_counter() - checked
            selected = route_base(mesh, groups, actuals, runtime, **(kwargs | {'_route_selector': job.native.route}))
            job.offer(key, mesh, selected)
            metrics['layer_routes_native_producers'] += 1
            return selected
        cached = job.routes.get(key)
        try:
            matched = cached is not None and context.matches(cached.mesh, mesh,
                any(row.get('selection') is None for row in groups), requires_parent_masks(groups))
        except (AttributeError, TypeError, ValueError):
            matched = False
        if matched:
            metrics['layer_routes_reused'] += 1
            metrics['layer_routes_rows_reused'] += sum(len(item.ids) for item in cached.selections)
            metrics['layer_routes_reuse_seconds'] += perf_counter() - checked
            return SimpleNamespace(selections=cached.selections)
        metrics['layer_routes_mismatch'] += 1
        metrics['layer_routes_reuse_seconds'] += perf_counter() - checked
        return route_base(mesh, groups, actuals, runtime, **kwargs)

    stack.enter_context(patch.object(chain, 'compute_snapshot', phase))
    stack.enter_context(patch.object(strokes, 'build_layers_steps', prepare))
    stack.enter_context(patch.object(pencil('style_job'), 'build_layers_steps', prepare))
    stack.enter_context(patch.object(router, 'select_plan', select))
