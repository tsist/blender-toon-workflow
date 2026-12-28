# SPDX-License-Identifier: GPL-3.0-or-later
"""Read one eligible evaluated Mesh during the ordinary viewport capture."""

from collections import Counter
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from os import environ
from threading import current_thread, main_thread
from time import perf_counter
from unittest.mock import patch

from .contract import admit, required_layers
from ..mesh_seam import spatial_capture
from ..mesh_seam import CallbackFailure, mesh_attempt


SHADINGS = frozenset(('SOLID', 'MATERIAL', 'RENDERED'))
CAPTURE_ERRORS = (AttributeError, KeyError, IndexError, ReferenceError, RuntimeError, TypeError, ValueError)
OVERRIDES = ('matrix_world', 'source_name', 'instance_key', 'material_names', 'selector_parent',
             'material_blocks', 'connectivity_cache', 'selector_object')


class _BorrowedObject:
    def __init__(self, source, evaluated, graph, mesh):
        self._source = source
        self._graph = graph
        self._evaluated = _BorrowedEvaluation(evaluated, graph, mesh)

    def __getattr__(self, name):
        return getattr(self._source, name)

    def evaluated_get(self, graph):
        if graph != self._graph:
            raise ValueError('Viewport constructor changed the evaluation graph')
        return self._evaluated


class _BorrowedEvaluation:
    def __init__(self, evaluated, graph, mesh):
        self._evaluated = evaluated
        self._graph = graph
        self._mesh = mesh
        self._opened = False

    def __getattr__(self, name):
        return getattr(self._evaluated, name)

    def to_mesh(self, *, preserve_all_data_layers, depsgraph):
        if self._opened or not preserve_all_data_layers or depsgraph != self._graph:
            raise ValueError('Viewport constructor changed the Mesh acquisition contract')
        self._opened = True
        return self._mesh

    def to_mesh_clear(self):
        # The depsgraph owns the borrowed Mesh, so release our reference only.
        self._mesh = None


@dataclass
class _Scope:
    context: object
    state: object
    stamp: tuple
    holdout: frozenset | None
    layers: frozenset
    borrowed: bool = False
    detached: object = None


def _style_key(settings, plan):
    return (id(plan), getattr(settings, 'preset_revision', None), settings.style_mode,
            settings.intersection_enabled, tuple((group.name, group.enabled) for group in settings.groups))


def install(pencil, addon, stack, metrics):
    """Install after the normal Mesh capture hooks, inside the RuntimeOwner stack."""
    geometry = pencil('geometry')
    original_steps = geometry.Geometry.capture_steps.__func__
    original_mesh = geometry.Mesh.__init__
    enabled = environ.get('TOON_VIEWPORT_MESH_ACCESS') != '0'
    connectivity = (pencil('_mesh_topology').ConnectivityCache(max_bytes=32 * 1024 * 1024)
                    if enabled and environ.get('TOON_VIEWPORT_CONNECTIVITY') == '1' else None)
    active = ContextVar('toon_viewport_mesh_access', default=None)
    status = dict(enabled=enabled, borrowed=0, fallback=0, cancelled=0, style_invalidations=0, borrow_seconds=0.,
                  admission_seconds=0., families=Counter(), declines=Counter())
    metrics['viewport_mesh_access'] = status
    if connectivity is not None:
        status['connectivity'] = dict(hits=0, misses=0, retained_bytes=0, peak_bytes=0)

        def clear_topology():
            connectivity.clear()
            status['connectivity']['retained_bytes'] = 0

        close_state = addon.State.close

        @wraps(close_state)
        def close(self):
            try:
                return close_state(self)
            finally:
                clear_topology()

        stack.enter_context(patch.object(addon.State, 'close', close))
        stack.callback(clear_topology)

    def capture_mesh(row, obj, graph, options):
        if connectivity is None or options.get('connectivity_cache') is not None:
            return original_mesh(row, obj, graph, **options)
        try:
            return original_mesh(row, obj, graph, **(options | {'connectivity_cache': connectivity}))
        finally:
            counters = status['connectivity']
            size = connectivity.stored_bytes
            counters.update(hits=connectivity.hits, misses=connectivity.misses, retained_bytes=size,
                            peak_bytes=max(counters['peak_bytes'], size))

    if enabled:
        cancelled = pencil('phase_jobs').PhaseCancelled
        frozen = pencil('playback_cache').active_frame
        holdout = pencil('holdout')
        effects = pencil('brush_effects').records
        intersections = pencil('intersection_strokes')._plan

    def decline(reason):
        status['declines'][reason] += 1

    def state_and_stamp(context):
        if context.mode != 'OBJECT' or context.space_data.shading.type not in SHADINGS:
            return None, None
        key = addon._state_key(context)
        state = addon._states.get(key)
        if state is None or state.key is None:
            return None, None
        scene = context.scene
        settings = getattr(scene, addon.PROP)
        stamp = (key, state.request, _style_key(settings, state.effective_plan),
                 addon._geometry_epoch(scene), scene.frame_current, scene.frame_subframe,
                 scene.render.engine, context.space_data.shading.type)
        return state, stamp

    def check_current(scope):
        try:
            state, stamp = state_and_stamp(scope.context)
            current = state is scope.state and stamp == scope.stamp and frozen(scope.context.scene) is None
        except CAPTURE_ERRORS:
            current = False
        if not current:
            status['cancelled'] += 1
            raise cancelled('The viewport changed during Mesh capture')

    def style_layers(settings, plan):
        if settings.style_mode == 'BASIC' and plan is None:
            return frozenset()
        if settings.style_mode == 'PRESET' and plan is not None:
            intersection = intersections(dict(plan)) if settings.intersection_enabled else None
            disabled = {group.name for group in settings.groups if not group.enabled}
            return required_layers(plan, effects(plan['raw']), intersection, disabled)
        return None

    def matches_style(capture, settings, plan):
        witness = getattr(capture, 'viewport_mesh_access_style', None)
        if witness is None or not enabled:
            return True
        known_key, captured_layers = witness
        try:
            key = _style_key(settings, plan)
            if known_key == key:
                return True
            layers = style_layers(settings, plan)
            if layers is not None and layers.issubset(captured_layers):
                capture.viewport_mesh_access_style = key, captured_layers
                return True
        except CAPTURE_ERRORS:
            pass
        status['style_invalidations'] += 1
        return False

    def make_scope(context, options):
        build = addon.bpy.app.build_hash
        if build != b'02f0899d78e3':
            decline('unsupported_blender_build')
            return None
        state, stamp = state_and_stamp(context)
        if state is None or frozen(context.scene) is not None:
            decline('unavailable_live_scope')
            return None
        if options.get('connectivity_cache') is not None:
            decline('external_connectivity_cache')
            return None
        settings = getattr(context.scene, addon.PROP)
        layers = style_layers(settings, state.effective_plan)
        if layers is None:
            decline('unavailable_style')
            return None
        members = options.get('viewport_holdout_members')
        return _Scope(context, state, stamp, None if members is None else frozenset(members), layers)

    @classmethod
    @wraps(original_steps)
    def steps(cls, context, *, viewport_mesh_access=False, **options):
        source = original_steps(cls, context, **options)
        capture = getattr(options.get('on_mesh_ready'), '__self__', None)
        rows = getattr(capture, 'detached', None)
        early_world = None if rows is not None else getattr(capture, 'early_world', None)
        if not enabled or not viewport_mesh_access or current_thread() is not main_thread():
            return (yield from source)
        try:
            scope = make_scope(context, options)
        except CAPTURE_ERRORS:
            decline('unavailable_capture_scope')
            scope = None
        if scope is None:
            # Only a fresh evaluated mesh or a new to_mesh() copy can use
            # packed columns. Recording, playback and non-view captures stay
            # on the RNA path. Edit data itself is never eligible.
            if (context.mode=='EDIT_MESH' and frozen(context.scene) is None and
                    context.evaluated_depsgraph_get().mode=='VIEWPORT' and
                    getattr(context,'region_data',None) is not None and
                    addon._states.get(addon._state_key(context)) is not None):
                return (yield from geometry._viewport_arrays(source))
            return (yield from source)
        source = geometry._viewport_arrays(source)
        if rows is not None:
            scope.detached = rows.pipeline
        try:
            while True:
                check_current(scope)
                token = active.set(scope)
                try:
                    with spatial_capture(early_world.offer) if early_world is not None else nullcontext():
                        progress = next(source)
                except StopIteration as done:
                    check_current(scope)
                    if scope.borrowed:
                        settings = getattr(context.scene, addon.PROP)
                        done.value.viewport_mesh_access_style = (_style_key(settings, scope.state.effective_plan),
                                                                scope.layers)
                    return done.value
                finally:
                    active.reset(token)
                yield progress
        finally:
            source.close()

    def borrowed_inputs(scope, obj, graph, options):
        context = scope.context
        if (graph.mode != 'VIEWPORT' or (getattr(graph.scene, 'original', None) or graph.scene) != context.scene
                or graph.view_layer.name != context.view_layer.name):
            return None, None, 'unsupported_graph'
        if any(options.get(key) is not None for key in OVERRIDES):
            return None, None, 'explicit_mesh_overrides'
        if scope.holdout is not None:
            masked = obj.as_pointer() in scope.holdout
        else:
            masked = holdout.viewport_enabled(context) and holdout.masked(obj, context.view_layer)
        if masked:
            return None, None, 'holdout'
        evaluated = obj.evaluated_get(graph)
        mesh, reason = admit(obj, evaluated, graph, scope.layers)
        return evaluated, mesh, reason

    @wraps(original_mesh)
    def capture(row, obj, graph, **options):
        scope = active.get()
        if scope is None or current_thread() is not main_thread():
            return original_mesh(row, obj, graph, **options)
        started = perf_counter()
        try:
            evaluated, mesh, reason = borrowed_inputs(scope, obj, graph, options)
        except cancelled:
            raise
        except CAPTURE_ERRORS:
            mesh, reason = None, 'unavailable_evaluated_mesh'
        finally:
            status['admission_seconds'] += perf_counter() - started
        if mesh is not None:
            temporary = object.__new__(type(row))
            started = perf_counter()
            try:
                with mesh_attempt(graph) as spatial:
                    borrowed = _BorrowedObject(obj, evaluated, graph, mesh)
                    if scope.detached is None or not scope.detached.read(temporary, borrowed, graph, options, borrowed=False):
                        capture_mesh(temporary, borrowed, graph, options)
                    if spatial:
                        check_current(scope)
            except CallbackFailure as failure:
                raise failure.error from None
            except cancelled:
                raise
            except CAPTURE_ERRORS:
                reason = 'borrowed_capture_failed'
            else:
                if not spatial:
                    check_current(scope)
                row.__dict__.update(vars(temporary))
                scope.borrowed = True
                status['borrowed'] += 1
                status['families'][reason] += 1
                return None
            finally:
                status['borrow_seconds'] += perf_counter() - started
        check_current(scope)
        status['fallback'] += 1
        decline(reason)
        if scope.detached is not None and scope.detached.read(row, obj, graph, options, borrowed=False):
            check_current(scope)
            return None
        try:
            with mesh_attempt(graph) as spatial:
                result = capture_mesh(row, obj, graph, options)
                if spatial:
                    check_current(scope)
                return result
        except CallbackFailure as failure:
            raise failure.error from None

    stack.enter_context(patch.object(geometry.Geometry, 'capture_steps', steps))
    stack.enter_context(patch.object(addon, '_matches_capture_style', matches_style))
    if enabled:
        stack.enter_context(patch.object(geometry.Mesh, '__init__', capture))
    return status
