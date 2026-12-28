# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare and retain only the current phase job's immutable source columns."""

import ast
from contextvars import ContextVar
from contextlib import nullcontext
from dataclasses import dataclass, field
from os import environ
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ...author_job.layer_pack.layer_routes import rule_stamp


_job = ContextVar('toon_frame_source_inputs', default=None)
_numeric = ContextVar('toon_frame_source_numeric_collector', default=False)
ROUTE_BYTES = 12 * 1024**2
PROJECTION_BYTES = 16 * 1024**2


def readonly(*arrays):
    for array in arrays:
        array.flags.writeable = False


def unique_bytes(arrays):
    retained = {}
    for array in arrays:
        while isinstance(array.base, np.ndarray):
            array = array.base
        retained[id(array)] = array
    return sum(array.nbytes for array in retained.values())


@dataclass(slots=True)
class FrameSources:
    metrics: dict
    prepared_routes: object = None
    route_inputs: object = None
    capture: object = None
    frame: tuple | None = None
    author: tuple | None = None
    owner_routes: dict = field(default_factory=dict)
    projections: dict = field(default_factory=dict)
    route_bytes: int = 0
    projection_bytes: int = 0

    def bind(self, pose, frame, groups, actuals, runtime, options):
        stamp = (frame['view'].tobytes(), frame['mvp'].tobytes(), frame['width'], frame['height'], frame['perspective'],
                 tuple(np.geterr().items()))
        capture = pose['rows']
        if self.capture is not capture or self.frame != stamp:
            self.capture, self.frame = capture, stamp
            if self.prepared_routes is not None:
                self.route_inputs = self.prepared_routes.detached_state()
            self.author = None
            self.owner_routes.clear()
            self.projections.clear()
            self.route_bytes = self.projection_bytes = 0
        author = rule_stamp(groups, actuals or {}, runtime, options)
        if author != self.author:
            self.author = author
            self.owner_routes.clear()
            self.route_bytes = 0

    def route(self, mesh_tag, prepare, select):
        if self.author is not None and mesh_tag in self.owner_routes:
            self.metrics['phase_source_route_reuses'] += 1
            return self.owner_routes[mesh_tag]
        started = perf_counter()
        result = select(prepare())
        self.metrics['phase_source_route_wall_seconds'] += perf_counter()-started
        self.metrics['phase_source_route_builds'] += 1
        if self.author is None:
            return result
        arrays = [result.kind_gate, result.owner, result.sides] if hasattr(result, 'kind_gate') else []
        if result is not None:
            for item in result.selections:
                arrays.extend((item.ids, item.sides, item.source_kinds, item.category_bits))
        added = unique_bytes(arrays)
        if self.route_bytes + added <= ROUTE_BYTES:
            readonly(*arrays)
            self.owner_routes[mesh_tag] = result
            self.route_bytes += added
            self.peak()
        return result

    def project(self, mesh, ids, frame, location, profile, operation):
        # The identity is scoped to an exactly validated pose and camera. Keep
        # physical edge order, signed zero, and the original positive-w gate.
        signature = (mesh['mesh_index'], profile, ids.dtype.str, ids.tobytes())
        cached = self.projections.get(signature)
        if cached is not None:
            self.metrics['phase_source_projection_reuses'] += 1
            self.metrics['phase_source_projection_reused_rows'] += len(ids)
            return cached
        started = perf_counter()
        from .... import tape
        result = tape.project(mesh,ids,frame,profile)
        if result is None:
            pairs = np.asarray(mesh['edges'][ids], dtype=np.int64)
            world = np.asarray(mesh['vertices'][pairs], dtype=np.float64)
            projected = operation(world, frame['mvp'], frame['width'], frame['height'], location, projection_profile=profile)
            result = pairs, world, *projected
        self.metrics['phase_source_projection_wall_seconds'] += perf_counter()-started
        self.metrics['phase_source_projection_builds'] += 1
        self.metrics['phase_source_projection_rows'] += len(ids)
        added = len(signature[-1]) + unique_bytes(result)
        if self.projection_bytes + added <= PROJECTION_BYTES:
            readonly(*result)
            self.projections[signature] = result
            self.projection_bytes += added
            self.peak()
        return result

    def peak(self):
        self.metrics['phase_source_retained_bytes_peak'] = max(
            self.metrics['phase_source_retained_bytes_peak'], self.route_bytes+self.projection_bytes)


def source_body(module):
    path = Path(module.__file__)
    body = path.read_text(encoding='utf-8')
    entry = next(node for node in ast.parse(body).body
                 if isinstance(node, ast.FunctionDef) and node.name == 'build_boundary_sources')
    return ast.get_source_segment(body, entry)


def edit(text, first, last, replacement):
    if text.count(first) != 1 or text.count(last) != 1:
        raise RuntimeError('Frozen boundary source anchors changed')
    start = text.index(first)
    end = text.index(last, start)
    return text[:start] + replacement + text[end:]


def install(pencil, stack, metrics):
    """Install after phase I/O and frame batching, before LayerJob producer capture."""
    boundary, device = pencil('boundary_sources'), pencil('device_boundary')
    typed, compute = pencil('array_phase'), pencil('chain_compute')
    builder, legacy = boundary.build_boundary_sources, compute.build_boundary_sources
    source_job, original_collect = compute.compute_snapshot, device.collect_domains
    include_sparse = environ.get('TOON_AUDIT_SELECTION_ROWS') == '1'
    reuse_route_inputs = environ.get('TOON_AUDIT_DETACHED_ROUTE_INPUTS') == '1'
    sparse = nullcontext
    if include_sparse:
        from ...author_job.native_route_job import selected_routes
        sparse = selected_routes
    metrics.update(phase_source_route_reuses=0, phase_source_route_builds=0, phase_source_route_wall_seconds=0.,
                   phase_source_projection_builds=0, phase_source_projection_reuses=0, phase_source_projection_rows=0,
                   phase_source_projection_reused_rows=0, phase_source_projection_wall_seconds=0.,
                   phase_source_auxiliary_rows_skipped=0, phase_source_retained_bytes_peak=0)

    def begin(pose, frame, groups, actuals, settings, runtime_settings):
        active = _job.get()
        if pose is None or active is None:
            raise RuntimeError('Prepared phase inputs require the current detached pose')
        runtime = {gid: control['enabled'] for gid, control in runtime_settings['groups'].items()}
        options = dict(source_categories=settings['source_categories'], include_open=settings['include_open'],
                       visibility=runtime_settings['visibility'])
        active.bind(pose, frame, groups, actuals, runtime, options)
        return active, runtime, options

    def route(prepared, mesh, frame, pose, groups, actuals, numeric_only):
        frame_inputs, runtime, options = prepared
        sparse_only = include_sparse and numeric_only
        def select(columns):
            if not sparse_only or frame_inputs.route_inputs is None:
                return boundary.source_routes.select_plan(columns, groups, actuals, runtime, **options)
            with frame_inputs.prepared_routes.detached_mesh_scope(frame_inputs.route_inputs, columns):
                return boundary.source_routes.select_plan(columns, groups, actuals, runtime, **options)

        with sparse() if sparse_only else nullcontext():
            return frame_inputs.route((mesh['mesh_index'], sparse_only),
                lambda: boundary._phase_io_route_mesh(mesh, frame, pose), select)

    def project(prepared, mesh, ids, frame, location, profile):
        return prepared[0].project(mesh, ids, frame, location, profile, boundary._project_strict)

    def count_skip(ids):
        metrics['phase_source_auxiliary_rows_skipped'] += len(ids)

    def rewrite():
        text = source_body(boundary)
        route_loop = '    for mesh in mesh_rows:\n        checkpoint()\n        routed = None\n        if wire_active:\n'
        text = edit(text, route_loop, '            kind_gate = np.array', '''    _prepared_sources = _frame_source_begin(_captured_rows, frame, groups, route_actuals, plan_settings, runtime_settings)
    numeric_only = _collect_device is not None and _frame_source_numeric() and not legacy_computed
    for mesh in mesh_rows:
        checkpoint()
        routed = None
        if wire_active:
            routed = _frame_source_route(_prepared_sources, mesh, frame, _captured_rows, groups, route_actuals, numeric_only)
            if routed is not None and not numeric_only:
                kind_gate = routed.kind_gate
                owner, sides = routed.owner, routed.sides
        if routed is None:
''')
        text = edit(text, "                pairs = np.asarray(mesh['edges'][ids], dtype=np.int64)\n",
                    '                supports = np.where(', '''                location = 'mesh_index=%d edge_index=%d group=%s slot=%s' % (
                    mesh['mesh_index'], int(ids[0]), group['id'], slot)
                pairs, world, pixel, clip_w, near_margin, legacy_xy = _frame_source_project(
                    _prepared_sources, mesh, ids, frame, location, projection_profile)
                if numeric_only:
                    for channel in (CHANNELS if selection is None else (selection.channel,)):
                        enabled = (group['visible_enabled'] if channel == 'VISIBLE' else group['hidden_enabled'])
                        if ((selection is None and not enabled)
                                or runtime_settings['visibility'] not in (channel, 'BOTH')):
                            continue
                        _collect_device(mesh, group, actual, slot, channel, ids, pairs, world,
                                        pixel, clip_w, near_margin, None, None, None, None, None, None)
                        _frame_source_count_skip(ids)
                    continue
''')
        scope = {}
        exec(compile(text, '<toon frame boundary source inputs>', 'exec'), vars(boundary), scope)
        return scope['build_boundary_sources']

    for name, fn in (('_frame_source_begin', begin), ('_frame_source_route', route), ('_frame_source_project', project),
                     ('_frame_source_count_skip', count_skip), ('_frame_source_numeric', _numeric.get)):
        stack.enter_context(patch.object(boundary, name, fn, create=True))
    optimized = rewrite()

    def make_builder(baseline):
        def build(**kwargs):
            if _job.get() is None or kwargs.get('_captured_rows') is None:
                return baseline(**kwargs)
            return optimized(**kwargs)
        return build

    def collect(build, source_module, payload, meshes, pose, checkpoint, *, local_ids=False):
        # This local ordinals mode only reads edge/vertex/world/xy/w; painters
        # receive support and corner columns from their actual source router.
        numeric = local_ids and _job.get() is not None
        token = _numeric.set(numeric)

        def checked_build(**kwargs):
            kwargs.setdefault('checkpoint', checkpoint)
            return build(**kwargs)

        try:
            return original_collect(checked_build if numeric else build, source_module, payload, meshes, pose,
                                    checkpoint, local_ids=local_ids)
        finally:
            _numeric.reset(token)

    def run(payload, checkpoint, *, _pose=None):
        if _job.get() is not None:
            return source_job(payload, checkpoint, _pose=_pose)
        prepared = None
        if reuse_route_inputs and include_sparse and payload['frame']['perspective'] is True:
            # Only the outer detached perspective frame can offer private
            # normalized route columns. Runtime calls outside it keep the
            # existing validation and packing behavior.
            binder = getattr(boundary.source_routes.select_routes, '__self__', None)
            prepared = getattr(binder, 'prepared_inputs', None)
        token = _job.set(FrameSources(metrics, prepared_routes=prepared))
        try:
            return source_job(payload, checkpoint, _pose=_pose)
        finally:
            _job.reset(token)

    if not hasattr(boundary, '_phase_io_route_mesh'):
        raise RuntimeError('Phase I/O route capture must be installed first')
    stack.enter_context(patch.object(boundary, 'build_boundary_sources', make_builder(builder)))
    stack.enter_context(patch.object(compute, 'build_boundary_sources', make_builder(legacy)))
    stack.enter_context(patch.object(typed, 'collect_domains', collect))
    stack.enter_context(patch.object(compute, 'compute_snapshot', run))
