# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare authored Line records once inside an evaluated frame request."""

from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import update_wrapper, wraps
from os import environ
from time import perf_counter
from unittest.mock import patch


_current = ContextVar('toon_author_frame_plan', default=None)


class PlanJob:
    def __init__(self, metrics):
        self.metrics = metrics
        self.plan = None
        self.document = None
        self.source = None
        self.records = {}
        self.visibility = None
        self.revision_plan = None

    def borrow(self, plan, compiled):
        """Borrow rule data from a complete, immutable live revision only."""
        self.plan = self.revision_plan = plan
        self.document = plan['raw']
        self.records = dict(brush=compiled.effects, functions=compiled.visibility_rules,
                            batch=None if compiled.batches is None else
                            [(line,list(ids)) for line,ids in compiled.batches])

    def bind(self, plan):
        if self.revision_plan is not None:
            if self.revision_plan is plan:
                return
            self.revision_plan = None
            self.records.clear()
        started = perf_counter()
        document = plan['raw'] if plan is not None else None
        request = document['request'] if document is not None else {}
        # These are the only author inputs used by the cached validation and
        # hierarchy. Brush/selector changes that use other fields still enter
        # the ordinary per-Line style and routing implementations.
        boundary = request.get('boundary', {}).get('groups', ())
        groups = tuple((row['id'], row['priority']) for row in boundary)
        order = request.get('selector_bindings', {}).get('order')
        source = (groups, order, request.get('line_hierarchy'), request.get('brush_effects'),
                  request.get('line_functions'), tuple(row['id'] for row in plan['groups']) if plan else ())
        if self.plan is not plan or self.source != source:
            self.plan, self.document = plan, document
            self.source = deepcopy(source)
            self.records.clear()
            self.metrics['frame_plan_revisions'] += 1
        self.metrics['frame_plan_revision_seconds'] += perf_counter() - started

    def accepts_document(self, document, kind):
        if self.document is None or type(document) is not dict:
            return False
        captured, offered = self.document['request'], document['request']
        return (offered.get(kind) is captured.get(kind)
                and offered.get('boundary') is captured.get('boundary'))

    def cached(self, name, operation, *args):
        if name not in self.records:
            self.records[name] = operation(*args)
            self.metrics[f'frame_plan_{name}_builds'] += 1
        else:
            self.metrics[f'frame_plan_{name}_reuses'] += 1
        return self.records[name]


@contextmanager
def frame_scope(metrics):
    """Own exactly one snapshot/phase/style request, with no persistent cache."""
    token = _current.set(PlanJob(metrics))
    metrics['frame_plan_jobs'] += 1
    try:
        yield _current.get()
    finally:
        _current.reset(token)


class ScopedEntry:
    """Enter one request without replacing the renderer code seen by its probes."""

    def __init__(self, operation, metrics):
        update_wrapper(self, operation)
        self.metrics = metrics

    @property
    def __code__(self):
        return self.__wrapped__.__code__

    def __call__(self, *args, **kwargs):
        with frame_scope(self.metrics):
            return self.__wrapped__(*args, **kwargs)


def install(pencil, stack, metrics, *, entry=None):
    """Install after phase, style and material hooks. Entry is (module, function)."""
    hierarchy, brush, functions, snapshots, strokes, style = (pencil(name) for name in (
        'line_hierarchy', 'brush_effects', 'line_functions', 'chain_snapshot', 'strokes', 'style_job'))
    original_brush, original_functions = brush.records, functions.records
    original_batches, original_groups = hierarchy.batches, hierarchy.active_groups
    original_slice = hierarchy.slice_plan
    original_snapshot = snapshots.snapshot_steps
    original_paint = strokes.build_layers_steps
    original_style = style.build_layers_steps
    original_visibility = functions.visibility_effective
    from .visibility import Visibility

    metrics.update(frame_plan_borrowed_line_slices=0, frame_plan_line_slice_seconds=0.,
                   frame_plan_jobs=0, frame_plan_revisions=0, frame_plan_revision_seconds=0.,
                   frame_plan_brush_builds=0, frame_plan_brush_reuses=0,
                   frame_plan_functions_builds=0, frame_plan_functions_reuses=0,
                   frame_plan_batch_builds=0, frame_plan_batch_reuses=0,
                   frame_plan_group_builds=0, frame_plan_group_reuses=0,
                   frame_plan_occluder_passes=0, frame_plan_visibility_checks=0,
                   frame_plan_visibility_palette_reuses=0, frame_plan_visibility_fallbacks=0)

    def effects(document, actuals=None):
        job = _current.get()
        if job is None or not job.accepts_document(document, 'brush_effects'):
            return original_brush(document, actuals)
        value = job.cached('brush', original_brush, document)
        if actuals is not None and any(actual not in actuals for actual in value):
            return original_brush(document, actuals)
        return value

    def line_functions(document):
        job = _current.get()
        if job is None or not job.accepts_document(document, 'line_functions'):
            return original_functions(document)
        return job.cached('functions', original_functions, document)

    def batches(plan):
        job = _current.get()
        if job is None or job.plan is not plan:
            return original_batches(plan)
        return job.cached('batch', original_batches, plan)

    def slice_plan(plan, ids, *, scale=1.):
        job = _current.get()
        if (job is None or job.plan is not plan or job.visibility is None
                or environ.get('TOON_AUDIT_BORROW_LINE_SLICES') != '1'):
            return original_slice(plan, ids, scale=scale)
        start = perf_counter()
        record = original_slice(plan, ids, scale=scale, _borrow_groups=True)
        metrics['frame_plan_borrowed_line_slices'] += 1
        metrics['frame_plan_line_slice_seconds'] += perf_counter() - start
        return record

    def groups(plan):
        job = _current.get()
        if job is None or job.plan is not plan:
            return original_groups(plan)
        return job.cached('group', original_groups, plan)

    def visibility(geometry, plan, enabled_groups=None, *, checkpoint=None, _material_cache=None):
        job = _current.get()
        if job is None or job.visibility is None or job.visibility.geometry is not geometry:
            return original_visibility(geometry, plan, enabled_groups, checkpoint=checkpoint, _material_cache=_material_cache)
        return job.visibility.resolve(plan, enabled_groups, checkpoint, _material_cache)

    @wraps(original_snapshot)
    def snapshot(geometry, plan, *args, **kwargs):
        job = _current.get()
        if job is not None:
            job.bind(plan)
        return (yield from original_snapshot(geometry, plan, *args, **kwargs))

    def paint_hook(original):
        @wraps(original)
        def paint(geometry, plan, *args, **kwargs):
            job = _current.get()
            if job is not None and job.visibility is not None:
                if plan is not None and plan.get('_line_slice') and job.visibility.geometry is geometry:
                    return (yield from original(geometry, plan, *args, **kwargs))
                job = None
            if job is None:
                job = PlanJob(metrics)
                metrics['frame_plan_jobs'] += 1
            job.bind(plan)
            job.visibility = Visibility(geometry, functions, original_visibility, metrics)
            steps = original(geometry, plan, *args, **kwargs)
            try:
                try:
                    while True:
                        # Detached styles and legacy owning-thread generators can
                        # interleave. No plan context remains set between yields.
                        token = _current.set(job)
                        try:
                            progress = next(steps)
                        finally:
                            _current.reset(token)
                        yield progress
                except StopIteration as done:
                    return done.value
            finally:
                token = _current.set(job)
                try:
                    steps.close()
                finally:
                    job.visibility = None
                    _current.reset(token)
        return paint

    for module, name, hook in ((brush, 'records', effects), (functions, 'records', line_functions),
        (functions, 'visibility_effective', visibility), (hierarchy, 'batches', batches),
        (hierarchy, 'slice_plan', slice_plan),
        (hierarchy, 'active_groups', groups), (snapshots, 'snapshot_steps', snapshot),
        (strokes, 'build_layers_steps', paint_hook(original_paint)),
        (style, 'build_layers_steps', paint_hook(original_style))):
        stack.enter_context(patch.object(module, name, hook))

    if entry is not None:
        owner, name = entry
        stack.enter_context(patch.object(owner, name, ScopedEntry(getattr(owner, name), metrics)))
