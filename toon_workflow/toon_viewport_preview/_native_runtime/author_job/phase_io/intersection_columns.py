# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep original intersection-instance phases as columns through painting."""

from inspect import getsource
from textwrap import dedent
from unittest.mock import patch

import numpy as np

from .columns import Lookup, RouteColumns, _rewrite


class IntersectionLookup(Lookup):
    """Preserve the historical tuple shape for individual inspection."""

    __slots__ = ()

    def __getitem__(self, key):
        value = super().__getitem__(key)
        return tuple(value) if self.arcs else (tuple(value[0]), value[1])

    def materialize(self):
        result = {}
        for prefix, route in self.routes.items():
            if self.arcs:
                result.update(((*prefix, edge), tuple(span)) for edge, span in
                              zip(route.edges.tolist(), route.arc.tolist(), strict=True))
            else:
                result.update(((*prefix, edge), (tuple(span), enabled)) for edge, span, enabled in
                              zip(route.edges.tolist(), route.phase.tolist(), route.enabled.tolist(), strict=True))
        return result


class RepeatedRoute(ValueError):
    """Unusual grouped input must preserve the frozen key validation and ordering."""


def merge_intersections(parts):
    routes = {}
    arcs = False
    for part in parts:
        if not part:
            continue
        if not isinstance(part, IntersectionLookup) or any(prefix in routes for prefix in part.routes):
            result = {}
            for candidate in parts:
                result.update(candidate.materialize() if isinstance(candidate, IntersectionLookup) else candidate)
            return result
        routes.update(part.routes)
        arcs = part.arcs
    return IntersectionLookup(routes, arcs) if routes else {}


def install(pencil, stack, metrics):
    worker = pencil('intersection_chain_compute')
    compute = pencil('chain_compute')
    painter = pencil('intersection_strokes')
    baseline = worker.compute_intersection_phases
    metrics.update(phase_ix_routes=0, phase_ix_rows=0, phase_ix_paint_batches=0, phase_ix_overlap_fallbacks=0)

    def publish(routes, prefix, edges, result, include_arc):
        if prefix in routes or (edges[1:] <= edges[:-1]).any():
            raise RepeatedRoute('Intersection source IDs do not form one ordered authored route')
        phase = np.asarray(result['phase'], np.float64)
        active = np.asarray(result['active'], bool)
        arc = np.asarray(result['arc_px'], np.float64) if include_arc else None
        if phase.shape != (len(edges), 2) or active.shape != (len(edges),) or (include_arc and arc.shape != phase.shape):
            raise RepeatedRoute('Intersection source column shape changed')
        for column in (edges, phase, active, arc):
            if column is not None:
                column.flags.writeable = False
        routes[prefix] = RouteColumns(edges, phase, active, arc)

    def lookup_routes(routes, include_arc):
        if not routes:
            return {}
        if not include_arc:
            metrics['phase_ix_routes'] += len(routes)
            metrics['phase_ix_rows'] += sum(len(route.edges) for route in routes.values())
        return IntersectionLookup(routes, arcs=include_arc)

    def gather(phase, prefix, edges, needs_arc, *, independent):
        lookup = phase['intersection']
        missing = 'Incomplete independent intersection channel phase' if independent else (
            'Current source phase result is incomplete for the captured intersection')
        arc_missing = 'Incomplete independent intersection dash arc' if independent else (
            'Full-source dash metric missing for captured intersection')
        if isinstance(lookup, IntersectionLookup):
            try:
                spans, active, _ = lookup.gather(prefix, edges)
            except KeyError:
                raise ValueError(missing) from None
            metrics['phase_ix_paint_batches'] += 1
        else:
            try:
                values = [lookup[(*prefix, int(edge))] for edge in edges]
            except KeyError:
                raise ValueError(missing) from None
            spans = np.asarray([value[0] for value in values], np.float64)
            active = np.asarray([value[1] for value in values], bool)
        if spans.shape != (len(edges), 2) or not np.isfinite(spans).all() or np.any((spans < 0) | (spans > 1)):
            raise ValueError('Invalid independent intersection source phase' if independent else 'Invalid full-source intersection phase')
        arc = None
        if needs_arc:
            arc_lookup = phase.get('intersection_arc', {})
            try:
                if isinstance(arc_lookup, IntersectionLookup):
                    arc = arc_lookup.gather(prefix, edges)[2]
                else:
                    arc = np.asarray([arc_lookup[(*prefix, int(edge))] for edge in edges], np.float64)
            except KeyError:
                raise ValueError(arc_missing) from None
            if arc is None:
                raise ValueError(arc_missing)
        return spans, active, arc

    for module, name, helper in ((worker, '_phase_ix_publish', publish), (worker, '_phase_ix_lookup', lookup_routes),
                                 (painter, '_phase_ix_gather', gather), (compute, '_phase_ix_merge', merge_intersections)):
        stack.enter_context(patch.object(module, name, helper, create=True))
    source = dedent(getsource(baseline))
    start = source.index('            for ordinal, index in enumerate(ids):')
    end = source.index('            reports.append(', start)
    packed = _rewrite(stack, worker, 'compute_intersection_phases', [
        ("    if include_arc:arc_lookup={}\n    enabled = []", "    enabled = []"),
        (source[start:end], '            _phase_ix_publish(lookup, (group["id"], actual, channel), ids, result, include_arc)\n'),
        ('    result = dict(lookup=lookup,', '    result = dict(lookup=_phase_ix_lookup(lookup, False),'),
        ("    if include_arc:result['arc_lookup']=arc_lookup", "    if include_arc:result['arc_lookup']=_phase_ix_lookup(lookup, True)"),
    ])

    def resolve(payload, checkpoint, *, _pose=None):
        try:
            return packed(payload, checkpoint, _pose=_pose)
        except RepeatedRoute:
            metrics['phase_ix_overlap_fallbacks'] += 1
            return baseline(payload, checkpoint, _pose=_pose)

    stack.enter_context(patch.object(worker, 'compute_intersection_phases', resolve))
    stack.enter_context(patch.object(compute, 'compute_intersection_phases', resolve))
    source = dedent(getsource(painter.add_layers_steps))
    start = source.index("            lookup=chain_phase['intersection']")
    end = source.index('                fragments=yield from _styled_segments_steps', start)
    _rewrite(stack, painter, 'add_layers_steps', [(source[start:end], '''            for channel,enabled in (('VISIBLE',g['visible_enabled']),('HIDDEN',g['hidden_enabled'])):
                if not enabled or settings.visibility not in (channel,'BOTH'):continue
                parameters,active,arcs=_phase_ix_gather(chain_phase,(g['id'],g['actual_brush'],channel),ids,
                    dash_pattern is not None,independent=False)
                source_tags=None if provenance is None else {name:values[active] for name,values in provenance.items()}
                if arcs is not None:arcs=arcs[active]
''')])
    source = dedent(getsource(painter._channel_layers_steps))
    start = source.index('            keys=[')
    end = source.index('        tags=None', start)
    _rewrite(stack, painter, '_channel_layers_steps', [(source[start:end], '''            cp,active,arc=_phase_ix_gather(chain_phase,(group['id'],actual,channel),ids,
                pattern is not None,independent=True)
''')])
