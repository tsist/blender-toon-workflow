# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep a short boundary domain from returning its entire Line to Python records."""

from contextvars import ContextVar
from hashlib import sha256
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ...author_job.phase_io import frame_boundary
from ...author_job.phase_io.columns import Lookup, RouteColumns


_independent = ContextVar('toon_short_domain_independent_lines', default=False)
_capturing = ContextVar('toon_short_domain_numeric_selection', default=None)


class LegacyValues(Lookup):
    """Array paint access with the frozen fallback's per-key tuple values."""

    __slots__ = ('legacy',)

    def __init__(self, routes, arcs, legacy):
        super().__init__(routes, arcs)
        self.legacy = frozenset(legacy)

    def __getitem__(self, key):
        value = super().__getitem__(key)
        if key[:-1] not in self.legacy:
            return value
        return tuple(value) if self.arcs else (tuple(value[0]), value[1])

    def materialize(self):
        result = super().materialize()
        for key, value in result.items():
            if key[:-1] in self.legacy:
                result[key] = tuple(value) if self.arcs else (tuple(value[0]), value[1])
        return result


def source_records(domain, batches, capture_id, canonical):
    """Restore v1 source identities for domains that need the reference linker."""
    records = []
    for batch in batches:
        end = batch.start + len(batch.edge)
        first, stop = np.searchsorted(domain.rows, (batch.start, end))
        if first == stop:
            continue
        prefix = canonical([capture_id, batch.mesh])[:-2] + b','
        suffix = b',' + canonical([batch.group, batch.actual, batch.channel])[1:]
        for i in range(first, stop):
            edge = int(batch.edge[domain.rows[i] - batch.start])
            ends = [domain.vertex_names[code] for code in domain.endpoint_codes[i]]
            records.append(dict(source_id='bndsrc1-' + sha256(prefix + str(edge).encode('ascii') + suffix).hexdigest(),
                                endpoint_ids=ends, xy=domain.xy[i].tolist(), w=domain.w[i].tolist(), domain=domain.name))
    return records


def install(pencil, stack, metrics):
    """Install after the optional frame source reuse and mixed column hooks."""
    device = pencil('device_boundary')
    boundary = pencil('boundary_sources')
    typed = pencil('array_phase')
    compute = pencil('chain_compute')
    exact = pencil('phase_adapter')._boundary_phase_spans
    original_collect = typed.collect_domains
    original_snapshot = compute._array_boundary_snapshot
    original_compute = compute.compute_snapshot
    original_merge = compute._phase_io_merge
    metrics.update(phase_source_short_lines=0, phase_source_short_exact_domains=0, phase_source_short_exact_sources=0,
                   phase_source_short_native_domains=0, phase_source_short_native_sources=0,
                   phase_source_short_seconds=0.)

    def collect(build, source_module, payload, meshes, pose, checkpoint, *, local_ids=False):
        result = original_collect(build, source_module, payload, meshes, pose, checkpoint, local_ids=local_ids)
        receiver = _capturing.get()
        if receiver is not None and local_ids:
            receiver[:] = result
        return result

    def prepare(payload, selected, checkpoint, include_arc):
        batches, domains, _ = selected
        routes = {}
        count = sum(len(batch.edge) for batch in batches)
        for batch in batches:
            prefix = batch.mesh, batch.group, batch.slot, batch.channel
            if prefix in routes or (batch.edge[1:] <= batch.edge[:-1]).any():
                return None
            routes[prefix] = slice(batch.start, batch.start+len(batch.edge)), batch.edge
        pending = frame_boundary.current_request()
        if pending is None or count == 0:
            return None
        native_walk = pencil('native_chain')
        walk = typed.operation()
        if walk is None:
            return None
        phase, active = np.empty((count, 2), np.float64), np.empty(count, bool)
        arc = np.empty_like(phase) if include_arc else None
        output = phase, active, arc
        reports = []
        exact_domains = exact_sources = native_domains = native_sources = 0
        started = perf_counter()
        for domain in domains:
            checkpoint()
            size = len(domain.rows)
            report = dict(domain=domain.name)
            reports.append(report)
            if size >= 64 and pending.submit(domain, output, report, (native_walk, walk)):
                native_domains += 1
                native_sources += size
                continue
            records = source_records(domain, batches, payload['capture_id'], boundary._canonical)
            if len(records) != size:
                raise RuntimeError('The boundary selection lost a source identity')
            spans, keep, distances, details = exact(records, policy=domain.policy, max_gap_px=0.,
                                                   checkpoint=checkpoint, include_arc=include_arc, seam_anchor=None)
            exact_domains += 1
            exact_sources += size
            phase[domain.rows], active[domain.rows] = spans, keep
            if include_arc:
                arc[domain.rows] = distances
            report.update(details)
        pending.seal(output)
        published = {prefix: RouteColumns(edge, phase[section], active[section], arc[section] if include_arc else None)
                     for prefix, (section,edge) in routes.items()}
        for route in published.values():
            pending.seal((route.phase, route.enabled, route.arc))
        metrics['phase_source_short_lines'] += 1
        metrics['phase_source_short_exact_domains'] += exact_domains
        metrics['phase_source_short_exact_sources'] += exact_sources
        metrics['phase_source_short_native_domains'] += native_domains
        metrics['phase_source_short_native_sources'] += native_sources
        metrics['phase_source_short_seconds'] += perf_counter()-started
        result = dict(boundary=LegacyValues(published, False, published), reports=reports,
                      enabled_actuals=[actual for actual, brush in payload['controls']['brushes'].items()
                                       if brush['boundary_enabled']])
        if include_arc:
            result['boundary_arc'] = LegacyValues(published, True, published)
        return result

    def snapshot(payload, meshes, pose, checkpoint, *, include_arc):
        if not _independent.get() or frame_boundary.current_request() is None:
            return original_snapshot(payload, meshes, pose, checkpoint, include_arc=include_arc)
        selected = []
        token = _capturing.set(selected)
        try:
            try:
                return original_snapshot(payload, meshes, pose, checkpoint, include_arc=include_arc)
            except device.LegacyRequired as error:
                if str(error) != 'short domain uses legacy topology' or not selected:
                    raise
                result = prepare(payload, selected, checkpoint, include_arc)
                if result is None:
                    raise
                return result
        finally:
            _capturing.reset(token)

    def merge(parts):
        if not any(isinstance(part, LegacyValues) for part in parts):
            return original_merge(parts)
        prefixes, historical = set(), set()
        for part in parts:
            if not part:
                continue
            if type(part) not in (Lookup, LegacyValues) or prefixes.intersection(part.routes):
                return original_merge([value.materialize() if isinstance(value, LegacyValues) else value for value in parts])
            prefixes.update(part.routes)
            if isinstance(part, LegacyValues):
                historical.update(part.legacy)
        combined = original_merge(parts)
        return LegacyValues(combined.routes, combined.arcs, historical)

    def run(payload, checkpoint, *, _pose=None):
        if _independent.get() or payload['plan'].get('line_batches') is None:
            return original_compute(payload, checkpoint, _pose=_pose)
        token = _independent.set(True)
        try:
            return original_compute(payload, checkpoint, _pose=_pose)
        finally:
            _independent.reset(token)

    stack.enter_context(patch.object(typed, 'collect_domains', collect))
    stack.enter_context(patch.object(compute, '_array_boundary_snapshot', snapshot))
    stack.enter_context(patch.object(compute, '_phase_io_merge', merge))
    stack.enter_context(patch.object(compute, 'compute_snapshot', run))
