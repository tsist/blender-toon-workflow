# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep column routes when another Line requires legacy source-keyed phase."""

from collections.abc import Mapping
from operator import index
from unittest.mock import patch

import numpy as np

from ..columns import Lookup


class LegacyRows:
    def __init__(self, values):
        self.values = values
        self.edges = np.array(sorted(values), dtype=np.int64)

    def value(self, edge, arcs):
        return self.values[edge]

    def phases(self, edges):
        values = [self.values[int(edge)] for edge in edges]
        return (np.asarray([value[0] for value in values], dtype=np.float64).reshape(-1, 2),
                np.asarray([value[1] for value in values], dtype=bool), None)

    def arc_rows(self, edges):
        return np.asarray([self.values[int(edge)] for edge in edges], dtype=np.float64).reshape(-1, 2)


class TypedRows:
    def __init__(self, columns):
        self.columns = columns
        self.edges = columns.edges

    def value(self, edge, arcs):
        phase, enabled, arc = self.columns.gather(np.array([edge], dtype=np.int64))
        if not arcs:
            return phase[0].tolist(), bool(enabled[0])
        if arc is None:
            raise KeyError(edge)
        return arc[0].tolist()

    def phases(self, edges):
        return self.columns.gather(edges)

    def arc_rows(self, edges):
        arc = self.columns.gather(edges)[2]
        if arc is None:
            raise KeyError('Missing edge arc in boundary phase columns')
        return arc


class Overlay:
    """Index which input owns each edge. The value remains in its original lane."""

    def __init__(self, parts):
        self.parts = parts
        if len(parts) == 1:
            self.edges, self.owner = parts[0].edges, None
        else:
            self.edges = np.unique(np.concatenate([part.edges for part in parts]))
            self.owner = np.empty(len(self.edges), dtype=np.int32)
            for position, part in enumerate(parts):
                self.owner[np.searchsorted(self.edges, part.edges)] = position

    def locate(self, edges):
        slots = np.searchsorted(self.edges, edges)
        if np.any(slots == len(self.edges)) or not np.array_equal(self.edges[slots], edges):
            raise KeyError('Missing edge identity in mixed boundary phases')
        return slots

    def value(self, edge, arcs):
        if self.owner is None:
            return self.parts[0].value(edge, arcs)
        slot = np.searchsorted(self.edges, edge)
        if slot == len(self.edges) or self.edges[slot] != edge:
            raise KeyError(edge)
        return self.parts[self.owner[slot]].value(edge, arcs)

    def phases(self, edges):
        if self.owner is None or len(edges) == 0:
            return self.parts[0].phases(edges)
        edges = np.asarray(edges)
        ids = self.owner[self.locate(edges)]
        first = ids[0]
        if np.all(ids == first):
            return self.parts[first].phases(edges)
        phase = np.empty((len(edges), 2), dtype=np.float64)
        enabled = np.empty(len(edges), dtype=bool)
        arcs = np.empty_like(phase)
        for item in np.unique(ids):
            keep = ids == item
            values, masks, span = self.parts[item].phases(edges[keep])
            phase[keep], enabled[keep] = values, masks
            if span is None:
                arcs = None
            elif arcs is not None:
                arcs[keep] = span
        return phase, enabled, arcs

    def arc_rows(self, edges):
        if self.owner is None or len(edges) == 0:
            return self.parts[0].arc_rows(edges)
        edges = np.asarray(edges)
        ids = self.owner[self.locate(edges)]
        first = ids[0]
        if np.all(ids == first):
            return self.parts[first].arc_rows(edges)
        arcs = np.empty((len(edges), 2), dtype=np.float64)
        for item in np.unique(ids):
            keep = ids == item
            arcs[keep] = self.parts[item].arc_rows(edges[keep])
        return arcs


class MixedLookup(Lookup):
    __slots__ = ('_mixed', '_iterators', '_inputs')

    def __init__(self, routes, mixed, iterators, inputs, arcs):
        super().__init__(routes, arcs)
        self._mixed = mixed
        self._iterators = iterators
        self._inputs = inputs
        self.rows += sum(len(route.edges) for route in mixed.values())

    def __iter__(self):
        seen = set()
        for kind, contents in self._iterators:
            if kind == 'columns':
                keys = ((*prefix, int(edge)) for prefix, route in contents for edge in route.edges)
            else:
                keys = contents
            for key in keys:
                if key[:-1] in self._mixed:
                    if key in seen:
                        continue
                    seen.add(key)
                yield key

    def __getitem__(self, key):
        try:
            prefix, edge = key[:-1], key[-1]
            if not isinstance(key, tuple) or len(key) != 5 or edge != int(edge):
                raise KeyError(key)
            if prefix in self._mixed:
                return self._mixed[prefix].value(int(edge), self.arcs)
            return super().__getitem__(key)
        except (IndexError, KeyError, OverflowError, TypeError, ValueError) as error:
            raise KeyError(key) from error

    def gather(self, prefix, edges):
        if prefix in self._mixed:
            if self.arcs:
                return None, None, self._mixed[prefix].arc_rows(edges)
            return self._mixed[prefix].phases(edges)
        return super().gather(prefix, edges)

    def lookup_arcs(self, prefix, edges):
        arcs = self.gather(prefix, edges)[2]
        if arcs is None:
            raise KeyError('Missing edge arc in mixed boundary phases')
        return arcs

    def materialize(self):
        return dict(self.items())


def lookup_arcs(mapping, prefix, edges):
    """Read the independently authored arc mapping using the same edge order."""
    if isinstance(mapping, MixedLookup):
        return mapping.lookup_arcs(prefix, edges)
    if isinstance(mapping, Lookup):
        arcs = mapping.gather(prefix, edges)[2]
        if arcs is None:
            raise KeyError('Missing edge arc in boundary phase columns')
        return arcs
    return np.asarray([mapping[(*prefix, int(edge))] for edge in edges], dtype=np.float64).reshape(-1, 2)


def merge_boundary(parts, fallback):
    """Retain only numeric ownership for overlapping prefixes and exact last writes."""
    parts = tuple(part for part in parts if part)
    modes = {part.arcs for part in parts if isinstance(part, Lookup)}
    if len(modes) != 1:
        return fallback(parts)
    arcs, = modes
    inputs = (lane for part in parts for lane in (part._inputs if isinstance(part, MixedLookup) else (part,)))
    parts_by_prefix, iterators, retained = {}, [], []
    for part in inputs:
        if isinstance(part, Lookup):
            routes = tuple(part.routes.items())
            retained.append(Lookup(dict(routes), arcs))
            iterators.append(('columns', routes))
            for prefix, route in routes:
                parts_by_prefix.setdefault(prefix, []).append(TypedRows(route))
            continue
        if not isinstance(part, Mapping):
            return fallback(parts)
        buckets, snapshot = {}, {}
        for key, value in part.items():
            if not isinstance(key, tuple) or len(key) != 5:
                return fallback(parts)
            try:
                edge = index(key[-1])
            except TypeError:
                return fallback(parts)
            if not -(1 << 63) <= edge < (1 << 63):
                return fallback(parts)
            buckets.setdefault(key[:-1], {})[edge] = value
            snapshot[key] = value
        retained.append(snapshot)
        iterators.append(('legacy', snapshot))
        for prefix, values in buckets.items():
            parts_by_prefix.setdefault(prefix, []).append(LegacyRows(values))
    routes, mixed = {}, {}
    for prefix, lane in parts_by_prefix.items():
        first = lane[0]
        if len(lane) == 1 and isinstance(first, TypedRows):
            routes[prefix] = first.columns
        else:
            mixed[prefix] = Overlay(lane)
    return MixedLookup(routes, mixed, iterators, tuple(retained), arcs) if mixed else Lookup(routes, arcs)


def install(pencil, stack, metrics):
    """Install after phase_io.columns without changing the frozen data producers."""
    compute, strokes = pencil('chain_compute'), pencil('strokes')
    base_merge, base_gather = compute._phase_io_merge, strokes._phase_io_gather
    metrics.update(phase_io_mixed_merges=0, phase_io_mixed_column_routes=0, phase_io_mixed_overlay_routes=0)

    def merge(parts):
        result = merge_boundary(parts, base_merge)
        if isinstance(result, MixedLookup):
            metrics['phase_io_mixed_merges'] += 1
            metrics['phase_io_mixed_column_routes'] += len(result.routes)
            metrics['phase_io_mixed_overlay_routes'] += len(result._mixed)
        return result

    def gather(phase, prefix, edges, requires_arc):
        if not requires_arc:
            return base_gather(phase, prefix, edges, False)
        spans, active, _ = base_gather(phase, prefix, edges, False)
        try:
            arcs = lookup_arcs(phase.get('boundary_arc', {}), prefix, edges)
        except KeyError:
            raise ValueError('Full-source dash metric missing for captured boundary') from None
        return spans, active, arcs[active]

    stack.enter_context(patch.object(compute, '_phase_io_merge', merge))
    stack.enter_context(patch.object(strokes, '_phase_io_gather', gather))
