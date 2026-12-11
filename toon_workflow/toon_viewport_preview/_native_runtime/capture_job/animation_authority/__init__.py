# SPDX-License-Identifier: GPL-3.0-or-later
"""Use one authoritative capture for repeatedly changing evaluated meshes."""

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from ..verified_access.fixed_witness import _Snapshot, _columns, _layout, _same_bytes


@dataclass(frozen=True, slots=True)
class Difference:
    kind: str
    fields: tuple
    field_count: int


@dataclass(slots=True)
class _MeshHistory:
    schema: tuple
    real_edges: int | None
    changes: int = 0
    remaining: int = 0


def _same_real_prefix(observed, previous, count):
    (dtype, shape), saved = previous
    if (count is None or not shape or observed.dtype.str != dtype or observed.ndim != len(shape)
            or observed.shape[1:] != shape[1:] or min(len(observed), shape[0]) < count):
        return False
    trailing = int(np.prod(shape[1:], dtype=np.int64))
    real = np.frombuffer(saved, dtype=np.dtype(dtype), count=count*trailing)
    return np.array_equal(observed[:count].reshape(-1), real)


class Policy:
    """Keep history per detached identity and schema within one RENDER graph.

    This policy only decides when to take the authoritative copy. The existing
    authority still proves every attempted borrow and decides its validity.
    """

    def __init__(self, metrics, *, limit=64, repeat=2, copy_visits=8, dense_tessellation_visits=0):
        if not all(type(value) is int for value in (limit, repeat, copy_visits, dense_tessellation_visits)):
            raise ValueError('Animation authority budgets must be integers')
        if (not 1 <= limit <= 512 or not 2 <= repeat <= 16 or not 1 <= copy_visits <= 64
                or not 0 <= dense_tessellation_visits <= copy_visits):
            raise ValueError('Animation authority budgets are outside their supported ranges')
        self.limit, self.repeat, self.copy_visits = limit, repeat, copy_visits
        self.dense_tessellation_visits = dense_tessellation_visits
        self._history = OrderedDict()
        self.metrics = dict(copy_only=0, suspensions=0, dense_tessellation_suspensions=0, reprobes=0, live_entries=0,
                            differences={}, recent=[])
        metrics['capture_animation_authority'] = self.metrics

    def _entry(self, key, schema):
        item = self._history.get(key)
        if item is not None and item.schema != schema:
            self.forget(key)
            return None
        if item is not None:
            self._history.move_to_end(key)
        return item

    def clear(self):
        self._history.clear()
        self.metrics['live_entries'] = 0

    def forget(self, key):
        self._history.pop(key, None)
        self.metrics['live_entries'] = len(self._history)

    def copy_only(self, key, schema):
        item = self._entry(key, schema)
        if item is None or not item.remaining:
            return False
        item.remaining -= 1
        self.metrics['copy_only'] += 1
        return True

    def hit(self, key, schema):
        item = self._entry(key, schema)
        if item is not None:
            item.changes = 0

    def difference(self, store, key, row):
        """Diagnose a mismatch while the expired exact witness is still owned."""
        try:
            return self._difference(store, key, row)
        except (AttributeError, BufferError, KeyError, MemoryError, TypeError, ValueError):
            return Difference('column_proof_unavailable', (), 0)

    def _difference(self, store, key, row):
        entry = None if store is None else store._entries.get(key)
        if not isinstance(entry, _Snapshot):
            return Difference('column_proof_unavailable', (), 0)
        columns = tuple(_columns(row, store._fixed_fields))
        layout = _layout(columns)
        if layout is None:
            return Difference('column_layout_unavailable', (), 0)
        original = {key: ((dtype, shape), blob) for (key, dtype, shape), blob
                    in zip(entry.layout, entry.columns, strict=True)}
        actual = {key: ((dtype, shape), array) for (key, dtype, shape), (_, array)
                  in zip(layout, columns, strict=True)}
        if len(original) != len(entry.layout) or len(actual) != len(layout):
            return Difference('column_layout_unavailable', (), 0)
        changed = []
        for key_name in original.keys() | actual.keys():
            before, after = original.get(key_name), actual.get(key_name)
            if before is None or after is None or before[0] != after[0] or not _same_bytes(after[1], before[1]):
                changed.append(key_name)
        history = self._history.get(key)
        previous_real = history.real_edges if history is not None else None
        real = getattr(row, 'original_edge_count', None)
        same_real_count = type(real) is int and real == previous_real
        author = set()
        topology = set()
        derived = set()
        for field in changed:
            kind, name = field[:2]
            if kind in ('color', 'uv') or name == 'face_material':
                author.add(field)
            elif name in ('triangles', 'triangle_loops', 'triangle_polygons'):
                derived.add(field)
            elif (name in ('edges', 'marks', 'smoothing') and same_real_count
                  and field in actual and field in original
                  and _same_real_prefix(actual[field][1], original[field], real)):
                derived.add(field)
            elif name in ('marks', 'smoothing'):
                author.add(field)
            else:
                topology.add(field)
        if author:
            reason = 'author_and_geometry_columns' if topology or derived else 'author_columns'
        elif topology:
            reason = 'base_topology_columns'
        elif any(name in ('triangles', 'triangle_loops', 'triangle_polygons') for _, name in derived):
            reason = 'evaluated_tessellation_columns'
        else:
            reason = 'unclassified_columns'
        labels = tuple('/'.join(field) for field in sorted(changed)[:16])
        return Difference(reason, labels, len(changed))

    def proved(self, key, schema, row, difference=None):
        """Return true when the caller should release the prior borrow witness."""
        item = self._entry(key, schema)
        if item is None:
            item = self._history[key] = _MeshHistory(schema, None)
            if len(self._history) > self.limit:
                self._history.popitem(last=False)
        real = getattr(row, 'original_edge_count', None)
        item.real_edges = real if type(real) is int and real >= 0 else None
        self.metrics['live_entries'] = len(self._history)
        if difference is None:
            if item.changes >= self.repeat:
                self.metrics['reprobes'] += 1
                item.changes = self.repeat - 1
            return False

        diagnostics = self.metrics['differences']
        diagnostics[difference.kind] = diagnostics.get(difference.kind, 0) + 1
        recent = self.metrics['recent']
        recent.append(dict(mesh=getattr(row, 'name', ''), kind=difference.kind,
                           changed_fields=difference.fields, field_count=difference.field_count))
        del recent[:-32]
        item.changes += 1
        if item.changes < self.repeat:
            if not (self.dense_tessellation_visits and difference.kind == 'evaluated_tessellation_columns'
                    and item.real_edges is not None and item.real_edges >= 100_000):
                return False
            # A full same-frame proof has passed. Reacquire the authoritative Mesh
            # directly for the next few visits while tessellation is changing.
            item.remaining = self.dense_tessellation_visits
            self.metrics['dense_tessellation_suspensions'] += 1
        else:
            item.remaining = self.copy_visits
        self.metrics['suspensions'] += 1
        return True
