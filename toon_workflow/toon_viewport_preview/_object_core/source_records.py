# SPDX-License-Identifier: GPL-3.0-or-later
"""Detached, immutable projection columns for the compact Object entry."""

from dataclasses import dataclass

import numpy as np


_GEOMETRY_SHAPES = ((2, 3), (2, 2), (2,))
_SUPPORT_NAMES = ('positive', 'negative', 'tangent', 'culled', 'degenerate',
                  'incident_triangle_edge_occurrences')
_SUPPORT_ORIENTATION = 'record.vertex_ids; signed projected cross(edge, third vertex)'


def _immutable_column(array):
    # A view of an owned ndarray can be made writable by its owner. Back the
    # detached columns with bytes so the certificate cannot outlive the data.
    return np.frombuffer(array.tobytes(order='C'), array.dtype).reshape(array.shape)


def _side_counts(counts):
    return dict(zip(_SUPPORT_NAMES, counts), orientation=_SUPPORT_ORIENTATION)


@dataclass(frozen=True, slots=True, init=False, eq=False)
class _SourceColumns:
    world: np.ndarray
    xy: np.ndarray
    depth: np.ndarray
    interval: np.ndarray | None
    clip_w: np.ndarray | None
    _certificate: tuple
    row_count: int

    def __init__(self, world, xy, depth, *, interval=None, clip_w=None):
        geometry = (world, xy, depth)
        count = len(world)
        numeric = all(type(array) is np.ndarray and array.shape == (count, *shape)
                      and array.dtype.kind in 'biuf'
                      for array, shape in zip(geometry, _GEOMETRY_SHAPES))
        # Retain the existing per-edge validation and error order for inputs
        # which cannot be certified here. Only the owning adapter creates rows.
        detached = tuple(_immutable_column(array) for array in geometry) if numeric else geometry
        for key, value in zip(('world', 'xy', 'depth'), detached):
            object.__setattr__(self, key, value)
        object.__setattr__(self, 'interval', None if interval is None else _immutable_column(interval))
        object.__setattr__(self, 'clip_w', None if clip_w is None else _immutable_column(clip_w))
        object.__setattr__(self, 'row_count', count)
        certificate = detached if numeric and all(np.isfinite(array).all() for array in detached) else ()
        object.__setattr__(self, '_certificate', certificate)

    def geometry_is_certified(self):
        # Array headers are mutable even when the byte storage is immutable.
        # Check the identity, current shape and flag once per consumed block.
        return bool(self._certificate) and all(
            column is sealed and not column.flags.writeable and column.shape == (self.row_count, *shape)
            for column, sealed, shape in zip((self.world, self.xy, self.depth), self._certificate, _GEOMETRY_SHAPES))


class _PackedSource:
    __slots__ = ('object_id', 'edge_id', 'original_edge_id', 'vertex_ids', 'kind',
                 'local_surface_domain_both_sides', 'u0', 'u1', '_support', '_columns', '_row')
    _fields = frozenset(('object_id', 'edge_id', 'original_edge_id', 'vertex_ids', 'kind',
                        'local_surface_domain_both_sides', 'local_surface_domain_side_counts',
                        'u0', 'u1', 'source', 'world', 'xy', 'depth'))

    def __init__(self, object_id, edge_id, original_edge_id, vertex_ids, kind,
                 local_both_sides, support, u0, u1, columns, row):
        self.object_id = object_id
        self.edge_id = edge_id
        self.original_edge_id = original_edge_id
        self.vertex_ids = vertex_ids
        self.kind = kind
        self.local_surface_domain_both_sides = local_both_sides
        self.u0, self.u1 = u0, u1
        self._support = support
        self._columns, self._row = columns, row

    def replace_projection(self, columns, row):
        self._columns, self._row = columns, row
        self.u0, self.u1 = 0.0, 1.0

    def original_window(self):
        columns, row = self._columns, self._row
        if columns.interval is None or columns.clip_w is None:
            return None
        return (float(columns.interval[row, 0]), float(columns.interval[row, 1]),
                float(columns.clip_w[row, 0]), float(columns.clip_w[row, 1]))

    def geometry_block(self):
        columns = self._columns
        if type(columns) is _SourceColumns and 0 <= self._row < columns.row_count:
            return columns
        return None

    @property
    def source(self):
        return self.object_id, self.edge_id, self.kind

    @property
    def local_surface_domain_side_counts(self):
        return _side_counts(self._support)

    @property
    def world(self):
        return self._columns.world[self._row]

    @property
    def xy(self):
        return self._columns.xy[self._row]

    @property
    def depth(self):
        return self._columns.depth[self._row]

    def __getitem__(self, key):
        try:
            return getattr(self, key)
        except AttributeError as error:
            raise KeyError(key) from error

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __contains__(self, key):
        return key in self._fields
