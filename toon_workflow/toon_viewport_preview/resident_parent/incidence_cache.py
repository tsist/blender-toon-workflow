# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep one resident parent's validated connectivity across changed world poses."""

from hashlib import sha256
from threading import RLock

import numpy as np

from .pose import incidence, packed_u32


def _row_identity(mesh):
    vertices = np.asarray(mesh['vertices'])
    columns = []
    for name in ('triangles', 'edges'):
        value = np.ascontiguousarray(mesh[name])
        if value.dtype.kind not in 'iu':
            return None
        columns.append((value.shape, value.dtype.str, sha256(value.view(np.uint8)).digest()))
    initial = mesh['original_edge_count']
    if type(initial) is not int:
        return None
    return vertices.shape, vertices.dtype.str, initial, *columns


def _vertex_block(mesh):
    xyz = np.ascontiguousarray(mesh['vertices'], dtype=np.float64)
    magnitude = np.abs(xyz)
    if (not np.max(magnitude, initial=0) <= 1e40
            or np.any((magnitude < 1e-60) & (magnitude != 0))):
        return None
    return xyz


def _positions(meshes):
    blocks = [_vertex_block(mesh) for mesh in meshes]
    if any(block is None for block in blocks):
        return None
    return np.concatenate(blocks) if blocks else np.empty((0, 3), dtype=np.float64)


class IncidenceCache:
    """One bounded key, with ordered connectivity verified on each reuse."""

    def __init__(self, max_bytes=96 * 1024**2):
        self.max_bytes = max_bytes
        self._lock = RLock()
        self.hits = 0
        self.partial_hits = 0
        self.last_reused_meshes = 0
        self.clear()

    def clear(self):
        with self._lock:
            self.key = self.fields = self.core = None
            self.stored_bytes = 0

    def prepare(self, meshes):
        with self._lock:
            return self._prepare(meshes)

    def _prepare(self, meshes):
        key = tuple(_row_identity(mesh) for mesh in meshes)
        eligible = all(row is not None for row in key)
        self.last_reused_meshes = 0
        if eligible and key == self.key:
            positions = _positions(meshes)
            if positions is not None:
                self.hits += 1
                self.last_reused_meshes = len(meshes)
                return dict(self.fields, positions=positions), self.core
        matched = ()
        if eligible and self.key is not None and key != self.key:
            matched = tuple(i < len(self.key) and row == self.key[i] for i, row in enumerate(key))
        partial = self._rebuild_changed(meshes, matched) if any(matched) else None
        if partial is not None:
            arrays, core = partial
            self.partial_hits += 1
            self.last_reused_meshes = sum(matched)
        else:
            arrays, core = incidence(meshes)
        self.clear()
        fields = {name: value for name, value in arrays.items() if name != 'positions'}
        values = [*fields.values(), *(value for _, part, ranks in core for value in (*part.values(), *ranks))]
        total = sum(value.nbytes for value in values)
        if eligible and total <= self.max_bytes:
            for mesh, (_, part, ranks) in zip(meshes, core, strict=True):
                if 'cached_duplicate_original_edge_ids' in part:
                    continue
                original_keys = ranks[0][:mesh['original_edge_count']]
                _, inverse, counts = np.unique(original_keys, return_inverse=True, return_counts=True)
                duplicate_ids = np.flatnonzero(counts[inverse] > 1)
                part['cached_duplicate_original_edge_ids'] = duplicate_ids
                values.append(duplicate_ids)
                total += duplicate_ids.nbytes
            if total > self.max_bytes:
                return arrays, core
            for value in values:
                value.flags.writeable = False
            self.key, self.fields, self.core, self.stored_bytes = key, fields, core, total
        return arrays, core

    def _rebuild_changed(self, meshes, matched):
        # Core ranks are mesh-local. Rebase triangle addresses and slices for
        # this frame even when a preceding mesh changed its size or disappeared.
        core, positions, triangles, precision = [], [], [], []
        vertex_base = triangle_base = 0
        for i, mesh in enumerate(meshes):
            if matched[i]:
                old_range, part, ranks = self.core[i]
                precision.append(self.fields['triangle_precision'][old_range])
                xyz = _vertex_block(mesh)
                if xyz is None:
                    return None
            else:
                local, local_core = incidence((mesh,))
                _, part, ranks = local_core[0]
                precision.append(local['triangle_precision'])
                xyz = local['positions']
            positions.append(xyz)
            indices = np.asarray(mesh['triangles'], dtype=np.int64)
            triangles.append(packed_u32(indices + vertex_base))
            new_end = triangle_base + len(indices)
            core.append((slice(triangle_base, new_end), part, ranks))
            triangle_base = new_end
            vertex_base += len(mesh['vertices'])
        return dict(positions=np.concatenate(positions), triangles=np.concatenate(triangles),
                    triangle_precision=np.concatenate(precision)), core
