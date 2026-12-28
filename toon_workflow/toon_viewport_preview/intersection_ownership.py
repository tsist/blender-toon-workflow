# SPDX-License-Identifier: GPL-3.0-or-later
"""Intersection side selection on an owned capture and one camera."""

import numpy as np

from .selector_bindings import face_membership


_MASK_CACHE_LIMIT = 32 * 1024 * 1024


def _mesh_field(mesh, key, default=None):
    return mesh.get(key, default) if isinstance(mesh, dict) else getattr(mesh, key, default)


class _MeshSupports:
    def __init__(self, mesh, refs, index):
        self.indices = np.flatnonzero(refs[:, 0] == index)
        self.name = _mesh_field(mesh, 'name')
        self.held = _mesh_field(mesh, 'holdout', False)
        polygons = _mesh_field(mesh, 'triangle_polygons')[refs[self.indices, 1]]
        self.polygons, self.inverse = np.unique(polygons, return_inverse=True)
        self.names = np.asarray(_mesh_field(mesh, 'face_material_names'))[self.polygons]
        self.source_meta = _mesh_field(mesh, 'selector_meta')
        self.meta = None

    def selected_meta(self):
        if self.source_meta is not None and self.meta is None:
            self.meta = dict(self.source_meta, materials=self.source_meta['materials'][self.polygons])
        return self.meta


class _SupportTable:
    def __init__(self, data, meshes, view, perspective, checkpoint, *, mask_budget=_MASK_CACHE_LIMIT):
        checkpoint()
        self.data = data
        self.meshes = meshes
        self.camera = None if view is None else (view.tobytes(), perspective)
        self.size = len(data['world'])
        if view is not None:
            inverse = np.linalg.inv(view)
            triangles = data['triangles'][data['pair']]
            normals = np.cross(triangles[:, :, 1] - triangles[:, :, 0], triangles[:, :, 2] - triangles[:, :, 0])
            norms = np.linalg.norm(normals, axis=2)
            normals = np.divide(normals, norms[:, :, None], out=np.zeros_like(normals),
                                where=norms[:, :, None] > 0)
            toward = inverse[:3, 3] - triangles.mean(axis=2) if perspective else np.broadcast_to(
                inverse[:3, 2], normals.shape)
            if perspective:
                toward /= np.linalg.norm(toward, axis=2)[:, :, None]
            facing = np.einsum('nsi,nsi->ns', normals, toward)
            self.front = (facing[:, 1] > 0) & ~(facing[:, 0] > 0)
            self.least = abs(facing[:, 1]) < abs(facing[:, 0])
        refs = data['references']
        self.cross_mesh = refs[:, 0, 0] != refs[:, 1, 0]
        line_refs = refs[:, :2, :2].reshape(-1, 2)
        self.supports = []
        self._eligible = {}
        self._matches = {}
        # One limit for retained masks in this pose and stage. The support
        # columns are built once and the table dies with the caller's capture.
        self._mask_budget = mask_budget
        self._mask_bytes = 0
        for index, mesh in enumerate(meshes):
            checkpoint()
            self.supports.append(_MeshSupports(mesh, line_refs, index))
        checkpoint()

    def _remember_mask(self, cache, key, value):
        size = value.nbytes
        if 0 < size <= self._mask_budget - self._mask_bytes:
            cache[key] = value
            self._mask_bytes += size

    def eligible(self, materials, checkpoint):
        key = tuple(materials)
        result = self._eligible.get(key)
        if result is not None:
            return result
        blocked = np.zeros(2 * self.size, dtype=bool)
        for mesh in self.supports:
            checkpoint()
            if mesh.held:
                blocked[mesh.indices] = True
            elif key:
                masked = np.isin(mesh.selected_meta()['materials'], materials)
                blocked[mesh.indices] = masked[mesh.inverse]
        result = ~blocked.reshape(-1, 2).any(axis=1)
        self._remember_mask(self._eligible, key, result)
        return result

    def matches(self, group, checkpoint):
        selection = group.get('selection')
        if selection is None:
            key = (tuple(group['object_ids']), tuple(group['material_names']))
        else:
            key = tuple(tuple(selection[field]) for field in ('objects', 'collections', 'materials'))
        result = self._matches.get(key)
        if result is not None:
            return result
        supported = np.zeros(2 * self.size, dtype=bool)
        for mesh in self.supports:
            checkpoint()
            meta = mesh.selected_meta() if selection is not None else None
            whole, masks = face_membership(mesh.name, mesh.names, group, meta)
            supported[mesh.indices] = True if whole else masks[mesh.inverse]
        result = supported.reshape(-1, 2)
        self._remember_mask(self._matches, key, result)
        return result

    def source_rows(self, owner, side, ordinal):
        indices = np.flatnonzero(owner == ordinal)
        return indices, side[indices]

    def owners(self, compiled, channels, checkpoint, *, strict_channel=False):
        checkpoint()
        results = {channel: (np.full(self.size, -1, np.int32), np.zeros(self.size, np.int8))
                   for channel in channels}
        eligible = self.eligible(compiled.get('disabled_materials', []), checkpoint)
        cross_eligible = eligible & self.cross_mesh
        for index, group in enumerate(compiled['groups']):
            checkpoint()
            matches = self.matches(group, checkpoint)
            policy = compiled['policy']
            if self.camera is None:
                # Interaction submits both supports. Side choice is a
                # per-view GPU operation; membership remains view independent.
                facing = None
            elif policy == 'priority_front_side.v1':
                facing = self.front
            elif policy == 'priority_least_absolute_facing.v1':
                facing = self.least
            else:
                raise ValueError('Unknown intersection support policy')
            if facing is not None:
                prefer_second = ~matches[:, 0] | (matches[:, 1] & facing)
            admitted = matches.any(axis=1)
            for channel, (owner, side) in results.items():
                if channel is None:
                    allow_self = compiled['self_intersection']
                elif strict_channel:
                    allow_self = group['self_channels'][channel]
                else:
                    allow_self = group.get('self_channels', {}).get(channel, compiled['self_intersection'])
                keep = (owner < 0) & (eligible if allow_self else cross_eligible) & admitted
                owner[keep] = index
                if facing is not None:
                    side[keep & prefer_second] = 1
        checkpoint()
        return results


def support_context(cache, data, meshes, view, perspective, checkpoint):
    """Publish only complete products of this author's detached pose."""
    view = np.asarray(view, np.float64)
    if cache is None:
        return _SupportTable(data, meshes, view, perspective, checkpoint)
    retained = cache.get('intersection_support')
    if (retained is None or retained.data is not data or retained.meshes is not meshes
            or retained.camera != (view.tobytes(), perspective)):
        retained = _SupportTable(data, meshes, view, perspective, checkpoint)
        cache['intersection_support'] = retained
    return retained


def motion_supports(data,meshes,checkpoint):
    """Detached ownership without the unused CPU-facing side column."""
    return _SupportTable(data,meshes,None,False,checkpoint)
