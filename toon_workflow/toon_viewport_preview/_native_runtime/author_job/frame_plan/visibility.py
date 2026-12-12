# SPDX-License-Identifier: GPL-3.0-or-later
"""Reduce Line Function visibility to one scene palette and per-Line targets."""

import numpy as np

from ...author_job.material_columns import material_codes


_UNCOMPILED = object()


class Visibility:
    """Owned by a single style invocation on one set of evaluated meshes."""

    def __init__(self, geometry, functions, fallback, metrics):
        self.geometry = geometry
        self.functions = functions
        self.fallback = fallback
        self.metrics = metrics
        self.palettes = {}
        self.occluders = None

    def palette(self, values, material_cache):
        cached = self.palettes.get(id(values))
        # Identity only avoids reading the same retained input column again
        # inside this invocation. The job owns no data across frames.
        if cached is not None and cached[0] is values:
            self.metrics['frame_plan_visibility_palette_reuses'] += 1
            return cached[1]
        helper = getattr(self.functions, '_author_job_material_names', None)
        if helper is not None and material_cache is not None:
            names = frozenset(helper(values, material_cache))
        else:
            column = material_codes(values)
            names = frozenset(values if column is None else column.names)
        self.palettes[id(values)] = values, names
        return names

    def sources(self, mesh, meta, group, need_names, material_cache):
        selection = group.get('selection')
        if selection is not None:
            whole = (not set(selection['objects']).isdisjoint(meta['objects'])
                     or not set(selection['collections']).isdisjoint(meta['collections']))
            # Here the mask would only answer whether this material appears at
            # all, or which selected labels appear. Work directly on its palette.
            wanted = selection['materials']
            if whole and not need_names:
                return True, ()
            if not whole and not wanted:
                return False, ()
            palette = self.palette(meta['materials'], material_cache)
            present = palette if whole else palette.intersection(wanted)
            return whole or bool(present), present if need_names else ()
        if mesh.name in group['object_ids'] or meta.get('smear_source') in group['object_ids']:
            return True, self.palette(meta['materials'], material_cache) if need_names else ()
        if not group['material_names']:
            return False, ()
        # Legacy display names can differ from captured datablock keys. Keep
        # exact polygon selection for this lane before reading target keys.
        _, faces = self.functions.face_membership(mesh.name, mesh.face_material_names, group, meta)
        found = bool(np.any(faces))
        if not found or not need_names:
            return found, ()
        helper = getattr(self.functions, '_author_job_material_names', None)
        return True, (meta['materials'][faces] if helper is None
                      else helper(meta['materials'], material_cache, faces))

    def resolve(self, plan, enabled, checkpoint, material_cache, *, records=_UNCOMPILED):
        functions, geometry = self.functions, self.geometry
        if plan is None:
            return False
        if records is _UNCOMPILED:
            records = functions.records(plan['raw'])
        if records is None:
            return False
        containers = [row for row in records['containers'] if functions._visibility_container(row)]
        masks = [row['group'] for row in records['masks'] if row['enabled']]
        if not containers and not masks:
            return False
        # Compiled capture columns are string arrays. For unusual detached
        # callers use the exact frozen validation and error behavior.
        for mesh in geometry.meshes:
            meta = getattr(mesh, 'selector_meta', None)
            materials = meta['materials'] if meta is not None else None
            if type(materials) is not np.ndarray or materials.ndim != 1 or materials.dtype.kind not in 'UO':
                self.metrics['frame_plan_visibility_fallbacks'] += 1
                return self.fallback(geometry, plan, enabled, checkpoint=checkpoint, _material_cache=material_cache)
        self.metrics['frame_plan_visibility_checks'] += 1
        if material_cache is None:
            material_cache = {}
        if containers and self.occluders is None:
            self.occluders = set()
            self.metrics['frame_plan_occluder_passes'] += 1
            for mesh in geometry.meshes:
                if checkpoint is not None:
                    checkpoint()
                if len(mesh.triangles):
                    self.occluders.update(self.palette(mesh.selector_meta['materials'], material_cache))
        groups = [row for row in plan['groups'] if enabled is None or row['id'] in enabled]
        objects, materials, group_ids = set(), set(), set()
        for mesh in geometry.meshes:
            if checkpoint is not None:
                checkpoint()
            if getattr(mesh, 'holdout', False):
                continue
            for group in groups:
                if not (group.get('visible_enabled', True) or group.get('hidden_enabled', True)):
                    continue
                found, names = self.sources(mesh, mesh.selector_meta, group, bool(containers), material_cache)
                if found:
                    group_ids.add(group['id'])
                    if containers:
                        objects.update(mesh.selector_meta['objects'])
                        materials.update(names)
        if not group_ids:
            return False

        def targets(row, prefix):
            return (not objects.isdisjoint(functions.key(ref) for ref in row[prefix+'_objects'])
                    or not materials.isdisjoint(functions.key(ref) for ref in row[prefix+'_materials']))

        for row in containers:
            if self.occluders.isdisjoint(functions.key(ref) for ref in row['materials']):
                continue
            if (row['draw_hidden_lines'] or row['draw_hidden_lines_of_targets'] and targets(row, 'draw')
                    or row['mask_hidden_lines_of_targets'] and targets(row, 'mask')):
                return True
        all_groups = {row['id']: row for row in plan.get('_all_groups', plan['groups'])}
        for gid in masks:
            if gid not in all_groups or enabled is not None and gid not in enabled or not group_ids - {gid}:
                continue
            for mesh in geometry.meshes:
                if checkpoint is not None:
                    checkpoint()
                if len(mesh.triangles) and self.sources(mesh, mesh.selector_meta, all_groups[gid], False, material_cache)[0]:
                    return True
        return False
