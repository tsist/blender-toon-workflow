# SPDX-License-Identifier: GPL-3.0-or-later
"""Sparse, current-pose authored marks on the interaction-only depth buffer."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np

from . import holdout, line_functions, line_hierarchy, map_amount_controls, motion_distance, source_routes
from .geometry import project_segments
from .selector_bindings import key
from .style import PreparedLayers, map_endpoints, size_scale



from contextvars import ContextVar as _SlotVar
_slot_frame = _SlotVar('toon_lab_slot_frame',default=None)


class _SlotRows:
    def __init__(self,ids,starts,count,counts):
        # Owned immutable witnesses. Do not certify a mutable view by id.
        self.ids=np.frombuffer(ids.tobytes(),np.int32)
        self.starts=np.frombuffer(starts.tobytes(),np.int32)
        self.faces=np.where((ids>=0)&(ids<count),ids,count)
        self.corner=np.repeat(self.faces,counts)
        self.corner.flags.writeable=False
        self.tri_count=counts-2
        self.tri=None
        self.used=None
        self.count=count

    def triangles(self):
        if self.tri is None:
            self.tri=np.repeat(self.faces.astype(np.intp),self.tri_count)
            self.tri.flags.writeable=False
        return self.tri


def _slot_rows(ids,starts,n,count,create=False):
    ledger=_slot_frame.get()
    if (ledger is None or n<8192 or n>2_000_000 or not 0<=count<=512
            or type(ids) is not np.ndarray or ids.dtype!=np.int32 or ids.ndim!=1
            or type(starts) is not np.ndarray or starts.dtype!=np.int32
            or starts.shape!=ids.shape or not len(ids)):
        return None
    key=(len(ids),n,count)
    found=ledger.get(key)
    if found is not None:
        if np.array_equal(ids,found.ids) and np.array_equal(starts,found.starts):
            return found
        return None
    # Reserve space for both expansions, the two witness columns, tri_count,
    # normalized faces and the used-slot list before allocating.
    cost=2048+len(ids)*20+n*4+(n-2*len(ids))*np.dtype(np.intp).itemsize+(count+1)*8
    if (not create or len(ledger)>128 or starts[0]!=0 or n<3*len(ids)
            or cost>ledger[None]):
        return None
    counts=np.diff(np.r_[starts,n])
    if np.any(counts<3) or int(counts.sum())!=n:return None
    row=_SlotRows(ids,starts,count,counts)
    ledger[key]=row
    ledger[None]-=cost
    return row


_MAX_MARKS = 4096
_MAX_ORIENTATION_BYTES = 64 * 1024**2
_MOTION_CATEGORIES = 8 | 32


@dataclass
class CapturedMarks:
    name: str
    object_id: int
    world: np.ndarray
    vertices: np.ndarray
    pairs: np.ndarray
    corners: np.ndarray
    marked: np.ndarray
    sharp: np.ndarray
    counts: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    centers: np.ndarray
    names: np.ndarray
    meta: dict
    layers: tuple
    source_vertices: object = None
    solo_sharp: object = None
    encoded_materials: object = None


def _rna(collection, name, width, dtype):
    from .geometry import _array, _live_columns
    token = _live_columns.set(True)
    try:
        return _array(collection,name,width,dtype)
    finally:
        _live_columns.reset(token)


def _flag(mesh, name):
    attribute = mesh.attributes.get(name)
    if (attribute is None or attribute.domain != 'EDGE'
            or attribute.data_type != 'BOOLEAN' or len(attribute.data) != len(mesh.edges)):
        return np.zeros(len(mesh.edges), dtype=bool)
    return _rna(attribute.data, 'value', 1, np.bool_)


def _subset(collection, field, indices, width, dtype):
    # Dense marks are common on a styled character. One RNA call amortizes the
    # native/Python boundary. Very sparse requests avoid touching a large mesh.
    # Polygon center/normal/material properties are computed per face by
    # Blender. For a sparse set, foreach_get would evaluate every polygon.
    rate = 12 if field in {'normal','center','material_index'} else 256
    if len(indices) > max(24, len(collection) // rate):
        return _rna(collection, field, width, dtype)[indices]
    values = [getattr(collection[int(i)], field) for i in indices] if width == 1 else [
        tuple(getattr(collection[int(i)], field)) for i in indices]
    shape = (-1,) if width == 1 else (-1, width)
    return np.asarray(values, dtype=dtype).reshape(shape)



def _paired_faces_s(mesh, ids):
    # The two stock _subset calls have the same sparse threshold. Never
    # switch bulk foreach_get to Python or visit a polygon outside support.
    if (_slot_frame.get() is None or type(ids) is not np.ndarray
            or ids.ndim != 1 or ids.dtype != np.int32 or not ids.flags.c_contiguous
            or not 32 <= len(ids) <= 2*_MAX_MARKS):
        return None
    try:
        import bpy
    except ImportError:
        return None
    if type(mesh) is not bpy.types.Mesh:
        return None
    faces = mesh.polygons
    if len(ids) > max(24, len(faces)//12) or ids.min() < 0 or ids.max() >= len(faces):
        return None
    try:
        # tolist converts the int32 indices at once. Only value tuples enter
        # the temporary list. Keep the original float32 rounding before widening.
        rows = []
        for i in ids.tolist():
            face = faces[i]
            x, y, z = face.normal
            a, b, c = face.center
            rows.append((x, y, z, a, b, c))
        table = np.asarray(rows, dtype=np.float32)
        return table[:, :3].astype(np.float64), table[:, 3:].astype(np.float64)
    except (AttributeError, IndexError, ReferenceError, RuntimeError,
            TypeError, ValueError, OverflowError, MemoryError):
        # Run both original getters, including their exception order.
        return None


def _paint_layers(mesh, vertices, corners, names=True):
    result = []
    for attr in mesh.color_attributes:
        if names is not True and attr.name not in names:
            continue
        if attr.domain not in ('POINT', 'CORNER'):
            continue
        selection = vertices if attr.domain == 'POINT' else corners
        read = _rna if isinstance(selection,slice) else lambda c,f,w,t:_subset(c,f,selection,w,t)
        linear=read(attr.data,'color',4,np.float32)
        if attr.data_type == 'BYTE_COLOR':
            srgb=read(attr.data,'color_srgb',4,np.float32)
            srgb[:, 3] = linear[:, 3]
        else:
            srgb = linear.copy()
            rgb = srgb[:, :3]
            srgb[:, :3] = np.where(rgb <= .0031308, 12.92*rgb, 1.055*np.maximum(rgb, 0)**(1/2.4)-.055)
        result.append(dict(name=attr.name, domain=attr.domain, linear_rgba=linear, srgb_rgba=srgb))
    return PreparedLayers(result)


def _sparse_incidence(loop_edges, starts, loop_vertices, edge_ids, pairs):
    """First/last support in loop order with the source endpoint orientation."""
    mark = np.full(int(loop_edges.max(initial=-1))+1, -1, dtype=np.int32)
    if len(mark) <= int(edge_ids.max(initial=-1)):
        mark = np.full(int(edge_ids.max())+1, -1, dtype=np.int32)
    mark[edge_ids] = np.arange(len(edge_ids))
    loops = np.flatnonzero(mark[loop_edges] >= 0)
    rows = mark[loop_edges[loops]]
    counts = np.bincount(rows, minlength=len(edge_ids)).astype(np.int32)
    first = np.full(len(edge_ids), len(loop_edges), np.int32)
    last = np.full(len(edge_ids), -1, np.int32)
    np.minimum.at(first, rows, loops)
    np.maximum.at(last, rows, loops)
    support = np.column_stack((first, last))
    present = counts > 0
    polygons = np.zeros((len(edge_ids), 2), np.int32)
    corner_pairs = np.full((len(edge_ids), 2, 2), -1, np.int32)
    if np.any(present):
        attached = support[present]
        poly = np.searchsorted(starts, attached, side='right')-1
        polygons[present] = poly
        next_start = np.r_[starts[1:], len(loop_edges)]
        follows = np.where(attached+1 == next_start[poly], starts[poly], attached+1)
        flip = loop_vertices[attached] != pairs[present, 0, None]
        corner_pairs[present, :, 0] = np.where(flip, follows, attached)
        corner_pairs[present, :, 1] = np.where(flip, attached, follows)
    return counts, polygons, corner_pairs


def _candidate_slots(obj, slots, selection_context, groups, categories):
    """Conservative per-object gate, including the invalid material sentinel."""
    from .selector_bindings import face_membership
    # One extra empty slot represents polygons with invalid material indices.
    indices = np.arange(len(slots)+1, dtype=np.int32)
    meta = selection_context.metadata(obj, slots, indices)
    names = np.asarray([s.name if s else '' for s in slots]+[''], dtype=str)
    masks = [np.zeros(len(indices),bool), np.zeros(len(indices),bool)]
    whole = [False, False]
    for group in groups:
        roles = _roles((group,), categories)[:2]
        if not any(roles):
            continue
        all_faces, selected = face_membership(obj.name, names, group, meta)
        for i, active in enumerate(roles):
            if active:
                whole[i] |= all_faces
                masks[i] |= selected
    return whole,masks


def _eligible_edges(obj, slots, selection_context, groups, categories, marked, sharp,
                    loops, starts, material_ids, *, allowed_slots=None):
    """Conservative admission only. Ownership and face side still use the full plan."""
    whole,masks=allowed_slots or _candidate_slots(obj,slots,selection_context,groups,categories)
    result = []
    shared=_slot_rows(material_ids,starts,len(loops),len(slots))
    if shared is None:
        counts = np.diff(np.r_[starts,len(loops)])
        slots_used = np.where((material_ids>=0)&(material_ids<len(slots)),material_ids,len(slots))
    for enabled, allowed, candidates in zip(whole, masks, (marked,sharp)):
        if enabled:
            result.append(candidates)
        else:
            hit = np.zeros(len(candidates), bool)
            if allowed.any():
                if (shared is not None and type(allowed) is np.ndarray
                        and allowed.dtype==np.bool_ and allowed.shape==(shared.count+1,)):
                    # Normalization proves every index is in [0,count].
                    hit[loops[np.take(allowed,shared.corner,mode='clip')]] = True
                elif shared is not None:
                    hit[loops[np.repeat(allowed[shared.faces],shared.tri_count+2)]] = True
                else:
                    hit[loops[np.repeat(allowed[slots_used],counts)]] = True
            result.append(candidates & hit)
    return result


def _admit(marked, smooth):
    """Preserve marks ahead of creases, then restore source edge order."""
    main = np.flatnonzero(marked)
    if len(main) >= _MAX_MARKS:
        return main[:_MAX_MARKS]
    extra = np.flatnonzero(smooth & ~marked)[:_MAX_MARKS-len(main)]
    return np.sort(np.concatenate((main, extra)))


def _capture(obj, evaluated, object_id, selection_context, *, marked_enabled, sharp_enabled,
             read_paint, materials=None, eligible_groups=None, categories=()):
    mesh = evaluated.data
    if mesh is None or not len(mesh.edges):
        return None, 0
    def loop_ids(name, field, limit):
        attr = mesh.attributes.get(name)
        if (attr is not None and attr.domain == 'CORNER' and attr.data_type == 'INT'
                and len(attr.data) == len(mesh.loops) and len(mesh.loops)):
            ids = _rna(attr.data, 'value', 1, np.int32)
            if ids.min() >= 0 and ids.max() < limit:
                return ids
        return _rna(mesh.loops, field, 1, np.int32)
    marked = _flag(mesh, 'freestyle_edge')
    sharp = _flag(mesh, 'sharp_edge') if selection_context is not None else np.zeros(len(mesh.edges),bool)
    explicit = sharp
    if not sharp_enabled and not marked.any():
        return None, 0
    starts = loop_edges = material_ids = None
    if selection_context is not None:
        flat = mesh.attributes.get('sharp_face')
        if flat is not None:
            if flat.domain=='FACE' and flat.data_type=='BOOLEAN' and len(flat.data)==len(mesh.polygons):
                flags = _rna(flat.data, 'value', 1, np.bool_)
            else:
                flags = ~_rna(mesh.polygons, 'use_smooth', 1, np.bool_)
            if flags.any():
                # Same multi-face rule as geometry.Mesh (including nonmanifold edges).
                from ._mesh_topology import smoothing_flags
                loop_edges = loop_ids('.corner_edge','edge_index',len(mesh.edges))
                starts = _rna(mesh.polygons,'loop_start',1,np.int32)
                loop_faces = np.repeat(np.arange(len(flags),dtype=np.int32), np.diff(np.r_[starts,len(loop_edges)]))
                sharp = smoothing_flags(sharp, ~flags, loop_edges, loop_faces,
                                        np.bincount(loop_edges,minlength=len(mesh.edges)))
    # Never remove the other predicate on an admitted edge. A disabled competing
    # LineSet may still own it under the exact router's priority rule.
    wanted_marks = marked if marked_enabled else np.zeros_like(marked)
    wanted_smooth = sharp if sharp_enabled else np.zeros_like(sharp)
    edge_ids = np.flatnonzero(wanted_marks | wanted_smooth)
    count = len(edge_ids)
    if not count:
        return None, 0
    slots = materials if materials is not None else [item.material for item in evaluated.material_slots]
    allowed=None
    if selection_context is not None and eligible_groups is not None:
        # Exclude unrelated meshes before reading corners, positions,
        # polygon normals and paint. Never remove the competing predicate
        # from an admitted edge; exact group routing still happens later.
        allowed=_candidate_slots(obj,slots,selection_context,eligible_groups,categories)
        whole,masks=allowed
        if not any(whole) and not any(m.any() for m in masks):return None,count
    if selection_context is not None and loop_edges is None:
        loop_edges = loop_ids('.corner_edge','edge_index',len(mesh.edges))
        starts = _rna(mesh.polygons,'loop_start',1,np.int32)
    if count > _MAX_MARKS or (count>128 and allowed is not None and not any(whole)):
        if allowed is not None:
            column=mesh.attributes.get('material_index')
            if (column is not None and column.domain=='FACE' and column.data_type=='INT'
                    and len(column.data)==len(mesh.polygons)):
                material_ids=_rna(column.data,'value',1,np.int32)
            else:
                material_ids=_rna(mesh.polygons,'material_index',1,np.int32)
            wanted_marks, wanted_smooth = _eligible_edges(
                obj, slots, selection_context, eligible_groups, categories,
                wanted_marks, wanted_smooth, loop_edges, starts, material_ids,allowed_slots=allowed)
        edge_ids = _admit(wanted_marks, wanted_smooth)
        if not len(edge_ids):
            return None, count
    pairs = _subset(mesh.edges, 'vertices', edge_ids, 2, np.int32)
    points, inverse = np.unique(pairs, return_inverse=True)
    positions = _subset(mesh.vertices, 'co', points, 3, np.float32).astype(np.float64)
    if selection_context is None:
        return CapturedMarks(obj.name, object_id, np.asarray(evaluated.matrix_world, np.float64),
                             positions, inverse.reshape(-1, 2), None, marked[edge_ids], sharp[edge_ids],
                             None, None, None, None, None, None, ()), count
    loop_vertices = loop_ids('.corner_vert','vertex_index',len(mesh.vertices))
    counts, support, corners = _sparse_incidence(
        loop_edges, starts, loop_vertices, edge_ids, pairs)
    polygons, face_index = np.unique(support[counts > 0], return_inverse=True)
    support[counts > 0] = face_index.reshape(-1, 2)
    pair_s = _paired_faces_s(mesh, polygons)
    if pair_s is None:
        normals = _subset(mesh.polygons, 'normal', polygons, 3, np.float32).astype(np.float64)
        centers = _subset(mesh.polygons, 'center', polygons, 3, np.float32).astype(np.float64)
    else:
        normals, centers = pair_s
    indices = mesh.attributes.get('material_index')
    if material_ids is not None:
        material_ids = material_ids[polygons]
    elif (indices is not None and indices.domain == 'FACE' and indices.data_type == 'INT'
            and len(indices.data) == len(mesh.polygons)):
        material_ids = _rna(indices.data,'value',1,np.int32)[polygons]
    else:
        material_ids = _subset(mesh.polygons, 'material_index', polygons, 1, np.int32)
    from .material_arrays import names_for_faces
    names=names_for_faces([item.name if item else '' for item in slots],material_ids,str)
    if read_paint:
        ids = corners >= 0
        corner_ids, corner_index = np.unique(corners[ids], return_inverse=True)
        corners[ids] = corner_index
        layers = _paint_layers(mesh, points, corner_ids, read_paint)
    else:
        layers = PreparedLayers([])
    meta = selection_context.metadata(obj, slots, material_ids)
    standalone = None
    if explicit.any():
        from .geometry import standalone_sharp
        chosen = np.flatnonzero(explicit)
        standalone = standalone_sharp(explicit,_subset(mesh.edges,'vertices',chosen,2,np.int32))[edge_ids]
    return CapturedMarks(obj.name, object_id, np.asarray(evaluated.matrix_world, np.float64),
                         positions, inverse.reshape(-1, 2), corners, marked[edge_ids], sharp[edge_ids],
                         counts, support, normals, centers, names, meta, layers, points,standalone), count


def _groups(plan):
    batches = line_hierarchy.batches(plan)
    if batches is None:
        return [sorted(plan['groups'], key=lambda g: g['priority'], reverse=True)]
    by_id = {g['id']: g for g in plan['groups']}
    return [sorted((by_id[i] for i in ids), key=lambda g: g['priority'], reverse=True)
            for line, ids in batches if not line.get('elements_only', False)]


def _roles(groups, categories):
    marked = sharp = False
    paint, all_layers = set(), False
    for group in groups:
        if group.get('line_options', {}).get('elements_only', False) or not group['visible_enabled']:
            continue
        edge_sources = group.get('edge_sources')
        if edge_sources and edge_sources['enabled']:
            allowed = {r['category'] for r in edge_sources['routes'] if r['enabled'] and r['channel'] == 'VISIBLE'}
            marked |= 'selected' in allowed
            sharp |= 'smooth' in allowed
        elif not group.get('wire_sources', {}).get('enabled', False):
            marked |= 'selected' in categories and group['marked_enabled'] is not False
            sharp |= 'smoothing' in categories and group['smoothing_enabled'] is not False
        for brush in group['brushes'].values():
            for item in (brush['width_map'],brush['alpha_map']):
                if item is not None:
                    selection = item.get('selection',{})
                    if set(selection) == {'name'}:
                        paint.add(selection['name'])
                    else:
                        # Ordinal maps require the complete author ordering.
                        all_layers = True
    return marked, sharp, True if all_layers else tuple(sorted(paint))


def _may_own_marks(data, batch):
    """Skip a whole layer only when no owner matches any captured face.

    Use the unexpanded table, since all four facing combinations reference
    these same materials. Never remove competitors from an admitted layer.
    """
    from .selector_bindings import face_membership
    for group in batch:
        whole, faces = face_membership(data.name, data.names, group, data.meta)
        if whole or faces.any():
            return True
    return False


def _facing(data, view, perspective):
    local_view = np.linalg.inv(view @ data.world)
    toward = (local_view[:3, 3]-data.centers if perspective else local_view[:3, 2])
    return np.sum(data.normals*toward, axis=1) >= 0


def _routing_mesh(data, view, perspective, orientations):
    """View predicates shared by independent layers on a single mesh."""
    try:
        inverse_world = np.linalg.inv(data.world[:3, :3])
        facing = _facing(data, view, perspective) if orientations is None else orientations
    except np.linalg.LinAlgError:
        return
    silhouette = np.zeros(len(data.marked), bool)
    material = silhouette.copy()
    normal_angle = np.zeros(len(silhouette), np.float64)
    if len(facing):
        silhouette = (data.counts == 2) & (facing[data.faces[:, 0]] != facing[data.faces[:, 1]])
        material = (data.counts == 2) & (data.names[data.faces[:, 0]] != data.names[data.faces[:, 1]])
        normals = data.normals@inverse_world
        normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], np.finfo(np.float64).tiny)
        dot = np.einsum('ij,ij->i', normals[data.faces[:, 0]], normals[data.faces[:, 1]])
        normal_angle = np.rad2deg(np.arccos(np.clip(dot, -1, 1)))
    opened = data.counts == 1
    kind = np.zeros(len(data.marked), np.int8)
    kind[data.sharp] = 3
    kind[data.counts <= 1] = 2
    kind[silhouette] = 1
    kind[data.marked] = 4
    predicates = dict(silhouette=silhouette, smoothing=data.sharp, material=material, selected=data.marked,
                      normal_angle=normal_angle, object_parent=silhouette | opened, object_open=opened)
    return source_routes.MeshArrays(data.name, kind, data.counts, data.faces[:,0], data.faces[:,1],
              data.names, facing, len(kind), np.zeros(len(kind), bool), predicates, data.meta)


def _select(data, groups, actuals, controls, view, perspective, categories, include_open, *, orientations=None, shared=None):
    """Reuse sparse author routing, with the interaction contour parent as a proxy."""
    rows = shared if shared is not None else _routing_mesh(data,view,perspective,orientations)
    if rows is None:
        return
    if source_routes.active(groups):
        runtime = {name: control.enabled for name, control in controls.items()}
        routed = source_routes.select_plan(rows, groups, actuals, runtime,
                                            source_categories=categories, include_open=include_open,
                                            visibility='VISIBLE')
        for selection in routed.selections:
            take = (selection.category_bits & _MOTION_CATEGORIES) != 0
            if np.any(take):
                yield (groups[selection.group_index], selection.slot, selection.actual,
                       selection.ids[take], selection.sides[take], selection.category_bits[take])
        return
    from .selector_bindings import face_membership
    # Legacy route filtering edits kinds in place. Never modify a layer's
    # input predicates or let a previous layer's filters win.
    kind = rows.raw_kinds.copy()
    facing = rows.facing
    if 'selected' not in categories:
        kind[np.isin(kind, (1, 2, 4))] = 0
    if 'smoothing' not in categories:
        kind[kind == 3] = 0
    if not include_open:
        kind[kind == 2] = 0
    owners = np.full(len(kind), -1, np.int32)
    sides = np.zeros(len(kind), np.int8)
    for gi, group in enumerate(groups):
        whole, selected = face_membership(data.name, data.names, group, data.meta)
        if whole:
            m0 = m1 = np.ones(len(kind), bool)
        elif len(selected):
            m0, m1 = (selected[data.faces[:, i]] & (data.counts > 0) for i in range(2))
        else:
            continue
        choose = (owners < 0) & (m0 | m1) & (kind > 0)
        owners[choose] = gi
        prefer1 = ~m0 & m1
        if len(facing):
            prefer1 |= m1 & facing[data.faces[:, 1]] & ~facing[data.faces[:, 0]]
        sides[choose & prefer1] = 1
    for gi, group in enumerate(groups):
        control = controls.get(group['id'])
        if not group['visible_enabled'] or (control is not None and not control.enabled):
            continue
        for value, gate, slot, bit in ((4, 'marked_enabled', 'marked_brush', 32),
                                       (3, 'smoothing_enabled', 'smoothing_brush', 8)):
            if group[gate] is False:
                continue
            ids = np.flatnonzero((owners == gi) & (kind == value))
            if len(ids):
                slot = slot if slot in group['brushes'] else 'brush'
                yield group, slot, actuals[(group['id'], slot)], ids, sides[ids], np.full(len(ids), bit, np.uint16)


def _color_policies(plan, scene):
    payload = plan['raw']['request'].get('toon_line_material_colors')
    if payload is None:
        return ()
    from ..toon_workflow_addon import line_material_colors as author
    result = []
    for row in payload['policies']:
        if not row['amount']:
            continue
        source = row['source']
        if source['kind'] == 'AUTHOR_RGB':
            rgb = source['color']
        elif source['kind'] == 'NODE_RGBA':
            import bpy
            material = bpy.data.materials.get(row['material']['name'])
            rgb = author._source(material, source, scene)[0] if material and not material.library else None
        else:
            rgb = None
        target = None if rgb is None else np.asarray(rgb)*row['gain']*np.asarray(row['tint'])
        bits = sum(author.BITS[author.CATEGORIES.index(name)] for name in row['categories'])
        result.append((key(row['material']), frozenset(row['groups']), bits, row['amount'], target))
    return result


class InkPalette:
    """Compact per-material overrides shared by both motion backends.

    Function colors prefer the first support, then category. Author
    material tints use document order and match either support. UV ink
    remains a per-fragment effect in the stationary render.
    """
    def __init__(self,plan,scene,bits):
        self.codes={}
        self.functions={}
        self.policies=[]
        def code(material):
            return self.codes.setdefault(material,len(self.codes)+1)
        ext=plan['raw']['request'].get('line_functions') or {}
        for row in ext.get('containers',()):
            for name,bit in zip(line_functions.CATEGORIES,line_functions.BITS):
                rule=row['overrides'][name]
                if bits&bit and rule['on']:
                    for ref in row['materials']:
                        self.functions[code(key(ref))]=rule['amount'],np.float32(rule['color'])
                    break
        for material,groups,category,amount,target in _color_policies(plan,scene):
            if bits&category:
                self.policies.append((code(material),groups,amount,target))

    def __bool__(self):
        return bool(self.codes)

    def apply(self,rgb,left,right,group):
        if not self or not len(rgb):return
        available=np.ones(len(rgb),bool)
        for side in (left,right):
            for label,(amount,color) in self.functions.items():
                match=available & (side==label)
                if match.any():
                    rgb[match]=rgb[match]*(1-amount)+color*amount
                    available[match]=False
        available.fill(True)
        for label,allowed,amount,target in self.policies:
            if allowed and group not in allowed:continue
            match=available & ((left==label)|(right==label))
            if match.any():
                if target is not None:
                    rgb[match]=rgb[match]*(1-amount)+target*amount
                available[match]=False

    def slots(self,names):
        return np.fromiter((self.codes.get(name,0) for name in names),np.int32,count=len(names))

    def face_codes(self,mesh,triangles):
        faces=mesh.triangle_polygons[triangles]
        names=mesh.selector_meta['materials']
        if not len(names):return np.zeros(len(faces),np.int32)
        if names.strides==(0,):
            return np.full(len(faces),self.codes.get(names[0],0),np.int32)
        ids,inverse=np.unique(faces,return_inverse=True)
        return self.slots(names[ids])[inverse.ravel()]


def _colors(data, ids, bits, group, brush, material_functions, ink_policies):
    rgb = np.tile(np.asarray(brush['color'], np.float32), (len(ids), 1))
    keep = np.ones(len(ids), bool)
    if not len(ids) or not len(data.meta['materials']) or not (material_functions or ink_policies):
        return rgb, keep
    # Material functions prefer the lower support face, then category order.
    source=data.meta['materials']
    # Comparing large UTF-32 strings on every facing variant of an edge
    # is costly. Deduplicate once over the original support faces.
    labels=getattr(data,'encoded_materials',None)
    if labels is None:
        if source.strides==(0,):
            names={source[0]:0}
            codes=np.zeros(len(source),np.int32)
        else:
            names={}
            codes=np.fromiter((names.setdefault(k,len(names)) for k in source),np.int32,count=len(source))
        data.encoded_materials=labels=(names,codes)
    names,codes=labels
    materials = codes[np.sort(data.faces[ids], axis=1)]
    attached = data.counts[ids] > 0
    available = attached.copy()
    for column in materials.T:
        for material, overrides in material_functions.items():
            if material not in names:continue
            eligible = available & (column == names[material])
            if not eligible.any():
                continue
            for name, bit in zip(line_functions.CATEGORIES, line_functions.BITS):
                row = overrides[name]
                if row['on']:
                    chosen = eligible & ((bits & bit) != 0)
                    rgb[chosen] = rgb[chosen]*(1-row['amount']) + np.asarray(row['color'])*row['amount']
                    eligible[chosen] = available[chosen] = False
    available = attached.copy()
    for material, groups, category, amount, target in ink_policies:
        if groups and group not in groups:
            continue
        if material not in names:continue
        code=names[material]
        chosen = available & ((bits & category) != 0) & ((materials[:,0]==code)|(materials[:,1]==code))
        if target is None:
            keep[chosen] = False  # requires exact per-fragment UV ink
        else:
            rgb[chosen] = rgb[chosen]*(1-amount) + target*amount
        available[chosen] = False
    return rgb, keep


def _short_authored_components(edges, projected, cut=None):
    """Identify whole short authored paths, not tiny pieces left by occlusion.

    At most _MAX_MARKS edges are admitted per mesh. Connectivity is computed
    before any per-pixel depth decisions, using mesh identity rather than
    merging unrelated nearby points in screen space.
    """
    count = len(edges)
    if not count:
        return np.zeros(0, bool)
    groups = np.arange(count, dtype=np.int32)
    _, inverse = np.unique(edges.reshape(-1), return_inverse=True)
    labels = np.empty(int(inverse.max())+1, np.int32)
    while True:
        labels.fill(count)
        np.minimum.at(labels, inverse, np.repeat(groups, 2))
        joined = labels[inverse].reshape(-1,2)
        nxt = np.minimum(joined[:,0],joined[:,1])
        nxt = nxt[nxt]
        if np.array_equal(nxt,groups):
            break
        groups = nxt
    span = np.zeros((count,2), np.float32)
    lo = np.full_like(span,np.inf)
    hi = np.full_like(span,-np.inf)
    np.minimum.at(lo, groups, np.minimum(projected[:,0,:2], projected[:,1,:2]))
    np.maximum.at(hi, groups, np.maximum(projected[:,0,:2], projected[:,1,:2]))
    # Motion's automatic filter now requires 13 connected samples including
    # its faint fringe. Keep a complete authored path independent until
    # even a one-pixel stroke can supply those samples at every alignment.
    full = np.maximum(hi[:,0]-lo[:,0],hi[:,1]-lo[:,1]) < 13.
    if cut is not None:
        # A clipped stroke can enter the picture as a two-pixel sliver.
        # Only complete short paths receive the author's endpoint exemption.
        full[groups[cut]] = False
    return full[groups]


def _segments(world, pairs, objects, widths, inks, view, mvp, width, height, max_gain=1., profiles=()):
    # Clip the centre line to a guard band. Widths are full pixel diameters,
    # and the box filter contributes another half pixel. Depth planes stay exact.
    padding = float(np.max(widths,initial=0.))*.5*max_gain + .5
    projected, picked, source_u = project_segments(
        world, mvp, width, height, with_parameters=True, padding=padding)
    if not len(picked):
        return None
    old = world[picked]
    clipped = old[:, 0, None]+source_u[:, :, None]*(old[:, 1]-old[:, 0])[:, None]
    clip_w = clipped @ mvp[3, :3]+mvp[3, 3]
    source_w = old @ mvp[3, :3]+mvp[3, 3]
    # Interpolate preview widths along their projected source. A behind-eye
    # endpoint cannot supply an onscreen arclength, so use the clipped source-u.
    denominator = (1-source_u)*source_w[:, 0, None]+source_u*source_w[:, 1, None]
    t = np.divide(source_u*source_w[:, 1, None], denominator, out=source_u.copy(),
                  where=(denominator>0)&(source_w>0).all(axis=1)[:, None])
    row_widths = widths[picked, 0, None]+t*(widths[picked, 1]-widths[picked, 0])[:, None]
    row_alpha = inks[picked, 3, None]+t*(inks[picked, 4]-inks[picked, 3])[:, None]
    if profiles:
        eye = np.linalg.inv(view)[:3, 3]
        for lo, hi, curve in profiles:
            active = (picked>=lo) & (picked<hi)
            dist = np.linalg.norm(clipped[active]-eye, axis=2)
            row_widths[active] *= np.interp(dist, curve[:,0], curve[:,1])
            row_alpha[active] *= np.interp(dist, curve[:,0], curve[:,2])
    depths = -(clipped @ view[2, :3]+view[2, 3])
    valid = np.isfinite(depths).all(axis=1) & (clip_w>0).all(axis=1)
    valid &= source_u[:,1] > source_u[:,0]
    # A line parallel to the viewing ray has no projected path. Confirm
    # exact collapse before float32 conversion, not by a screen-size cutoff.
    collapsed = np.flatnonzero(valid & (projected[:,0,0]==projected[:,1,0])
                                   & (projected[:,0,1]==projected[:,1,1]))
    if len(collapsed):
        uv = (clipped[collapsed] @ mvp[:2,:3].T + mvp[:2,3]) / clip_w[collapsed,:,None]
        valid[collapsed] = np.any(uv[:,0] != uv[:,1],axis=1)
    if not valid.any():
        return None
    source = picked[valid]
    cut = (source_u[valid,0] > 0.) | (source_u[valid,1] < 1.)
    # A marked line has authored endpoints. A generated sharp/smoothing
    # boundary can collapse to a dot at distance and needs normal support.
    owners = np.abs(objects[source]).astype(np.float32)
    marked = objects[source]>0
    if marked.any():
        keep = _short_authored_components(pairs[source[marked]], projected[valid][marked], cut[marked])
        owners[marked] *= np.where(keep,-1.,1.)
    return (np.concatenate((projected[valid, :, :2], depths[valid, :, None], clip_w[valid, :, None]), axis=2),
            row_widths[valid], inks[picked[valid], :3], row_alpha[valid],
            owners)


@dataclass(frozen=True,slots=True)
class WorldBatch:
    image: object
    count: int
    origin: object = None
    reductions: bool = False


@dataclass(frozen=True,slots=True)
class PenBatch:
    """Only a view with short, uncut authored strokes needs two depth tests."""
    geometry: object


def _shader(*,world=False):
    import gpu
    info = gpu.types.GPUShaderCreateInfo()
    if world:
        from .motion_distance import LOOKUP
        info.vertex_in(0,'VEC2','corner')
        info.sampler(1,'FLOAT_2D','markRows')
        info.push_constant('MAT4','marksMVP')
        info.push_constant('VEC4','markDepth')
        info.sampler(3,'FLOAT_2D','nearTree')
    else:
        for i,(kind,name) in enumerate((('VEC2','corner'),('VEC4','firstPoint'),
            ('VEC4','lastPoint'),('VEC2','lineWidths'),('VEC3','lineColor'),
            ('VEC2','lineAlpha'),('FLOAT','sourceObject'))):
            info.vertex_in(i,kind,name)
    # Keep the anchor in the instance texture. Reserve room for Blender's
    # own draw constants under the portable 128-byte Vulkan limit.
    info.push_constant('VEC4', 'markView')
    if world:
        # Camera relative to the same high-precision origin as the rows.
        # Signed footprint preserves the projection kind without another slot.
        info.push_constant('VEC4', 'eyeFoot')
    else:
        info.push_constant('FLOAT', 'perspective')
        info.push_constant('FLOAT', 'pixelFootprint')
    info.push_constant('FLOAT', 'widthGain')
    info.push_constant('INT', 'visibilityMode')
    info.sampler(0, 'FLOAT_2D', 'surfaces')
    info.sampler(2, 'FLOAT_2D', 'blockers')
    varying = gpu.types.GPUStageInterfaceInfo('toon_motion_marks')
    if world:
        varying.flat('VEC3','startA')
        varying.flat('VEC3','startB')
    for kind, name in (('VEC4','a'), ('VEC4','b'), ('VEC2','widths'), ('VEC3','ink'),
                       ('VEC2','alphas'), ('FLOAT','owner')):
        varying.flat(kind, name)
    info.vertex_out(varying)
    info.fragment_out(0, 'VEC4', 'result')
    info.depth_write('ANY')
    vertex="""
        bool plane(float u,float v,inout vec2 rangeT) {
            if(min(u,v)>=0.)return true;
            if(max(u,v)<0.)return false;
            float t=u/(u-v);
            if(u<0.)rangeT.x=max(rangeT.x,t);
            else rangeT.y=min(rangeT.y,t);
            return rangeT.x<rangeT.y;
        }
        void main() {
            // Exactly four aligned texels per stroke. No duplicated endpoints
            // in a six-vertex CPU stream and no view-dependent repacking.
            int offset=(gl_InstanceID+1)*4;
            ivec2 q0=ivec2(offset&2047,offset>>11);
            vec4 firstPoint=texelFetch(markRows,q0,0);
            vec4 lastPoint=texelFetch(markRows,q0+ivec2(1,0),0);
            vec4 weights=texelFetch(markRows,q0+ivec2(2,0),0);
            vec2 lineWidths=weights.xy,lineAlpha=weights.zw;
            vec4 pigment=texelFetch(markRows,q0+ivec2(3,0),0);
            ink=pigment.rgb;
            widths=lineWidths*widthGain;
            alphas=lineAlpha;owner=firstPoint.w;
            {
                gl_Position=vec4(2.,2.,2.,1.);
                vec4 u=vec4(firstPoint.xyz,1.),v=vec4(lastPoint.xyz,1.);
                vec4 x=marksMVP*u,y=marksMVP*v;
                vec2 t=vec2(0.,1.);
                if(!plane(x.w+x.z,y.w+y.z,t)||!plane(x.w-x.z,y.w-y.z,t))return;
                float padding=max(lineWidths.x,lineWidths.y)*8.+1.;
                vec2 limit=1.+padding/markView.xy;
                if(!plane(x.w*limit.x+x.x,y.w*limit.x+y.x,t) ||
                   !plane(x.w*limit.x-x.x,y.w*limit.x-y.x,t) ||
                   !plane(x.w*limit.y+x.y,y.w*limit.y+y.y,t) ||
                   !plane(x.w*limit.y-x.y,y.w*limit.y-y.y,t))return;
                vec4 c=mix(x,y,t.x),e=mix(x,y,t.y);
                if(min(c.w,e.w)<=0.)return;
                a=vec4((c.xy/c.w+1.)*.5*markView.xy,dot(markDepth,mix(u,v,t.x)),c.w);
                b=vec4((e.xy/e.w+1.)*.5*markView.xy,dot(markDepth,mix(u,v,t.y)),e.w);
                startA=mix(u.xyz,v.xyz,t.x);
                startB=mix(u.xyz,v.xyz,t.y);
                if(all(equal(a.xy,b.xy)))return;
                if(t.x>0. || t.y<1.){
                    vec2 q=(min(x.w,y.w)>0.) ? t*y.w/vec2(c.w,e.w) : t;
                    widths=mix(lineWidths.xx,lineWidths.yy,q)*widthGain;
                    alphas=mix(lineAlpha.xx,lineAlpha.yy,q);
                }
                if(pigment.w>0.) {
                    ivec2 profile=ivec2(lastPoint.w,pigment.w);
                    vec2 first=cameraGain(markRows,profile,distance(startA,eyeFoot.xyz));
                    vec2 last=cameraGain(markRows,profile,distance(startB,eyeFoot.xyz));
                    widths*=vec2(first.x,last.x);
                    alphas*=vec2(first.y,last.y);
                }
            }
    """ if world else """
        void main() {
            a=firstPoint; b=lastPoint; widths=lineWidths*widthGain; ink=lineColor;
            alphas=lineAlpha; owner=sourceObject;
            if(markView.w<0. && owner>=0.){gl_Position=vec4(2.,2.,2.,1.);return;}
    """
    info.vertex_source((LOOKUP if world else '')+vertex+"""
            vec2 d=b.xy-a.xy;
            float len=length(d);
            vec2 along=len>0.0 ? d/len : vec2(1.0,0.0);
            vec2 across=vec2(-along.y,along.x);
            float r=max(widths.x,widths.y)*0.5+1.0;
            vec2 p=mix(a.xy,b.xy,corner.x)+r*(along*(corner.x*2.0-1.0)+across*corner.y);
            gl_Position=vec4(p/markView.xy*2.0-1.0,0.0,1.0);
        }
    """)
    from .motion_occlusion import WORLD_FRAGMENT,DEPTH_BREAK
    prefix=('#define VERIFY_SOURCE\n#define perspective (eyeFoot.w>0.?1.:0.)\n'
            '#define pixelFootprint abs(eyeFoot.w)\n'+WORLD_FRAGMENT+DEPTH_BREAK) if world else ''
    from .motion_mask import MASK_TEST
    info.fragment_source(prefix+MASK_TEST+"""
        float planeDepth(vec4 v, vec2 delta, float z, float limit, float tolerance, bool outside) {
            // Only used for samples on this stroke's own object. Clamping an
            // off-screen centre to the image edge can exceed the normal slope
            // limit. Accept a longer extrapolation only if it predicts the
            // actual centre depth, including for adjacent support samples.
            float shift=dot(v.zw,delta);
            float hit=perspective>0.5 ? v.y/(1.0+v.y*shift) : v.y+shift;
            bool close=abs(hit-v.y)<=limit || (outside && abs(hit-z)<=tolerance);
            return close && (perspective<0.5 || hit>0.) ? hit : v.y;
        }
        vec2 supported(vec4 v, vec2 delta, float z, float foot, float tolerance, bool outside) {
            float hit=planeDepth(v,delta,z,10.0*foot,tolerance,outside);
            float eps=max(max(1.e-6,abs(z)*2.e-6),0.025*foot);
            return 1.0-smoothstep(vec2(tolerance,eps),vec2(tolerance+0.4*foot,eps*2.),
                                  vec2(z-hit,abs(z-hit)));
        }
        void main() {
            vec2 d=b.xy-a.xy;
            vec2 p=gl_FragCoord.xy;
            float l2=dot(d,d);
            float t=l2>0.0 ? clamp(dot(p-a.xy,d)/l2,0.0,1.0) : 0.0;
            vec2 center=mix(a.xy,b.xy,t);
            float radius=mix(widths.x,widths.y,t)*0.5;
            float dist=length(p-center);
            float cover=clamp(radius+0.5-dist,0.0,1.0)-clamp(0.5-radius-dist,0.0,1.0);
            if (radius<=0.0 || cover<=0.0) discard;
            float z=mix(a.z,b.z,(t/b.w)/((1.0-t)/a.w+t/b.w));
            ivec2 size=textureSize(surfaces,0);
            vec2 uv=center*vec2(size)/markView.xy;
            ivec2 pixel=clamp(ivec2(floor(uv)),ivec2(0),size-1);
            vec4 hit=texelFetch(surfaces,pixel,0);
            // Evaluate the nearest triangle's plane at the actual line
            // centre. Nearest-texel depth alone alternates across a sloped
            // face as the view moves, leaving dots along an authored seam.
            float tolerance=0.0;
            float confidence=1.0;
            bool certain=false;
            #ifdef VERIFY_SOURCE
            float rayStep=pixelFootprint*markView.y/float(size.y)*(perspective>0.5 ? abs(z) : 1.0);
            int ownId=int(abs(owner)),second=ownId;
            bool inside=markView.z>0. && visibilityMode==0 &&
                       all(greaterThanEqual(uv,vec2(0.))) && all(lessThan(uv,vec2(size)));
            bool trace=inside && abs(z-hit.y)<12.*rayStep;
            float foreground=0.;
            #endif
            if (abs(hit.x) == abs(owner)) {
                float foot=pixelFootprint*markView.y/float(size.y)*(perspective>0.5 ? abs(z) : 1.0);
                vec2 offset=uv-(vec2(pixel)+0.5);
                tolerance=max(max(5.e-6,abs(z)*8.e-6),0.12*foot);
                float gap=z-hit.y;
                bool outside=any(lessThan(uv,vec2(0.))) || any(greaterThanEqual(uv,vec2(size)));
                #ifdef VERIFY_SOURCE
                if(inside && gap>=12.*foot && gap<96.*foot)
                    trace=depthBreak(pixel,size,hit,foot);
                #endif
                hit.y=planeDepth(hit,offset,z,8.0*foot,tolerance,outside);
                bool initiallyBlocked=z>hit.y+tolerance;
                // A grazing crease can round to an unrelated triangle on
                // the same object. Two local planes landing precisely on
                // the stroke give stronger evidence than a majority of
                // distant samples. Never override a different foreground
                // object, or a depth jump larger than a single subpixel.
                bool vote=z<=hit.y+max(foot,tolerance);
                if (vote
                    #ifdef VERIFY_SOURCE
                    || trace
                    #endif
                ) {
                    float count=0.0;
                    vec2 votes=vec2(0.0);
                    for (int i=0; i<4; i++) {
                        ivec2 dxy=i==0?ivec2(1,0):i==1?ivec2(-1,0):i==2?ivec2(0,1):ivec2(0,-1);
                        ivec2 tap=pixel+dxy;
                        if (any(lessThan(tap,ivec2(0))) || any(greaterThanEqual(tap,size))) continue;
                        vec4 other=texelFetch(surfaces,tap,0);
                        if (abs(other.x)==abs(owner)) {
                            count+=1.0;
                            votes+=supported(other,offset-vec2(dxy),z,foot,tolerance,outside);
                            #ifdef VERIFY_SOURCE
                            // At a depth discontinuity the nearest texel
                            // may have missed both the stroke and a thin
                            // strand in front of it. Only reject on a hit.
                            if(inside && gap < -foot && z > other.y+tolerance)
                                foreground=max(foreground,min(64.*foot,z-other.y));
                            #endif
                        }
                        #ifdef VERIFY_SOURCE
                        // A foreground sliver on an adjacent subpixel can
                        // run through a mark even when the centre texel
                        // belongs to the brush's own surface.
                        else if(second==ownId && other.x!=0. && abs(z-other.y)<12.*foot){
                            second=int(abs(other.x));
                        }
                        #endif
                    }
                    float aligned=vote?smoothstep(1.0,2.0,votes.y)*(1.-smoothstep(0.65*foot,foot,z-hit.y)):0.;
                    if (count>1.0) confidence=max(aligned,smoothstep(0.25,0.72,votes.x/count));
                    certain = votes.x >= count-0.1 && abs(z-hit.y)<=tolerance;
                    if (z>hit.y+tolerance && aligned>0.) {
                        confidence=aligned;
                        hit.y=z;
                    }
                }
                #ifdef VERIFY_SOURCE
                if(foreground>0. || (trace && (initiallyBlocked || confidence<.999 || second!=ownId))){
                    float u=(t/b.w)/((1.-t)/a.w+t/b.w);
                    vec3 start=mix(startA,startB,u)+texelFetch(markRows,ivec2(1,0),0).xyz;
                    vec3 anchor=texelFetch(markRows,ivec2(0),0).xyz;
                    int obstruction=centerContact(ivec2(ownId,second),start,anchor,marksMVP,markDepth.xyz,
                                                  center*2./markView.xy-1.,z,foot,max(foreground,max(gap,z-hit.y)));
                    // A neighbour vote can adjust confidence, but cannot
                    // overrule the sampled blocker on an incomplete walk.
                    if(obstruction>0 || (obstruction<0 && initiallyBlocked))discard;
                    if(obstruction==0 && trace){
                        confidence=1.;
                        hit.y=z;
                    }
                }
                #endif
            }
            #ifdef VERIFY_SOURCE
            else if(trace && hit.x!=0. && z<=hit.y){
                // A foreign owner may only *reject* a stroke here.
                float u=(t/b.w)/((1.-t)/a.w+t/b.w);
                vec3 start=mix(startA,startB,u)+texelFetch(markRows,ivec2(1,0),0).xyz;
                vec3 anchor=texelFetch(markRows,ivec2(0),0).xyz;
                if(centerContact(ivec2(int(abs(hit.x))),start,anchor,marksMVP,markDepth.xyz,
                                 center*2./markView.xy-1.,z,rayStep,0.)>0)discard;
            }
            #endif
            bool occluded=(hit.x!=0.0 || hit.y!=0.0) && z>hit.y+tolerance;
            if (visibilityMode!=2 && occluded!=(visibilityMode==1 || visibilityMode==3)) discard;
            if (visibilityMode==3) {
                float scale=pixelFootprint*(perspective>0.5?abs(z):1.);
                if(maskBlocks(center,z,scale,perspective>0.5,tolerance))discard;
            }
            if (visibilityMode!=0) {
                confidence=1.0;
                certain=true;
            }
            float alpha=clamp(cover*confidence*mix(alphas.x,alphas.y,t),0.0,1.0);
            // Faint ink now has a continuous support measure too. Only
            // an uncut, intentionally short path may bypass that test.
            bool protect = certain && owner<0.0;
            if(alpha<=0. || (markView.w>0. && protect) || (markView.w<0. && !protect))discard;
            result=vec4(ink*alpha,protect ? alpha : -alpha);
            gl_FragDepth=1.0-alpha;
        }
    """)
    return gpu.shader.create_from_info(info)


def _orientation_table(data):
    """Four independent local facing cases, in the same mesh and slot order.

    The sparse mark router uses only these two Booleans from the view.
    Expand incident faces locally so reversing one face cannot affect any
    other edge. Projection, clipping, depth and occlusion stay per-view.
    """
    n = len(data.pairs)
    src = np.tile(data.faces.ravel(),4)
    faces = np.arange(8*n,dtype=np.int32).reshape(-1,2)
    orientations = np.repeat(np.array(((0,0),(0,1),(1,0),(1,1)),bool),n,axis=0).ravel()
    meta = dict(data.meta,materials=data.meta['materials'][src])
    row = replace(data,faces=faces,meta=meta,encoded_materials=None,counts=np.tile(data.counts,4),
                  marked=np.tile(data.marked,4),sharp=np.tile(data.sharp,4),
                  names=data.names[src],normals=data.normals[src])
    return row, orientations


def _can_expand(inputs, groups):
    """Limit temporary facing tables and the planned four-case output together."""
    count = sum(len(d.pairs) for d in inputs)
    if count > _MAX_MARKS or len(groups) > 12:
        return False
    # Each edge can emit at most one selected and one smooth slot per Line.
    # Keep room for the simultaneous projection inputs and world-row copies.
    estimate = count * 4 * max(1, len(groups)) * 2 * 224
    for d in inputs:
        if not len(d.normals):
            return False
        size = d.names.dtype.itemsize + d.meta['materials'].dtype.itemsize
        estimate += len(d.pairs) * 8 * (size + 128)
    return estimate <= _MAX_ORIENTATION_BYTES


def _invariant_ink(ids,state,widths,inks):
    if not len(ids) or len(ids)%4:
        return False
    def same(column):
        data=np.ascontiguousarray(column).view(np.uint8).reshape(-1,4,column.dtype.itemsize*column.size//len(ids))
        return np.all(data[:,:1]==data[:,1:])
    return (np.all(state.reshape(-1,4)==np.arange(4)) and
            np.all(np.diff(ids[::4])>0) and same(ids) and same(widths) and same(inks))


def _world_rows(rows, scales=None):
    # Each brush run keeps its own vertex range. Joining the projection and
    # clip pass must never join components from different strokes or objects.
    result = []
    offset = 0
    for ordinal,(data, ids, state, widths, inks, *effect) in enumerate(rows):
        valid = (widths>0).any(axis=1) & (inks[:,3:]>0).any(axis=1)
        ids, widths, inks = ids[valid], widths[valid], inks[valid]
        if not len(ids):
            continue
        if state is not None:
            state = state[valid]
            # Drop facing evaluation only when all four exact orientation
            # cases agree, down to the binary width/alpha and color values.
            if len(ids)%4==0 and _invariant_ink(ids,state,widths,inks):
                ids, widths, inks = (v[::4].copy() for v in (ids,widths,inks))
                state=None
        pairs = data.pairs[ids]
        world = data.vertices[pairs] @ data.world[:3,:3].T + data.world[:3,3]
        author = data.marked[ids]
        if data.solo_sharp is not None:
            author |= data.solo_sharp[ids]
        owner = np.where(author,data.object_id,-data.object_id).astype(np.int32)
        curve = None
        taper = ()
        # Never turn an authored mark into a distance-filtered speck. Only
        # runs with a complete, invariant automatic route can have a fixed
        # chain. The GPU still reevaluates every camera and clipped endpoint.
        if effect and not author.any():
            curve, brush = effect
            if curve is not None and state is None and len(ids)<=_MAX_MARKS:
                taper = motion_distance.taper_plan(pairs, brush)
        group = (world, pairs+offset, owner, widths, inks)
        if curve is not None:
            group += (curve, *taper)
        if scales is not None:
            scales[len(result)] = scales[ordinal]
        result.append((data, ids, state, group))
        offset += len(data.vertices)
    if scales is not None:
        del scales[len(result):]
    return result


def _project_marks(rows, matrix, projection, perspective, width, height, max_gain):
    facing = {}
    selected = []
    profiles = []
    offset = 0
    for data, ids, state, group in rows:
        curve = group[5] if len(group)>5 else None
        group = (*group[:3], *motion_distance.ink_for_pose(group))
        if state is not None:
            if id(data) not in facing:
                flags = _facing(data, matrix, perspective)
                facing[id(data)] = (flags[data.faces[:,0]].astype(np.uint8)*2 |
                                    flags[data.faces[:,1]].astype(np.uint8))
            use = np.flatnonzero(facing[id(data)][ids] == state)
            if not len(use):
                continue
            group = tuple(v[use] for v in group)
        if curve is not None:
            profiles.append((offset, offset+len(group[0]), curve))
        offset += len(group[0])
        selected.append(group)
    if not selected:
        return None
    combined = selected[0] if len(selected)==1 else tuple(np.concatenate(c) for c in zip(*selected))
    return _segments(*combined,matrix,projection,width,height,max_gain,profiles)


@dataclass(frozen=True, slots=True)
class FaceView:
    world: np.ndarray
    faces: np.ndarray
    normals: np.ndarray
    centers: np.ndarray


@dataclass(frozen=True, slots=True)
class MarkPose:
    size: tuple
    holdout: bool
    sources: tuple
    rows: tuple
    cost: int
    scales: tuple
    vertex_map: tuple = ()

    def for_size(self, size, plan):
        # Positions/visibility are reprojected below. Width is the only
        # frozen quantity in screen units; restore each brush independently
        # when a sidebar, split or DPI change resizes a playing viewport.
        if tuple(size)==self.size or plan is None:
            return self.rows
        ratios={}
        rows=[]
        for row,key in zip(self.rows,self.scales):
            if key not in ratios:
                mode,initial=key
                a=size_scale(mode,*self.size,plan['units'],initial)
                b=size_scale(mode,*size,plan['units'],initial)
                ratios[key]=b/a if a>0. else 1.
            r=ratios[key]
            if r==1.:
                rows.append(row)
            else:
                data,ids,orient,(world,pairs,owner,widths,*paint)=row
                rows.append((data,ids,orient,(world,pairs,owner,widths*r,*paint)))
        return rows

    def matches(self, replay, members, masked):
        if masked!=self.holdout and any(row.holdout for row in replay.surface_rows.values()):
            return False
        # Surface IDs are ordinal in the current depth target. Do not reuse
        # them if Blender has changed the order of the source objects.
        return self.sources==tuple(replay.surface_rows[ptr].source.as_pointer()
                                   if ptr in replay.surface_rows else None for ptr,_,_ in members)


def _mark_options(settings, plan):
    groups = _groups(plan) if plan is not None else []
    inactive = frozenset(g.name for g in settings.groups
                         if not g.enabled or g.opacity<=0. or g.width_scale<=0.) if plan is not None else frozenset()
    eligible = [g for batch in groups for g in batch if g['id'] not in inactive]
    roles = (_roles(eligible,plan['settings'].get('source_categories', ('selected','smoothing')))
             if plan is not None else (bool(settings.marked_edges),False,False))
    return groups, inactive, eligible, roles


def _reuse_marks(frame,previous,members,dimensions,masked,budget):
    """Only facing-invariant, fully verified material/slot layouts qualify.

    Match the actual privately frozen mesh, not just vertex counts. All
    live point and corner *color* attributes, topology and edge flags are
    covered by the native layout identity. No face side or projected point
    is carried from the previous camera. Each packet stands on its own.
    """
    earlier=previous.mark_pose if previous is not None else None
    if earlier is None or not earlier.vertex_map:return
    meta,old=frame.overlay,previous.overlay
    if (meta['plan'] is not old['plan'] or meta['signature']!=old['signature']
            or meta['amounts']!=old['amounts'] or meta['dashes']!=old['dashes']
            or masked!=earlier.holdout or dimensions!=earlier.size
            or earlier.sources!=tuple(ptr for ptr,_,_ in members)):
        return
    for ptr in earlier.sources:
        a,b=frame.samples[ptr],previous.samples[ptr]
        if (a.data is not b.data or a.materials!=b.materials or a.holdout!=b.holdout
                or not abs(a.world.to_3x3().determinant())>1.e-12):
            return
    output=[]
    cost=1024+len(earlier.sources)*64+len(earlier.scales)*128
    for (ptr,verts),(_,_,_,(_,*paint)) in zip(earlier.vertex_map,earlier.rows,strict=True):
        surface=frame.samples[ptr]
        m=np.asarray(surface.world,np.float64)
        points=surface.positions[verts].astype(np.float64)@m[:3,:3].T+m[:3,3]
        cost+=points.nbytes+1024
        if cost>budget:return
        output.append((None,None,None,(points,*paint)))
    return MarkPose(dimensions,masked,earlier.sources,tuple(output),cost,earlier.scales,earlier.vertex_map)


def freeze_marks(context, frame, budget, previous=None):
    """Compile the sparse pose on the author graph, never from a stale frame.

    Keep only independent numeric columns, not RNA, complete vertex fields
    or the 4-case routing scratch. Reproject and retest depth on every view.
    """
    from .addon import _source_members
    settings, plan = frame.overlay['settings'],frame.overlay['plan']
    if (settings.visibility=='HIDDEN' and settings.style_mode=='PRESET') or settings.opacity<=0. or budget<4096:
        return None
    members=_source_members(context)
    region=context.region
    dimensions=region.width,region.height
    masked=holdout.viewport_enabled(context)
    if previous is not None:
        cached=_reuse_marks(frame,previous,members,dimensions,masked,budget)
        if cached is not None:return cached
    groups, inactive, eligible, roles = _mark_options(settings, plan)
    if not (roles[0] or roles[1]) or len(groups)>12:
        return None
    engine=MotionMarks()
    engine._capture_pose(context,context.evaluated_depsgraph_get(),members,plan,roles,None,
                         eligible_groups=eligible)
    if (engine.report['admitted_sources']>_MAX_MARKS or
            (plan is not None and not _can_expand(engine.inputs,groups))):
        return None
    scales=[]
    compiled=engine._prepare_rows(context,settings,plan,groups,(0,0,*dimensions),None,False,frame,True,scales)
    sources = tuple(ptr for ptr,_,_ in members)
    cost = 1024 + len(sources)*64 + len(scales)*128
    faces = {}
    output = []
    def freeze(a):
        nonlocal cost
        if a is None:return None
        arr=a if a.flags.owndata and a.flags.c_contiguous else a.copy(order='C')
        cost+=arr.nbytes+256
        return arr
    for data, ids, orient, values in compiled:
        if orient is not None and id(data) not in faces:
            faces[id(data)]=FaceView(freeze(data.world),freeze(data.faces),freeze(data.normals),freeze(data.centers))
            cost+=512
        output.append((faces.get(id(data)),freeze(ids) if orient is not None else None,
                       freeze(orient),tuple(freeze(x) for x in values)))
        cost+=512
        if cost>budget:return None
    template=()
    # Preserve the compact control map only on the first packet. Later
    # packets can share it while that packet is retained in this range.
    if (plan is not None and output and all(orient is None and data.source_vertices is not None
                                            for data,_,orient,_ in compiled)
            and all(abs(frame.samples[ptr].world.to_3x3().determinant())>1.e-12 for ptr in sources)
            and not any(r['enabled'] and r['category']=='normal_angle'
                        for g in plan['groups'] if (g.get('edge_sources') or {}).get('enabled')
                        for r in g['edge_sources']['routes'])
            and not any(p['source']['kind']=='NODE_RGBA'
                        for p in (plan['raw']['request'].get('toon_line_material_colors') or {}).get('policies',()))):
        extra=sum(512+8*len(ids) for _,ids,_,_ in compiled)
        if cost+extra<=budget:
            template=tuple((sources[data.object_id-1],np.asarray(data.source_vertices[data.pairs[ids]],np.int32))
                           for data,ids,_,_ in compiled)
            cost+=extra
    return MarkPose(dimensions,masked,sources,tuple(output),cost,tuple(scales),template)



class _PenRowsT(list):
    """Frame-owned rows also usable by the unchanged high precision clipper."""
    __slots__=('plan','points')


class _PenPlanT:
    """A private copy of the brush constants and endpoint addressing.

    Its lifetime is the existing verified template's lifetime. Never use a
    mesh address, size or previous frame as evidence of an unchanged pose.
    """
    def __init__(self,rows):
        if not 1<=len(rows)<=32:raise ValueError
        count=sum(len(ids) for _,ids,_,_ in rows)
        if not 1<=count<=4096:raise ValueError
        self.count=count
        self.identity=np.eye(3)
        self.parts=[]
        self.tapers=[]
        limits=[2*1024**2]
        def freeze(x):
            if type(x) is not np.ndarray or x.dtype.kind not in 'fiu' or x.nbytes>limits[0]:
                raise ValueError
            limits[0]-=x.nbytes
            return np.frombuffer(x.tobytes(),x.dtype).reshape(x.shape)
        records=np.zeros((count+1,4,4),np.float32)
        tables={}
        cursor=4*(count+1)
        offset=total=0
        layout=[]
        for data,ids,state,group in rows:
            n=len(ids)
            if (not n or state is not None or len(group) not in (5,6,9)
                    or not 1<=data.object_id<=128 or type(data.name) is not str):
                raise ValueError
            source=data.source_vertices
            if (type(source) is not np.ndarray or source.ndim!=1 or source.dtype.kind not in 'iu'
                    or not len(source) or len(source)>8192 or source.min()<0
                    or source.max()>2**31-1 or np.shape(ids)!=(n,)):
                raise ValueError
            ends=source[data.pairs[ids]]
            if ends.shape!=(n,2):raise ValueError
            paint=tuple(freeze(x) for x in group[1:5])
            pairs,owner,widths,inks=paint
            if (pairs.shape!=(n,2) or owner.shape!=(n,) or owner.dtype!=np.int32
                    or (owner>=0).any() or widths.shape!=(n,2) or inks.shape!=(n,5)
                    or widths.dtype!=np.float64 or inks.dtype!=np.float64):
                raise ValueError
            block=records[1+offset:1+offset+n]
            block[:,0,3]=-owner
            block[:,2,:2]=widths
            block[:,2,2:]=inks[:,3:5]
            block[:,3,:3]=inks[:,:3]
            if len(group)>5:
                curve=group[5]
                if curve.dtype!=np.float32 or not 2<=len(curve)<=32 or curve.shape!=(len(curve),4):
                    raise ValueError
                # Match the existing table sharing and first-use order *within*
                # this capture; each table is detached before the next draw.
                if id(curve) not in tables:
                    tables[id(curve)]=cursor,freeze(curve)
                    cursor+=len(curve)
                start,table=tables[id(curve)]
                block[:,1,3]=start
                block[:,3,3]=len(table)
                paint+=(table,)
            if len(group)==9:
                chain,size,alpha=map(freeze,group[6:])
                if (chain.shape!=(n,4) or chain.dtype!=np.int32
                        or any(x.ndim!=1 or x.dtype!=np.float64 or len(x)>4096 for x in (size,alpha))):
                    raise ValueError
                edges,forward,first,last=chain.T
                idx=np.arange(n)
                if (not np.array_equal(np.sort(edges),idx) or not np.all((forward==0)|(forward==1))
                        or not np.all((first>=0)&(first<=idx)&(last>idx)&(last<=n))):
                    raise ValueError
                heads=np.flatnonzero(first==idx)
                if not np.array_equal(last[heads],np.r_[heads[1:],n]):raise ValueError
                seq=total+len(layout)
                layout.append((edges+offset,heads+total,last[heads]-heads,
                               first+seq,last+seq,idx+seq,
                               2*(edges+total)+(1-forward),2*(edges+total)+forward))
                knots=lambda x:np.linspace(0.,1.,len(x)) if len(x) else None
                self.tapers.append((slice(offset,offset+n),slice(total,total+n),
                                    slice(seq+1,seq+1+n),widths,inks[:,3:5],
                                    size,knots(size),alpha,knots(alpha)))
                total+=n
                paint+=(chain,size,alpha)
            self.parts.append((int(data.object_id)-1,data.name,int(source.max()),
                               freeze(ends.astype(np.intp,copy=False)),slice(offset,offset+n),paint))
            offset+=n
        if not np.isfinite(records).all():raise ValueError
        self.parts=tuple(self.parts)
        self.tapers=tuple(self.tapers)
        if layout:
            self.address=tuple(freeze(np.concatenate(cols).astype(np.intp,copy=False))
                               for cols in zip(*layout))
        self.curves=bool(tables)
        self.texels=freeze(np.vstack([records.reshape(-1,4),*(t for _,t in tables.values())]))

    def pose(self,context,graph,members,batches):
        out=_PenRowsT()
        out.plan=self
        points=out.points=np.empty((self.count,2,3),np.float64)
        for ordinal,name,highest,ids,region,paint in self.parts:
            ptr,_,actual=members[ordinal]
            batch=batches.get(ptr)
            obj=context.view_layer.objects.get(actual)
            if batch is None or name!=actual or obj is None:return None
            vertices=batch[0][0]
            if highest>=len(vertices):raise IndexError('Invalid live mark vertex')
            # The same current matrix and 2x3 by 3x3 operations as repose.
            # Validate *all* source indices above before using np.take.
            local=np.take(vertices,ids,axis=0,mode='clip')
            world=np.asarray(obj.evaluated_get(graph).matrix_world,np.float64)
            dst=points[region]
            shift=world[:3,3]
            # Identity multiplies add only signed zero to finite terms.
            # Positive zero translation canonicalizes both zero signs.
            # Keep the general path for negative zero translation or NaNs.
            if (np.array_equal(world[:3,:3],self.identity)
                    and not (np.signbit(shift)&(shift==0.)).any() and np.isfinite(local).all()):
                np.add(local,shift,out=dst,dtype=np.float64)
            else:
                np.matmul(local.astype(np.float64,copy=False),world[:3,:3].T,out=dst)
                dst+=shift
            out.append((None,None,None,(dst,*paint)))
        return out

    def texture(self,world):
        # The ordinary path owns large origins and the exact projection
        # fallback. No quantized coordinates enter the taper calculation.
        if np.max(np.abs(world[0,0]))>=2. or not np.max(np.abs(world))<=1024.:return
        buf=self.texels.copy()
        block=buf[4:4*(self.count+1)].reshape(self.count,4,4)
        target=block[:,:2,:3]
        target[:]=world
        delta=world[:,1]-world[:,0]
        if not np.array_equal(target,world):
            rounded=np.subtract(target[:,1],target[:,0],dtype=np.float64)
            err=delta-rounded
            if np.any(np.einsum('ij,ij->i',err,err)>np.einsum('ij,ij->i',delta,delta)*.0001):
                return
        if self.tapers:
            # One length calculation for all brushes. Keep one independent
            # cumulative sum *per original brush*, including its original
            # addition order. Never carry the previous chain's pose forward.
            edges,heads,runs,first,last,at,left,right=self.address
            lengths=np.linalg.norm(delta,axis=1)[edges]
            if not np.isfinite(lengths).all():return
            scale=np.repeat(np.maximum.reduceat(lengths,heads),runs)
            lengths/=np.where(scale>0.,scale,1.)
            prefix=np.zeros(len(edges)+len(self.tapers),np.float64)
            for _,src,dest,*_rest in self.tapers:
                np.cumsum(lengths[src],out=prefix[dest])
            base=prefix[first]
            total=prefix[last]-base
            span=np.where(total>0.,total,1.)
            phase=np.empty((len(edges),2),np.float64)
            phase.ravel()[left]=(prefix[at]-base)/span
            phase.ravel()[right]=(prefix[at+1]-base)/span
            for dst,src,_,widths,alphas,size,x,alpha,y in self.tapers:
                if x is not None:block[dst,2,:2]=widths*np.interp(phase[src],x,size)
                if y is not None:block[dst,2,2:]=alphas*np.interp(phase[src],y,alpha)
            if not np.isfinite(block[:,2]).all():return
        return buf


class MotionMarks:
    """Own at most one detached pose and one GPU batch for this viewport."""

    def __init__(self):
        self.capture_key = self.batch_key = None
        self.mask_image=None
        self.capture_plan = None
        self.inputs = []
        self.options_cache = None
        self.shader = self.batch = self.world_program = None
        from os import environ
        self.world_enabled=environ.get('TOON_VIEWPORT_WORLD_MARKS')!='0'
        self.atlas=None
        self.atlas_key=None
        self.world_rows=self.world_batch=None
        self.target = self.color = self.depth = self.target_size = self.rendered_key = None
        self.automatic = self.auto_target = None
        self.report = {}
        self.prepared = None
        self.pose_batches = OrderedDict()
        self.pose_bytes = 0

    def _start_visible(self,order,context,graph,members,source_key,settings,plan,style):
        _,inactive,eligible,roles=_mark_options(settings,plan)
        if not any(roles[:2]) or order.done():
            return None
        key=(source_key,settings.style_mode,roles,holdout.viewport_enabled(context),inactive)
        staged=MotionMarks()
        steps=staged._capture_steps(context,graph,members,plan,roles,key,eligible_groups=eligible)
        # A completed object is the smallest safe interruption point. Keep
        # neither the future nor the iterator in a persistent viewport cache.
        for _ in steps:
            if order.done():break
        return plan,style,key,staged,steps

    def _capture_pose(self, context, graph, members, plan, roles, cache_key, replay=None, eligible_groups=None):
        for _ in self._capture_steps(context,graph,members,plan,roles,cache_key,replay,eligible_groups):
            pass

    def _capture_steps(self, context, graph, members, plan, roles, cache_key, replay=None, eligible_groups=None):
        self.inputs = []
        self.capture_plan = plan
        self.world_rows=self.world_batch=None
        self.prepared = None
        self.batch = None
        self.batch_key = None
        self.report = dict(authored_sources=0, admitted_sources=0, skipped_large_objects=0,
                           oversized_objects=0, drawn_segments=0,
                           hidden_policy='nearest depth only: hidden and through-hair strokes refine after idle')
        from .selector_capture import Context
        selection_context = Context() if plan is not None else None
        marked, sharp, read_paint = roles
        if not marked and not sharp:
            self.capture_key = cache_key
            return
        mask = holdout.viewport_enabled(context)
        categories = plan['settings'].get('source_categories', ('selected','smoothing')) if plan is not None else ()
        for object_id, (pointer, _, name) in enumerate(members, 1):
            if object_id>1:yield
            obj = context.view_layer.objects.get(name)
            row = replay.surface_rows.get(pointer) if replay is not None else None
            if obj is None or (mask and (row.holdout if row is not None else holdout.masked(obj, context.view_layer))):
                continue
            evaluated = obj.evaluated_get(graph)
            data, count = _capture(row.source if row is not None else obj, evaluated, object_id, selection_context,
                                   marked_enabled=marked, sharp_enabled=sharp, read_paint=read_paint,
                                   eligible_groups=eligible_groups, categories=categories,
                                   materials=row.materials if row is not None else None)
            self.report['authored_sources'] += count
            if count > _MAX_MARKS:
                self.report['oversized_objects'] += 1
            if data is not None:
                self.report['admitted_sources'] += len(data.pairs)
                self.inputs.append(data)
            elif count > _MAX_MARKS:
                self.report['skipped_large_objects'] += 1
        self.capture_key = cache_key

    def _prepare_rows(self, context, settings, plan, groups, viewport, matrix, perspective, replay, compile_views, scales=None, *, visible=True):
        output = []
        width, height = viewport[2:]
        if plan is None:
            a = settings.opacity*(settings.line_color[3] if len(settings.line_color) == 4 else 1.)
            for data in self.inputs:
                n = len(data.pairs)
                inks = np.tile((*settings.line_color[:3], a, a), (n, 1))
                if scales is not None:scales.append(None)
                output.append((data,np.arange(n),None,np.full((n,2),settings.line_width),inks))
        else:
            from .addon import _map_amounts
            from .motion_distance import Profiles
            profiles = Profiles(plan) if visible and '_motion_author' not in plan else None
            controls = {g.name: g for g in settings.groups}
            amounts = replay.overlay['amounts'] if replay is not None else _map_amounts(context.scene, plan)
            aliases = {(r['group'], r['slot']): r['brush_id']
                       for r in plan['raw']['request'].get('boundary_aliases', [])}
            ext = line_functions.records(plan['raw'])
            material_functions = {key(ref): row['overrides'] for row in ext['containers']
                                  if any(v['on'] for v in row['overrides'].values())
                                  for ref in row['materials']} if ext else {}
            ink_policies = _color_policies(plan, context.scene)
            tables = [_orientation_table(d) if compile_views else (d,None) for d in self.inputs]
            shared = {}
            if len(groups)>1:
                # Bound retained predicates when a large set falls back to
                # per-view capture instead of a four-way orientation table.
                remaining = 4*_MAX_MARKS
                for table,orientations in tables:
                    if len(table.marked)<=remaining:
                        shared[id(table)]=_routing_mesh(table,matrix,perspective,orientations)
                        remaining-=len(table.marked)
            for batch in groups:
                actuals = {(g['id'], slot): aliases.get((g['id'], slot), g['brush_meta'][slot]['uid'] or slot)
                           for g in batch for slot in g['brush_slots']}
                for data,(table,orientations) in zip(self.inputs,tables):
                    if len(groups)>1 and not _may_own_marks(data, batch):
                        continue
                    options = plan['settings']
                    for group, slot, actual, ids, sides, bits in _select(
                            table, batch, actuals, controls, matrix, perspective,
                            options.get('source_categories', ('selected', 'smoothing')), options.get('include_open', True),
                            orientations=orientations,shared=shared.get(id(table))):
                        if group.get('line_options', {}).get('elements_only', False):
                            continue
                        state = None
                        if orientations is not None:
                            state, ids = np.divmod(ids,len(data.pairs))
                            order = np.argsort(ids,kind='stable')
                            state, ids, sides, bits = state[order].astype(np.uint8), ids[order], sides[order], bits[order]
                        brush = group['brushes'][slot]
                        ink, eligible = _colors(data, ids, bits, group['id'], brush, material_functions, ink_policies)
                        ids, sides, ink = ids[eligible], sides[eligible], ink[eligible]
                        if not len(ids):
                            continue
                        control = controls.get(group['id'])
                        opacity = settings.opacity*brush['blend_amount']*(control.opacity if control else 1.)
                        size = (group['brush_meta'][slot]['native_size']*group['coverage_extent_factor']
                                *(control.width_scale if control else 1.)
                                *size_scale(group['size_mode'], width, height, plan['units'], group['initial_scale_ex']))
                        amount = map_amount_controls.factor(amounts, aliases.get((group['id'], slot)))
                        try:
                            pairs = data.pairs[ids]
                            corners = data.corners[ids, sides]
                            widths = size*(map_amount_controls.mix(map_endpoints(brush['width_map'], data.layers, pairs, corners), amount)
                                           if amount else np.ones((len(ids),2)))
                            alpha = opacity*map_endpoints(brush['alpha_map'], data.layers, pairs, corners)
                        except ValueError:
                            # Unrepresentable sparse CORNER maps remain with the full renderer.
                            continue
                        if state is not None:
                            state = state[eligible]
                        if scales is not None:scales.append((group['size_mode'],group['initial_scale_ex']))
                        output.append((data,ids,state,widths,np.column_stack((ink,alpha)),
                                       profiles.get(actual) if profiles else None,brush))
        return _world_rows(output,scales)

    def _world_batch(self, rows):
        # Only automatic marks with identical paint for all facing states
        # qualify. Tiny intentional marks require full projected component
        # analysis. Retain the double precision clipper for those sources.
        if not self.world_enabled or not rows:
            return None
        if self.world_rows is rows:
            return self.world_batch
        if isinstance(rows,_PenRowsT) and self.world_program is not None:
            try:texels=rows.plan.texture(rows.points)
            except (MemoryError,FloatingPointError):texels=None
            if texels is not None:
                from .motion_preview import _image
                try:image=_image(texels)
                except (RuntimeError,ValueError,TypeError,MemoryError):return None
                self.world_batch=WorldBatch(image,rows.plan.count,None,rows.plan.curves)
                self.world_rows=rows
                self.report['drawn_segments']=rows.plan.count
                return self.world_batch
        if any(r[2] is not None or (r[3][2]>0).any() for r in rows):
            return None
        amount=sum(len(r[3][0]) for r in rows)
        if not 0<amount<=16384:
            return None
        from .motion_preview import _image
        # Express distant vertices relative to one high-precision anchor
        # before the float32 texture conversion. Keep small scenes on the
        # exact original coordinate path. Wide multiscale scenes can still
        # use the CPU clipper when the conversion distorts a short chord.
        origin=next(r[3][0][0,0] for r in rows if len(r[3][0]))
        origin=np.asarray(origin,dtype=np.float64).copy() if np.max(np.abs(origin))>=2. else None
        records=np.empty((amount+1,4,4),np.float32)
        records[0]=0.
        if origin is not None:records[0,0,:3]=origin
        if origin is not None:records[0,1,:3]=origin-records[0,0,:3]
        offset=1
        tables = {}
        cursor = len(records)*4
        for _,_,_,group in rows:
            points,_,owner = group[:3]
            widths,inks = motion_distance.ink_for_pose(group)
            block=records[offset:offset+len(points)]
            local=points-origin if origin is not None else points
            if not len(local):continue
            if np.max(np.abs(local))>1024.:
                return None
            block[:,:2,:3]=local
            delta=local[:,1]-local[:,0]
            # A large translation must not turn real strokes into points,
            # even when the batch also contains a different distant object.
            rounded=block[:,1,:3].astype(np.float64)-block[:,0,:3]
            if np.any(np.einsum('ij,ij->i',delta-rounded,delta-rounded)>
                      np.einsum('ij,ij->i',delta,delta)*0.0001):
                return None
            block[:,0,3]=-owner
            block[:,1,3]=0.
            block[:,2,:2]=widths
            block[:,2,2:]=inks[:,3:5]
            block[:,3,:3]=inks[:,:3]
            block[:,3,3]=0.
            if len(group)>5:
                curve = group[5]
                if id(curve) not in tables:
                    tables[id(curve)] = (cursor, curve)
                    cursor += len(curve)
                block[:,1,3] = tables[id(curve)][0]
                block[:,3,3] = len(curve)
            offset+=len(points)
        if not np.isfinite(records).all():
            return None
        if self.world_program is None:
            from gpu_extras.batch import batch_for_shader
            try:
                shader=_shader(world=True)
                quad=batch_for_shader(shader,'TRIS',{'corner':[(0,-1),(1,-1),(1,1),(0,1)]},
                                      indices=((0,1,2),(0,2,3)))
                self.world_program=shader,quad
            except (RuntimeError,ValueError,TypeError,MemoryError) as exc:
                import warnings
                warnings.warn('Motion world marks fallback: '+str(exc),RuntimeWarning)
                self.world_enabled=False
                return None
        try:
            texels=records.reshape(-1,4)
            if tables:
                texels=np.vstack([texels, *(t for _,t in tables.values())])
            image=_image(texels)
        except (RuntimeError,ValueError,TypeError,MemoryError):
            return None
        self.world_batch=WorldBatch(image,amount,origin,bool(tables))
        self.world_rows=rows
        self.report['drawn_segments']=amount
        return self.world_batch

    def _build_batch(self, rows, matrix, projection, perspective, viewport, max_gain):
        batch=self._world_batch(rows)
        if batch is not None:
            return batch
        output = _project_marks(rows,matrix,projection,perspective,*viewport[2:],max_gain)
        self.report['drawn_segments'] = len(output[0]) if output else 0
        if not self.report['drawn_segments']:
            return None
        return self._upload_batch(output)

    def _upload_batch(self, output):
        from gpu_extras.batch import batch_for_shader
        geom, widths, rgb, alpha, owner = (x.astype(np.float32,copy=False) for x in output)
        if self.shader is None:
            self.shader = _shader()
        corners = np.array([[0,-1],[1,-1],[1,1],[0,-1],[1,1],[0,1]], np.float32)
        batch=batch_for_shader(self.shader, 'TRIS', {
            'corner': np.tile(corners, (len(geom),1)),
            'firstPoint': np.repeat(geom[:,0],6,axis=0),
            'lastPoint': np.repeat(geom[:,1],6,axis=0),
            'lineWidths': np.repeat(widths,6,axis=0),
            'lineColor': np.repeat(rgb,6,axis=0),
            'lineAlpha': np.repeat(alpha,6,axis=0),
            'sourceObject': np.repeat(owner,6),
        })
        return PenBatch(batch) if np.any(owner<0.) else batch

    def template_for(self, source_key, plan, dimensions, style, masked):
        # An earlier draw may have deliberately declined to rebuild. Never
        # promote its prepared rows to a new pose on geometry identity alone.
        if self.prepared is None or self.prepared[1] is not plan or self.capture_key is None:
            return None
        if (self.capture_key[0]!=source_key or self.capture_key[3]!=masked or
                self.prepared[0]!=(self.capture_key,dimensions,style)):
            return None
        rows=self.prepared[2]
        if rows and all(orient is None and data.source_vertices is not None for data,_,orient,_ in rows):
            if self.world_enabled and self.world_program is not None:
                try:return _PenPlanT(rows)
                except (AttributeError,IndexError,ValueError,TypeError,OverflowError,
                        MemoryError,FloatingPointError):
                    pass
            return rows
        return None

    @staticmethod
    def repose(context,graph,members,batches,template):
        """Update only the positions of a verified, facing-independent ink plan."""
        if isinstance(template,_PenPlanT):
            return template.pose(context,graph,members,batches)
        result=[]
        for data,ids,_,(_,*paint) in template:
            ptr,_,name=members[data.object_id-1]
            batch=batches.get(ptr)
            obj=context.view_layer.objects.get(name)
            if batch is None or name!=data.name or obj is None:return None
            posed=batch[0][0][data.source_vertices].astype(np.float64)
            world=np.asarray(obj.evaluated_get(graph).matrix_world,np.float64)
            points=posed[data.pairs[ids]] @ world[:3,:3].T+world[:3,3]
            result.append((None,None,None,(points,*paint)))
        return result

    def draw_pose(self, context, viewport, source_key, settings, surfaces, rows):
        region=context.region_data
        matrix=np.asarray(region.view_matrix,np.float64)
        projection=np.asarray(region.perspective_matrix,np.float64)
        perspective=bool(region.is_perspective)
        key=('live',source_key,viewport,matrix.tobytes(),projection.tobytes(),perspective)
        if settings.width_multiplier<=0.:return
        if key!=self.batch_key:
            self.batch=self._build_batch(rows,matrix,projection,perspective,viewport,8.)
            self.batch_key=key
        return self._submit(viewport,region,surfaces,perspective,settings.width_multiplier,
                            'HIDDEN' if self.mask_image is not None else 'VISIBLE')

    def draw(self, context, graph, members, source_key, settings, surfaces, viewport, *,
             plan=None, replay=None, defer_rebuild=False, reuse_only=False, style_key=None, ready=None):
        if settings.style_mode == 'PRESET' and (plan is None or (settings.visibility=='HIDDEN' and self.mask_image is None)):
            self.batch = self.batch_key = None
            return
        if settings.style_mode != 'PRESET':
            plan = None
        from .addon import _style_signature
        cached = getattr(replay, 'mark_pose', None)
        if cached is not None and cached.matches(replay, members, holdout.viewport_enabled(context)):
            region=context.region_data
            matrix=np.asarray(region.view_matrix,np.float64)
            projection=np.asarray(region.perspective_matrix,np.float64)
            perspective=bool(region.is_perspective)
            gain = settings.width_multiplier if plan is not None else 1.
            key = ('pose',(source_key,id(cached)),viewport,matrix.tobytes(),projection.tobytes(),perspective)
            if gain<=0.:
                return
            if key!=self.batch_key:
                compact=(id(cached),viewport[2:])
                view_key=(id(cached),*key[2:])
                if compact in self.pose_batches:
                    view_key=compact
                hit=self.pose_batches.get(view_key)
                if hit is not None and hit[0] is cached:
                    self.pose_batches.move_to_end(view_key)
                    self.batch = hit[1]
                    self.report['drawn_segments'] = hit[2]
                else:
                    self.batch=self._build_batch(cached.for_size(viewport[2:],plan),matrix,projection,perspective,viewport,
                                                 8. if plan is not None else 1.)
                    count=self.report['drawn_segments']
                    if isinstance(self.batch,WorldBatch):
                        view_key=compact
                        amount=1024+self.batch.image.width*self.batch.image.height*16
                    else:
                        amount=1024+count*6*18*4
                    limit=24*1024**2
                    if amount<=limit:
                        while self.pose_bytes+amount>limit:
                            self.pose_bytes-=self.pose_batches.popitem(last=False)[1][-1]
                        self.pose_batches[view_key]=(cached,self.batch,count,amount)
                        self.pose_bytes+=amount
                self.batch_key = key
            return self._submit(viewport,region,surfaces,perspective,gain,settings.visibility if plan is None else 'VISIBLE')
        if replay is None and self.pose_batches:
            self.pose_batches.clear()
            self.pose_bytes=0
        if style_key is not None and self.options_cache is not None and self.options_cache[0] is plan and self.options_cache[1]==style_key:
            groups,inactive,eligible,roles=self.options_cache[2]
        else:
            options=_mark_options(settings,plan)
            groups,inactive,eligible,roles=options
            self.options_cache=(plan,style_key,options) if style_key is not None else None
        capture_key = (source_key, settings.style_mode, roles, holdout.viewport_enabled(context), inactive)
        if (self.capture_key != capture_key or
                (self.report.get('oversized_objects') and self.capture_plan is not plan)):
            if defer_rebuild or reuse_only:
                return
            if (ready is not None and replay is None and self.capture_key is None
                    and ready[0] is plan and ready[1]==style_key and ready[2]==capture_key):
                staged,steps=ready[3:]
                for _ in steps:pass
                self.inputs,self.report=staged.inputs,staged.report
                self.capture_key,self.capture_plan=staged.capture_key,staged.capture_plan
                self.world_rows=self.world_batch=self.prepared=self.batch=self.batch_key=None
            else:
                self._capture_pose(context, graph, members, plan, roles, capture_key, replay=replay,
                                   eligible_groups=eligible)
        if not self.inputs:
            return
        region = context.region_data
        matrix = np.asarray(region.view_matrix, np.float64)
        projection = np.asarray(region.perspective_matrix, np.float64)
        perspective = bool(region.is_perspective)
        gain = settings.width_multiplier if plan is not None else 1.
        if gain <= 0.:
            return
        # Clip once to the maximum permitted author radius. Only the final
        # screen diameter changes when the user drags the width slider.
        style = (replay.overlay['signature'] if replay is not None else style_key
                 if style_key is not None else _style_signature(settings, ignore_width_multiplier=True))
        batch_key = (capture_key, id(plan), viewport, matrix.tobytes(), projection.tobytes(),
                     perspective, style)
        if batch_key != self.batch_key or self.capture_plan is not plan:
            if defer_rebuild:
                return
            key = (capture_key, viewport[2:], style)
            if (self.prepared is not None and self.prepared[0] == key
                    and self.prepared[1] is plan):
                rows = self.prepared[2]
            else:
                if reuse_only:
                    return
                self.prepared = None
                compile_views = (replay is None and self.report['admitted_sources'] <= _MAX_MARKS
                    and len(groups) <= 12 and (plan is None or (
                        _can_expand(self.inputs, groups) and
                        not any(p['source']['kind']=='NODE_RGBA'
                                for p in (plan['raw']['request'].get('toon_line_material_colors') or {}).get('policies',())))))
                rows = self._prepare_rows(context,settings,plan,groups,viewport,matrix,perspective,replay,compile_views)
                if compile_views:
                    self.prepared = (key,plan,rows)
            self.batch = self._build_batch(rows,matrix,projection,perspective,viewport,
                                           8. if plan is not None else 1.)
            self.capture_plan = plan
            self.batch_key = batch_key
        return self._submit(viewport,region,surfaces,perspective,gain,
                            settings.visibility if plan is None or self.mask_image is not None else 'VISIBLE')

    def _submit(self,viewport,region,surfaces,perspective,gain,visibility='VISIBLE'):
        import gpu
        if self.batch is None:
            return
        # Keep the strongest contribution at joins. Ordinary source-over
        # visibly darkens every tessellation endpoint on a translucent line.
        from .drawing import _gpu_state
        width, height = viewport[2:]
        if self.target_size != (width,height):
            self.auto_target = self.automatic = None
            self.target = self.color = self.depth = None
            self.color = gpu.types.GPUTexture((width,height), format='RGBA16F')
            self.depth = gpu.types.GPUTexture((width,height), format='DEPTH_COMPONENT32F')
            self.target = gpu.types.GPUFrameBuffer(color_slots=(self.color,), depth_slot=self.depth)
            self.target_size = (width,height)
            self.rendered_key = None
        rendered = (self.batch_key, gain, visibility,id(self.atlas),self.atlas_key)
        if self.rendered_key != rendered:
            # A translucent authored dot and an automatic line can both
            # contribute to the same sample. Max alpha must be local to
            # each layer, otherwise an unsupported cap erases both. Reuse
            # the depth attachment, and allocate no extra image on the
            # common world/automatic path.
            split=isinstance(self.batch,PenBatch)
            if split and self.auto_target is None:
                self.automatic=gpu.types.GPUTexture((width,height),format='RGBA16F')
                self.auto_target=gpu.types.GPUFrameBuffer(color_slots=(self.automatic,),depth_slot=self.depth)
            elif not split:
                self.auto_target=self.automatic=None
            with _gpu_state(width,height), self.target.bind():
                gpu.state.viewport_set(0,0,width,height)
                gpu.state.depth_mask_set(True)
                gpu.state.depth_test_set('LESS_EQUAL')
                gpu.state.blend_set('NONE')
                self.target.clear(color=(0,0,0,0), depth=1.)
                instanced=isinstance(self.batch,WorldBatch)
                shader=self.world_program[0] if instanced else self.shader
                shader.bind()
                shader.uniform_float('markView', (width,height,float(self.atlas is not None),0.))
                footprint=2.0/(height*max(1.e-8,abs(region.window_matrix[1][1])))
                if instanced:
                    eye=(0.,0.,0.)
                    if self.batch.reductions:
                        eye=np.linalg.inv(np.asarray(region.view_matrix, np.float64))[:3,3]
                        if self.batch.origin is not None:eye-=self.batch.origin
                    shader.uniform_float('eyeFoot',(*eye,footprint if perspective else -footprint))
                else:
                    shader.uniform_float('perspective',float(perspective))
                    shader.uniform_float('pixelFootprint',footprint)
                shader.uniform_float('widthGain',gain)
                shader.uniform_int('visibilityMode',3 if self.mask_image is not None else
                                   {'VISIBLE':0,'HIDDEN':1,'BOTH':2}[visibility])
                shader.uniform_sampler('blockers',self.mask_image if self.mask_image is not None else surfaces)
                shader.uniform_sampler('surfaces',surfaces)
                if instanced:
                    origin=self.batch.origin
                    mvp,depth=region.perspective_matrix,-region.view_matrix[2]
                    if origin is not None:
                        from mathutils import Matrix
                        shifted=np.asarray(mvp,dtype=np.float64)
                        shifted[:,3]+=shifted[:,:3]@origin
                        mvp=Matrix(shifted)
                        depth[3]+=float(np.dot(depth[:3],origin))
                    shader.uniform_float('marksMVP',mvp)
                    shader.uniform_float('markDepth',depth)
                    atlas=self.atlas
                    shader.uniform_sampler('nearTree',atlas if atlas is not None else surfaces)
                    shader.uniform_sampler('markRows',self.batch.image)
                    self.world_program[1].draw_instanced(shader,instance_count=self.batch.count)
                elif split:
                    with self.auto_target.bind():
                        gpu.state.viewport_set(0,0,width,height)
                        self.auto_target.clear(color=(0,0,0,0),depth=1.)
                        shader.uniform_float('markView',(width,height,0.,1.))
                        self.batch.geometry.draw(shader)
                    gpu.state.viewport_set(0,0,width,height)
                    self.target.clear(depth=1.)
                    shader.uniform_float('markView',(width,height,0.,-1.))
                    self.batch.geometry.draw(shader)
                else:
                    self.batch.draw(shader)
            self.rendered_key = rendered
        return self.color
