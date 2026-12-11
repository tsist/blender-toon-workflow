# SPDX-License-Identifier: GPL-3.0-or-later
"""Sparse, current-pose authored marks on the interaction-only depth buffer."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import holdout, line_functions, line_hierarchy, map_amount_controls, source_routes
from .geometry import project_segments
from .selector_bindings import key
from .style import PreparedLayers, map_endpoints, size_scale


_MAX_MARKS = 4096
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


def _rna(collection, name, width, dtype):
    values = np.empty((len(collection), width), dtype=dtype)
    collection.foreach_get(name, values.ravel())
    return values[:, 0] if width == 1 else values


def _flag(mesh, name):
    attribute = mesh.attributes.get(name)
    if (attribute is None or attribute.domain != 'EDGE'
            or attribute.data_type != 'BOOLEAN' or len(attribute.data) != len(mesh.edges)):
        return np.zeros(len(mesh.edges), dtype=bool)
    return _rna(attribute.data, 'value', 1, np.bool_)


def _subset(collection, field, indices, width, dtype):
    # Dense marks are common on a styled character. One RNA call amortizes the
    # native/Python boundary. Very sparse requests avoid touching a large mesh.
    if len(indices) > max(24, len(collection) // 256):
        return _rna(collection, field, width, dtype)[indices]
    values = [getattr(collection[int(i)], field) for i in indices] if width == 1 else [
        tuple(getattr(collection[int(i)], field)) for i in indices]
    shape = (-1,) if width == 1 else (-1, width)
    return np.asarray(values, dtype=dtype).reshape(shape)


def _paint_layers(mesh, vertices, corners):
    result = []
    for attr in mesh.color_attributes:
        if attr.domain not in ('POINT', 'CORNER'):
            continue
        selection = vertices if attr.domain == 'POINT' else corners
        linear = _subset(attr.data, 'color', selection, 4, np.float32)
        if attr.data_type == 'BYTE_COLOR':
            srgb = _subset(attr.data, 'color_srgb', selection, 4, np.float32)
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


def _capture(obj, evaluated, object_id, selection_context, *, marked_enabled, sharp_enabled, read_paint, materials=None):
    mesh = evaluated.data
    if mesh is None or not len(mesh.edges):
        return None, 0
    marked = _flag(mesh, 'freestyle_edge') if marked_enabled else np.zeros(len(mesh.edges), bool)
    sharp = _flag(mesh, 'sharp_edge') if sharp_enabled else np.zeros(len(mesh.edges), bool)
    edge_ids = np.flatnonzero(marked | sharp)
    if not len(edge_ids) or len(edge_ids) > _MAX_MARKS:
        return None, len(edge_ids)
    pairs = _subset(mesh.edges, 'vertices', edge_ids, 2, np.int32)
    points, inverse = np.unique(pairs, return_inverse=True)
    positions = _subset(mesh.vertices, 'co', points, 3, np.float32).astype(np.float64)
    slots = materials if materials is not None else [item.material for item in evaluated.material_slots]
    if selection_context is None:
        return CapturedMarks(obj.name, object_id, np.asarray(evaluated.matrix_world, np.float64),
                             positions, inverse.reshape(-1, 2), None, marked[edge_ids], sharp[edge_ids],
                             None, None, None, None, None, None, ()), len(edge_ids)
    loop_edges = _rna(mesh.loops, 'edge_index', 1, np.int32)
    loop_vertices = _rna(mesh.loops, 'vertex_index', 1, np.int32)
    counts, support, corners = _sparse_incidence(
        loop_edges, _rna(mesh.polygons, 'loop_start', 1, np.int32), loop_vertices, edge_ids, pairs)
    polygons, face_index = np.unique(support[counts > 0], return_inverse=True)
    support[counts > 0] = face_index.reshape(-1, 2)
    normals = _subset(mesh.polygons, 'normal', polygons, 3, np.float32).astype(np.float64)
    centers = _subset(mesh.polygons, 'center', polygons, 3, np.float32).astype(np.float64)
    material_ids = _subset(mesh.polygons, 'material_index', polygons, 1, np.int32)
    names = np.asarray([slots[i].name if 0 <= i < len(slots) and slots[i] else ''
                        for i in material_ids], dtype=str)
    if read_paint:
        ids = corners >= 0
        corner_ids, corner_index = np.unique(corners[ids], return_inverse=True)
        corners[ids] = corner_index
        layers = _paint_layers(mesh, points, corner_ids)
    else:
        layers = PreparedLayers([])
    meta = selection_context.metadata(obj, slots, material_ids)
    return CapturedMarks(obj.name, object_id, np.asarray(evaluated.matrix_world, np.float64),
                         positions, inverse.reshape(-1, 2), corners, marked[edge_ids], sharp[edge_ids],
                         counts, support, normals, centers, names, meta, layers), len(edge_ids)


def _groups(plan):
    batches = line_hierarchy.batches(plan)
    if batches is None:
        return [sorted(plan['groups'], key=lambda g: g['priority'], reverse=True)]
    by_id = {g['id']: g for g in plan['groups']}
    return [sorted((by_id[i] for i in ids), key=lambda g: g['priority'], reverse=True)
            for line, ids in batches if not line.get('elements_only', False)]


def _roles(groups, categories):
    marked = sharp = read_paint = False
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
        read_paint |= any(b['width_map'] is not None or b['alpha_map'] is not None for b in group['brushes'].values())
    return marked, sharp, read_paint


def _facing(data, view, perspective):
    local_view = np.linalg.inv(view @ data.world)
    toward = (local_view[:3, 3]-data.centers if perspective else local_view[:3, 2])
    return np.sum(data.normals*toward, axis=1) >= 0


def _select(data, groups, actuals, controls, view, perspective, categories, include_open):
    """Reuse sparse author routing, with the interaction contour parent as a proxy."""
    try:
        inverse_world = np.linalg.inv(data.world[:3, :3])
        facing = _facing(data, view, perspective)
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
    if source_routes.active(groups):
        predicates = dict(silhouette=silhouette, smoothing=data.sharp, material=material, selected=data.marked,
                          normal_angle=normal_angle,
                          object_parent=silhouette | opened, object_open=opened)
        rows = source_routes.MeshArrays(data.name, kind, data.counts, data.faces[:, 0], data.faces[:, 1],
              data.names, facing, len(kind), np.zeros(len(kind), bool), predicates, data.meta)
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


def _colors(data, ids, bits, group, brush, material_functions, ink_policies):
    rgb = np.tile(np.asarray(brush['color'], np.float32), (len(ids), 1))
    keep = np.ones(len(ids), bool)
    if not len(ids) or not len(data.meta['materials']):
        return rgb, keep
    # Material functions prefer the lower support face, then category order.
    materials = data.meta['materials'][np.sort(data.faces[ids], axis=1)]
    attached = data.counts[ids] > 0
    available = attached.copy()
    for column in materials.T:
        for material, overrides in material_functions.items():
            eligible = available & (column == material)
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
        chosen = available & ((bits & category) != 0) & (materials == material).any(axis=1)
        if target is None:
            keep[chosen] = False  # requires exact per-fragment UV ink
        else:
            rgb[chosen] = rgb[chosen]*(1-amount) + target*amount
        available[chosen] = False
    return rgb, keep


def _segments(data, ids, widths, inks, view, mvp, width, height):
    take = (widths>0).any(axis=1)&(inks[:, 3:]>0).any(axis=1)
    ids, widths, inks = ids[take], widths[take], inks[take]
    local = data.vertices[data.pairs[ids]]
    world = local @ data.world[:3, :3].T + data.world[:3, 3]
    projected, picked, source_u = project_segments(world, mvp, width, height, with_parameters=True)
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
    depths = -(clipped @ view[2, :3]+view[2, 3])
    valid = np.isfinite(depths).all(axis=1) & (clip_w>0).all(axis=1)
    return (np.concatenate((projected[valid, :, :2], depths[valid, :, None], clip_w[valid, :, None]), axis=2),
            row_widths[valid], inks[picked[valid], :3], row_alpha[valid],
            np.full(np.count_nonzero(valid), data.object_id, np.float32))


def _shader():
    import gpu
    info = gpu.types.GPUShaderCreateInfo()
    for i, (kind, name) in enumerate((('VEC2', 'corner'), ('VEC4', 'firstPoint'),
        ('VEC4', 'lastPoint'), ('VEC2', 'lineWidths'), ('VEC3', 'lineColor'),
        ('VEC2', 'lineAlpha'), ('FLOAT', 'sourceObject'))):
        info.vertex_in(i, kind, name)
    info.push_constant('VEC4', 'rect')
    info.push_constant('FLOAT', 'perspective')
    info.push_constant('FLOAT', 'pixelFootprint')
    info.sampler(0, 'FLOAT_2D', 'surfaces')
    varying = gpu.types.GPUStageInterfaceInfo('toon_motion_marks')
    for kind, name in (('VEC4','a'), ('VEC4','b'), ('VEC2','widths'), ('VEC3','ink'),
                       ('VEC2','alphas'), ('FLOAT','owner')):
        varying.flat(kind, name)
    info.vertex_out(varying)
    info.fragment_out(0, 'VEC4', 'result')
    info.vertex_source("""
        void main() {
            a=firstPoint; b=lastPoint; widths=lineWidths; ink=lineColor;
            alphas=lineAlpha; owner=sourceObject;
            vec2 d=b.xy-a.xy;
            float len=length(d);
            vec2 along=len>0.0 ? d/len : vec2(1.0,0.0);
            vec2 across=vec2(-along.y,along.x);
            float r=max(widths.x,widths.y)*0.5+1.0;
            vec2 p=mix(a.xy,b.xy,corner.x)+r*(along*(corner.x*2.0-1.0)+across*corner.y);
            gl_Position=vec4(p/rect.zw*2.0-1.0,0.0,1.0);
        }
    """)
    info.fragment_source("""
        vec2 surfaceAt(ivec2 p, ivec2 size) {
            return texelFetch(surfaces,clamp(p,ivec2(0),size-1),0).rg;
        }
        void main() {
            vec2 d=b.xy-a.xy;
            vec2 p=gl_FragCoord.xy-rect.xy;
            float l2=dot(d,d);
            float t=l2>0.0 ? clamp(dot(p-a.xy,d)/l2,0.0,1.0) : 0.0;
            vec2 center=mix(a.xy,b.xy,t);
            float radius=mix(widths.x,widths.y,t)*0.5;
            float cover=clamp(radius+0.5-length(p-center),0.0,1.0);
            if (radius<=0.0 || cover<=0.0) discard;
            float z=mix(a.z,b.z,(t/b.w)/((1.0-t)/a.w+t/b.w));
            ivec2 size=textureSize(surfaces,0);
            vec2 uv=center*vec2(size)/rect.zw;
            vec2 hit=surfaceAt(ivec2(floor(uv)),size);
            if (hit.x == owner && (perspective < 0.5 || hit.y > 0.0)) {
                // Interpolate a smooth surface only when all four texels are
                // our own object. Avoid borrowing eye/hair depths across IDs.
                vec2 at=uv-0.5;
                ivec2 cell=ivec2(floor(at));
                vec2 h0=surfaceAt(cell,size), h1=surfaceAt(cell+ivec2(1,0),size);
                vec2 h2=surfaceAt(cell+ivec2(0,1),size), h3=surfaceAt(cell+ivec2(1,1),size);
                if (h0.x==owner && h1.x==owner && h2.x==owner && h3.x==owner) {
                    vec4 depth=vec4(h0.y,h1.y,h2.y,h3.y);
                    if (perspective < 0.5 || all(greaterThan(depth,vec4(0.0)))) {
                        vec2 f=fract(at);
                        float step=max(max(abs(depth.x-depth.y),abs(depth.z-depth.w)),
                                       max(abs(depth.x-depth.z),abs(depth.y-depth.w)));
                        float limit=4.0*pixelFootprint*rect.w/float(size.y)
                                    *(perspective>0.5 ? z : 1.0);
                        if (step<=limit) {
                            if (perspective>0.5) depth=1.0/depth;
                            float residual=abs((depth.x-depth.y)-(depth.z-depth.w));
                            if (residual<=max(1.e-9,abs(depth.x)*3.e-6)) {
                                float value=mix(mix(depth.x,depth.y,f.x),mix(depth.z,depth.w,f.x),f.y);
                                hit.y=perspective>0.5 ? 1.0/value : value;
                            }
                        }
                    }
                }
            }
            // Surface id zero with a nonzero depth is an actual holdout.
            float tolerance=hit.x==owner ? max(5.e-6,abs(z)*8.e-6) : 0.0;
            if ((hit.x!=0.0 || hit.y!=0.0) && z>hit.y+tolerance) discard;
            float alpha=clamp(cover*mix(alphas.x,alphas.y,t),0.0,1.0);
            result=vec4(ink*alpha,alpha);
        }
    """)
    return gpu.shader.create_from_info(info)


class MotionMarks:
    """Own at most one detached pose and one GPU batch for this viewport."""

    def __init__(self):
        self.capture_key = self.batch_key = None
        self.inputs = []
        self.shader = self.batch = None
        self.report = {}

    def _capture_pose(self, context, graph, members, plan, roles, cache_key, replay=None):
        self.inputs = []
        self.batch = None
        self.batch_key = None
        self.report = dict(authored_sources=0, skipped_large_objects=0, drawn_segments=0,
                           hidden_policy='nearest depth only: hidden and through-hair strokes refine after idle')
        from .selector_capture import Context
        selection_context = Context() if plan is not None else None
        marked, sharp, read_paint = roles
        if not marked and not sharp:
            self.capture_key = cache_key
            return
        mask = holdout.viewport_enabled(context)
        for object_id, (pointer, _, name) in enumerate(members, 1):
            obj = context.view_layer.objects.get(name)
            row = replay.surface_rows.get(pointer) if replay is not None else None
            if obj is None or (mask and (row.holdout if row is not None else holdout.masked(obj, context.view_layer))):
                continue
            evaluated = obj.evaluated_get(graph)
            data, count = _capture(row.source if row is not None else obj, evaluated, object_id, selection_context,
                                   marked_enabled=marked, sharp_enabled=sharp, read_paint=read_paint,
                                   materials=row.materials if row is not None else None)
            self.report['authored_sources'] += count
            if data is not None:
                self.inputs.append(data)
            elif count > _MAX_MARKS:
                self.report['skipped_large_objects'] += 1
        self.capture_key = cache_key

    def _build_batch(self, context, settings, plan, groups, viewport, matrix, projection, perspective, replay=None):
        from gpu_extras.batch import batch_for_shader
        output = []
        width, height = viewport[2:]
        if plan is None:
            a = settings.opacity*(settings.line_color[3] if len(settings.line_color) == 4 else 1.)
            for data in self.inputs:
                n = len(data.pairs)
                inks = np.tile((*settings.line_color[:3], a, a), (n, 1))
                output.append(_segments(data, np.arange(n), np.full((n, 2), settings.line_width), inks,
                                        matrix, projection, width, height))
        else:
            from .addon import _map_amounts
            controls = {g.name: g for g in settings.groups}
            amounts = replay.overlay['amounts'] if replay is not None else _map_amounts(context.scene, plan)
            aliases = {(r['group'], r['slot']): r['brush_id']
                       for r in plan['raw']['request'].get('boundary_aliases', [])}
            ext = line_functions.records(plan['raw'])
            material_functions = {key(ref): row['overrides'] for row in ext['containers'] for ref in row['materials']} if ext else {}
            ink_policies = _color_policies(plan, context.scene)
            for batch in groups:
                actuals = {(g['id'], slot): aliases.get((g['id'], slot), g['brush_meta'][slot]['uid'] or slot)
                           for g in batch for slot in g['brush_slots']}
                for data in self.inputs:
                    options = plan['settings']
                    for group, slot, actual, ids, sides, bits in _select(
                            data, batch, actuals, controls, matrix, perspective,
                            options.get('source_categories', ('selected', 'smoothing')), options.get('include_open', True)):
                        if group.get('line_options', {}).get('elements_only', False):
                            continue
                        brush = group['brushes'][slot]
                        ink, eligible = _colors(data, ids, bits, group['id'], brush, material_functions, ink_policies)
                        ids, sides, ink = ids[eligible], sides[eligible], ink[eligible]
                        if not len(ids):
                            continue
                        control = controls.get(group['id'])
                        opacity = settings.opacity*brush['blend_amount']*(control.opacity if control else 1.)
                        size = (group['brush_meta'][slot]['native_size']*group['coverage_extent_factor']
                                *settings.width_multiplier*(control.width_scale if control else 1.)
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
                        output.append(_segments(data, ids, widths, np.column_stack((ink, alpha)),
                                                matrix, projection, width, height))
        output = [row for row in output if row is not None and len(row[0])]
        self.report['drawn_segments'] = sum(len(row[0]) for row in output)
        if not output:
            return None
        geom, widths, rgb, alpha, owner = (np.concatenate(rows).astype(np.float32, copy=False) for rows in zip(*output))
        if self.shader is None:
            self.shader = _shader()
        corners = np.array([[0,-1],[1,-1],[1,1],[0,-1],[1,1],[0,1]], np.float32)
        return batch_for_shader(self.shader, 'TRIS', {
            'corner': np.tile(corners, (len(geom),1)),
            'firstPoint': np.repeat(geom[:,0],6,axis=0),
            'lastPoint': np.repeat(geom[:,1],6,axis=0),
            'lineWidths': np.repeat(widths,6,axis=0),
            'lineColor': np.repeat(rgb,6,axis=0),
            'lineAlpha': np.repeat(alpha,6,axis=0),
            'sourceObject': np.repeat(owner,6),
        })

    def draw(self, context, graph, members, source_key, settings, surfaces, viewport, *,
             plan=None, replay=None, defer_rebuild=False):
        import gpu
        if settings.visibility == 'HIDDEN' or (settings.style_mode == 'PRESET' and plan is None):
            self.batch = self.batch_key = None
            return
        if settings.style_mode != 'PRESET':
            plan = None
        from .addon import _style_signature
        groups = _groups(plan) if plan is not None else []
        roles = (_roles([g for batch in groups for g in batch],
                       plan['settings'].get('source_categories', ('selected', 'smoothing')))
                 if plan is not None else (bool(settings.marked_edges), False, False))
        capture_key = (source_key, settings.style_mode, roles, holdout.viewport_enabled(context))
        if self.capture_key != capture_key:
            if defer_rebuild:
                return
            self._capture_pose(context, graph, members, plan, roles, capture_key, replay=replay)
        if not self.inputs:
            return
        region = context.region_data
        matrix = np.asarray(region.view_matrix, np.float64)
        projection = np.asarray(region.perspective_matrix, np.float64)
        perspective = bool(region.is_perspective)
        batch_key = (capture_key, id(plan), viewport, matrix.tobytes(), projection.tobytes(),
                     perspective, replay.overlay['signature'] if replay is not None else _style_signature(settings))
        if batch_key != self.batch_key:
            if defer_rebuild:
                return
            self.batch = self._build_batch(context, settings, plan, groups, viewport, matrix, projection, perspective, replay=replay)
            self.batch_key = batch_key
        if self.batch is None:
            return
        old_blend, old_depth = gpu.state.blend_get(), gpu.state.depth_test_get()
        try:
            gpu.state.blend_set('ALPHA_PREMULT')
            gpu.state.depth_test_set('NONE')
            self.shader.bind()
            self.shader.uniform_float('rect', viewport)
            self.shader.uniform_float('perspective', float(perspective))
            footprint = 2.0/(viewport[3]*max(1.e-8, abs(region.window_matrix[1][1])))
            self.shader.uniform_float('pixelFootprint', footprint)
            self.shader.uniform_sampler('surfaces', surfaces)
            self.batch.draw(self.shader)
        finally:
            gpu.state.depth_test_set(old_depth)
            gpu.state.blend_set(old_blend)
