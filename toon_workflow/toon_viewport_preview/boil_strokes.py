# SPDX-License-Identifier: GPL-3.0-or-later
"""Redraw finished strokes, keeping visibility, fill and animation on the source.

Only called on the owner of the scene capture, after deferred brush publication.
All spatial and temporal samples are independent of rendering order.
"""
import hashlib
import math
import re
import numpy as np


def snapshot(scene, evaluated_scene=None):
    if not hasattr(scene, 'toon_line_boil'):
        return None
    from ..toon_workflow_addon import line_boil
    current = line_boil.snapshot(scene, evaluated_scene)
    if current is None and scene.toon_line_boil.enabled:
        # Keyframing ink down to zero must not change the raster profile.
        # Turning the feature off explicitly still restores the legacy renderer.
        return dict(amount=0.)
    return current


def preview_layers(layers, plan, dashes):
    # Match the authored mother-addon coverage on both Pencil preview paths.
    # This is only called for active redraws. Preserve legacy unstyled output.
    from ..toon_workflow_addon.joint_line_adapter import raster_profiles
    profiles = raster_profiles(plan)
    if not profiles:
        return layers
    pixels = {key for key, row in profiles.items() if row['coverage_profile']=='pixel_box.v1'}
    if pixels:
        from ..toon_workflow_addon.pixel_coverage import validate_dashes
        validate_dashes(plan, pixels, dashes)
    return [dict(row, **profiles.get(row.get('group_id'), {})) for row in layers]


def preview_renderer(base):
    from ..toon_workflow_addon import pixel_coverage
    return pixel_coverage.renderer_class(renderer_class(base))


def renderer_class(base):
    """Unbrushed lines need their old projected position for BVH and source Alpha.
    Full and compact authored brushes already carry their source in record 20.
    """
    class Redrawn(base):
        line_fields = (*base.line_fields, ('VEC4', 'boilSourceXY'))

        def extra_columns(self, layer, first, end):
            xy = layer.get('boil_source')
            if xy is None:
                xy = layer['projected'][:, :, :2]
            return (*super().extra_columns(layer, first, end), xy[first:end].reshape(-1, 4))

        def build_line_shader(self, inputs, constants, vertex, fragment, *args, **options):
            marker = 'vec2 alphaPosition=samplePosition;'
            if fragment.count(marker) != 1:
                raise ValueError('手绘重描需要检查当前线条着色器')
            fragment = fragment.replace(marker, '''
                vec2 originalCenter=mix(boilSourceXY.xy,boilSourceXY.zw,t);
                vec2 alphaPosition=samplePosition+(originalCenter-center);
                center=originalCenter;''')
            return super().build_line_shader(inputs, constants, vertex, fragment, *args, **options)
    return Redrawn


def _refine(layer, spacing, matrix, eligible):
    """Sample plain long edges. Authored brushes already sample in subpixel / 4px steps."""
    if 'brush_effect_rows' in layer:
        return layer
    from .render_elements import PRIMITIVE_ARRAYS
    p = layer['projected']
    lengths = np.linalg.norm(p[:, 1, :2] - p[:, 0, :2], axis=1)
    counts = np.where(eligible, np.clip(np.ceil(lengths/spacing), 1, 512), 1).astype(np.int64)
    if counts.max(initial=1) == 1:
        return layer
    # Limit additional storage even on very dense wireframes.
    if counts.sum() - len(counts) > 500000:
        counts = 1 + ((counts-1) * (500000.0/(counts.sum()-len(counts)))).astype(np.int64)
    ids = np.repeat(np.arange(len(counts)), counts)
    i = np.arange(len(ids)) - (np.cumsum(counts)-counts)[ids]
    t = np.column_stack((i, i+1))/counts[ids, None]
    world = layer['world']
    w = world @ matrix[3, :3] + matrix[3, 3]
    w0, w1 = w[ids, 0, None], w[ids, 1, None]
    u = np.divide(t*w0, (1-t)*w1+t*w0, out=t.copy(), where=(w0>0)&(w1>0))
    out = layer.copy()
    for key in PRIMITIVE_ARRAYS:
        if key not in layer:
            continue
        a = layer[key][ids]
        if key in ('projected', 'world', 'widths', 'alphas', 'rgb_endpoints', 'brush_phase'):
            q = u if key in ('world', 'rgb_endpoints') else t
            q = q[:, :, None] if a.ndim == 3 else q
            a = ((1-q)*a[:, :1] + q*a[:, 1:2]).astype(a.dtype)
        out[key] = a
    return out


def _uv_reference(mesh, data, size):
    """Recover a stable scale from the original UV map even after subdivision.
    UV islands need separate endpoints. Select a single face per edge, and pin
    UV seams so adjacent islands cannot pull their common vertex apart.
    """
    if not getattr(mesh, 'uv_layers', None) or not len(mesh.loop_vertex):
        return None
    for layer in mesh.uv_layers:
        authored = data.uv_layers.get(layer['name'])
        if authored is None or not len(data.loops):
            continue
        uv = layer['uv']
        if not np.isfinite(uv).all():
            continue
        rest = np.empty((len(data.vertices), 3), np.float32)
        data.vertices.foreach_get('co', rest.ravel())
        loops = np.empty(len(data.loops), np.int32)
        data.loops.foreach_get('vertex_index', loops)
        uv0 = np.empty((len(loops), 2), np.float32)
        authored.uv.foreach_get('vector', uv0.ravel())
        starts = np.empty(len(data.polygons), np.int32)
        data.polygons.foreach_get('loop_start', starts)
        # Consecutive corners of a face are adjacent in both spaces.
        valid = np.ones(len(loops), bool)
        valid[starts] = False
        xyz = rest[loops]
        a = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        b = np.linalg.norm(np.diff(uv0, axis=0), axis=1)
        ok = valid[1:] & (a>1e-8) & (b>1e-8)
        if np.count_nonzero(ok) < max(1, len(loops)//12):
            continue
        ratio = float(np.median(a[ok]/b[ok]))
        if not math.isfinite(ratio) or ratio<=0:
            continue
        # Seams are discontinuous in UV but represent one physical vertex.
        n = len(mesh.vertices)
        uv3 = np.zeros((n, 3), np.float32)
        uv3[mesh.loop_vertex, :2] = uv
        discontinuity = np.max(np.abs(uv3[mesh.loop_vertex, :2]-uv), axis=1)>1e-5
        seam = np.ones(n, np.float32)
        seam[mesh.loop_vertex] = 0.
        seam[mesh.loop_vertex[discontinuity]] = 1.
        following = np.arange(len(uv))+1
        following[np.r_[mesh.face_start[1:], len(uv)]-1] = mesh.face_start
        first = np.full(len(mesh.edges), -1, np.int32)
        first[mesh.loop_edge] = np.arange(len(uv), dtype=np.int32)
        return (uv3, ratio*size, .93, (uv, seam, first, following))
    return None


def _reference(mesh, name):
    """Only trust rest coordinates when vertex and edge correspondence survives."""
    import bpy
    obj = bpy.data.objects.get(name)
    vertices = mesh.vertices
    if obj is not None and obj.type == 'MESH':
        data = obj.data
        transform = np.asarray(obj.matrix_world, np.float64)
        scales = np.linalg.norm(transform[:3, :3], axis=0)
        if len(data.vertices) == len(vertices) and len(data.edges) == mesh.original_edge_count:
            pairs = np.empty((len(data.edges), 2), np.int32)
            data.edges.foreach_get('vertices', pairs.ravel())
            if np.array_equal(pairs, mesh.edges[:len(pairs)]):
                coords = np.empty((len(vertices), 3), np.float32)
                data.vertices.foreach_get('co', coords.ravel())
                return coords, max(1e-8, float(np.median(scales))), 1., None
        stable_uv = _uv_reference(mesh, data, max(1e-8, float(np.median(scales))))
        if stable_uv is not None:
            return stable_uv
        # Modified topology still follows the object's local frame, at reduced gain.
        rotation = transform[:3, :3] / np.maximum(scales, 1e-12)
        return (vertices-transform[:3, 3]) @ rotation, 1., .52, None
    return vertices-vertices.mean(axis=0), 1., .34, None


def _mask(mesh, config):
    if not config['mask']:
        return None
    for row in mesh.layers:
        if row['name'] != config['mask']:
            continue
        values = np.clip(row['linear_rgba'][:, 'RGBA'.index(config['mask_channel'])], 0., 1.)
        if row['domain'] == 'POINT':
            return values
        if row['domain'] == 'CORNER':
            # A protected face corner wins at a color seam.
            result = np.ones(len(mesh.vertices), np.float32)
            np.minimum.at(result, mesh.loop_vertex, values)
            return result
    return np.zeros(len(mesh.vertices), np.float32)


def _field(xyz, key, frequency):
    """A stationary 3D vector field. Blend fixed octaves on a dolly, never
    multiply the sample position by a continuously varying lens factor.
    The third component drives ink pressure independently of curvature.
    """
    level = math.log2(max(1.e-8, frequency))
    lo = math.floor(level)
    mix = level-lo
    mix = mix*mix*(3.-2.*mix)
    result = np.zeros((len(xyz), 3), np.float64)
    for octave, weight in ((lo, 1.-mix), (lo+1, mix)):
        digest = hashlib.blake2b((key+'|'+str(octave)).encode(), digest_size=64).digest()
        params = np.frombuffer(digest, '<u2').astype(np.float64)/32768.-1.
        axes = params[:12].reshape(4, 3)
        axes /= np.maximum(np.linalg.norm(axes, axis=1)[:, None], 1e-6)
        # Unrelated wavelengths prevent a mechanically repeating sine.
        axes *= (math.tau * 2.**octave) * np.array([.82, 1.37, 1.92, 2.73])[:, None]
        waves = np.sin(xyz @ axes.T + math.pi*params[12:16])
        result += weight * (waves @ params[16:28].reshape(4, 3))
    return np.tanh(result * (1.45/math.hypot(mix, 1.-mix)))


_FEATURE = re.compile(r'眼|眉|睫|瞳|嘴|口型|口线|口腔|唇|齿|舌|鼻|iris|eye|lash|brow|lip|mouth|nose|teeth|tongue', re.I)


_FACE = re.compile(r'面部|脸部|面影|顔|face', re.I)


def _weights(mesh, sources, config, group, base, name, categories):
    meta = getattr(mesh, 'selector_meta', {}) or {}
    alias = meta.get('smear_slots', {})
    obj = config['objects'].get(mesh.name, config['objects'].get(name))
    weights = np.full(len(sources), base if obj is None else obj, dtype=np.float64)
    # An explicit slot takes precedence over object/group values. At a material
    # boundary use the smaller of the two explicit values.
    if len(mesh.face_material) and mesh.material_names:
        palette = []
        face_interior = []
        for slot in mesh.material_names:
            original = alias.get(slot, slot)
            scale = config['materials'].get(slot, config['materials'].get(original))
            automatic = scale is None and obj is None and group in config.get('automatic_groups', ())
            # Face-body presets often store nose and lip strokes in the skin
            # group. Keep the silhouette; protect internal facial detail.
            face_interior.append(bool(automatic and _FACE.search(re.split('[（(]', original)[0])))
            if automatic and _FEATURE.search(original):
                scale = 0.
            palette.append(np.inf if scale is None else scale)
        palette = np.array([*palette, np.inf])
        if np.isfinite(palette).any() or any(face_interior):
            face_interior = np.asarray(face_interior)
            internal = (categories & 1)==0
            limit = np.full(len(sources), np.inf)
            for side, faces in enumerate((mesh.faces0, mesh.faces1)):
                slots = mesh.face_material[faces[sources]]
                valid = (mesh.counts[sources] > side) & (slots >= 0) & (slots < len(palette)-1)
                choices = palette[slots[valid]]
                choices[internal[valid]&face_interior[slots[valid]]] = 0.
                limit[valid] = np.minimum(limit[valid], choices)
            weights = np.where(np.isfinite(limit), limit, weights)
    return weights * (config['smear_scale'] if 'smear_source' in meta else 1.)


def _intersection_gain(geometry, supports, config, group, base, cache):
    """No unique owner: both contributing surfaces can protect an intersection."""
    key = ('contacts', group)
    if key not in cache:
        size = max((m.face_offset+len(m.triangle_polygons) for m in geometry.meshes), default=1)
        table = np.full(size, base, np.float64)
        for mesh in geometry.meshes:
            meta = getattr(mesh, 'selector_meta', {}) or {}
            name = meta.get('smear_source', mesh.name)
            obj = config['objects'].get(mesh.name, config['objects'].get(name))
            scale = obj if obj is not None else base
            polygons = mesh.triangle_polygons
            if not len(polygons):
                continue
            values = np.full(len(polygons), scale, np.float64)
            slots = mesh.face_material[polygons]
            for i, slot in enumerate(mesh.material_names):
                source = meta.get('smear_slots', {}).get(slot,slot)
                weight = config['materials'].get(slot, config['materials'].get(source))
                if (weight is None and obj is None and group in config.get('automatic_groups', ())
                        and (_FEATURE.search(source) or _FACE.search(re.split('[（(]', source)[0]))):
                    weight = 0.
                if weight is not None:
                    values[slots==i] = weight
            if 'smear_source' in meta:
                values *= config['smear_scale']
            if config['mask']:
                values *= _mask(mesh,config)[mesh.triangles].min(axis=1)
            table[mesh.face_offset:mesh.face_offset+len(values)] = values
        cache[key] = table
    table = cache[key]
    ids = supports.astype(np.int64)
    valid = (ids>0)&(ids<len(table))
    fallback = 0. if config['mask'] or config['objects'] or config['materials'] else base
    return np.min(np.where(valid,table[np.where(valid,ids,0)],fallback),axis=1)[:,None]


def _sample_mesh(mesh, ids, source, world, categories, config, group, base, cache, stats):
    meta = getattr(mesh, 'selector_meta', {}) or {}
    name = meta.get('smear_source', mesh.name)
    edges = mesh.edges[source]
    gain = _weights(mesh, source, config, group, base, name, categories[ids])
    if not gain.any():
        return None
    if id(mesh) not in cache:
        cache[id(mesh)] = (*_reference(mesh, name), _mask(mesh, config))
    ref, size, trust, chart, mask = cache[id(mesh)]
    parent = mesh.vertices[edges].astype(np.float64)
    delta = parent[:, 1] - parent[:, 0]
    length2 = np.einsum('ij,ij->i', delta, delta)
    u = np.einsum('ijk,ik->ij', world[ids]-parent[:, :1], delta)/np.maximum(1e-24, length2[:, None])
    u = np.clip(u, 0., 1.)
    coords = ref[edges]
    if chart is not None:
        uv, seam, first, following = chart
        a = first[source]
        b = following[a]
        forward = mesh.loop_vertex[a] == edges[:, 0]
        coords[:, 0, :2] = uv[np.where(forward, a, b)]
        coords[:, 1, :2] = uv[np.where(forward, b, a)]
        gain[a < 0] = 0.
    xyz = (1-u[..., None])*coords[:, :1] + u[..., None]*coords[:, 1:]
    factor = np.broadcast_to((gain*trust)[:, None], u.shape).copy()
    if chart is not None:
        factor *= 1.-((1-u)*seam[edges[:, 0], None] + u*seam[edges[:, 1], None])
        stats['uv_sources'][mesh.name] = True
    if mask is not None:
        factor *= (1-u)*mask[edges[:, 0], None] + u*mask[edges[:, 1], None]
    factor[length2 <= 1e-24] = 0.
    if trust < 1. and chart is None:
        stats['reduced_sources'][mesh.name] = trust
    return xyz, size, name, factor, u


def _endpoints(mesh, source, u, origin):
    # Distinct ranges per mesh for original vertices and interior points on
    # source edges. Screen-space coincidences must never pin unrelated ink.
    steps = 1 << 20
    pairs = mesh.edges[source].astype(np.int64) + origin
    interior = ((source.astype(np.int64)[:, None]+len(mesh.vertices))*steps
                + np.rint(u*steps).astype(np.int64) + origin)
    return np.where(u<=1e-5, pairs[:, :1], np.where(u>=1.-1e-5, pairs[:, 1:], interior))


def _join(xy, field, gain, widths, limit, px, keys):
    """Resolve both ends of a join identically. No chain orientation dependency."""
    delta = xy[:, 1] - xy[:, 0]
    length = np.linalg.norm(delta, axis=1)
    normals = np.column_stack((-delta[:, 1], delta[:, 0])) / np.maximum(1e-10, length[:, None])
    distance = np.einsum('ijk,ik->ij', field[:, :, :2], normals)
    motion = normals[:, None, :]*np.clip(distance, -1., 1.)[..., None]
    # Co-located cuts share the same vector, including closed seams, reversed
    # edges and corners. Project before averaging to soften high-curvature bends.
    _, index, counts = np.unique(keys.ravel(), return_inverse=True, return_counts=True)
    index = index.reshape(-1)
    strengths = np.full(len(counts), np.inf)
    np.minimum.at(strengths, index, gain.ravel())
    radius = np.full(len(counts), np.inf)
    np.minimum.at(radius, index, widths.ravel())
    # Fade isolated subpixel segments without damping every finely cut stroke.
    short = np.minimum(1., length/max(px*3., 1.))
    isolated = np.all(counts[index].reshape(-1, 2) == 1, axis=1)
    strengths[index.reshape(-1, 2)[isolated]] *= short[isolated, None]
    amplitude = np.minimum(strengths*limit, np.maximum(radius*.72, .15*px))
    offset = np.column_stack([np.bincount(index, weights=motion[:, :, k].ravel()) for k in (0, 1)])
    offset *= (amplitude/counts)[:, None]
    pressure = np.bincount(index, weights=field[:, :, 2].ravel())*strengths/counts
    return offset[index].reshape(xy.shape), pressure[index].reshape(widths.shape)


def apply(geometry, layers, config, width, height, matrix):
    """Finish the same authored primitives in the viewport, stills and joint passes."""
    if not config or not config['amount']:
        return layers, None
    matrix = np.asarray(matrix, np.float64)
    px = height/1080.
    wavelength = max(4., config['wavelength']*px)
    focal = max(1.e-8, np.linalg.norm(matrix[1, :3])*height*.5)
    cache = {}
    result = []
    stats = dict(drawing=config['drawing'], groups={}, reduced_sources={}, uv_sources={}, peak_px=0.,
                 primitives=0, changed=0, input_primitives=sum(len(l['world']) for l in layers))
    for row in layers:
        group = row.get('group_id', '__BASIC__')
        basic = group == '__BASIC__'
        base = config['basic_scale'] if basic else config['groups'].get(
            group, 0. if config['protect_unknown'] else 1.)
        report = stats['groups'].setdefault(group, dict(scale=base, changed=0, primitives=0))
        if (not len(row['world']) or 'source_mesh_indices' not in row or
                (row.get('visibility') == 'HIDDEN' and group not in config.get('manual_groups', ())) or
                (base == 0. and not config['objects'] and not config['materials'])):
            result.append(row)
            report['primitives'] += len(row['world'])
            continue
        if 'brush_effect_rows' not in row:
            eligible = row['source_mesh_indices'] >= 0
            if config['objects'] or config['materials'] or config['mask']:
                for mi in np.unique(row['source_mesh_indices'][eligible]):
                    if mi >= len(geometry.meshes):
                        continue
                    mesh = geometry.meshes[mi]
                    name = (getattr(mesh,'selector_meta',{}) or {}).get('smear_source',mesh.name)
                    take = np.flatnonzero(row['source_mesh_indices']==mi)
                    source = row['source_indices'][take]
                    valid = (source>=0)&(source<len(mesh.edges))
                    eligible[take[~valid]] = False
                    take, source = take[valid], source[valid]
                    eligible[take] = _weights(mesh, source, config, group, base, name, row['category_bits'][take])>0
                    if config['mask']:
                        eligible[take] &= np.any(_mask(mesh,config)[mesh.edges[source]]>0, axis=1)
            row = _refine(row, max(2., wavelength*.115), matrix, eligible)
        world = row['world']
        xy = np.asarray(row['projected'][:, :, :2], np.float64)
        n = len(world)
        motion = np.zeros((n, 2, 3), np.float64)
        gain = np.zeros((n, 2), np.float64)
        keys = -1-np.arange(n*2, dtype=np.int64).reshape(n, 2)
        origin = 0
        meshes = row['source_mesh_indices']
        cuts = ((row['category_bits'] & 4) != 0) | (row['source_kinds'] == 5)
        for mi in np.unique(meshes):
            ids = np.flatnonzero(meshes == mi)
            if 0 <= mi < len(geometry.meshes):
                mesh = geometry.meshes[mi]
                source = row['source_indices'][ids]
                valid = (source >= 0) & (source < len(mesh.edges))
                ids = ids[valid]
                if not len(ids):
                    continue
                data = _sample_mesh(mesh, ids, source[valid], world, row['category_bits'], config, group, base, cache, stats)
                if data is None:
                    continue
                xyz, size, name, factor, u = data
                keys[ids] = _endpoints(mesh, source[valid], u, origin)
                origin += (len(mesh.vertices)+len(mesh.edges)+1) << 20
                center = mesh.vertices.mean(axis=0, dtype=np.float64)
            else:
                ids = ids[cuts[ids]]
                if not len(ids):
                    continue
                # A computed intersection has no persistent source edge.
                xyz, size, name = world[ids], 1., '__intersection__'
                # There is no source edge ID for an intersection. Only join
                # coincident world-space endpoints, never projected crossings.
                _, shared = np.unique(xyz.reshape(-1, 3), axis=0, return_inverse=True)
                keys[ids] = shared.reshape(-1, 2)+origin
                origin += len(ids)*2
                center = xyz.mean(axis=(0, 1))
                factor = _intersection_gain(geometry, row['supports'][ids], config, group, base, cache)
            depth = abs(center @ matrix[3, :3]+matrix[3, 3])
            density = focal/max(depth, 1.e-6)
            key = f"{config['seed']}|{config['drawing']}|{group}|{name}"
            values = _field(xyz.reshape(-1, 3), key, size*density/wavelength)
            motion[ids] = values.reshape(-1, 2, 3)
            distance = np.linalg.norm(world[ids, 1]-world[ids, 0], axis=1)
            projected = np.linalg.norm(xy[ids, 1]-xy[ids, 0], axis=1)
            ratio = projected/np.maximum(1e-9, distance*density)
            gain[ids] = factor*np.clip(.28+ratio[:, None]*2.4, .28, 1.)
        gain[cuts] *= config['reduced_intersection']
        gain *= config['amount']
        offset, pressure = _join(xy, motion, gain, row['widths'], config['amplitude']*px, px, keys)
        ink = np.clip(1.+pressure*config['pressure'], .35, 2.)
        projected = row['projected'].copy()
        projected[:, :, :2] = xy + offset
        widths = (row['widths']*ink).astype(row['widths'].dtype)
        moved = np.any(projected != row['projected'], axis=(1, 2)) | np.any(widths != row['widths'], axis=1)
        report['primitives'] += n
        report['changed'] += int(moved.sum())
        stats['peak_px'] = max(stats['peak_px'], float(np.max(np.linalg.norm(offset, axis=2))))
        result.append(dict(row, projected=projected, widths=widths, boil_source=row['projected'][:, :, :2]))
    stats['primitives'] = sum(v['primitives'] for v in stats['groups'].values())
    stats['changed'] = sum(v['changed'] for v in stats['groups'].values())
    return result, stats
