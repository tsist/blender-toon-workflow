# SPDX-License-Identifier: GPL-3.0-or-later
"""Author frame-gated historical limb meshes for the scene's regular renderers."""

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import blake2s
from math import isfinite

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


GENERATED = 'toon_smear_generated'
SOURCE = 'toon_smear_source'
SHOT = 'toon_smear_shot'
FRAME = 'toon_smear_frame'
SAMPLE = 'toon_smear_sample'
FADE = 'toon_smear_fade'
SOURCE_LIBRARY = 'toon_smear_source_library'
SOURCE_ID = 'toon_smear_source_id'
CAMERA_ID = 'toon_smear_camera_id'
LIGHT_GROUP = 'toon_smear_receiver_'

_WEIGHT_FLOOR = .35
_PROXIMAL_START = .30
_PROXIMAL_FULL = .83
_FADE_COLOR = (1., 1., 1., 1.)


def _shot_collections(scene, shot_id):
    return [collection for collection in scene.collection.children
            if collection.get(GENERATED) and collection.get(SHOT) == shot_id]


def _light_groups(stage):
    return [stage[k] for k in stage.keys() if k.startswith(LIGHT_GROUP) and stage[k]]


def _receiver_states(receiver, sources):
    """Follow explicit member links, then the top-level child collection rules."""
    states = {}
    for child, link in zip(receiver.children, receiver.collection_children):
        for obj in sources:
            if child.all_objects.get(obj.name) == obj:
                states[obj] = link.light_linking.link_state
    for obj, link in zip(receiver.objects, receiver.collection_objects):
        if obj in sources:
            states[obj] = link.light_linking.link_state
    return states


def _link_light_groups(scene, stage):
    """Share the source light rules without editing lights or their existing members."""
    by_source = defaultdict(list)
    for obj in stage.objects:
        by_source[obj.get(SOURCE_ID)].append(obj)
    by_source.pop(None, None)
    receivers = {o.light_linking.receiver_collection for o in scene.objects
                 if o.type in {'LIGHT', 'MESH'} and o.light_linking.receiver_collection}
    for receiver in sorted(receivers, key=lambda c: c.name_full):
        states = _receiver_states(receiver, by_source)
        if not states:
            continue
        if (not receiver.is_editable or receiver.library or any(
                s != scene and receiver in set(s.collection.children_recursive)
                for s in bpy.data.scenes)):
            raise ValueError(f'灯光关联集合「{receiver.name}」只读或被其他场景共用。请先在独立副本中处理。')
        for state in sorted(set(states.values())):
            group = bpy.data.collections.new(f'拖影受光 · {stage[SHOT]} · {receiver.name}')
            stage[LIGHT_GROUP + str(len(_light_groups(stage)))] = group
            group[SHOT] = stage[SHOT]
            group.hide_render = stage.hide_render
            group.hide_viewport = stage.hide_viewport
            for source, value in states.items():
                if state == value:
                    for obj in by_source[source]:
                        group.objects.link(obj)
            receiver.children.link(group)
            receiver.collection_children[receiver.children.find(group.name)].light_linking.link_state = state


def _check_batch_contents(collections, shot_id):
    for collection in collections:
        if collection.children or any(not obj.get(GENERATED) or obj.get(SHOT) != shot_id
                                      for obj in collection.objects):
            raise ValueError('拖影集合里含有手工加入的对象或子集合。请先将它们移至其他集合。')
        for group in _light_groups(collection):
            if (collection.users > 1 or group.users > 2 or group.children or group.get(SHOT) != shot_id
                    or any(collection.objects.get(obj.name) != obj for obj in group.objects)):
                raise ValueError('拖影受光集合被共用或手工修改。请先恢复独立的拖影集合。')


def _remove_batch(scene, collection):
    """Release just this scene's ownership when a duplicated scene shares a batch."""
    if scene.collection.children.get(collection.name) == collection:
        scene.collection.children.unlink(collection)
    if collection.users:
        return
    for group in _light_groups(collection):
        bpy.data.collections.remove(group, do_unlink=True)
    materials = set()
    for obj in list(collection.objects):
        if not obj.get(GENERATED) or obj.get(SHOT) != collection.get(SHOT):
            continue
        mesh = obj.data
        collection.objects.unlink(obj)
        if obj.users:
            continue
        bpy.data.objects.remove(obj)
        if mesh and mesh.users == 0 and mesh.get(GENERATED):
            materials.update(material for material in mesh.materials if material and material.get(GENERATED))
            bpy.data.meshes.remove(mesh)
    bpy.data.collections.remove(collection)
    for material in materials:
        if material.users == 0:
            bpy.data.materials.remove(material)


def clear(context, shot_id):
    """Remove the generated batches owned by this scene and shot."""
    collections = _shot_collections(context.scene, shot_id)
    _check_batch_contents(collections, shot_id)
    for collection in collections:
        _remove_batch(context.scene, collection)
    return len(collections)


def set_enabled(context, shot_id, enabled):
    """Gate the entire batch without editing its per-object frame drivers."""
    collections = _shot_collections(context.scene, shot_id)
    _check_batch_contents(collections, shot_id)
    if any(collection.users > 1 for collection in collections):
        raise ValueError('该拖影集合由多个场景共享。请在当前场景重新生成后切换显示。')
    for collection in collections:
        for part in (collection, *_light_groups(collection)):
            part.hide_render = not enabled
            part.hide_viewport = not enabled
    context.view_layer.update()
    return len(collections)


def deform_bones(bone, proximal):
    """Pair the weighted fingers/toes with the weighted segments of the lower limb."""
    distal = {item.name for item in (bone, *bone.children_recursive) if item.use_deform}
    if proximal is None:
        proximal = bone.parent
    if proximal is None:
        return distal, set()
    axis = proximal.tail_local - proximal.head_local
    length = axis.length
    if length <= 1e-6:
        return distal, {proximal.name} if proximal.use_deform else set()
    direction = axis / length
    lower_limb = {proximal.name} if proximal.use_deform else set()
    for item in proximal.children_recursive:
        if not item.use_deform or item.name in distal:
            continue
        root = item.head_local - proximal.head_local
        child_axis = item.tail_local - item.head_local
        if child_axis.length <= 1e-6 or child_axis.normalized().dot(direction) < .72:
            continue
        start = root.dot(direction)
        middle = start + child_axis.dot(direction) * .5
        if (-.08 * length <= middle <= 1.04 * length
                and (root - start * direction).length <= .22 * length):
            lower_limb.add(item.name)
    return distal, lower_limb


def _source(context, shot):
    scene = context.scene
    rig = scene.objects.get(shot['armature'])
    camera = scene.objects.get(shot['camera'])
    if rig is None or rig.type != 'ARMATURE':
        raise ValueError('镜头中找不到指定的骨架。')
    if camera is None or camera.type != 'CAMERA' or camera.data.type not in {'PERSP', 'ORTHO'}:
        raise ValueError('拖影需要镜头中的透视或正交相机。')
    bone = rig.data.bones.get(shot['bone'])
    if bone is None:
        raise ValueError('骨架中找不到指定的手部或脚部骨骼。')
    ancestors = bone.parent_recursive
    proximal_name = shot.get('proximal')
    if proximal_name:
        proximal = rig.data.bones.get(proximal_name)
        if proximal not in ancestors:
            raise ValueError('前臂或小腿骨骼必须是指定手脚骨骼的上游骨骼。')
    else:
        proximal = bone.parent
    distal, lower_limb = deform_bones(bone, proximal)
    sources = []
    for name in dict.fromkeys(shot['meshes']):
        obj = scene.objects.get(name)
        if obj is None or obj.type != 'MESH' or obj.get(GENERATED):
            raise ValueError(f'镜头中找不到指定的蒙皮网格 {name}。')
        if not any(modifier.type == 'ARMATURE' and modifier.object == rig
                   and modifier.show_viewport and modifier.show_render and modifier.use_vertex_groups
                   for modifier in obj.modifiers):
            raise ValueError(f'{name} 未通过指定骨架的顶点组蒙皮。')
        groups = {group.index for group in obj.vertex_groups if group.name in distal}
        segments = {group.index for group in obj.vertex_groups if group.name in lower_limb}
        if groups or segments:
            sources.append((obj, groups, segments))
    if not sources:
        raise ValueError('所选网格上找不到手脚和邻近关节的蒙皮顶点组。')
    return rig, camera, proximal, sources


def _proximal_axis(evaluated_rig, proximal, evaluated_obj):
    if proximal is None:
        return None
    bone = evaluated_rig.pose.bones[proximal.name]
    transform = evaluated_obj.matrix_world.inverted() @ evaluated_rig.matrix_world
    start = transform @ bone.head
    axis = transform @ bone.tail - start
    return (start, axis) if axis.length_squared > 1e-12 else None


_ATTRIBUTE_FIELDS = {
    'FLOAT': ('value', 1, np.float32),
    'INT': ('value', 1, np.int32),
    'BOOLEAN': ('value', 1, np.bool_),
    'FLOAT_VECTOR': ('vector', 3, np.float32),
    'FLOAT_COLOR': ('color', 4, np.float32),
    'BYTE_COLOR': ('color_srgb', 4, np.float32),
    'FLOAT2': ('vector', 2, np.float32),
    'FLOAT4': ('vector', 4, np.float32),
    'INT8': ('value', 1, np.int32),
    'INT16_2D': ('value', 2, np.int32),
    'INT32_2D': ('value', 2, np.int32),
    'QUATERNION': ('value', 4, np.float32),
    'FLOAT4X4': ('value', 16, np.float32),
}
_TOPOLOGY = {'position', '.edge_verts', '.corner_vert', '.corner_edge'}


def _read(rows, prop, width=1, dtype=np.int32):
    values = np.empty((len(rows), width), dtype=dtype)
    rows.foreach_get(prop, values.ravel())
    return values if width > 1 else values[:, 0]


def _copy_attributes(source, output, domains):
    for layer in source.uv_layers:
        target = output.uv_layers.new(name=layer.name, do_init=False)
        if layer.active_render:
            target.active_render = True
        if layer.active_clone:
            target.active_clone = True
    if len(output.uv_layers):
        output.uv_layers.active_index = source.uv_layers.active_index
    for attribute in source.attributes:
        if attribute.name in _TOPOLOGY:
            continue
        locations = domains[attribute.domain]
        target = output.attributes.get(attribute.name)
        if target is None:
            target = output.attributes.new(attribute.name, attribute.data_type, attribute.domain)
        if attribute.data_type == 'STRING':
            for row, index in zip(target.data, locations):
                row.value = attribute.data[int(index)].value
        else:
            prop, width, dtype = _ATTRIBUTE_FIELDS[attribute.data_type]
            values = _read(attribute.data, prop, width, dtype)
            target.data.foreach_set(prop, values[locations].ravel())
    if len(output.color_attributes):
        output.color_attributes.active_color_name = source.color_attributes.active_color_name
        output.color_attributes.default_color_name = source.color_attributes.default_color_name


def _weights(mesh, distal_groups, segment_groups):
    """Read deform weights once for each evaluated source at a sampled time."""
    def rows():
        for vertex in mesh.vertices:
            distal = segment = 0.
            for group in vertex.groups:
                index = group.group
                if index in distal_groups:
                    distal += group.weight
                elif index in segment_groups:
                    segment += group.weight
            yield distal, segment
    return np.fromiter(rows(), dtype=np.dtype((np.float32, 2)), count=len(mesh.vertices))


def _sparse_region(mesh, distal_groups, segment_groups, axis):
    if not len(mesh.polygons) or not len(mesh.vertices):
        return None
    distal, segment = _weights(mesh, distal_groups, segment_groups).T
    coordinates = _read(mesh.vertices, 'co', 3, np.float32)
    keep = distal >= _WEIGHT_FLOOR
    if axis is not None:
        origin, direction = (np.asarray(part, np.float32) for part in axis)
        fraction = ((coordinates - origin) @ direction) / (direction @ direction)
        keep |= (fraction > _PROXIMAL_START) & (distal + segment >= _WEIGHT_FLOOR)
    corners = _read(mesh.loops, 'vertex_index')
    starts = _read(mesh.polygons, 'loop_start')
    faces = np.flatnonzero(np.logical_and.reduceat(keep[corners], starts))
    if not len(faces):
        return None
    lengths = np.diff(starts, append=len(corners))[faces]
    offsets = np.cumsum(lengths) - lengths
    loop_ids = np.repeat(starts[faces] - offsets, lengths) + np.arange(int(lengths.sum()))
    point_ids, face_vertices = np.unique(corners[loop_ids], return_inverse=True)
    loop_edge = _read(mesh.loops, 'edge_index')[loop_ids]
    edge_ids, edge_indices = np.unique(loop_edge, return_inverse=True)
    source_edges = _read(mesh.edges, 'vertices', 2)[edge_ids]
    edges = np.searchsorted(point_ids, source_edges).astype(np.int32)
    domains = dict(POINT=point_ids, EDGE=edge_ids, FACE=faces, CORNER=loop_ids)
    original = coordinates[point_ids]
    narrowed = original.copy()
    if axis is not None:
        along = fraction[point_ids]
        taper = np.clip((along - _PROXIMAL_START) / (_PROXIMAL_FULL - _PROXIMAL_START), 0., 1.)
        taper = taper * taper * (3. - 2. * taper)
        taper = np.where(distal[point_ids] >= _WEIGHT_FLOOR, 1.,
                         np.maximum(.03, np.maximum(taper, distal[point_ids])))
        center = origin + along[:, None] * direction
        narrowed = center + (original - center) * taper[:, None]
    return narrowed, original, face_vertices, offsets, edges, edge_indices, domains


@dataclass
class _Pose:
    mesh: object
    matrix: object
    slots: tuple
    texspace: tuple
    points: np.ndarray


def _capture_pose(evaluated, graph, groups, segments, axis):
    """Read from the dense source mesh and allocate only the selected limb region."""
    source = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
    if source is None:
        raise ValueError(f'无法计算 {evaluated.name} 的蒙皮网格。')
    local = None
    try:
        region = _sparse_region(source, groups, segments, axis)
        if region is None:
            return None
        points, original, face_vertices, offsets, edges, edge_indices, domains = region
        local = bpy.data.meshes.new('Toon Smear Sample')
        local.vertices.add(len(points))
        local.edges.add(len(edges))
        local.loops.add(len(face_vertices))
        local.polygons.add(len(offsets))
        local.vertices.foreach_set('co', points.ravel())
        local.edges.foreach_set('vertices', edges.ravel())
        local.polygons.foreach_set('loop_start', offsets.astype(np.int32))
        local.loops.foreach_set('vertex_index', face_vertices.astype(np.int32))
        local.loops.foreach_set('edge_index', edge_indices.astype(np.int32))
        local.update()
        _copy_attributes(source, local, domains)
        if source.has_custom_normals:
            normals = _read(source.corner_normals, 'vector', 3, np.float32)[domains['CORNER']]
            local.normals_split_custom_set(normals.tolist())
        slots = tuple(slot.material.original if slot.material else None for slot in evaluated.material_slots)
        texspace = tuple(getattr(source, prop).copy() for prop in ('texspace_location', 'texspace_size'))
        return _Pose(local, evaluated.matrix_world.copy(), slots, texspace, original)
    except BaseException:
        if local is not None:
            bpy.data.meshes.remove(local)
        raise
    finally:
        evaluated.to_mesh_clear()


def _projection(point, view):
    perspective, position, forward, right, up, *_ = view
    offset = point - position
    depth = offset.dot(forward)
    if depth <= 1e-8:
        return None
    scale = depth if perspective else 1.
    return offset.dot(right) / scale, offset.dot(up) / scale, depth


def _extent(points):
    points = [point for point in points if point is not None]
    if not points:
        return None
    x, y, depth = zip(*points)
    return min(x), max(x), min(y), max(y), min(depth), max(depth)


def _current_surfaces(poses, view):
    surfaces = []
    for pose in poses.values():
        raw = pose.points @ np.asarray(pose.matrix.to_3x3()).T + np.asarray(pose.matrix.translation)
        # Use the original, untapered limb to occlude older poses.
        points = [Vector(point) for point in raw]
        bounds = _extent(_projection(point, view) for point in points)
        if bounds:
            faces = [tuple(poly.vertices) for poly in pose.mesh.polygons]
            surfaces.append((BVHTree.FromPolygons(points, faces), bounds))
    return surfaces


def _may_overlap(first, second):
    return (first is not None and first[0] <= second[1] and first[1] >= second[0]
            and first[2] <= second[3] and first[3] >= second[2] and first[4] <= second[5])


def _prefer_current(mesh, world, view, surfaces, history_index):
    """Place coincident samples behind the current limb on the same camera ray."""
    if not surfaces:
        return
    perspective, position, forward, _, _, pixels_x, pixels_y = view
    inverse = world.inverted()

    def behind_current(point, projected_point):
        if projected_point is None:
            return None
        x, y, depth = projected_point
        candidates = [surface for surface, bounds in surfaces
                      if bounds[0] <= x <= bounds[1] and bounds[2] <= y <= bounds[3] and depth <= bounds[5]]
        if not candidates:
            return None
        if perspective:
            origin = position
            ray = point - position
            distance = ray.length
            ray /= distance
        else:
            distance = depth
            ray = forward
            origin = point - distance * ray
        hits = [surface.ray_cast(origin, ray)[3] for surface in candidates]
        nearest = min((hit for hit in hits if hit is not None), default=None)
        if nearest is not None and nearest + .0005 >= distance:
            margin = max(.002, nearest * .001) * history_index
            return inverse @ (origin + (nearest + margin) * ray)
        return None

    world_points = {vertex: world @ vertex.co for vertex in mesh.verts}
    projected = {vertex: _projection(point, view) for vertex, point in world_points.items()}
    contact = {vert: behind_current(point, projected[vert]) for vert, point in world_points.items()}

    def length_pixels(edge):
        a, b = (projected[vertex] for vertex in edge.verts)
        if a is None or b is None:
            return 0.
        return max(abs(a[0] - b[0]) * pixels_x, abs(a[1] - b[1]) * pixels_y)

    defects = []
    tested_edges = {}
    for face in mesh.faces:
        bounds = _extent(projected[vertex] for vertex in face.verts)
        if not any(_may_overlap(bounds, current) for _, current in surfaces):
            continue
        span = max(map(length_pixels, face.edges))
        if span <= 2.5:
            continue
        coverage = [contact[vertex] is not None for vertex in face.verts]
        if all(coverage):
            continue
        if any(coverage) or span >= 15.:
            defects.append((face, span))
            continue
        # A thin finger may cross the middle of a polygon while missing all its
        # original corners. Sample its interior and shared edge midpoints.
        center = world @ face.calc_center_median()
        crossing = behind_current(center, _projection(center, view)) is not None
        if not crossing:
            for edge in face.edges:
                if edge not in tested_edges:
                    first, second = edge.verts
                    mid = world_points[first].lerp(world_points[second], .5)
                    tested_edges[edge] = behind_current(mid, _projection(mid, view)) is not None
                if tested_edges[edge]:
                    crossing = True
                    break
        if crossing:
            defects.append((face, span))
    if defects:
        coarse = [face for face, _ in defects if len(face.verts) > 4]
        edges = {edge for face, _ in defects for edge in face.edges}
        if coarse:
            triangles = bmesh.ops.triangulate(mesh, faces=coarse)['faces']
            edges.update(edge for face in triangles for edge in face.edges)
        mesh.edges.index_update()
        cuts = max(1, min(5, int(max(span for _, span in defects) / 2.5)))
        bmesh.ops.subdivide_edges(mesh, edges=sorted(edges, key=lambda edge: edge.index),
                                  cuts=cuts, use_grid_fill=True)
    for vertex in mesh.verts:
        if vertex in contact:
            point = contact[vertex]
        else:
            world_point = world @ vertex.co
            point = behind_current(world_point, _projection(world_point, view))
        if point is not None:
            vertex.co = point


def _mark(block, shot_id):
    block[GENERATED] = True
    block[SHOT] = shot_id


def _mark_source(block, source):
    block[SOURCE] = source.name
    block[SOURCE_ID] = source
    if source.library:
        block[SOURCE_LIBRARY] = bpy.path.abspath(source.library.filepath, library=source.library.parent)


def _data_name(shot_id, source, *suffix):
    source_name = source.name if source is not None else 'Default'
    library = source.library.filepath if source is not None and source.library else ''
    identity = repr((shot_id, source_name, library, suffix)).encode('utf-8')
    return f'Toon Smear {blake2s(identity, digest_size=6).hexdigest()} {source_name}'


def _inked_copy(source, amount, shot_id, cache):
    key = (source, amount)
    if key in cache:
        return cache[key]
    material = source.copy() if source is not None else bpy.data.materials.new('Toon Smear Default')
    cache[key] = material
    _mark(material, shot_id)
    material[FADE] = amount
    if source is not None:
        _mark_source(material, source)
    material.name = _data_name(shot_id, source, amount)
    color = tuple(material.diffuse_color)
    material.diffuse_color = tuple((1. - amount) * a + amount * b for a, b in zip(color[:3], _FADE_COLOR)) + (color[3],)
    if material.node_tree is None:
        material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    outputs = [node for node in nodes if node.type == 'OUTPUT_MATERIAL' and node.is_active_output]
    if not outputs:
        outputs = [nodes.new('ShaderNodeOutputMaterial')]
    for output in outputs:
        surface = output.inputs['Surface']
        base = surface.links[0].from_socket if surface.is_linked else None
        if base is None:
            shader = nodes.new('ShaderNodeBsdfPrincipled')
            shader.inputs['Base Color'].default_value = color
            base = shader.outputs[0]
        light = nodes.new('ShaderNodeEmission')
        light.inputs[0].default_value = _FADE_COLOR
        mix = nodes.new('ShaderNodeMixShader')
        mix.label = '拖影浅化'
        mix.inputs[0].default_value = amount
        mix.location = (output.location.x - 200, output.location.y)
        light.location = (mix.location.x - 200, mix.location.y - 170)
        links.new(base, mix.inputs[1])
        links.new(light.outputs[0], mix.inputs[2])
        links.new(mix.outputs[0], surface)
    return material


def _camera_target(driver, name, kind, path, *, target=None, missing=-1):
    variable = driver.variables.new()
    variable.name = name
    variable.type = kind
    binding = variable.targets[0]
    if kind == 'CONTEXT_PROP':
        binding.context_property = 'ACTIVE_SCENE'
    else:
        binding.id_type = 'OBJECT'
        binding.id = target
    binding.data_path = path
    binding.use_fallback_value = True
    binding.fallback_value = missing


def _gate(obj, frame, camera):
    for path in ('hide_render', 'hide_viewport'):
        driver = obj.driver_add(path).driver
        driver.type = 'SCRIPTED'
        # Evaluated IDs have a zero UID. Follow their original IDs in the current
        # scene instead of modifying either camera or saving a process-local UID.
        _camera_target(driver, 'live_camera', 'CONTEXT_PROP', 'camera.original.session_uid')
        _camera_target(driver, 'shot_camera', 'SINGLE_PROP', 'original.session_uid', target=camera, missing=-2)
        driver.expression = f'frame < {frame} or frame >= {frame + 1} or live_camera != shot_camera'


def _owned_mesh(pose, view, occluders, history_index):
    mesh = pose.mesh.copy()
    if not occluders:
        return mesh
    bounds = _extent(_projection(pose.matrix @ vertex.co, view) for vertex in mesh.vertices)
    if not any(_may_overlap(bounds, occluder) for _, occluder in occluders):
        return mesh
    patch = bmesh.new()
    try:
        # Preserve artist normals through the contact refinement, including the
        # interpolated corners added by the edge subdivision.
        normals_name = None
        if mesh.has_custom_normals:
            attribute = mesh.attributes.new('_toon_smear_contact_normal', 'FLOAT_VECTOR', 'CORNER')
            normals_name = attribute.name
            attribute.data.foreach_set('vector', _read(mesh.corner_normals, 'vector', 3, np.float32).ravel())
        patch.from_mesh(mesh)
        _prefer_current(patch, pose.matrix, view, occluders, history_index)
        patch.to_mesh(mesh)
        mesh.update()
        if normals_name:
            attribute = mesh.attributes.get(normals_name)
            if attribute is not None:
                normals = _read(attribute.data, 'vector', 3, np.float32).tolist()
                mesh.attributes.remove(attribute)
                mesh.normals_split_custom_set(normals)
        return mesh
    except BaseException:
        bpy.data.meshes.remove(mesh)
        raise
    finally:
        patch.free()


def _mesh_object(collection, data, pose, original, camera, shot_id, frame, sample, fade, cache):
    name = _data_name(shot_id, original, frame, sample)
    data.name = name
    _mark(data, shot_id)
    obj = bpy.data.objects.new(name, data)
    _mark(obj, shot_id)
    collection.objects.link(obj)
    _mark_source(obj, original)
    obj[FRAME] = frame
    obj[SAMPLE] = sample
    obj[FADE] = fade
    obj[CAMERA_ID] = camera
    obj.hide_select = True
    obj.matrix_world = pose.matrix
    obj.visible_shadow = False
    data.use_auto_texspace = False
    data.texspace_location, data.texspace_size = pose.texspace
    slots = pose.slots
    remap = {}
    face_materials = _read(data.polygons, 'material_index')
    for index in np.unique(face_materials):
        material = slots[index] if 0 <= index < len(slots) else None
        remap[index] = len(data.materials)
        data.materials.append(_inked_copy(material, fade, shot_id, cache))
    mapped = np.fromiter((remap[index] for index in face_materials), dtype=np.int32, count=len(face_materials))
    data.polygons.foreach_set('material_index', mapped)
    _gate(obj, frame, camera)
    return name, obj


def _frames(shot, frames):
    start, end = shot['start'], shot['end']
    if type(start) is not int or type(end) is not int or start > end:
        raise ValueError('拖影镜头的起止帧必须是顺序正确的整数帧。')
    for frame, row in frames.items():
        if type(frame) is not int or not start <= frame <= end:
            raise ValueError('拖影目标帧必须是镜头范围内的整数帧。')
        poses, spacing, strength = row['poses'], row['spacing'], row['strength']
        if type(poses) is not int or poses not in (2, 3) or type(spacing) is not int or spacing < 1:
            raise ValueError('拖影每帧可用两姿或三姿，取样间隔至少一帧。')
        if type(strength) not in (int, float) or not isfinite(strength) or not 0. <= strength <= 1.:
            raise ValueError('拖影强度必须在 0 到 1 之间。')
    return start


def _frame_plan(start, frames, cut_frames, skipped):
    plan = {}
    uses = Counter()
    times = set()
    for frame, settings in frames.items():
        if not settings['strength']:
            continue
        samples = [(i, frame - settings['spacing'] * i) for i in range(1, settings['poses'])]
        samples = [(i, sample) for i, sample in samples if sample >= start]
        if not samples:
            skipped.append({'frame': frame, 'reason': 'shot_start'})
            continue
        first = samples[-1][1]
        cuts = cut_frames[bisect_right(cut_frames, first):bisect_right(cut_frames, frame)]
        times.update([frame, *cuts])
        for _, sample in samples:
            times.add(sample)
            uses[sample] += 1
        plan[frame] = (samples, cuts, settings['strength'])
    return plan, uses, sorted(times)


def _view(scene, camera):
    matrix = camera.matrix_world
    frame = camera.data.view_frame(scene=scene)
    perspective = camera.data.type == 'PERSP'
    x = [pt.x / -pt.z if perspective else pt.x for pt in frame]
    y = [pt.y / -pt.z if perspective else pt.y for pt in frame]
    render = scene.render
    scale = render.resolution_percentage / 100.
    pixels_x = scale * render.resolution_x / max(max(x) - min(x), 1e-8)
    pixels_y = scale * render.resolution_y / max(max(y) - min(y), 1e-8)
    return (perspective, matrix.translation, -matrix.col[2].to_3d().normalized(),
            matrix.col[0].to_3d().normalized(), matrix.col[1].to_3d().normalized(), pixels_x, pixels_y)


def _clear_poses(poses):
    for pose in poses.values():
        bpy.data.meshes.remove(pose.mesh)


def _capture_poses(context, rig, proximal, sources):
    graph = context.evaluated_depsgraph_get()
    evaluated_rig = rig.evaluated_get(graph)
    poses = {}
    try:
        for source, groups, segments in sources:
            evaluated = source.evaluated_get(graph)
            if evaluated.hide_render:
                continue
            axis = _proximal_axis(evaluated_rig, proximal, evaluated)
            pose = _capture_pose(evaluated, graph, groups, segments, axis)
            if pose is not None:
                poses[source] = pose
        return graph, poses
    except BaseException:
        _clear_poses(poses)
        raise


def bake(context, shot, frames, *, only_frames=None):
    """Replace only the requested exposure frames, as one collection transaction."""
    scene = context.scene
    shot_id = shot['id']
    if not isinstance(shot_id, str) or not shot_id:
        raise ValueError('拖影镜头需要固定标识。')
    start = _frames(shot, frames)
    rig, camera, proximal, sources = _source(context, shot)
    previous = _shot_collections(scene, shot_id)
    _check_batch_contents(previous, shot_id)
    retained = []
    if only_frames is not None:
        selected = set(only_frames)
        frames = {frame: row for frame, row in frames.items() if frame in selected}
        retained = list(dict.fromkeys(obj for collection in previous for obj in collection.objects
                                     if obj.get(FRAME) not in selected))
    name = f'Toon Smear · {shot_id}'
    stage = bpy.data.collections.new(name)
    _mark(stage, shot_id)
    stage[CAMERA_ID] = camera
    assets = []
    counts = defaultdict(int)
    skipped = []
    snapshots = {}
    materials = {(material.get(SOURCE_ID), material[FADE]): material
                 for obj in retained for material in obj.data.materials
                 if material and material.get(GENERATED) and FADE in material}
    for obj in retained:
        counts[obj[FRAME]] += 1
    original_frame = scene.frame_current
    original_subframe = scene.frame_subframe
    original_camera = scene.camera
    cut_frames = sorted({marker.frame for marker in scene.timeline_markers if marker.camera})
    try:
        try:
            plan, uses, times = _frame_plan(start, frames, cut_frames, skipped)
            valid_camera = {}
            for frame in times:
                scene.frame_set(frame)
                valid_camera[frame] = scene.camera == camera
                if valid_camera[frame] and (frame in plan or uses[frame]):
                    graph, current = _capture_poses(context, rig, proximal, sources)
                    snapshots[frame] = current
                if frame not in plan:
                    continue
                samples, cuts, strength = plan[frame]
                boundaries = [frame, *cuts, *(sample for _, sample in samples)]
                last_cut = max((time for time in boundaries if not valid_camera[time]), default=start - 1)
                allowed = [(index, sample) for index, sample in samples if sample > last_cut]
                if allowed != samples:
                    skipped.append({'frame': frame, 'reason': 'camera_cut' if cut_frames else 'shot_camera'})
                if allowed:
                    view = _view(scene, camera.evaluated_get(graph))
                    surfaces = _current_surfaces(current, view)
                    for index, sample in allowed:
                        fade = 1. - strength * ((.68, .45)[index - 1])
                        for source, pose in snapshots.get(sample, {}).items():
                            if source not in current:
                                continue
                            data = _owned_mesh(pose, view, surfaces, index)
                            try:
                                assets.append(_mesh_object(stage, data, pose, source, camera, shot_id,
                                                           frame, sample, fade, materials))
                            except BaseException:
                                if not data.users:
                                    bpy.data.meshes.remove(data)
                                raise
                            counts[frame] += 1
                    if not counts[frame]:
                        skipped.append({'frame': frame, 'reason': 'empty_weighted_patch'})
                for time in [frame, *(sample for _, sample in samples)]:
                    if time != frame:
                        uses[time] -= 1
                    if uses[time] == 0:
                        _clear_poses(snapshots.pop(time, {}))
            if assets or retained:
                for obj in retained:
                    stage.objects.link(obj)
                stage.hide_render = not shot.get('enabled', True)
                stage.hide_viewport = stage.hide_render
                scene.collection.children.link(stage)
                _link_light_groups(scene, stage)
        finally:
            for poses in snapshots.values():
                _clear_poses(poses)
            scene.frame_set(original_frame, subframe=original_subframe)
            if scene.camera != original_camera:
                scene.camera = original_camera
    except BaseException:
        for obj in retained:
            if stage.objects.get(obj.name) == obj:
                stage.objects.unlink(obj)
        material_names = [material.name for material in materials.values()]
        _remove_batch(scene, stage)
        for material_name in material_names:
            material = bpy.data.materials.get(material_name)
            if material and material.users == 0 and material.get(GENERATED):
                bpy.data.materials.remove(material)
        raise
    for old in previous:
        _remove_batch(scene, old)
    if assets or retained:
        stage.name = name
        for asset_name, obj in assets:
            obj.name = asset_name
            obj.data.name = asset_name
        for (source, fade), material in materials.items():
            material.name = _data_name(shot_id, source, fade)
    else:
        bpy.data.collections.remove(stage)
    objects = [obj.name for obj in retained] + [obj.name for _, obj in assets]
    return {'collection': stage.name if objects else None, 'objects': objects,
            'frames': sorted(frame for frame, count in counts.items() if count),
            'skipped': sorted(skipped, key=lambda row: row['frame']), 'count': len(objects)}
