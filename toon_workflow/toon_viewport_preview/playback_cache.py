# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional native-mesh replay in one disposable viewport Scene.

All Blender work stays on the owning main thread. A hit changes only owned
proxy objects. The renderer sees ordinary meshes, materials, lights and depth.
Source Scene time is set temporarily when sampling, and once on a normal exit.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
from statistics import median
import time

import numpy as np

from . import playback_shaded_material as shaded


DEFAULT_BYTES = 512 * 1024 * 1024
MAX_BYTES = 4 * 1024 * 1024 * 1024
MAX_FRAMES = 120
_session = None
_last = {'state': 'IDLE'}
_MATERIAL_FIELDS = ('name', 'diffuse_color', 'metallic', 'roughness', 'use_nodes',
                    'surface_render_method', 'use_transparency_overlap', 'use_backface_culling')
_WORLD_FIELDS = ('name', 'color', 'use_nodes')
_LIGHT_FIELDS = ('name', 'type', 'color', 'energy', 'use_shadow', 'use_nodes', 'angle',
                 'size', 'size_y', 'shape', 'shadow_soft_size', 'spot_size', 'spot_blend')


class Unsupported(ValueError):
    """Return to the ordinary author-scene viewport."""


class _Capacity(Unsupported):
    """A complete prefix can survive a failed frame allocation."""


@dataclass(frozen=True, slots=True)
class SourceIdentity:
    object: object
    scene: object
    layer: object
    collections: tuple
    holdout: bool


@dataclass(frozen=True, slots=True)
class Surface:
    source: object
    data: object
    world: object
    holdout: bool
    positions: object = None
    triangles: object = None
    color: tuple = ()
    pass_index: int = 0
    materials: tuple = ()
    pose_fields: tuple = ()


@dataclass(slots=True)
class Frame:
    number: int
    samples: dict
    overlay: object = None
    surface_rows: dict = field(default_factory=dict)
    shaded_samples: dict = field(default_factory=dict)


def settings():
    """Expose fixed memory bounds to the existing UI."""
    return dict(default_bytes=DEFAULT_BYTES, max_bytes=MAX_BYTES, max_frames=MAX_FRAMES)


def _range(first, last, budget):
    if (type(first) is not int or type(last) is not int or not 1 <= last - first + 1 <= MAX_FRAMES
            or not -1048574 <= first <= last <= 1048574):
        raise ValueError(f'预缓存需要连续整数帧（最多 {MAX_FRAMES} 帧）')
    if type(budget) is not int or not 0 < budget <= MAX_BYTES:
        raise ValueError('预缓存的内存预算无效')
    return range(first, last + 1)


def _pointer(value):
    return value.as_pointer() if value is not None else 0


def _same(left, right):
    return _pointer(left) == _pointer(right)


def _visible_objects(layer, space):
    return tuple(obj for obj in layer.objects if obj.visible_get(view_layer=layer, viewport=space))


def _author_visibility(scene, layer, space):
    """Read collection links and native base visibility without evaluating a graph."""
    visible = tuple((_pointer(obj), obj.is_holdout) for obj in _visible_objects(layer, space))
    collections = []
    pending = [layer.layer_collection]
    while pending:
        branch = pending.pop()
        collection = branch.collection
        collections.append((_pointer(collection), branch.exclude, branch.hide_viewport,
                            branch.holdout, branch.indirect_only, collection.hide_viewport,
                            tuple(map(_pointer, collection.objects)), len(collection.children)))
        pending.extend(branch.children)
    return (_pointer(scene.camera), layer.name, space.local_view is not None, space.use_local_camera,
            visible, tuple(collections))


def _array(collection, name, width, dtype=np.int32):
    values = np.empty((len(collection), width), dtype=dtype)
    collection.foreach_get(name, values.ravel())
    values.flags.writeable = False
    return values


def _surface_data(mesh):
    digest = hashlib.blake2b(digest_size=20)
    for collection, field_name, width in (
            (mesh.edges, 'vertices', 2), (mesh.loops, 'vertex_index', 1),
            (mesh.loops, 'edge_index', 1), (mesh.polygons, 'loop_start', 1),
            (mesh.polygons, 'loop_total', 1)):
        values = _array(collection, field_name, width)
        digest.update(len(values).to_bytes(8, 'little'))
        digest.update(values)
    mesh.calc_loop_triangles()
    return ((len(mesh.vertices), digest.digest()), _array(mesh.vertices, 'co', 3, np.float32),
            _array(mesh.loop_triangles, 'vertices', 3))


def _mesh_bytes(mesh):
    # Conservative estimates for frozen native storage, calculated normals and
    # draw caches, plus the explicit position and triangle arrays. This budget
    # does not claim to report Blender's allocator or total process RSS.
    widths = {'BOOLEAN': 2, 'INT8': 2, 'INT': 8, 'FLOAT': 8, 'FLOAT2': 16,
              'FLOAT_VECTOR': 24, 'FLOAT4': 32, 'BYTE_COLOR': 8, 'FLOAT_COLOR': 32,
              'INT16_2D': 8, 'INT32_2D': 16, 'QUATERNION': 32, 'FLOAT4X4': 128}
    result = (4096 + 48 * len(mesh.vertices) + 32 * len(mesh.edges) + 36 * len(mesh.loops)
              + 32 * len(mesh.polygons) + 24 * len(mesh.loop_triangles))
    for attribute in mesh.attributes:
        if attribute.data_type not in widths:
            raise Unsupported('预缓存不支持属性类型 ' + attribute.data_type)
        result += len(attribute.data) * widths[attribute.data_type]
    return result


def _mesh_identity(mesh, topology, positions, triangles, materials, *, with_layout=False, pose_fields=None):
    """Conservatively share only identical frozen native Draw inputs."""
    attribute_fields = {'BOOLEAN': ('value', 1, np.bool_), 'INT8': ('value', 1, np.int32),
                        'INT': ('value', 1, np.int32), 'FLOAT': ('value', 1, np.float32),
                        'FLOAT2': ('vector', 2, np.float32), 'FLOAT_VECTOR': ('vector', 3, np.float32),
                        'FLOAT4': ('vector', 4, np.float32), 'FLOAT_COLOR': ('color', 4, np.float32),
                        'BYTE_COLOR': ('color', 4, np.float32), 'INT16_2D': ('value', 2, np.int32),
                        'INT32_2D': ('value', 2, np.int32), 'QUATERNION': ('value', 4, np.float32),
                        'FLOAT4X4': ('value', 16, np.float32)}
    unavailable = (None, None) if with_layout else None
    if getattr(mesh, 'texture_mesh', None) is not None:
        return unavailable
    digest = hashlib.blake2b(digest_size=24)
    digest.update(topology[1])
    try:
        active_uv = mesh.uv_layers.active
        environment = (tuple(map(_pointer, materials)), mesh.has_custom_normals,
                       tuple((layer.name, layer.active_render) for layer in mesh.uv_layers),
                       active_uv.name if active_uv is not None else None,
                       mesh.color_attributes.active_color_name, mesh.color_attributes.default_color_name)
        digest.update(repr(environment).encode('utf8'))
        layout_digest = digest.copy()
        for attribute in mesh.attributes:
            field_name, width, dtype = attribute_fields[attribute.data_type]
            header = repr((attribute.name, attribute.domain, attribute.data_type, len(attribute.data))).encode('utf8')
            digest.update(header)
            layout_digest.update(header)
            if len(attribute.data) and (attribute.name, attribute.domain, attribute.data_type) != ('position', 'POINT', 'FLOAT_VECTOR'):
                values = _array(attribute.data, field_name, width, dtype)
                stamp = hashlib.blake2b(values, digest_size=24).digest()
                digest.update(stamp)
                if (pose_fields is not None and not mesh.has_custom_normals and
                        (attribute.domain, attribute.data_type) == ('POINT', 'FLOAT_VECTOR') and
                        not attribute.name.startswith('.') and not getattr(attribute, 'is_internal', False) and
                        not getattr(attribute, 'is_required', False)):
                    pose_fields[attribute.name] = values
                else:
                    layout_digest.update(stamp)
        auto_texspace = getattr(mesh, 'use_auto_texspace', False)
        texspace = repr((tuple(mesh.texspace_location), tuple(mesh.texspace_size))).encode()
        texspace_mode = b'auto' if auto_texspace else b'explicit' + texspace
        digest.update(texspace_mode)
        layout_digest.update(texspace_mode)
        # Keep the immutable native-mesh path for authored split normals.
        layout = None if mesh.has_custom_normals else layout_digest.digest()
        digest.update(positions)
        digest.update(triangles)
        digest.update(texspace)
        if mesh.has_custom_normals:
            digest.update(_array(mesh.corner_normals, 'vector', 3, np.float32))
    except (KeyError, AttributeError, TypeError, RuntimeError, ValueError):
        return unavailable
    return (digest.digest(), layout) if with_layout else digest.digest()


def _set_pose(mesh, positions, pose_fields=()):
    mesh.vertices.foreach_set('co', positions.ravel())
    for name, values in pose_fields:
        mesh.attributes[name].data.foreach_set('vector', values.ravel())
    mesh.update()


def _matches_native_pose(mesh, evaluated, triangles):
    # N-gon tessellation and generated texture coordinates can depend on position.
    mesh.calc_loop_triangles()
    return (np.array_equal(_array(mesh.loop_triangles, 'vertices', 3), triangles)
            and tuple(mesh.texspace_location) == tuple(evaluated.texspace_location)
            and tuple(mesh.texspace_size) == tuple(evaluated.texspace_size))


def _same_float_bits(left, right):
    return left.shape == right.shape and np.array_equal(left.view(np.uint32), right.view(np.uint32))


def _matches_pose_fields(mesh, evaluated, pose_fields):
    for name, values in pose_fields:
        attribute = mesh.attributes.get(name)
        if (attribute is None or (attribute.domain, attribute.data_type) != ('POINT', 'FLOAT_VECTOR')
                or attribute.data[0].is_property_readonly('vector')
                or not _same_float_bits(_array(attribute.data, 'vector', 3, np.float32), values)):
            return False
    # These artist attributes can drive shaders. Check native normals too when
    # admitting the mutable layout, before any replay frame may be published.
    if pose_fields:
        native = _array(evaluated.corner_normals, 'vector', 3, np.float32)
        actual = _array(mesh.corner_normals, 'vector', 3, np.float32)
        return _same_float_bits(actual, native)
    return True


def _has_animation(block):
    animation = getattr(block, 'animation_data', None)
    return bool(animation and (animation.action or animation.drivers or animation.nla_tracks))


def _action_curves(action):
    if action is None:
        return
    for layer in action.layers:
        for strip in layer.strips:
            for bag in getattr(strip, 'channelbags', ()):
                yield from bag.fcurves


def _anim_paths(block):
    animation = getattr(block, 'animation_data', None)
    if animation is None:
        return ()
    return tuple(sorted({curve.data_path for curve in _action_curves(animation.action)} |
                        {curve.data_path for curve in animation.drivers}))


def _node_anim_paths(tree, visited=None):
    if tree is None:
        return ()
    visited = set() if visited is None else visited
    key = _pointer(tree)
    if key in visited:
        return ()
    visited.add(key)
    result = [(tree.name, path) for path in _anim_paths(tree)]
    for node in tree.nodes:
        result.extend(_node_anim_paths(getattr(node, 'node_tree', None), visited))
    return tuple(result)


def _static_shader(owner, watched, *, admit_tree=None):
    if owner is None or _pointer(owner) in watched:
        return
    watched[_pointer(owner)] = owner
    tree = getattr(owner, 'node_tree', owner if hasattr(owner, 'nodes') else None)
    if _has_animation(owner) and (tree != owner or admit_tree is None):
        raise Unsupported('动态材质、灯光节点或世界节点需要实时求值')
    if tree is not None and _has_animation(tree):
        if admit_tree is None:
            raise Unsupported('动态材质、灯光节点或世界节点需要实时求值')
        admit_tree(tree)
    if tree is None:
        return
    watched[_pointer(tree)] = tree
    for node in tree.nodes:
        if node.type == 'TEX_COORD' and (node.object is not None or node.from_instancer):
            raise Unsupported('使用外部物体或实例坐标的着色需要实时求值')
        if node.type == 'OBJECT_INFO':
            random = node.outputs.get('Random')
            if random is not None and random.is_linked:
                raise Unsupported('使用原物体随机值的着色需要实时求值')
        if node.type == 'ATTRIBUTE' and node.attribute_type not in {'GEOMETRY', 'LIGHT'}:
            raise Unsupported('使用物体、实例或视图层属性的着色需要实时求值')
        image = getattr(node, 'image', None)
        if image is not None:
            watched[_pointer(image)] = image
            if image.source in {'SEQUENCE', 'MOVIE'}:
                raise Unsupported('视频和图像序列贴图需要实时求值')
        group = getattr(node, 'node_tree', None)
        if group is not None:
            _static_shader(group, watched, admit_tree=admit_tree)


def _check_mesh_object(obj):
    stateful = {'CLOTH', 'SOFT_BODY', 'FLUID', 'DYNAMIC_PAINT', 'PARTICLE_SYSTEM',
                'MESH_SEQUENCE_CACHE', 'OCEAN', 'EXPLODE'}
    if obj.particle_systems or any(modifier.type in stateful for modifier in obj.modifiers):
        raise Unsupported('含模拟、粒子或序列缓存的物体需要实时求值：' + obj.name)
    nodes = [modifier.node_group for modifier in obj.modifiers
             if modifier.type == 'NODES' and modifier.node_group is not None]
    visited = set()
    while nodes:
        group = nodes.pop()
        if _pointer(group) in visited:
            continue
        visited.add(_pointer(group))
        for node in group.nodes:
            if node.bl_idname in {'GeometryNodeSimulationInput', 'GeometryNodeSimulationOutput', 'GeometryNodeBake'}:
                raise Unsupported('含有几何节点模拟或烘焙的物体需要实时求值：' + obj.name)
            subgroup = getattr(node, 'node_tree', None)
            if subgroup is not None:
                nodes.append(subgroup)
def _copy_settings(source, target, names):
    for name in names:
        if hasattr(source, name) and hasattr(target, name):
            setattr(target, name, getattr(source, name))


def _copy_eevee(source, target):
    # Reproduce native viewport shadow and temporal settings. Pointer and
    # collection RNA are intentionally excluded from the disposable Scene.
    if source is not None and target is not None:
        for prop in source.bl_rna.properties:
            if (not prop.is_readonly and prop.type in {'BOOLEAN', 'INT', 'FLOAT', 'ENUM'}
                    and not getattr(prop, 'is_array', False)):
                setattr(target, prop.identifier, getattr(source, prop.identifier))


def _shared_values(properties):
    values = []
    for block, name in properties:
        value = getattr(block, name)
        values.append(value if isinstance(value, (str, int, float, bool)) else tuple(value))
    return tuple(values)


def _author_rna_changed(job):
    if _session is job and job.state == 'ACTIVE' and not job.mutating:
        invalidate('原作者的材质、灯光或环境设置已变化')
        _defer_service()


def _author_motion_changed(job):
    if _session is job and job.state == 'ACTIVE' and not job.mutating:
        invalidate('原场景物体、骨骼或形态键动作已变化')
        _defer_service()


def _action_coordinates_changed(job):
    if _session is job and job.state == 'ACTIVE' and not job.mutating and job.action_changed():
        _author_motion_changed(job)


def _shading_changed(job):
    if _session is not job or job.state != 'ACTIVE' or job.mutating:
        return False
    try:
        supported = job.supports_shading()
    except ReferenceError:
        supported = False
    if not supported:
        invalidate('此窗口的视口着色不适用当前预缓存，请使用兼容的实体模式，已回实时')
        _defer_service()
        return True
    return False


def _notify_shading_changed(job):
    _shading_changed(job)


def _defer_service():
    import bpy

    # Blender iterates native subscriptions during notify. Scene disposal and
    # clearing the owner belong to a subsequent main-loop tick.
    if not bpy.app.background and not bpy.app.timers.is_registered(_service_invalidated):
        bpy.app.timers.register(_service_invalidated, first_interval=0.)


def _service_invalidated():
    if _session is not None and _session.state == 'INVALID':
        service()
    return None


def _stage_author_time(scene, frame, subframe):
    """Stage time while the author Scene is inactive; its window switch evaluates it."""
    if (scene.frame_current, scene.frame_subframe) == (frame, subframe):
        return
    properties = scene.bl_rna.properties
    if scene.frame_subframe != subframe and properties['frame_subframe'].is_readonly:
        scene.frame_set(frame, subframe=subframe)
        return
    scene.frame_current = frame
    if scene.frame_subframe != subframe:
        scene.frame_subframe = subframe
    if (scene.frame_current, scene.frame_subframe) != (frame, subframe):
        scene.frame_set(frame, subframe=subframe)


class _Playback:
    def __init__(self, context, frames, budget, capture_overlay):
        from . import _playback_memory

        self.window = context.window
        self.source, self.layer = context.scene, context.view_layer
        self.space = context.space_data
        self.area = context.area
        self.region = next(region for region in self.area.regions if region.type == 'WINDOW')
        self.frames = frames
        self.requested_last = frames.stop - 1
        self.requested_budget = budget
        self.total_physical, self.host_available = _playback_memory.physical_memory()
        self.author_reserve = _playback_memory.author_reserve(self.total_physical)
        self.budget = min(budget, max(0, self.host_available - self.author_reserve)) if self.host_available is not None else min(budget, _playback_memory.GIB)
        if self.budget == 0:
            raise _Capacity('可用主机内存不足，保持实时')
        self.host_charged = 0
        self.next_memory_check = 0.
        self.frame_costs = []
        self.partial = False
        self.gpu_surface_bytes = 0
        self.capture_overlay = capture_overlay
        self.records = {}
        self.geometry = {}
        self.mesh_pool = {}
        self.pose_bases = {}
        self.streaming_meshes = set()
        self.applied_poses = {}
        self.pose_frames = 0
        self.indices = {}
        self.unique_meshes = 0
        self.reused_meshes = 0
        self.static_native = {}
        self.solid_materials = {}
        self.source_materials = {}
        self.shading_limits = {}
        self.shaded_replays = {}
        self.shaded_signature = {}
        self.live = {}
        self.reverse = {}
        self.collections = {}
        self.watched = {}
        self.shared_properties = ()
        self.shared_signature = ()
        self.author_signature = None
        self.visibility_signature = _author_visibility(self.source, self.layer, self.space)
        self.next_author_check = 0.
        self.action_sources = ()
        self.action_signature = None
        self.action_check_draw = False
        self.data = []
        self.objects = []
        self.preview = None
        self.anchor = None
        self.current = None
        self.members = None
        self.camera = None
        self.bytes = 0
        self.mutating = 0
        self.state = 'BUILDING'
        self.reason = None
        self.missed_time = None
        self.apply_seconds = None
        self.preparation_seconds = 0.
        _static_shader(self.source.world, self.watched)

    def supports_shading(self):
        # The proxy scene is installed on the window. A split sibling sees the
        # same proxy geometry even if its own outline overlay is disabled.
        screen = self.window.screen
        if screen is None:
            return False
        for area in screen.areas:
            if area.type != 'VIEW_3D':
                continue
            shading = area.spaces.active.shading
            if shading.type == 'SOLID' and shading.color_type == 'RANDOM':
                return False
            if self.shading_limits and (shading.type != 'SOLID' or shading.color_type == 'TEXTURE'):
                return False
            if self.shaded_replays and shading.type in {'MATERIAL', 'RENDERED'}:
                if (shading.type == 'RENDERED' and self.source.render.engine != 'BLENDER_EEVEE'
                        or getattr(shading, 'use_compositor', 'DISABLED') != 'DISABLED'):
                    return False
        return True

    def visibility_changed(self):
        try:
            return _author_visibility(self.source, self.layer, self.space) != self.visibility_signature
        except ReferenceError:
            return True

    @contextmanager
    def mutation(self):
        self.mutating += 1
        try:
            yield
        finally:
            self.mutating -= 1

    def charge(self, amount):
        if self.bytes + amount > self.budget:
            raise _Capacity('预缓存超过内存预算')
        if self.host_available is not None and self.host_available - self.host_charged - amount < self.author_reserve:
            raise _Capacity('当前可用主机内存已逼近原工程所需余量')
        self.bytes += amount
        self.host_charged += amount

    def check_host(self):
        from . import _playback_memory

        _, self.host_available = _playback_memory.physical_memory()
        self.host_charged = 0
        self.next_memory_check = time.perf_counter() + .5
        if self.host_available is not None and self.host_available < self.author_reserve:
            raise _Capacity('当前可用主机内存不足，已回实时')

    def rollback_frame(self, saved):
        data_start, values, keys = saved
        for repository, block in reversed(self.data[data_start:]):
            if block.users == 0:
                repository.remove(block)
        del self.data[data_start:]
        for name, value in values.items():
            setattr(self, name, value)
        for name, eligible in keys.items():
            table = getattr(self, name)
            for key in table.keys() - eligible:
                del table[key]

    def _collect(self, context, number):
        from . import holdout
        from .selector_capture import Context

        graph = context.evaluated_depsgraph_get()
        if graph.mode != 'VIEWPORT':
            raise Unsupported('预缓存需要实际视口依赖图')
        if any(item.is_instance and item.show_self for item in graph.object_instances):
            raise Unsupported('可见的实例或生成实例需要实时求值')
        sources = _visible_objects(self.layer, self.space)
        allowed = {'MESH', 'CAMERA', 'LIGHT', 'ARMATURE', 'EMPTY'}
        if any(obj.type not in allowed or obj.library is not None for obj in sources):
            raise Unsupported('存在当前预缓存无法复现的可见对象或链接库')
        visible = tuple(obj for obj in sources if obj.type in {'MESH', 'LIGHT', 'CAMERA'})
        if self.source.camera is not None and self.source.camera not in visible:
            visible += (self.source.camera,)
        if not any(obj.type == 'MESH' for obj in visible):
            raise Unsupported('没有通过当前视图层显示的网格')
        member_ids = tuple(map(_pointer, visible))
        camera_id = _pointer(self.source.camera)
        if self.members is None:
            self.members, self.camera = member_ids, camera_id
            selector = Context()
            for obj in visible:
                if obj.type == 'MESH':
                    _check_mesh_object(obj)
                    buckets = selector.metadata(obj, (), ())['collections']
                    self.collections[_pointer(obj)] = tuple(buckets)
        elif self.members != member_ids or self.camera != camera_id:
            raise Unsupported('帧段内的可见对象或有效相机发生变化')
        rows = {}
        shaded_samples = {}
        for obj in visible:
            linking = getattr(obj, 'light_linking', None)
            if linking is not None and (linking.receiver_collection or linking.blocker_collection):
                raise Unsupported('灯光/阴影链接需要原集合，当前使用实时求值：' + obj.name)
            evaluated = obj.evaluated_get(graph)
            masked = holdout.masked(obj, self.layer)
            row = self._freeze(obj, evaluated, graph, masked, shaded_samples)
            rows[_pointer(obj)] = row
        payload = None
        if self.capture_overlay is not None:
            payload, amount = self.capture_overlay(context, number, self.budget - self.bytes)
            if type(amount) is not int or amount < 0:
                raise ValueError('叠加缓存应返回非负字节数')
            self.charge(amount)
        return Frame(number, rows, payload, shaded_samples=shaded_samples)

    def _freeze(self, obj, evaluated, graph, masked, shaded_samples):
        import bpy

        native = evaluated.data
        world = evaluated.matrix_world.copy()
        if not np.isfinite(np.asarray(world)).all():
            raise Unsupported('物体世界矩阵含非有限数值：' + obj.name)
        if obj.type != 'MESH':
            if obj.type == 'CAMERA' and (native.dof.use_dof or native.type not in {'PERSP', 'ORTHO'}):
                raise Unsupported('景深或全景相机需要实时求值')
            if obj.type == 'LIGHT':
                _static_shader(obj.data, self.watched)
            static = not _has_animation(obj.data)
            data_key = _pointer(obj.data)
            if static and data_key in self.static_native:
                return Surface(obj, self.static_native[data_key], world, masked)
            self.charge(8192)
            frozen = obj.data.copy()
            repository = bpy.data.lights if obj.type == 'LIGHT' else bpy.data.cameras
            self.data.append((repository, frozen))
            if _has_animation(frozen):
                frozen.animation_data_clear()
            if obj.type == 'CAMERA':
                _copy_settings(native, frozen, ('type', 'lens', 'ortho_scale', 'shift_x', 'shift_y', 'sensor_fit',
                               'sensor_width', 'sensor_height', 'clip_start', 'clip_end', 'passepartout_alpha'))
                frozen.dof.focus_object = None
            if static:
                self.static_native[data_key] = frozen
            return Surface(obj, frozen, world, masked)
        topology, positions, triangles = _surface_data(native)
        key = _pointer(obj)
        if self.geometry.setdefault(key, topology) != topology:
            raise Unsupported('帧段内拓扑发生变化：' + obj.name)
        if not np.isfinite(positions).all():
            raise Unsupported('形变网格含非有限顶点：' + obj.name)
        originals = tuple(slot.material for slot in evaluated.material_slots)
        materials = [self._material(material, graph, shaded_samples) for material in originals]
        captured_fields = {}
        identity, layout = _mesh_identity(native, topology, positions, triangles, materials,
                                          with_layout=True, pose_fields=captured_fields)
        pose_fields = tuple(captured_fields.items()) if layout is not None else ()
        pose_field_bytes = sum(values.nbytes for _, values in pose_fields)
        prior = self.mesh_pool.get((key, identity)) if identity is not None else None
        color, pass_index = tuple(evaluated.color), evaluated.pass_index
        if prior is not None:
            self.charge(512)
            self.reused_meshes += 1
            frozen, positions, triangles, pose_fields = prior
            return Surface(obj, frozen, world, masked, positions, triangles, color, pass_index, originals, pose_fields)
        estimated = _mesh_bytes(native)
        triangle_key = (key, hashlib.blake2b(triangles, digest_size=16).digest())
        shared = self.indices.get(triangle_key)
        if shared is not None:
            estimated -= triangles.nbytes
            triangles = shared
        basis = self.pose_bases.get((key, layout)) if layout is not None else None
        if basis is not None:
            self.streaming_meshes.add(_pointer(basis))
            try:
                _set_pose(basis, positions, pose_fields)
                matched = (_matches_native_pose(basis, native, triangles)
                           and _matches_pose_fields(basis, native, pose_fields))
            except (AttributeError, KeyError, TypeError, RuntimeError, ValueError):
                matched = False
            if matched:
                self.charge(512 + positions.nbytes + pose_field_bytes + (triangles.nbytes if shared is None else 0))
                self.indices[triangle_key] = triangles
                self.mesh_pool[(key, identity)] = (basis, positions, triangles, pose_fields)
                self.pose_frames += 1
                self.gpu_surface_bytes += positions.nbytes + triangles.nbytes
                return Surface(obj, basis, world, masked, positions, triangles, color, pass_index, originals, pose_fields)
        self.charge(estimated)
        self.indices[triangle_key] = triangles
        frozen = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=graph)
        self.data.append((bpy.data.meshes, frozen))
        self.unique_meshes += 1
        self.gpu_surface_bytes += positions.nbytes + triangles.nbytes
        if frozen.shape_keys is not None or len(frozen.materials) != len(materials):
            raise Unsupported('无法分离形态键或材质槽：' + obj.name)
        if not np.array_equal(positions, _array(frozen.vertices, 'co', 3, np.float32)):
            raise Unsupported('冻结网格与当帧视口顶点有差异：' + obj.name)
        for index, material in enumerate(materials):
            if frozen.materials[index] != material:
                frozen.materials[index] = material
        shareable = layout is not None and basis is None
        if shareable and pose_fields:
            try:
                shareable = (_matches_native_pose(frozen, native, triangles)
                             and _matches_pose_fields(frozen, native, pose_fields))
            except (AttributeError, KeyError, TypeError, RuntimeError, ValueError):
                shareable = False
        if shareable:
            self.charge(pose_field_bytes)
            self.pose_bases[(key, layout)] = frozen
        else:
            pose_fields = ()
        if identity is not None:
            self.mesh_pool[(key, identity)] = (frozen, positions, triangles, pose_fields)
        return Surface(obj, frozen, world, masked, positions, triangles, color, pass_index, originals, pose_fields)

    def _material(self, material, graph, shaded_samples):
        import bpy

        if material is None:
            return None
        original = material.original
        identity = _pointer(original)
        replay = self.shaded_replays.get(identity)
        if replay is not None:
            self._sample_shading(identity, replay, graph, shaded_samples)
            return replay.proxy
        if identity not in self.shading_limits:
            if identity in self.watched:
                return original
            inspected, supported = {}, []
            try:
                _static_shader(original, inspected,
                    admit_tree=lambda tree: supported.append(shaded.inputs(tree, self.layer.objects)))
            except (Unsupported, shaded.Unsupported) as error:
                self.watched.update(inspected)
                self.shading_limits[identity] = dict(material=original.name, reason=str(error),
                    material_paths=_anim_paths(original), node_paths=_node_anim_paths(original.node_tree))
            else:
                if not supported:
                    self.watched.update(inspected)
                    return original
                if original.library is not None or sum(len(row.paths) for row in supported) > shaded.LIMIT:
                    self.watched.update(inspected)
                    self.shading_limits[identity] = dict(material=original.name,
                        reason='着色缓存只支持本地材质及有限的矩阵标量输入',
                        material_paths=_anim_paths(original), node_paths=_node_anim_paths(original.node_tree))
                else:
                    try:
                        replay = shaded.make(original, supported, self.charge, self.data)
                        self._sample_shading(identity, replay, graph, shaded_samples)
                    except shaded.Unsupported as error:
                        raise Unsupported(str(error)) from error
                    self.shaded_replays[identity] = replay
                    self.source_materials[_pointer(replay.proxy)] = original
                    self.watched.update(inspected)
                    if not self.supports_shading():
                        raise Unsupported('当前渲染引擎或视口合成设置需要实时着色')
                    return replay.proxy
        if not self.supports_shading():
            raise Unsupported(f'材质 {original.name} 只支持实体帧缓存，已回实时')
        evaluated = original.evaluated_get(graph)
        color = tuple(evaluated.diffuse_color)
        metal, rough = float(evaluated.metallic), float(evaluated.roughness)
        key = identity, color, metal, rough
        if key not in self.solid_materials:
            self.charge(4096)
            proxy = bpy.data.materials.new(original.name + ' · 实体缓存')
            self.data.append((bpy.data.materials, proxy))
            proxy.diffuse_color, proxy.metallic, proxy.roughness = color, metal, rough
            self.solid_materials[key] = proxy
            self.source_materials[_pointer(proxy)] = original
        return self.solid_materials[key]

    def _sample_shading(self, identity, replay, graph, shaded_samples):
        if identity not in shaded_samples:
            try:
                packet = replay.sample(graph)
            except shaded.Unsupported as error:
                raise Unsupported(str(error)) from error
            self.charge(128 + len(packet))
            shaded_samples[identity] = packet

    def capture(self):
        import bpy

        number = self.frames[len(self.records)]
        if not _same(self.window.scene, self.source) or not _same(self.window.view_layer, self.layer):
            raise Unsupported('作者窗口或视图层已切换')
        if self.visibility_changed():
            raise Unsupported('原视图层可见对象、活动相机或图层状态已变化')
        author_time = (self.source.frame_current, self.source.frame_subframe)
        author_camera = self.source.camera
        started = time.perf_counter()
        locals_before = {name: getattr(self, name) for name in
                         ('bytes', 'gpu_surface_bytes', 'reused_meshes', 'unique_meshes', 'pose_frames')}
        mapped = ('geometry', 'mesh_pool', 'pose_bases', 'indices', 'static_native', 'solid_materials',
                  'source_materials', 'shading_limits', 'watched', 'shaded_replays')
        saved = (len(self.data), locals_before, {name: set(getattr(self, name)) for name in mapped})
        with self.mutation(), bpy.context.temp_override(window=self.window, area=self.area, region=self.region,
                                                        scene=self.source, view_layer=self.layer):
            self.check_host()
            try:
                self.source.frame_set(number, subframe=0.)
                self.layer.update()
                self.records[number] = self._collect(bpy.context, number)
                self.frame_costs.append(self.bytes - locals_before['bytes'])
            except _Capacity as error:
                if len(self.records) < 2:
                    raise
                self.rollback_frame(saved)
                self.streaming_meshes = {_pointer(basis) for basis in self.pose_bases.values()}
                self.frames = range(self.frames.start, number)
                self.partial = True
                self.reason = f'{error}，已保留完整的 {self.frames.start}–{number - 1} 帧'
            finally:
                self.source.frame_set(author_time[0], subframe=author_time[1])
                if self.source.camera != author_camera:
                    self.source.camera = author_camera
                self.layer.update()
        self.preparation_seconds += time.perf_counter() - started
        if len(self.records) == len(self.frames):
            self.state = 'READY'

    def _make_preview(self):
        import bpy

        source = self.source
        preview = self.preview = bpy.data.scenes.new('Toon Playback · 临时预览')
        preview.world = source.world
        preview.render.engine = source.render.engine
        _copy_settings(source.render, preview.render, ('fps', 'fps_base', 'resolution_x', 'resolution_y',
                       'resolution_percentage', 'pixel_aspect_x', 'pixel_aspect_y', 'film_transparent'))
        _copy_eevee(getattr(source, 'eevee', None), getattr(preview, 'eevee', None))
        _copy_settings(source.display_settings, preview.display_settings, ('display_device',))
        _copy_settings(source.view_settings, preview.view_settings, ('view_transform', 'look', 'exposure', 'gamma'))
        first, last = self.frames.start, self.frames.stop - 1
        preview.frame_step = 1
        if first < 0 and bpy.context.preferences.edit.use_negative_frames:
            preview.use_preview_range = True
            preview.frame_preview_start, preview.frame_preview_end = first, last
            actual = preview.frame_preview_start, preview.frame_preview_end
        else:
            preview.frame_start, preview.frame_end = first, last
            actual = preview.frame_start, preview.frame_end
        if actual != (first, last):
            raise Unsupported('Blender 无法在临时预览场景设定该帧域')
        preview.sync_mode = source.sync_mode
        target_layer = preview.view_layers[0]
        target_layer.name = self.layer.name
        for attribute in ('world_override', 'material_override'):
            override = getattr(self.layer, attribute, None)
            if override is not None:
                _static_shader(override, self.watched)
                setattr(target_layer, attribute, override)
        self.anchor = bpy.data.objects.new('Toon Playback Transform Root', None)
        preview.collection.objects.link(self.anchor)
        self.objects.append(self.anchor)
        self.anchor.hide_select = True
        self.anchor.empty_display_size = 0.
        for key, row in next(iter(self.records.values())).samples.items():
            source_obj = row.source
            proxy = bpy.data.objects.new(source_obj.name + ' · Preview', row.data)
            self.objects.append(proxy)
            preview.collection.objects.link(proxy)
            proxy.parent = self.anchor
            _copy_settings(source_obj, proxy, ('display_type', 'color', 'pass_index', 'show_transparent',
                           'visible_camera', 'visible_shadow', 'visible_diffuse', 'visible_glossy',
                           'visible_transmission', 'visible_volume_scatter'))
            proxy.hide_select = True
            self.live[key] = proxy
            self.reverse[_pointer(proxy)] = key
        if self.camera:
            preview.camera = self.live[self.camera]
        for frame in self.records.values():
            frame.surface_rows = {_pointer(self.live[key]): row for key, row in frame.samples.items()
                                  if row.positions is not None}

    def apply(self, number):
        started = time.perf_counter()
        frame = self.records[number]
        with self.mutation():
            for identity, packet in frame.shaded_samples.items():
                self.shaded_replays[identity].apply(packet)
            for key, row in frame.samples.items():
                proxy = self.live[key]
                data_id = _pointer(row.data)
                if data_id in self.streaming_meshes:
                    applied = self.applied_poses.get(data_id)
                    if applied is None or applied[0] is not row.positions or applied[1] is not row.pose_fields:
                        _set_pose(row.data, row.positions, row.pose_fields)
                        self.applied_poses[data_id] = row.positions, row.pose_fields
                if not _same(proxy.data, row.data):
                    proxy.data = row.data
                if proxy.matrix_parent_inverse != row.world:
                    proxy.matrix_parent_inverse = row.world
                if proxy.is_holdout != row.holdout:
                    proxy.is_holdout = row.holdout
                if row.color and tuple(proxy.color) != row.color:
                    proxy.color = row.color
                if row.color and proxy.pass_index != row.pass_index:
                    proxy.pass_index = row.pass_index
        self.current = number
        self.apply_seconds = time.perf_counter() - started

    def watch_shared_settings(self):
        import bpy
        from . import _playback_source_guard

        selected = []
        for block in self.watched.values():
            if isinstance(block, bpy.types.Material):
                fields = _MATERIAL_FIELDS
            elif isinstance(block, bpy.types.World):
                fields = _WORLD_FIELDS
            elif isinstance(block, bpy.types.Light):
                fields = _LIGHT_FIELDS
            else:
                continue
            for name in fields:
                if not hasattr(block, name):
                    continue
                selected.append((block, name))
                try:
                    bpy.msgbus.subscribe_rna(key=block.path_resolve(name, False), owner=self,
                                             args=(self,), notify=_author_rna_changed)
                except (TypeError, ValueError):
                    # Some primitive properties cannot produce an RNA key on
                    # every host. The owning timer checks the same values.
                    pass
        self.shaded_signature = {key: replay.signature() for key, replay in self.shaded_replays.items()}
        for replay in self.shaded_replays.values():
            for socket, name in replay.subscriptions():
                try:
                    bpy.msgbus.subscribe_rna(key=socket.path_resolve(name, False), owner=self,
                                             args=(self,), notify=_author_rna_changed)
                except (TypeError, ValueError):
                    pass
        self.shared_properties = tuple(selected)
        self.shared_signature = _shared_values(self.shared_properties)
        self.author_signature = _playback_source_guard.signature(self.layer)
        self.next_author_check = time.perf_counter() + .2
        self.action_sources = _playback_source_guard.author_actions(self.layer)
        self.action_signature = _playback_source_guard.key_coordinates(self.action_sources)
        self.action_check_draw = 0 < _playback_source_guard.curve_count(self.action_sources) <= _playback_source_guard.DRAW_CURVE_LIMIT
        for name in ('type', 'color_type'):
            try:
                bpy.msgbus.subscribe_rna(key=(bpy.types.View3DShading, name), owner=self,
                                         args=(self,), notify=_notify_shading_changed)
            except (TypeError, ValueError):
                pass
        bpy.msgbus.subscribe_rna(key=(bpy.types.Keyframe, 'co'), owner=self, args=(self,), notify=_action_coordinates_changed)
        for type_name, properties in (
                ('Object', ('location', 'rotation_euler', 'rotation_quaternion', 'rotation_axis_angle', 'scale')),
                ('PoseBone', ('location', 'rotation_euler', 'rotation_quaternion', 'rotation_axis_angle', 'scale')),
                ('ShapeKey', ('value', 'mute')),
                ('Keyframe', ('handle_left', 'handle_right', 'interpolation', 'easing')),
                ('AnimData', ('action', 'action_slot'))):
            data_type = getattr(bpy.types, type_name, None)
            if data_type is not None:
                for name in properties:
                    if data_type.bl_rna.properties.get(name) is not None:
                        bpy.msgbus.subscribe_rna(key=(data_type, name), owner=self, args=(self,), notify=_author_motion_changed)

    def action_changed(self):
        from . import _playback_source_guard

        try:
            return _playback_source_guard.key_coordinates(self.action_sources) != self.action_signature
        except ReferenceError:
            return True

    def author_changed(self):
        from . import _playback_source_guard

        now = time.perf_counter()
        if now < self.next_author_check:
            return False
        self.next_author_check = now + .2
        if _playback_source_guard.signature(self.layer) != self.author_signature:
            return True
        return any(replay.signature() != self.shaded_signature[key]
                   for key, replay in self.shaded_replays.items())

    def snapshot(self):
        remaining = self.requested_last - self.frames.start + 1 - len(self.records)
        estimated = self.bytes + int(median(self.frame_costs[-4:])) * remaining if self.frame_costs else None
        return dict(state=self.state, first=self.frames.start, last=self.frames.stop - 1,
                    ready_frames=len(self.records), total_frames=len(self.frames), bytes=self.bytes,
                    budget_bytes=self.budget, frame=self.current, reason=self.reason,
                    preparation_seconds=self.preparation_seconds, apply_seconds=self.apply_seconds,
                    shading_limit='SOLID' if self.shading_limits else None,
                    material_adapters=list(self.shading_limits.values()), native_meshes=self.unique_meshes,
                    reused_mesh_frames=self.reused_meshes, shared_triangle_arrays=len(self.indices),
                    shared_native_pose_frames=self.pose_frames,
                    requested_last=self.requested_last, requested_budget_bytes=self.requested_budget,
                    host_available_bytes=self.host_available, host_reserve_bytes=self.author_reserve,
                    estimated_total_bytes=estimated, partial=self.partial,
                    estimated_gpu_surface_bytes=self.gpu_surface_bytes)

    def dispose(self, restore_time):
        import bpy

        bpy.msgbus.clear_by_owner(self)
        with self.mutation():
            if self.preview is not None:
                try:
                    owned_window = _same(self.window.scene, self.preview)
                except ReferenceError:
                    owned_window = False
                if owned_window:
                    if restore_time and self.current is not None:
                        _stage_author_time(self.source, *(self.missed_time or (self.current, 0.)))
                    self.window.scene = self.source
                    if not _same(self.window.view_layer, self.layer):
                        self.window.view_layer = self.layer
                bpy.data.batch_remove(ids=(self.preview, *self.objects))
            for repository, data in reversed(self.data):
                if data.users == 0:
                    repository.remove(data)
        self.records.clear()
        self.data.clear()
        self.static_native.clear()
        self.mesh_pool.clear()
        self.pose_bases.clear()
        self.streaming_meshes.clear()
        self.applied_poses.clear()
        self.indices.clear()
        self.solid_materials.clear()
        self.source_materials.clear()
        self.shaded_replays.clear()
        self.shaded_signature.clear()


def begin(context, first, last, *, capture_overlay=None, budget_bytes=DEFAULT_BYTES, release_view=None):
    """Start optional per-frame preparation. The caller drives `advance()`."""
    global _session, _last
    if _session is not None and _session.state == 'ACTIVE':
        raise Unsupported('请先退出当前缓存播放，再选择新帧段')
    close(restore_time=False)
    frames = _range(first, last, budget_bytes)
    window, screen, space = context.window, context.screen, context.space_data
    if (window is None or screen is None or context.area is None or screen.is_animation_playing or context.mode != 'OBJECT'
            or space is None or space.type != 'VIEW_3D' or space.local_view is not None
            or space.use_local_camera or context.scene.library is not None
            or context.scene.rigidbody_world is not None or context.scene.view_settings.use_curve_mapping
            or context.scene.render.engine not in {'BLENDER_EEVEE', 'BLENDER_WORKBENCH'}):
        raise Unsupported('请在原工程的普通三维视口、物体模式和静止时间轴启动预缓存')
    if release_view is not None:
        release_view(scene=context.scene.as_pointer(), area=context.area.as_pointer())
    _session = _Playback(context, frames, budget_bytes, capture_overlay)
    _last = _session.snapshot()
    return dict(_last)


def advance():
    """Capture one real author frame, or return the current terminal status."""
    if _session is not None and _session.state == 'BUILDING':
        try:
            _session.capture()
        except Exception as error:
            invalidate(str(error))
            service()
    return status()


def activate(context):
    """Switch only the requesting window to native proxy geometry."""
    import bpy

    job = _session
    if (job is None or job.state != 'READY' or not _same(context.window, job.window)
            or not _same(context.scene, job.source) or not _same(context.view_layer, job.layer)
            or context.screen.is_animation_playing):
        raise Unsupported('作者窗口、视图层或缓存状态已变化')
    number = min(max(job.source.frame_current, job.frames.start), job.frames.stop - 1)
    if not job.supports_shading():
        raise Unsupported('视口着色已改变，请回到实体模式或清退此缓存')
    if job.visibility_changed():
        reason = '原视图层可见对象、活动相机或图层状态已变化'
        invalidate(reason)
        service()
        raise Unsupported(reason)
    try:
        with job.mutation():
            job._make_preview()
            job.preview.frame_set(number)
            job.apply(number)
            job.window.scene = job.preview
            job.window.view_layer = job.preview.view_layers[0]
            job.window.view_layer.update()
            job.watch_shared_settings()
            job.state = 'ACTIVE'
    except Exception:
        close(restore_time=False)
        raise
    return status()


def _current_frame(job, scene):
    if (job is not None and job.state == 'ACTIVE' and _same(scene, job.preview)
            and job.current == scene.frame_current and scene.frame_subframe == 0.):
        return job.records[job.current]
    return None


def _visibility_invalidated(job):
    if not job.visibility_changed():
        return False
    invalidate('原视图层可见对象、活动相机或图层状态已变化')
    _defer_service()
    return True


def active_frame(scene):
    job = _session
    frame = _current_frame(job, scene)
    if frame is None or _shading_changed(job) or _visibility_invalidated(job):
        return None
    if job.action_check_draw and job.action_changed():
        _author_motion_changed(job)
        return None
    return frame


def owner(scene):
    job = _session
    if job is not None and (_same(scene, job.preview) or _same(scene, job.source)):
        return job
    return None


def source_for_proxy(obj):
    job = _session
    if job is not None and job.current is not None:
        key = job.reverse.get(_pointer(obj))
        if key is not None:
            return job.records[job.current].samples[key].source
    return None


def source_material(material):
    """Translate a replay cache slot back to its author Material ID."""
    job = _session
    return job.source_materials.get(_pointer(material), material) if job is not None else material


def source_identity(scene, obj):
    job = _session
    frame = _current_frame(job, scene)
    if frame is not None:
        key = job.reverse.get(_pointer(obj))
        if key is not None:
            row = frame.samples[key]
            return SourceIdentity(row.source, job.source, job.layer, job.collections.get(key, ()), row.holdout)
    return None


def frame_before(scene, *_):
    """Hook frame_change_pre. Never touch the author rig on a replay hit."""
    job = _session
    if job is None or job.mutating or job.state != 'ACTIVE' or not _same(scene, job.preview):
        return
    if _visibility_invalidated(job):
        return
    if _shading_changed(job):
        return
    if scene.frame_subframe != 0. or scene.frame_current not in job.records:
        job.missed_time = (scene.frame_current, scene.frame_subframe)
        invalidate('该帧没有预缓存，已切回实时')
        _defer_service()
        return
    try:
        job.apply(scene.frame_current)
    except Exception as error:
        job.missed_time = (scene.frame_current, scene.frame_subframe)
        invalidate(str(error))
        _defer_service()


def depsgraph_changed(scene, graph):
    """Only mark invalidation in Blender's evaluation callback."""
    job = _session
    if job is None or job.mutating or job.state not in {'BUILDING', 'READY', 'ACTIVE'}:
        return
    if _same(scene, job.source) and any(graph.updates):
        invalidate('原工程已变化，缓存播放已失效')
    elif _same(scene, job.preview) and any(_pointer(u.id.original) in job.watched for u in graph.updates):
        invalidate('缓存共享的材质、灯光或环境已变化')


def invalidate(reason='缓存已失效'):
    job = _session
    if job is not None and job.state != 'INVALID':
        job.state, job.reason = 'INVALID', str(reason)


def service():
    """Call from the owner's main loop, outside graph callbacks and drawing."""
    job = _session
    if job is not None and job.state == 'ACTIVE':
        try:
            if not _same(job.window.scene, job.preview):
                invalidate('已离开缓存播放场景')
            elif not job.supports_shading():
                invalidate('此材质预缓存只适用实体模式，已回实时')
            elif _shared_values(job.shared_properties) != job.shared_signature:
                # Solid shading can leave materials completely outside the
                # native graph update stream; authored RNA still changes.
                invalidate('原作者的材质、灯光或环境设置已变化')
            elif job.author_changed():
                invalidate('原场景物体、骨骼或形态键动作已变化')
            elif time.perf_counter() >= job.next_memory_check:
                job.check_host()
        except ReferenceError:
            invalidate('缓存播放窗口已关闭')
        except (ValueError, RuntimeError) as error:
            invalidate(str(error))
    if job is not None and job.state == 'INVALID':
        close(restore_time=True)
    return status()


def close(*_arguments, restore_time=True):
    """Dispose all owned buffers. Use on save/undo/load/unregister."""
    global _session, _last
    job = _session
    if job is not None:
        _session = None
        _last = job.snapshot()
        _last.update(discarded_frames=_last['ready_frames'], discarded_bytes=_last['bytes'])
        _last.update(state='INVALID' if job.state == 'INVALID' else 'IDLE', ready_frames=0, bytes=0)
        job.dispose(restore_time)
    return dict(_last)


def status():
    return _session.snapshot() if _session is not None else dict(_last)
