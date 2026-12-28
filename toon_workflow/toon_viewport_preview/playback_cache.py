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
_playing = None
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
    mark_pose: object = None
    crossing_pose: object = None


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


def playback_started(scene, window):
    """Remember the native timer owner without keeping an RNA wrapper alive."""
    global _playing
    _playing = scene.session_uid, _pointer(window)


def playback_stopped():
    global _playing
    _playing = None


def _stop_preview_playback(preview):
    """ScreenAnimData keeps its original Scene even after a window switch.

    The playback flag and animation_cancel are global in Blender. Never stop
    another scene. A cancel can return PASS_THROUGH even when successful, so
    verify the actual clock before freeing any ID it might still reference.
    """
    import bpy

    if preview is None or bpy.app.background:
        return True
    try:
        manager = bpy.context.window_manager
        if manager is None:
            return False
        windows = tuple(w for w in manager.windows if w.screen is not None)
        owner = _playing
        if not any(w.screen.is_animation_playing for w in windows):
            # animation_playback_pre runs *before* the native timer exists.
            # A synchronous close in another pre callback must retain the ID.
            return owner is None or owner[0] != preview.session_uid
        if owner is None:
            return False
        if owner[0] != preview.session_uid:
            return True
        window = next((w for w in windows if _pointer(w) == owner[1]), None)
        if window is None:
            return False
        with bpy.context.temp_override(window=window, area=None, region=None):
            if bpy.ops.screen.animation_cancel.poll():
                bpy.ops.screen.animation_cancel(restore_frame=False)
        return not any(w.screen.is_animation_playing for w in manager.windows if w.screen)
    except (AttributeError, ReferenceError, RuntimeError, ValueError, TypeError):
        return False


def _preview_in_use(data, preview, members):
    """Only release temporary IDs whose entire user graph is still ours.

    Test after all preview windows have returned to their author scenes.
    A compositor or a sequence strip can reference the Scene itself even
    if the temporary objects have no users outside of it.
    """
    targets = {preview, *members}
    if any(getattr(block, 'use_fake_user', False) for block in targets):
        return True
    owned = targets | {preview.collection}
    return any(refs - owned for refs in data.user_map(subset=targets).values())


def _window_conflict(window, manager, scene):
    # Switching a parent window's scene also switches its linked children.
    # Independent author windows share one timeline; never sample or seek it
    # across another window's edits, even when it appeared during replay.
    return (window.parent is not None or
            any(other.parent == window or (other != window and other.scene == scene)
                for other in manager.windows))


def _visible_objects(layer, space):
    return tuple(obj for obj in layer.objects if obj.visible_get(view_layer=layer, viewport=space))


def _split_visibility_conflict(screen, layer, owner):
    """One proxy scene serves the whole window. Compare actual local subsets."""
    others = [area.spaces.active for area in screen.areas
              if area.type == 'VIEW_3D' and not _same(area.spaces.active, owner)]
    if not others:
        return False

    def local(space):
        return space.local_view is not None or space.use_local_collections

    def members(space):
        return {_pointer(obj) for obj in _visible_objects(layer, space)
                if obj.type in {'MESH', 'CAMERA', 'LIGHT'}}

    expected = None
    for space in others:
        if local(space) or local(owner):
            if expected is None:
                expected = members(owner)
            if members(space) != expected:
                return True
    return False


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


_topology_verified = None
_triangle_faces_verified = None
_TRIANGLE_CORNERS = object()
_TRIANGLE_STAMP = object()


def _host_column_hasher():
    """Windows 10+ CNG, using the documented SHA-256 algorithm pseudo-handle.

    Only independent, contiguous NumPy copies are passed to the system. Never
    pass an RNA address, a Blender handle or a live GPU mapping to this API.
    """
    import os, sys
    if sys.platform!='win32' or os.getenv('TOON_VIEWPORT_CNG')=='0':
        return None
    import ctypes as c
    try:
        # LOAD_LIBRARY_SEARCH_SYSTEM32 only. Pseudo-handles need no cleanup.
        fn = c.WinDLL('bcrypt.dll', winmode=0x800).BCryptHash
        u, v = c.c_ulong, c.c_void_p
        fn.argtypes = (v,v,u,v,u,v,u)
        fn.restype = c.c_long
        def compute(array):
            out = c.create_string_buffer(32)
            if fn(0x41, None, 0, array.ctypes.data, array.nbytes, out, 32) == 0:
                return out.raw
            return hashlib.sha256(array).digest()
        probe = np.arange(65539,dtype=np.int32)
        if compute(probe) == hashlib.sha256(probe).digest():
            return compute
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return None


_host_stamp = _host_column_hasher()


def _column_stamp(values):
    if (_host_stamp is not None and 32768<=values.nbytes<2**32
            and values.flags.c_contiguous and not values.dtype.hasobject):
        try:
            return _host_stamp(values)
        except (OSError, ValueError, AttributeError, TypeError):
            return hashlib.sha256(values).digest()
    return hashlib.blake2b(values,digest_size=24).digest()


def _fast_surface(mesh, attributes=None):
    # In the verified viewport build these are literal Mesh columns.
    # No address survives the synchronous copy. Use the actual current
    # tessellation: an animated quad may choose a different diagonal.
    from .geometry import _packed_copy
    if _topology_verified is False:
        return None
    edges=_packed_copy(mesh.edges,'vertices',2,np.int32)
    if edges is None:
        return None
    columns=[edges]
    for key in ('.corner_vert','.corner_edge'):
        a=mesh.attributes.get(key)
        if (a is None or a.domain!='CORNER' or a.data_type!='INT' or len(a.data)!=len(mesh.loops)):
            return None
        column=_packed_copy(a.data,'value',1,np.int32)
        if column is None:
            return None
        columns.append(column)
    starts=_packed_copy(mesh.polygons,'loop_start',1,np.int32)
    xyz=_packed_copy(mesh.vertices,'co',3,np.float32)
    corners=_packed_copy(mesh.loop_triangles,'loops',3,np.int32)
    if (starts is None or xyz is None or corners is None or corners.min()<0
            or corners.max()>=len(columns[1]) or starts[0]!=0):
        return None
    totals=np.diff(starts,append=np.int32(len(mesh.loops)))
    if totals.dtype!=np.int32 or np.any(totals<3):
        return None
    columns.extend((starts,totals))
    triangles=np.take(columns[1],corners,mode='clip')
    if triangles.min()<0 or triangles.max()>=len(xyz):
        return None
    if attributes is not None:
        # Ephemeral data from this very evaluation, never retained by a pose.
        attributes[_TRIANGLE_CORNERS]=(columns[3],columns[4],corners)
    return columns,xyz,triangles


def _surface_data(mesh,attributes=None):
    global _topology_verified
    from .geometry import _packed_policy
    mesh.calc_loop_triangles()
    fast=_fast_surface(mesh,attributes)
    if fast is None or _topology_verified is not True or _packed_policy=='witness':
        columns=[_array(c,k,n) for c,k,n in (
            (mesh.edges,'vertices',2),(mesh.loops,'vertex_index',1),
            (mesh.loops,'edge_index',1),(mesh.polygons,'loop_start',1),
            (mesh.polygons,'loop_total',1))]
        xyz=_array(mesh.vertices,'co',3,np.float32)
        triangles=_array(mesh.loop_triangles,'vertices',3)
        if fast is not None:
            _topology_verified=all(a.tobytes()==b.tobytes() for a,b in
                zip([*columns,xyz,triangles],[*fast[0],fast[1],fast[2]],strict=True))
            if not _topology_verified:
                if attributes is not None:
                    attributes.pop(_TRIANGLE_CORNERS,None)
                fast=None
    else:
        columns,xyz,triangles=fast
    if attributes is not None and fast is not None:
        for name,values in zip(('.edge_verts','.corner_vert','.corner_edge'),columns):
            attributes[name]=values
    digest=hashlib.blake2b(digest_size=20)
    for values in columns:
        digest.update(len(values).to_bytes(8,'little'))
        digest.update(_column_stamp(values))
    xyz.flags.writeable=False
    triangles.flags.writeable=False
    return ((len(mesh.vertices),digest.digest()),xyz,triangles)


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


def _mesh_identity(mesh, topology, positions, triangles, materials, *, with_layout=False, pose_fields=None, surface_columns=None, stamps=None):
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
                values=surface_columns.get(attribute.name) if surface_columns else None
                if (values is None or dtype!=np.int32 or values.size!=width*len(attribute.data)
                        or attribute.domain!=('EDGE' if attribute.name=='.edge_verts' else 'CORNER')):
                    values = _array(attribute.data, field_name, width, dtype)
                    stamp = _column_stamp(values)
                else:
                    # These exact topology columns already participated in the
                    # digest above. The header includes name, domain and type.
                    stamp = topology[1]
                digest.update(stamp)
                if (pose_fields is not None and not mesh.has_custom_normals and
                        ((attribute.domain == 'POINT' and attribute.data_type in ('FLOAT_VECTOR','FLOAT')) or
                         (attribute.domain == 'CORNER' and attribute.data_type == 'FLOAT2')) and
                        not attribute.name.startswith('.') and not getattr(attribute, 'is_internal', False) and
                        not getattr(attribute, 'is_required', False)):
                    pose_fields[attribute.name] = values
                    if stamps is not None:
                        stamps[attribute.name] = stamp
                else:
                    layout_digest.update(stamp)
        auto_texspace = getattr(mesh, 'use_auto_texspace', False)
        texspace = repr((tuple(mesh.texspace_location), tuple(mesh.texspace_size))).encode()
        texspace_mode = b'auto' if auto_texspace else b'explicit' + texspace
        digest.update(texspace_mode)
        layout_digest.update(texspace_mode)
        # Keep the immutable native-mesh path for authored split normals.
        layout = None if mesh.has_custom_normals else layout_digest.digest()
        digest.update(_column_stamp(positions))
        triangle_stamp = _column_stamp(triangles)
        if stamps is not None:
            stamps[_TRIANGLE_STAMP] = triangle_stamp
        digest.update(triangle_stamp)
        digest.update(texspace)
        if mesh.has_custom_normals:
            digest.update(_column_stamp(_array(mesh.corner_normals, 'vector', 3, np.float32)))
    except (KeyError, AttributeError, TypeError, RuntimeError, ValueError):
        return unavailable
    return (digest.digest(), layout) if with_layout else digest.digest()


@dataclass(frozen=True,slots=True)
class _FieldDelta:
    """Lossless changes relative to one already charged, immutable column.

    A sparse column stores the differing uint32 bit patterns. A mostly
    coherent column stores signed low-byte differences plus explicit
    exceptions. No chain, float arithmetic or tolerance is involved.
    """
    base: object
    delta: object
    indices: object
    words: object

    def __len__(self):
        return len(self.base)

    @property
    def shape(self):
        return self.base.shape

    @property
    def nbytes(self):
        return self.indices.nbytes+self.words.nbytes+(self.delta.nbytes if self.delta is not None else 0)+384

    def decode(self):
        bits=self.base.view(np.int32)
        out=bits.copy() if self.delta is None else np.add(bits,self.delta,dtype=np.int32)
        out.reshape(-1)[self.indices]=self.words
        out.flags.writeable=False
        return out.view(np.float32)


def _dense(value):
    return value.decode() if isinstance(value,_FieldDelta) else value


def _compact_field(base,values):
    if (base is None or values.nbytes<16384 or values.shape!=base.shape or
            base.dtype!=np.float32 or values.dtype!=np.float32 or base.flags.writeable or
            not base.flags.c_contiguous or not values.flags.c_contiguous or values.size>=2**31):
        return values
    a,b=base.view(np.int32),values.view(np.int32)
    # Skip costly work for changing normals and other dense fields.
    sample=b.ravel()[::64]-a.ravel()[::64]
    if np.count_nonzero(sample!=sample.astype(np.int8))>len(sample)*.36:
        return values
    changed=a!=b
    count=int(np.count_nonzero(changed))
    if not count:return base
    delta=None
    if 8*count>values.nbytes*.25:
        diff=b-a
        delta=diff.astype(np.int8)
        changed=diff!=delta
        count=int(np.count_nonzero(changed))
        delta.flags.writeable=False
    if count*8+384+(0 if delta is None else delta.nbytes)>values.nbytes*.76:
        return values
    indices=np.flatnonzero(changed).astype(np.int32)
    words=b.ravel()[indices]
    indices.flags.writeable=words.flags.writeable=False
    return _FieldDelta(base,delta,indices,words)


def _set_pose(mesh, positions, pose_fields=(), previous=()):
    # Native float3 attribute storage has the same vertex order without
    # the per-vertex MeshVertex RNA conversion. The owner is a private
    # preview mesh. Non-standard storage retains Blender's normal setter.
    attr=mesh.attributes.get('position')
    if (attr is not None and attr.domain=='POINT' and attr.data_type=='FLOAT_VECTOR'
            and len(attr.data)==len(positions) and len(positions)
            and not attr.data[0].is_property_readonly('vector')):
        attr.data.foreach_set('vector',positions.ravel())
        # An attribute write alone need not invalidate the tessellation.
        # MeshVertex.co invokes tag_positions_changed() in rna_mesh.cc.
        mesh.vertices[0].co=positions[0]
    else:
        mesh.vertices.foreach_set('co', positions.ravel())
    unchanged = dict(previous)
    for name, values in pose_fields:
        if unchanged.get(name) is values:
            continue
        # Only writable author attributes on a private native copy are
        # eligible. Scalar AO/weight fields can vary on otherwise identical
        # topology just like vector fields. Never quantize or skip changes.
        prop = 'value' if values.shape[1] == 1 else 'vector'
        mesh.attributes[name].data.foreach_set(prop, _dense(values).ravel())
    mesh.update()


def _matches_native_pose(mesh, evaluated, triangles):
    # N-gon tessellation and generated texture coordinates can depend on position.
    mesh.calc_loop_triangles()
    if (tuple(mesh.texspace_location) != tuple(evaluated.texspace_location) or
            tuple(mesh.texspace_size) != tuple(evaluated.texspace_size)):
        return False
    from .geometry import _packed_copy
    if _topology_verified:
        actual=_fast_surface(mesh)
        expected=_packed_copy(evaluated.vertices,'co',3,np.float32)
        if actual is not None and expected is not None:
            return (_same_float_bits(actual[1],expected) and np.array_equal(actual[2],triangles))
    return (_same_float_bits(_array(mesh.vertices,'co',3,np.float32),
                             _array(evaluated.vertices,'co',3,np.float32))
            and np.array_equal(_array(mesh.loop_triangles, 'vertices', 3), triangles))


def _same_float_bits(left, right):
    return left.shape == right.shape and np.array_equal(_dense(left).view(np.uint32), _dense(right).view(np.uint32))


def _matches_pose_fields(mesh, evaluated, pose_fields):
    for name, values in pose_fields:
        attribute = mesh.attributes.get(name)
        width=values.shape[1]
        domain,kind,prop = {1:('POINT','FLOAT','value'), 2:('CORNER','FLOAT2','vector'),
                            3:('POINT','FLOAT_VECTOR','vector')}[width]
        if (attribute is None or (attribute.domain, attribute.data_type) != (domain, kind)
                or len(attribute.data)!=len(values) or attribute.data[0].is_property_readonly(prop)
                or not _same_float_bits(_array(attribute.data, prop, width, np.float32), values)):
            return False
    # These artist attributes can drive shaders. Check native normals too when
    # admitting the mutable layout, before any replay frame may be published.
    native = _array(evaluated.corner_normals, 'vector', 3, np.float32)
    actual = _array(mesh.corner_normals, 'vector', 3, np.float32)
    return _same_float_bits(actual, native)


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



def _single_layer_clock(scene):
    """Can we evaluate just the author viewport for a transient sample?

    Public frame_set updates *all* view layers and runs frame handlers.
    Never bypass user hooks or camera cuts. This shortcut is limited to
    the verified interactive host, an exclusive window and integer time.
    """
    from os import environ
    import bpy
    if (bpy.app.background or bpy.app.build_hash!=b'02f0899d78e3'
            or environ.get('TOON_VIEWPORT_LAYER_TIME')=='0'
            or scene.frame_subframe!=0. or len(scene.view_layers)<2
            or any(marker.camera is not None for marker in scene.timeline_markers)):
        return False
    from . import playback_ui, fixed_camera_playback as fixed, addon
    if getattr(fixed,'_session',None) is not None:return False
    pre=(playback_ui.on_frame_before,fixed._frame_before)
    post=(addon._frame_changed,fixed._frame_after)
    return (all(any(callback is allowed for allowed in pre) for callback in bpy.app.handlers.frame_change_pre)
            and all(any(callback is allowed for allowed in post) for callback in bpy.app.handlers.frame_change_post))


def _sample_time(scene,layer,frame,subframe,local):
    if local and not subframe:
        try:
            scene.frame_current=frame
            scene.update_tag(refresh={'TIME'})
            layer.update()
            observed=layer.depsgraph.scene_eval
            if (scene.frame_current==observed.frame_current==frame and
                    scene.frame_subframe==observed.frame_subframe==0.):
                return True
        except (AttributeError,ReferenceError,TypeError,ValueError,RuntimeError):
            pass
    scene.frame_set(frame,subframe=subframe)
    layer.update()
    return False


class _CrossingTask:
    """One owner for a cancellable native job. No Blender access on the pool."""

    def __init__(self, pool, engine, meshes):
        self.engine = engine
        self.handle = engine.create()
        if not self.handle:
            raise MemoryError('Cannot allocate playback intersection job')
        try:
            self.future = pool.submit(engine._capture, meshes, self.handle)
        except BaseException:
            self._close()
            raise

    def _close(self):
        if self.handle:
            self.engine.close(self.handle)
            self.handle = None

    def result(self):
        try:
            return self.future.result()
        finally:
            if self.future.done():
                self._close()

    def cancel(self):
        # A running native call owns borrowed arrays and polls its own flag.
        # Never release its handle until the executor has joined that call.
        if self.handle and not self.future.cancel() and not self.future.done():
            self.engine.cancel(self.handle)


def _crossing_scratch(samples, graph, names, *, replaying=False):
    # Account for both encodings of every requested layer before any copy,
    # including the largest temporary linear/sRGB conversion. The remaining
    # headroom is for world columns, LBVH construction and candidate rows.
    layers = peak = geometry = 0
    for row in samples:
        mesh = row.data if replaying else row.source.evaluated_get(graph).data
        if not len(row.triangles):
            continue
        geometry += len(row.positions)*64 + len(row.triangles)*352
        for attr in mesh.color_attributes:
            if attr.domain in ('POINT', 'CORNER') and attr.name in names:
                count = len(attr.data)
                layers += count*32
                peak = max(peak, count*48)
    return geometry + layers + peak + 48*1024**2


_NO_CROSSINGS = object()


def _triangle_faces(mesh, columns):
    """Recover faces from same-evaluation corners; prove every correspondence."""
    global _triangle_faces_verified
    from .geometry import _packed_policy
    from .motion_marks import _rna
    faces = loops = None
    if columns is None and _triangle_faces_verified is not False:
        # Blender exposes a direct polygon-index array in recent releases.
        # Validate the mapping against both MeshLoopTriangle properties.
        from .geometry import _packed_copy
        mapping = getattr(mesh, 'loop_triangle_polygons', None)
        if mapping is not None and len(mapping) == len(mesh.loop_triangles):
            faces = _packed_copy(mapping,'value',1,np.int32)
            if faces is not None:
                loops = _packed_copy(mesh.loop_triangles,'loops',3,np.int32)
                if (loops is None or faces.min()<0 or faces.max()>=len(mesh.polygons)
                        or loops.min()<0 or loops.max()>=len(mesh.loops)):
                    faces = loops = None
    if columns is not None and _triangle_faces_verified is not False and _topology_verified:
        starts, totals, corners = columns
        if (len(starts)==len(mesh.polygons) and len(corners)==len(mesh.loop_triangles)
                and len(corners)==len(mesh.loops)-2*len(starts)):
            # Blender's common order emits n-2 triangles per polygon.
            # All three loops must actually belong to that polygon, even
            # after quad flips. If not, use the RNA result unconditionally.
            ranks = np.repeat(np.arange(len(starts),dtype=np.int32), totals-2)
            lo = starts[ranks]
            hi = lo+totals[ranks]
            if all(np.all((col>=lo)&(col<hi)) for col in corners.T):
                faces,loops = ranks,corners
    if faces is None or _triangle_faces_verified is not True or _packed_policy=='witness':
        ref_faces = _rna(mesh.loop_triangles,'polygon_index',1,np.int32)
        ref_loops = _rna(mesh.loop_triangles,'loops',3,np.int32)
        if faces is not None:
            _triangle_faces_verified=(np.array_equal(faces,ref_faces) and np.array_equal(loops,ref_loops))
        return ref_faces,ref_loops
    return faces,loops


def motion_crossings(context, graph, members, batches, settings, plan, *, replay=None):
    """Bounded native fallback for unsupported brushes and devices.

    Read detached coordinates from the current pass. On replay the native
    mesh is the current private pose, with author identifiers for selectors.
    No re-evaluation of the original rig is necessary.
    """
    from types import SimpleNamespace
    from . import holdout, _playback_memory
    from .intersection_strokes import _plan
    spec = _plan(plan)
    controls = {g.name:g for g in settings.groups}
    def enabled(g):
        control = controls.get(g['id'])
        return g.get('visible_enabled') and (control is None or
            (control.enabled and control.opacity>0. and control.width_scale>0.))
    if not spec or not any(enabled(g) for g in spec['groups']):
        return None
    total, available = _playback_memory.physical_memory()
    if available is not None and available < _playback_memory.author_reserve(total)+384*1024**2:
        return None
    samples = {}
    for pointer, _, name in members:
        obj = context.view_layer.objects.get(name)
        if obj is None or obj.as_pointer()!=pointer:
            return None
        if replay is not None:
            packet=replay.surface_rows.get(pointer)
            if packet is None or packet.data is None:return None
            samples[pointer]=packet
            continue
        evaluated = obj.evaluated_get(graph)
        batch = batches.get(pointer)
        if batch is None:
            if len(evaluated.data.loop_triangles):
                return None
            positions, triangles = (), ()
        else:
            positions, triangles = batch[0]
        samples[pointer] = Surface(obj, None, evaluated.matrix_world, holdout.masked(obj,context.view_layer),
                                   positions,triangles,materials=tuple(s.material for s in evaluated.material_slots))
    frame = Frame(context.scene.frame_current,samples,dict(plan=plan,settings=settings))
    from os import environ
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import nullcontext
    parallel = (len(batches)>1 and sum(len(s.triangles) for s in samples.values())>=8192
                and environ.get('TOON_VIEWPORT_CROSSING_PIECES')!='0')
    scope = ThreadPoolExecutor(max_workers=4, thread_name_prefix='toon-view-ix') if parallel else nullcontext()
    # No jobs escape this draw. During the optional worker's native call the
    # owner thread can safely read the remaining paint and selector metadata.
    with scope as pool:
        snapshot = crossing_snapshot(context,frame,pool=pool,replaying=replay is not None)
        if snapshot is None or snapshot is _NO_CROSSINGS:
            return None
        engine, meshes, captured, _, _ = snapshot
        if captured!=members:
            return None
        sources=engine.result() if pool is not None else engine.capture(meshes)
    return SimpleNamespace(meshes=meshes,intersection_sources=sources)


def _assemble_world(engine, rows, pieces):
    # Retain every piece (and its lease) until this call has joined.
    for _, built in pieces:
        built.result()
    handle=engine.create()
    if not handle:
        raise MemoryError('Cannot allocate native preview intersection job')
    try:
        return engine._capture(rows,handle,tuple(piece.handle for piece,_ in pieces))
    finally:
        engine.close(handle)


def crossing_snapshot(context, frame, triangle_columns=None, *, pool=None, replaying=False):
    """Use this frame's already-frozen pose for the native intersection job."""
    from types import SimpleNamespace
    from .addon import _source_members
    from .intersection_strokes import _plan
    from .intersection_sources import capture
    from .material_arrays import names_for_faces
    from .selector_capture import Context
    from .motion_marks import _paint_layers,_rna
    from . import holdout
    overlay=frame.overlay
    plan=overlay['plan']
    settings=overlay['settings']
    if (plan is None or settings.style_mode!='PRESET' or not settings.intersection_enabled
            or settings.visibility=='HIDDEN' or settings.opacity<=0.):
        return _NO_CROSSINGS
    spec=_plan(plan)
    if not spec or not any(g.get('visible_enabled') for g in spec['groups']):
        return _NO_CROSSINGS
    # Do not start unbounded Python fallback work on the Blender UI thread.
    if (getattr(capture,'__self__',None) is None or
            not capture.__module__.endswith('.geometry.geometry_hooks')):
        return None
    names=set()
    for group in spec['groups']:
        if not group.get('visible_enabled'):continue
        brush=group['brush']
        for mapping in (brush['width_map'],brush['alpha_map']):
            if not mapping:continue
            if set(mapping['selection'])!={'name'}:return None
            names.add(mapping['selection']['name'])
    members=_source_members(context)
    samples=[frame.samples[k] for k,_,_ in members]
    if len(members)>128 or sum(len(row.triangles) for row in samples)>600000:
        return None
    selectors=Context()
    mask=holdout.viewport_enabled(context)
    meshes=[]
    offset=0
    graph=context.evaluated_depsgraph_get()
    if _crossing_scratch(samples,graph,names,replaying=replaying)>384*1024**2:
        return None
    engine=capture.__self__
    numeric=[]
    pieces=[]
    active=[row for row in samples if len(row.triangles)]
    for row in active:
        mv=np.asarray(row.world,np.float64)
        vertices=np.asarray(row.positions@mv[:3,:3].T+mv[:3,3],np.float32)
        if not np.isfinite(vertices).all():return None
        packet=SimpleNamespace(vertices=vertices,triangles=row.triangles,face_offset=offset,
                               triangle_count=len(row.triangles))
        numeric.append(packet)
        offset+=len(row.triangles)
        if pool is not None:
            piece=engine._new_mesh_piece()
            pieces.append((piece,pool.submit(piece.build,packet)))
    if not numeric:return None
    if pool is not None:
        engine=pool.submit(_assemble_world,engine,tuple(numeric),tuple(pieces))
    for row,packet in zip(active,numeric,strict=True):
        mesh=row.data if replaying else row.source.evaluated_get(graph).data
        if replaying:mesh.calc_loop_triangles()
        from .geometry import _scalar_array, _use_native_attributes, _live_columns
        token=_live_columns.set(True)
        try:
            mat=_scalar_array(mesh,mesh.polygons,'material_index',np.int32,_use_native_attributes(graph))
        finally:
            _live_columns.reset(token)
        columns = triangle_columns.get(row.source.as_pointer()) if triangle_columns else None
        polys,loops = _triangle_faces(mesh,columns)
        layers=_paint_layers(mesh,slice(None),slice(None),names)
        meshes.append(SimpleNamespace(
            name=row.source.name,holdout=mask and row.holdout,**vars(packet),
            triangle_polygons=polys,triangle_loops=loops,
            face_material_names=names_for_faces([m.name if m else '' for m in row.materials],mat,str),
            selector_meta=selectors.metadata(row.source,row.materials,mat),layers=layers))
    size=context.region.width,context.region.height
    return engine,meshes,members,mask,size

@dataclass(frozen=True,slots=True)
class CrossingPose:
    size: tuple
    holdout: bool
    sources: tuple
    table: object
    least: bool
    count: int
    spans: tuple
    cost: int

    def resolve(self, frame, members, size, masked):
        if self.table is None or not self.matches(frame,members,masked):
            return None
        if size==self.size:
            return self.table,self.least,self.count
        return self._resize(frame,size)

    def matches(self,frame,members,masked):
        if masked!=self.holdout and any(row.holdout for row in frame.surface_rows.values()):
            return False
        ids=tuple(frame.surface_rows[ptr].source.as_pointer() if ptr in frame.surface_rows else None
                  for ptr,_,_ in members)
        return ids==self.sources

    def _resize(self,frame,size):
        from .style import size_scale
        out=self.table.copy()
        base=0
        units=frame.overlay['plan']['units']
        for span in self.spans:
            count,mode,initial=span[:3]
            before=size_scale(mode,*self.size,units,initial)
            after=size_scale(mode,*size,units,initial)
            if before<=0.:return None
            ratio=after/before
            if len(span)==4:
                # Mixed facing scales address disjoint primary and secondary
                # width texels directly. Count only primary strokes here.
                out[span[3],:2]*=ratio
                base+=count*4
                continue
            out[base+2:base+count*4:4,:2]*=ratio
            extra=out[base+3:base+count*4:4,3]
            extra=extra[extra>0].astype(np.intp)
            out[self.count*4+(extra-1)*5+4,:2]*=ratio
            base+=count*4
        if base!=self.count*4:return None
        return out,self.least,self.count


def _finish_crossings(job):
    from types import SimpleNamespace
    from .intersection_strokes import motion_table
    future,frame,meshes,members,masked,size=job
    overlay=frame.overlay
    sources=tuple(k for k,_,_ in members)
    spans=[]
    geometry=SimpleNamespace(meshes=meshes,intersection_sources=future.result())
    if len(geometry.intersection_sources['world'])>65536:
        raise ValueError('Pose intersection table exceeds the viewport cap')
    result=motion_table(geometry,overlay['plan'],overlay['settings'],overlay['amounts'],
                        overlay['dashes'],members,size,spans)
    table,least,count=result if result is not None else (None,False,0)
    cost=2048+len(sources)*64+len(spans)*192+(table.nbytes if table is not None else 0)
    cost+=sum(128+span[3].nbytes for span in spans if len(span)==4)
    return CrossingPose(size,masked,sources,table,least,count,tuple(spans),cost)


class _Playback:
    _staging = False

    def __init__(self, context, frames, budget, capture_overlay):
        from . import _playback_memory

        self.window = context.window
        self.source, self.layer = context.scene, context.view_layer
        self.layer_pointer = _pointer(self.layer)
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
        self.value_pool = {}
        self.field_roots = {}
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
        self.linked_lights = False
        self.mask_mode = None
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
        self.preview_ids = None
        self.preview = None
        self.anchor = None
        self.current = None
        self.members = None
        self.camera = None
        self.bytes = 0
        # Optional sparse ink is reclaimed first; a smaller memory limit
        # must never evict a complete author pose to preserve an overlay.
        from os import environ
        self.crossing_bytes=0
        self.crossing_job=self.crossing_pool=None
        self.capture_crossings=(environ.get('TOON_VIEWPORT_CROSSINGS')!='0'
                                and environ.get('TOON_VIEWPORT_REPLAY_CROSSINGS')!='0')
        self.capture_marks = environ.get('TOON_VIEWPORT_REPLAY_MARKS')!='0'
        self.mark_bytes = 0
        self.mutating = 0
        self.state = 'BUILDING'
        self.reason = None
        self.missed_time = None
        self.apply_seconds = None
        self.preparation_seconds = 0.
        _static_shader(self.source.world, self.watched)
        from . import _playback_source_guard
        self.author_signature = _playback_source_guard.signature(self.layer)
        self.style_signature = self._line_signature()
        self.next_ready_check = 0.

    def _shared_fields(self):
        import bpy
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
        return tuple(selected)

    def _line_signature(self):
        if self.capture_overlay is None:
            return None
        from . import addon
        settings = getattr(self.source, addon.PROP)
        return (addon._style_signature(settings), settings.basic_line_set_id,
                settings.basic_elements_only, settings.preset_text, addon._retry_source(settings))

    def validate_source(self):
        # Check the original, restored time only. An animated style or pose
        # may legitimately differ on every frame inside the capture.
        from . import _playback_source_guard
        import bpy
        if _window_conflict(self.window, bpy.context.window_manager, self.source):
            raise Unsupported('原场景被其他窗口使用，已回实时')
        if not _same(self.window.scene, self.source) or not _same(self.window.view_layer, self.layer):
            raise Unsupported('作者窗口或视图层已切换')
        if self.visibility_changed():
            raise Unsupported('原视图层可见对象、活动相机或图层状态已变化')
        if _split_visibility_conflict(self.window.screen, self.layer, self.space):
            raise Unsupported('同窗三维视口的局部可见对象不同，请使用实时预览')
        if self._line_signature() != self.style_signature:
            raise Unsupported('原工程描边设置已变化，已回实时')
        if _playback_source_guard.signature(self.layer) != self.author_signature:
            raise Unsupported('原场景物体、骨骼或形态键动作已变化，已回实时')
        if (_shared_values(self.shared_properties) != self.shared_signature
                or any(self.shaded_replays[k].signature() != v for k,v in self.shaded_signature.items())):
            raise Unsupported('原作者的材质、灯光或环境设置已变化')
        self.next_ready_check = time.perf_counter() + .2

    def admit_shared(self):
        # Capture the baseline as each new material becomes visible. Do not
        # adopt values edited while a ready range waited for activation.
        selected = self._shared_fields()
        if len(selected) != len(self.shared_properties):
            self.shared_properties = selected
            self.shared_signature = _shared_values(selected)
        for key,replay in self.shaded_replays.items():
            if key not in self.shaded_signature:
                self.shaded_signature[key] = replay.signature()

    def supports_shading(self):
        # The proxy scene is installed on the window. A split sibling sees the
        # same proxy geometry even if its own outline overlay is disabled.
        if self.preview is not None:
            import bpy
            if _window_conflict(self.window, bpy.context.window_manager, self.source):
                return False
            if any(not _same(w, self.window) and _same(w.scene, self.preview)
                   for w in bpy.context.window_manager.windows):
                return False
        screen = self.window.screen
        if screen is None:
            return False
        for area in screen.areas:
            if area.type != 'VIEW_3D':
                continue
            shading = area.spaces.active.shading
            if self.mask_mode is not None and self.mask_mode!=(shading.type in {'MATERIAL','RENDERED'}):
                return False
            if shading.type == 'SOLID' and shading.color_type == 'RANDOM':
                return False
            if (self.shading_limits or self.linked_lights) and (
                    shading.type != 'SOLID' or shading.color_type == 'TEXTURE'):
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

    def preview_changed(self):
        # Also check at close/save. Neither depsgraph notifications nor the
        # draw loop are guaranteed to run between an edit and saving.
        if self.preview_ids is None:
            return False
        try:
            root = self.preview.collection
            return (bool(len(root.children)) or len(root.objects) != len(self.preview_ids)
                    or any(obj.session_uid not in self.preview_ids for obj in root.objects))
        except (ReferenceError, RuntimeError, AttributeError):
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
        if not self._staging:
            self._commit_budget()

    def _commit_budget(self):
        # A failed frame must not release any ink in the surviving prefix.
        # Frame scratch still obeys the host reserve test on every charge.
        free = self.budget - self.bytes
        if self.crossing_bytes and self.mark_bytes+self.crossing_bytes>free:
            self._end_crossings(drop=True)
        if self.mark_bytes>free:
            self._drop_marks()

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

    def _end_crossings(self, *, drop=False):
        # The pool receives numeric arrays only. Join it before releasing
        # the runtime, cancelling capture or detaching an author scene.
        pending = self.crossing_job
        self.crossing_job=None
        if self.crossing_pool is not None:
            try:
                if pending is not None:
                    pending[0].cancel()
            finally:
                self.crossing_pool.shutdown(wait=True,cancel_futures=True)
                self.crossing_pool=None
                if pending is not None:
                    pending[0]._close()
        self.capture_crossings=False
        if drop:
            self.crossing_bytes=0
            for frame in self.records.values():
                frame.crossing_pose=None

    def _compile_crossings(self, context, frame=None, triangle_columns=None):
        if not self.capture_crossings:return
        try:
            if self.crossing_job is not None:
                prior=self.crossing_job[1]
                pose=_finish_crossings(self.crossing_job)
                self.crossing_job=None
                if (pose.cost>3*1024**2 or
                        self.crossing_bytes+pose.cost>min(self.budget//6,80*1024**2) or
                        self.bytes+self.mark_bytes+self.crossing_bytes+pose.cost>self.budget):
                    self._end_crossings(drop=True)
                    return
                prior.crossing_pose=pose
                self.crossing_bytes+=pose.cost
            if frame is None:
                self._end_crossings()
                return
            available=self.budget-self.bytes-self.mark_bytes-self.crossing_bytes
            if (frame.overlay is None or available<4096 or
                    (self.host_available is not None and
                     self.host_available-self.host_charged<self.author_reserve+384*1024**2)):
                self._end_crossings(drop=True)
                return
            snapshot=crossing_snapshot(context,frame,triangle_columns)
            if snapshot is _NO_CROSSINGS:
                return  # Deliberate empty pose, e.g. opacity keyed to zero.
            if snapshot is None:
                self._end_crossings(drop=True)
                return
            engine,meshes,members,masked,size=snapshot
            if self.crossing_pool is None:
                from concurrent.futures import ThreadPoolExecutor
                self.crossing_pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='toon-playback-ix')
            # Keep the current frame's topology and detached arrays alive,
            # never hand bpy data or concurrent scene changes to the worker.
            self.crossing_job=(_CrossingTask(self.crossing_pool,engine,meshes),
                               frame,meshes,members,masked,size)
        except (ArithmeticError,ValueError,TypeError,KeyError,IndexError,AttributeError,
                RuntimeError,ReferenceError,MemoryError) as exc:
            import warnings
            warnings.warn('Optional playback intersections unavailable: '+str(exc),RuntimeWarning)
            self._end_crossings(drop=True)

    def _drop_marks(self):
        self.capture_marks=False
        self.mark_bytes=0
        for frame in self.records.values():
            frame.mark_pose=None

    def _compile_marks(self, context, frame):
        if not self.capture_marks or frame.overlay is None:
            return
        settings = frame.overlay['settings']
        if settings.visibility=='HIDDEN' or settings.opacity<=0.:
            # No ink was requested here. Other frames still own their ink.
            return
        limit = min(self.budget-self.bytes-self.crossing_bytes, self.budget//6, 64*1024**2)-self.mark_bytes
        if self.host_available is not None:
            limit = min(limit,self.host_available-self.host_charged-self.author_reserve)
        # All or none. Never alternate between sparse and contour-only
        # frames because optional memory ran out partway through a range.
        if limit>=4096:
            from .motion_marks import freeze_marks
            try:
                frame.mark_pose=freeze_marks(context,frame,min(limit,2*1024**2),
                                              self.records.get(frame.number-1))
            except (ArithmeticError,ValueError,TypeError,KeyError,IndexError,AttributeError,RuntimeError,MemoryError) as exc:
                import warnings
                warnings.warn('Optional playback ink unavailable: '+str(exc),RuntimeWarning)
            if frame.mark_pose is not None and frame.mark_pose.cost<=limit:
                self.mark_bytes+=frame.mark_pose.cost
                return
            frame.mark_pose=None
        self._drop_marks()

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
        triangle_columns = {} if self.capture_crossings else None
        for obj in visible:
            linking = getattr(obj, 'light_linking', None)
            if linking is not None and (linking.receiver_collection or linking.blocker_collection):
                # Workbench studio/matcap lighting does not evaluate scene
                # lights. Preserve the original linked light and restrict
                # *every* sibling viewport to Solid for this proxy's lifetime.
                if obj.type == 'LIGHT':
                    self.linked_lights = True
                if obj.type != 'LIGHT' or not self.supports_shading():
                    raise Unsupported('灯光/阴影链接仅支持实体视图缓存，当前使用实时求值：' + obj.name)
            evaluated = obj.evaluated_get(graph)
            masked = holdout.masked(obj, self.layer)
            row = self._freeze(obj, evaluated, graph, masked, shaded_samples, triangle_columns)
            rows[_pointer(obj)] = row
        payload = None
        if self.capture_overlay is not None:
            payload, amount = self.capture_overlay(context, number, self.budget - self.bytes)
            if type(amount) is not int or amount < 0:
                raise ValueError('叠加缓存应返回非负字节数')
            self.charge(amount)
        if payload is not None and any(row.holdout and row.positions is not None for row in rows.values()):
            masked = holdout.viewport_enabled(context)
            if self.mask_mode is not None and self.mask_mode!=masked:
                raise Unsupported('遮罩显示模式变化，已回实时')
            self.mask_mode = masked
        frame=Frame(number, rows, payload, shaded_samples=shaded_samples)
        # All mandatory frame charges have now succeeded, even for no ink.
        self._commit_budget()
        self._compile_marks(context,frame)
        self._compile_crossings(context,frame,triangle_columns)
        return frame

    def _freeze(self, obj, evaluated, graph, masked, shaded_samples, triangle_columns=None):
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
        surface_columns={}
        topology, positions, triangles = _surface_data(native,surface_columns)
        key = _pointer(obj)
        if triangle_columns is not None and _TRIANGLE_CORNERS in surface_columns:
            triangle_columns[key] = surface_columns.pop(_TRIANGLE_CORNERS)
        if self.geometry.setdefault(key, topology) != topology:
            raise Unsupported('帧段内拓扑发生变化：' + obj.name)
        if not np.isfinite(positions).all():
            raise Unsupported('形变网格含非有限顶点：' + obj.name)
        originals = tuple(slot.material for slot in evaluated.material_slots)
        materials = [self._material(material, graph, shaded_samples) for material in originals]
        captured_fields, stamps = {}, {}
        identity, layout = _mesh_identity(native, topology, positions, triangles, materials,
                                          with_layout=True, pose_fields=captured_fields, surface_columns=surface_columns, stamps=stamps)
        prior = self.mesh_pool.get((key, identity)) if identity is not None else None
        color, pass_index = tuple(evaluated.color), evaluated.pass_index
        if prior is not None:
            self.charge(512)
            self.reused_meshes += 1
            frozen, positions, triangles, pose_fields = prior
            return Surface(obj, frozen, world, masked, positions, triangles, color, pass_index, originals, pose_fields)
        # A single varying UV or AO value should not duplicate the entire
        # mesh. Intern exact columns independently. Recheck the full bits on
        # every match; never substitute nearby values or assume a UV is static.
        fields, additions, roots = [], {}, {}
        if layout is not None:
            for name, values in captured_fields.items():
                token = (key, name, values.shape, stamps[name])
                old = self.value_pool.get(token)
                if old is not None and _same_float_bits(old, values):
                    values = old
                else:
                    reference=token[:3]
                    base=self.field_roots.get(reference)
                    if base is None:roots[reference]=values
                    else:values=_compact_field(base,values)
                    additions[(token,len(self.value_pool)) if old is not None else token] = values
                fields.append((name,values))
        pose_fields = tuple(fields)
        # Verify against the captured RNA columns, independently of the
        # storage codec. Decoding here would also waste two allocations.
        live_fields = tuple(captured_fields.items())
        pose_field_bytes = (sum(values.nbytes + 128 for values in additions.values())
                            + 96 * len(fields) + 192 * len(roots))
        estimated = _mesh_bytes(native)
        triangle_key = (key, stamps.get(_TRIANGLE_STAMP) or _column_stamp(triangles))
        shared = self.indices.get(triangle_key)
        if shared is not None and not np.array_equal(shared, triangles):
            raise Unsupported('预缓存三角面数据不一致，已回实时')
        if shared is not None:
            estimated -= triangles.nbytes
            triangles = shared
        basis = self.pose_bases.get((key, layout)) if layout is not None else None
        if basis is not None:
            self.streaming_meshes.add(_pointer(basis))
            try:
                _set_pose(basis, positions, live_fields)
                matched = (_matches_native_pose(basis, native, triangles)
                           and _matches_pose_fields(basis, native, live_fields))
            except (AttributeError, KeyError, TypeError, RuntimeError, ValueError):
                matched = False
            if matched:
                self.charge(512 + positions.nbytes + pose_field_bytes + (triangles.nbytes if shared is None else 0))
                self.indices[triangle_key] = triangles
                self.value_pool.update(additions)
                self.field_roots.update(roots)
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
        if not _same_float_bits(positions, _array(frozen.vertices, 'co', 3, np.float32)):
            raise Unsupported('冻结网格与当帧视口顶点有差异：' + obj.name)
        for index, material in enumerate(materials):
            if frozen.materials[index] != material:
                frozen.materials[index] = material
        shareable = layout is not None and basis is None
        if shareable:
            try:
                shareable = (_matches_native_pose(frozen, native, triangles)
                             and _matches_pose_fields(frozen, native, live_fields))
            except (AttributeError, KeyError, TypeError, RuntimeError, ValueError):
                shareable = False
        if shareable:
            self.charge(pose_field_bytes)
            self.value_pool.update(additions)
            self.field_roots.update(roots)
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
        # Flush edits queued in this same UI turn before mutating the scene.
        # A pending geometry notification must not be swallowed by frame_set.
        self.layer.update()
        if self.state != 'BUILDING':
            raise Unsupported(self.reason or '原工程已变化')
        self.validate_source()
        author_time = (self.source.frame_current, self.source.frame_subframe)
        author_camera = self.source.camera
        started = time.perf_counter()
        locals_before = {name: getattr(self, name) for name in
                         ('bytes', 'gpu_surface_bytes', 'reused_meshes', 'unique_meshes', 'pose_frames')}
        mapped = ('geometry', 'mesh_pool', 'value_pool', 'field_roots', 'pose_bases', 'indices', 'static_native', 'solid_materials',
                  'source_materials', 'shading_limits', 'watched', 'shaded_replays')
        saved = (len(self.data), locals_before, {name: set(getattr(self, name)) for name in mapped})
        with self.mutation(), bpy.context.temp_override(window=self.window, area=self.area, region=self.region,
                                                        scene=self.source, view_layer=self.layer):
            self.check_host()
            local=_single_layer_clock(self.source)
            try:
                local=_sample_time(self.source,self.layer,number,0.,local)
                self._staging = len(self.records) >= 2
                try:
                    self.records[number] = self._collect(bpy.context, number)
                finally:
                    self._staging = False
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
                _sample_time(self.source,self.layer,*author_time,local)
                if self.source.camera != author_camera:
                    self.source.camera = author_camera
                    self.layer.update()
        if len(self.records)==len(self.frames):
            self._compile_crossings(None)
        self.admit_shared()
        self.preparation_seconds += time.perf_counter() - started
        if len(self.records) == len(self.frames):
            self.validate_source()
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
        self.preview_ids = frozenset(obj.session_uid for obj in self.objects)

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
                        _set_pose(row.data, row.positions, row.pose_fields, applied[1] if applied else ())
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

        selected = self._shared_fields()
        for block, name in selected:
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
        if (self._line_signature() != self.style_signature or
                _playback_source_guard.signature(self.layer) != self.author_signature):
            return True
        return any(replay.signature() != self.shaded_signature[key]
                   for key, replay in self.shaded_replays.items())

    def snapshot(self):
        remaining = self.requested_last - self.frames.start + 1 - len(self.records)
        estimated = (self.bytes+self.mark_bytes+self.crossing_bytes + int(median(self.frame_costs[-4:])) * remaining
                     if self.frame_costs else None)
        return dict(state=self.state, first=self.frames.start, last=self.frames.stop - 1,
                    ready_frames=len(self.records), total_frames=len(self.frames), bytes=self.bytes+self.mark_bytes+self.crossing_bytes,
                    mark_bytes=self.mark_bytes, crossing_bytes=self.crossing_bytes,
                    budget_bytes=self.budget, frame=self.current, reason=self.reason,
                    preparation_seconds=self.preparation_seconds, apply_seconds=self.apply_seconds,
                    shading_limit='SOLID' if self.shading_limits or self.linked_lights else None,
                    linked_lights_solid_only=self.linked_lights,
                    material_adapters=list(self.shading_limits.values()), native_meshes=self.unique_meshes,
                    reused_mesh_frames=self.reused_meshes, shared_triangle_arrays=len(self.indices),
                    shared_native_pose_frames=self.pose_frames,
                    requested_last=self.requested_last, requested_budget_bytes=self.requested_budget,
                    host_available_bytes=self.host_available, host_reserve_bytes=self.author_reserve,
                    estimated_total_bytes=estimated, partial=self.partial,
                    estimated_gpu_surface_bytes=self.gpu_surface_bytes)

    def _retire_preview(self, restore_time):
        import bpy

        stopped = _stop_preview_playback(self.preview)
        try:
            owned_window = _same(self.window.scene, self.preview)
        except ReferenceError:
            owned_window = False
        if owned_window:
            if (restore_time and self.current is not None
                    and (self.source.frame_current,self.source.frame_subframe)==self.author_at_activation
                    and not _window_conflict(self.window,bpy.context.window_manager,self.source)):
                _stage_author_time(self.source, *(self.missed_time or (self.current, 0.)))
            self.window.scene = self.source
        # The old layer may have been removed. Search only live RNA.
        active=next((layer for layer in self.source.view_layers
                     if _pointer(layer)==self.layer_pointer),None)
        for other in bpy.context.window_manager.windows:
            if _same(other.scene, self.preview):
                other.scene = self.source
            elif not (owned_window and _same(other, self.window)):
                continue
            if active is not None and not _same(other.view_layer, active):
                try:
                    other.view_layer = active
                except (ReferenceError, RuntimeError, TypeError):
                    pass
        if not stopped or not _stop_preview_playback(self.preview):
            return '播放仍在使用临时场景或无法确认播放归属'
        if self.preview_changed():
            return '预览场景内的物体或集合已改变'
        # A linked-out proxy must never be removed globally. Test external
        # references only at teardown, never in the interactive draw loop.
        if _preview_in_use(bpy.data, self.preview, self.objects):
            return '预览场景或物体仍被保留或引用'
        bpy.data.batch_remove(ids=(self.preview, *self.objects))

    def dispose(self, restore_time):
        import bpy

        self._end_crossings(drop=True)
        bpy.msgbus.clear_by_owner(self)
        recovery = None
        with self.mutation():
            if self.preview is not None:
                try:
                    recovery = self._retire_preview(restore_time)
                except (ReferenceError, RuntimeError, ValueError, TypeError, AttributeError) as error:
                    recovery = '无法安全清理预览场景：' + str(error)
                if recovery:
                    # Preserve the original scene and all relationships. Do
                    # not guess which author scene should receive a new ID.
                    try:
                        self.preview.name = 'Toon Playback · 恢复'
                        recovery += '，已保留在 ' + self.preview.name
                    except (ReferenceError, RuntimeError, TypeError):
                        recovery += '，请检查场景列表'
            for repository, data in reversed(self.data):
                try:
                    if data.users == 0:
                        repository.remove(data)
                except ReferenceError:
                    pass  # Already removed outside the cache.
        self.records.clear()
        self.data.clear()
        self.static_native.clear()
        self.mesh_pool.clear()
        self.value_pool.clear()
        self.field_roots.clear()
        self.pose_bases.clear()
        self.streaming_meshes.clear()
        self.applied_poses.clear()
        self.indices.clear()
        self.solid_materials.clear()
        self.source_materials.clear()
        self.shaded_replays.clear()
        self.shaded_signature.clear()
        return recovery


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
    if _window_conflict(window, context.window_manager, context.scene):
        raise Unsupported('预缓存需要独立窗口，原场景不能同时在其他窗口中打开')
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
    try:
        job.layer.update()
        if _session is not job or job.state != 'READY':
            raise Unsupported(job.reason or '原工程已变化')
        job.validate_source()
    except (ReferenceError, ValueError, RuntimeError) as error:
        invalidate(str(error))
        service()
        raise Unsupported(str(error)) from error
    try:
        with job.mutation():
            job.author_at_activation=(job.source.frame_current,job.source.frame_subframe)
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
    if job.preview_changed():
        invalidate('预览场景内的物体或集合已改变')
    elif job.visibility_changed():
        invalidate('原视图层可见对象、活动相机或图层状态已变化')
    elif _split_visibility_conflict(job.window.screen, job.layer, job.space):
        invalidate('同窗三维视口的局部可见对象不同，已回实时')
    else:
        return False
    _defer_service()
    return True


def active_frame(scene):
    job = _session
    frame = _current_frame(job, scene)
    if frame is None or _shading_changed(job) or _visibility_invalidated(job):
        return None
    if job.style_signature is not None and not job.mutating:
        from . import addon
        if job.style_signature[-1]!=addon._retry_source(getattr(job.source, addon.PROP)):
            invalidate('描边样式文档已变化，已回实时')
            _defer_service()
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
    if job is None or job.mutating or not _same(scene, job.preview):
        return
    if job.state != 'ACTIVE':
        if job.state == 'INVALID' and job.missed_time is not None:
            # Multiple seeks can arrive before the deferred teardown runs.
            job.missed_time = (scene.frame_current, scene.frame_subframe)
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


def line_changed(scene):
    job = _session
    if (job is not None and not job.mutating and _same(job.source, scene)
            and job.state in {'BUILDING','READY','ACTIVE'}
            and job.style_signature != job._line_signature()):
        invalidate('原工程描边设置已变化，已回实时')
        _defer_service()


def invalidate(reason='缓存已失效'):
    job = _session
    if job is not None and job.state != 'INVALID':
        job.state, job.reason = 'INVALID', str(reason)


def service():
    """Call from the owner's main loop, outside graph callbacks and drawing."""
    job = _session
    if job is not None and not job.mutating and job.state == 'READY':
        try:
            if time.perf_counter() >= job.next_ready_check:
                job.validate_source()
            if time.perf_counter() >= job.next_memory_check:
                job.check_host()
        except (ReferenceError, ValueError, RuntimeError) as error:
            invalidate(str(error))
    if job is not None and job.state == 'ACTIVE':
        try:
            if not _same(job.window.scene, job.preview):
                invalidate('已离开缓存播放场景')
            elif job.preview_changed():
                invalidate('预览场景内的物体或集合已改变')
            elif _split_visibility_conflict(job.window.screen, job.layer, job.space):
                invalidate('同窗三维视口的局部可见对象不同，已回实时')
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
        _last.update(state='INVALID' if job.state == 'INVALID' else 'IDLE', ready_frames=0, bytes=0,
                     mark_bytes=0, crossing_bytes=0, estimated_gpu_surface_bytes=0)
        recovery = job.dispose(restore_time)
        if recovery:
            _last.update(state='INVALID', reason=recovery)
    return dict(_last)


def status():
    return _session.snapshot() if _session is not None else dict(_last)
