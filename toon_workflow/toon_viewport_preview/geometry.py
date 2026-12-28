# SPDX-License-Identifier: GPL-3.0-or-later
"""Read evaluated geometry, classify real mesh edges, then clip/project in 2D.

No Blender datablocks are created or edited. Arrays own their data after capture.
This preview does not claim the exact backend's semantic or arithmetic contract.
"""
import sys
import time
import numpy as np

from ._mesh_topology import build_topology, smoothing_flags


_GRAZING_TOLERANCE = 4 * np.finfo(np.float32).eps


# Only the current Blender owner's evaluated viewport collections are eligible.
# No RNA pointer crosses a yield, worker boundary or subsequent depsgraph update.
from contextvars import ContextVar
from threading import current_thread, main_thread
import ctypes
import os
import struct


_live_columns = ContextVar('toon_live_columns', default=False)
# Public RNA element pointers in the pinned 02f0899d78e3 Windows build.
# Property names that require computed getters must never use this path.
_PACKED = frozenset({
    ('MeshLoopTriangle','loops',3,'<i4'), ('MeshEdge','vertices',2,'<i4'),
    ('IntAttributeValue','value',1,'<i4'), ('MeshPolygon','loop_start',1,'<i4'),
    ('MeshVertex','co',3,'<f4'), ('ReadOnlyInteger','value',1,'<i4'),
    ('FloatColorAttributeValue','color',4,'<f4'),
})
_layouts = {}
_pack_probes = {
    (width, kind): struct.Struct('=' + str(width*4) + ('i' if kind=='<i4' else 'f')).pack
    for _, _, width, kind in _PACKED if kind in {'<i4','<f4'}
}
_packed_policy = os.environ.get('TOON_VIEWPORT_PACKED_COLUMNS','1')


_compare_bytes=None


def _unchanged(addr, saved, length):
    """Compare only a verified, live owner-thread column. Never retain addr."""
    global _compare_bytes
    if not isinstance(saved,bytes) or len(saved)!=length:return False
    if _compare_bytes is None:
        try:
            # System32 only. PyDLL keeps the interpreter lock while reading
            # the source. No address or view of host storage leaves the call.
            compare=ctypes.PyDLL('ucrtbase.dll',winmode=0x800).memcmp
            compare.argtypes=(ctypes.c_void_p,ctypes.c_char_p,ctypes.c_size_t)
            compare.restype=ctypes.c_int
            _compare_bytes=compare
        except (AttributeError,OSError,TypeError):
            _compare_bytes=False
    return _compare_bytes is not False and _compare_bytes(addr,saved,length)==0


def _packed_copy(collection, name, width, dtype, *, raw=False, previous=None):
    """Copy known contiguous primitive columns into independently owned arrays.

    Confirm the exact host, type, byte stride and current RNA endpoints on
    each call, plus a full byte-for-byte RNA witness on first use of each
    layout. A mismatch disables only that layout. No Blender memory is written.
    """
    if (current_thread() is not main_thread() or sys.platform != 'win32'
            or _packed_policy not in {'1','witness'} or os.environ.get('TOON_VIEWPORT_MESH_ACCESS')=='0'
            or type(collection).__name__ != 'bpy_prop_collection'):
        return None
    count = len(collection)
    if count < 384 or count > 2**25:
        return None
    bpy = sys.modules.get('bpy')
    if bpy is None or bpy.app.build_hash != b'02f0899d78e3' or bpy.app.background:
        return None
    try:
        first = collection[0]
        kind = type(first).__name__
        key = (kind,name,width,np.dtype(dtype).str)
        if (key not in _PACKED or _layouts.get(key) is False
                or type(first) is not getattr(bpy.types, kind, None)):
            return None
        owner = first.id_data
        if not isinstance(owner,bpy.types.Mesh) or owner.is_editmode:
            return None
        stride = width * 4
        addr = first.as_pointer()
        if not addr or addr % 4:
            return None
        # Keep the four RNA wrappers only during this call. Verify their
        # ownership, stride, exact property bits and the live head again
        # after the getters, without constructing two tiny NumPy arrays.
        middle, length = (count//2)*stride, count*stride
        second, mid, last = collection[1], collection[count//2], collection[count-1]
        pack = _pack_probes.get((width, key[3]))
        if pack is None:return None
        if width == 1:
            expected = pack(getattr(first,name), getattr(second,name), getattr(mid,name), getattr(last,name))
        else:
            expected = pack(*getattr(first,name), *getattr(second,name), *getattr(mid,name), *getattr(last,name))
        if (len(collection)!=count or first.id_data!=owner or second.id_data!=owner
                or mid.id_data!=owner or last.id_data!=owner
                or first.as_pointer()!=addr or second.as_pointer()!=addr+stride
                or mid.as_pointer()!=addr+middle or last.as_pointer()!=addr+length-stride
                or collection[0].as_pointer()!=addr):
            return None
        # Synchronous owner-thread copy. The addresses stay local to this call.
        if (raw and previous is not None and _layouts.get(key) and _packed_policy=='1'
                and _unchanged(addr,previous,count*stride)):
            owned = previous
        else:
            owned = ctypes.string_at(addr, count*stride)
        if owned[:2*stride]+owned[middle:middle+stride]+owned[-stride:] != expected:
            _layouts[key] = False
            return None
        shape=(count,width) if width>1 else (count,)
        if key not in _layouts or _packed_policy == 'witness':
            ref = np.empty(shape,dtype=dtype)
            collection.foreach_get(name,ref.ravel())
            _layouts[key] = np.array_equal(np.frombuffer(owned,np.uint32),ref.ravel().view(np.uint32))
            return ref.tobytes() if raw else ref
        # The stamp can use the immutable snapshot itself. Other callers
        # may change their local columns and must receive writable arrays.
        return owned if raw else np.frombuffer(owned,dtype=dtype).reshape(shape).copy()
    except (AttributeError,ReferenceError,IndexError,TypeError,ValueError,OverflowError,OSError,struct.error):
        return None


def _viewport_arrays(source):
    """Enter only while the owner advances a real viewport capture."""
    try:
        while True:
            token = _live_columns.set(True)
            try:
                progress = next(source)
            except StopIteration as result:
                return result.value
            finally:
                _live_columns.reset(token)
            yield progress
    finally:
        source.close()


def _array(collection, name, width, dtype):
    if _live_columns.get():
        copied = _packed_copy(collection, name, width, dtype)
        if copied is not None:
            return copied
    value = np.empty(len(collection) * width, dtype=dtype)
    collection.foreach_get(name, value)
    return value.reshape((-1, width)) if width > 1 else value


# These aliases and missing-layer defaults match the RNA getters in the pinned
# Blender build for both evaluated viewport and render meshes.
_MESH_ATTRIBUTES = {
    'use_edge_sharp': ('sharp_edge', 'EDGE', 'BOOLEAN', False, False),
    'use_smooth': ('sharp_face', 'FACE', 'BOOLEAN', True, True),
    'material_index': ('material_index', 'FACE', 'INT', 0, False),
    'edge_index': ('.corner_edge', 'CORNER', 'INT', None, False),
    'vertex_index': ('.corner_vert', 'CORNER', 'INT', None, False),
}


def _use_native_attributes(graph):
    if getattr(graph, 'mode', None) not in ('RENDER', 'VIEWPORT'):
        return False
    app = getattr(sys.modules.get('bpy'), 'app', None)
    return getattr(app, 'build_hash', None) == b'02f0899d78e3'


def _scalar_array(mesh, collection, prop, dtype, native):
    if native:
        name, domain, kind, default, invert = _MESH_ATTRIBUTES[prop]
        attribute = mesh.attributes.get(name)
        count = len(collection)
        if attribute is None and default is not None:
            return np.full(count, default, dtype=dtype)
        if (attribute is not None and attribute.domain == domain and attribute.data_type == kind
                and len(attribute.data) == count):
            values = _array(attribute.data, 'value', 1, dtype)
            if invert:
                np.logical_not(values, out=values)
            return values
    return _array(collection, prop, 1, dtype)


def _uv_array(mesh, layer, native):
    if native:
        values = getattr(layer, 'uv', None)
        if values is not None and len(values) == len(mesh.loops):
            return _array(values, 'vector', 2, np.float32)
    return _array(layer.data, 'uv', 2, np.float32)


def standalone_sharp(sharp, selected_edges):
    """Preserve individually marked sharp edges, including very short ones.

    A run of generated smoothing edges still has to survive clipping and
    subpixel filtering as a connected stroke. Freestyle marks bypass that
    rule entirely. No assumption about an edge or vertex index is made.
    """
    result=np.zeros_like(sharp)
    if len(selected_edges):
        _,inverse,counts=np.unique(selected_edges.ravel(),return_inverse=True,return_counts=True)
        result[sharp]=(counts[inverse].reshape(-1,2)==1).all(axis=1)
    return result


class Mesh:
    def __init__(self, obj, graph, *, matrix_world=None, source_name=None,
                 instance_key=None, material_names=None,selector_context=None,selector_parent=None,material_blocks=None,
                 connectivity_cache=None,selector_object=None):
        evaluated = obj.evaluated_get(graph)
        self.holdout=False
        native = _use_native_attributes(graph)
        mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=graph)
        try:
            mesh.calc_loop_triangles()
            local = _array(mesh.vertices, 'co', 3, np.float32)
            world = np.asarray(evaluated.matrix_world if matrix_world is None
                               else matrix_world, dtype=np.float64)
            self.vertices = np.asarray(local @ world[:3, :3].T + world[:3, 3], dtype=np.float32)
            self.triangles = _array(mesh.loop_triangles, 'vertices', 3, np.int32)
            triangle_loops = _array(mesh.loop_triangles,'loops',3,np.int32)
            self.triangle_loops=triangle_loops
            self.triangle_polygons = _array(mesh.loop_triangles, 'polygon_index', 1, np.int32)
            self.edges = _array(mesh.edges, 'vertices', 2, np.int32)
            self.name = obj.name if source_name is None else source_name
            self.pointer = obj.as_pointer()
            self.instance_key = (None if instance_key is None
                                 else tuple(instance_key))
            # RNA polygon normal/center are float arrays. Read their native
            # float32 buffer, then widen before the original world arithmetic.
            normals = _array(mesh.polygons, 'normal', 3, np.float32).astype(np.float64)
            # A singular transform has no well-defined normal transform.
            if not np.isfinite(world).all() or not np.isfinite(self.vertices).all():
                raise ValueError('Non-finite evaluated transform or vertices: '+obj.name)
            try:
                normal_matrix = np.linalg.inv(world[:3, :3]).T
                self.normals = normals @ normal_matrix.T
                self.normal_policy='inverse_transpose'
            except np.linalg.LinAlgError:
                starts=_array(mesh.polygons,'loop_start',1,np.int32)
                totals=_array(mesh.polygons,'loop_total',1,np.int32)
                vertices=_scalar_array(mesh, mesh.loops, 'vertex_index', np.int32, native)
                points=self.vertices[vertices].astype(np.float64)
                following=np.arange(len(points))+1
                if len(starts):following[starts+totals-1]=starts
                self.normals=(np.add.reduceat(np.cross(points,points[following]),starts)
                              if len(starts) else np.empty((0,3)))
                self.normal_policy='world_polygon_area_for_singular'
            length = np.linalg.norm(self.normals, axis=1)
            self.normals /= np.maximum(length[:, None], np.finfo(np.float64).tiny)
            centers = _array(mesh.polygons, 'center', 3, np.float32).astype(np.float64)
            self.centers = centers @ world[:3, :3].T + world[:3, 3]
            loop_edges = _scalar_array(mesh, mesh.loops, 'edge_index', np.int32, native)
            self.loop_edge = loop_edges.copy()
            self.loop_vertex = _scalar_array(mesh, mesh.loops, 'vertex_index', np.int32, native)
            self.face_start = _array(mesh.polygons,'loop_start',1,np.int32)
            totals = _array(mesh.polygons, 'loop_total', 1, np.int32)
            topology_inputs = (self.edges, loop_edges, self.loop_vertex, self.face_start,
                               totals, self.triangles, triangle_loops, self.triangle_polygons)
            topology_counts = (len(local), len(self.edges), len(loop_edges), len(totals), len(self.triangles))
            topology_key = (self.name, self.instance_key)
            cached = connectivity_cache.get(topology_key, topology_counts, topology_inputs) if connectivity_cache is not None else None
            topology, loop_faces = cached if cached is not None else build_topology(*topology_inputs)
            self.__dict__.update(topology)
            real_edge_count = self.original_edge_count
            real_faces0 = self.faces0[:real_edge_count]
            real_faces1 = self.faces1[:real_edge_count]
            real_counts = self.counts[:real_edge_count]
            mark = mesh.attributes.get('freestyle_edge')
            if mark is not None:
                if mark.domain != 'EDGE' or mark.data_type != 'BOOLEAN':
                    raise ValueError('freestyle_edge requires a BOOLEAN EDGE attribute')
                self.marks = _array(mark.data, 'value', 1, np.bool_)
            else:
                self.marks = np.zeros(real_edge_count, dtype=np.bool_)
            material = _scalar_array(mesh, mesh.polygons, 'material_index', np.int32, native)
            self.face_material=material
            from .selector_capture import Context
            selectors=selector_context if selector_context is not None else Context()
            self.selector_meta=selectors.metadata(selector_object if selector_object is not None else obj,material_blocks if material_blocks is not None else
                [slot.material for slot in evaluated.material_slots],material,parent=selector_parent)
            self.material_names=(list(material_names) if material_names is not None else
                [slot.material.name if slot.material else '' for slot in obj.material_slots])
            from .material_arrays import assign_captured_materials
            assign_captured_materials(self, self.material_names, material)
            self.material_boundary = ((material[real_faces0] != material[real_faces1]) & (real_counts == 2)
                                      if len(material) else np.zeros(real_edge_count,dtype=np.bool_))
            dots = (np.einsum('ij,ij->i', self.normals[real_faces0], self.normals[real_faces1])
                    if len(self.normals) else np.ones(real_edge_count))
            self.normal_dot = np.clip(dots, -1.0, 1.0)
            self.layers=[]
            for attr in mesh.color_attributes:
                linear=_array(attr.data,'color',4,np.float32)
                if attr.data_type=='BYTE_COLOR':
                    srgb=_array(attr.data,'color_srgb',4,np.float32)
                    # Blender 5.3 RNA color vs color_srgb can differ by 1 float32 ULP (~6e-8) on byte alpha
                    srgb[:,3]=linear[:,3]
                else:
                    srgb=linear.copy()
                    rgb=srgb[:,:3]
                    srgb[:,:3]=np.where(rgb<=0.0031308,12.92*rgb,1.055*np.maximum(rgb,0)**(1/2.4)-0.055)
                self.layers.append(dict(name=attr.name,domain=attr.domain,
                    linear_rgba=linear,srgb_rgba=srgb))
            from .style import PreparedLayers
            self.layers=PreparedLayers(self.layers)
            self.uv_layers=[dict(name=layer.name,uv=_uv_array(mesh, layer, native)) for layer in mesh.uv_layers]
            sharp=_scalar_array(mesh, mesh.edges, 'use_edge_sharp', np.bool_, native)
            smooth=_scalar_array(mesh, mesh.polygons, 'use_smooth', np.bool_, native)
            self.explicit_sharp = standalone_sharp(sharp,self.edges[:real_edge_count][sharp])
            self.smoothing = smoothing_flags(sharp, smooth, loop_edges, loop_faces, real_counts)
            added = len(self.edges) - real_edge_count
            if added:
                for name in ('marks', 'smoothing', 'material_boundary'):
                    setattr(self, name, np.concatenate((getattr(self, name), np.zeros(added, bool))))
                self.normal_dot = np.concatenate((self.normal_dot, np.ones(added)))
            points = self.vertices[self.triangles].astype(np.float64)
            self.triangle_normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
            self.triangle_centers = points.mean(axis=1)
            self.depth_batch = None
            self.nonmanifold_count = int(np.count_nonzero(self.counts > 2))
        finally:
            evaluated.to_mesh_clear()
        if connectivity_cache is not None and cached is None:
            connectivity_cache.put(topology_key, topology_counts, topology_inputs, topology, loop_faces)

    def _view_value(self,name,view_matrix,perspective,compute,*options,borrow=False):
        cache=getattr(self,'_view_inputs',None)
        if cache is None:
            return compute(view_matrix,perspective,*options)
        key=(name,bool(perspective),options,np.asarray(view_matrix,np.float64).tobytes())
        value=cache.get(key)
        if value is None:
            value=compute(view_matrix,perspective,*options)
            value.flags.writeable=False
            cache[key]=value
        return value if borrow else value.copy()

    def _detached_route(self,view,perspective):
        """Read-only rows for two consumers of the same private live frame."""
        silhouette=self._view_value('silhouettes',view,perspective,self._silhouettes,False,borrow=True)
        kinds=self._view_value('categories',view,perspective,self._categories,borrow=True)
        if len(self.normals):
            facing=self._view_value('facing',view,perspective,self._facing,borrow=True)
        else:
            facing=np.empty(0,np.bool_)
            facing.flags.writeable=False
        return silhouette,kinds,facing

    def silhouettes(self,view_matrix,perspective,*,exclude_orthographic_grazing=False):
        return self._view_value('silhouettes',view_matrix,perspective,self._silhouettes,
                                bool(exclude_orthographic_grazing))

    def _silhouettes(self,view_matrix,perspective,exclude_orthographic_grazing):
        if not len(self.triangles):return np.zeros(len(self.edges),bool)
        inv=np.linalg.inv(np.asarray(view_matrix,np.float64))
        if perspective:
            facing=np.einsum('ij,ij->i',self.triangle_normals,inv[:3,3]-self.triangle_centers)>=0
        else:
            axis=inv[:3,2]
            dots=self.triangle_normals@axis
            if exclude_orthographic_grazing:
                # At an axial view a grazing side projects to zero area.
                # Choose its near rim, where it meets the true front face.
                tolerance=_GRAZING_TOLERANCE*np.linalg.norm(axis)*np.linalg.norm(self.triangle_normals,axis=1)
                facing=dots>tolerance
            else:
                facing=dots>=0
        a,b=self.triangle_supports.T
        selected=(self.triangle_edge_count==2)&(facing[np.maximum(a,0)]!=facing[np.maximum(b,0)])
        for edge,triangles in self.extra_triangles:
            selected[edge]=bool(np.any(facing[triangles]) and not np.all(facing[triangles]))
        return selected

    def facing(self,view_matrix,perspective):
        return self._view_value('facing',view_matrix,perspective,self._facing)

    def _facing(self,view_matrix,perspective):
        inv=np.linalg.inv(np.asarray(view_matrix,dtype=np.float64))
        return (np.einsum('ij,ij->i',self.normals,inv[:3,3]-self.centers)>=0.0 if perspective
                else self.normals@inv[:3,2]>=0.0)

    def categories(self,view_matrix,perspective):
        return self._view_value('categories',view_matrix,perspective,self._categories)

    def _categories(self,view_matrix,perspective):
        """Return one autonomous source kind per real edge; no native credit."""
        kind=np.zeros(len(self.edges),np.int8)
        kind[self.smoothing]=3
        kind[self.counts<=1]=2
        kind[self.silhouettes(view_matrix,perspective)]=1
        kind[self.marks]=4
        return kind

    def selected_indices(self, view_matrix, perspective, settings):
        if self.holdout:return np.empty(0,np.int64)
        if not len(self.normals):
            keep = np.full(len(self.edges),settings.open_edges,dtype=np.bool_)
            if settings.marked_edges:
                keep |= self.marks
            if getattr(settings, 'wireframe_edges', False):
                keep[:self.original_edge_count] |= True
            return np.flatnonzero(keep)
        facing=self.facing(view_matrix,perspective)
        f0, f1 = facing[self.faces0], facing[self.faces1]
        manifold = self.counts == 2
        keep = np.zeros(len(self.edges), dtype=np.bool_)
        if settings.silhouette:
            keep |= self.silhouettes(view_matrix,perspective,
                exclude_orthographic_grazing=getattr(settings,'style_mode','BASIC')=='BASIC')
        if settings.open_edges:
            keep |= self.counts == 1
        if settings.marked_edges:
            keep |= self.marks
        if settings.crease_edges:
            keep |= manifold & (f0 | f1) & (self.normal_dot < np.cos(np.deg2rad(settings.crease_angle)))
        if settings.material_edges:
            keep |= self.material_boundary & (f0 | f1)
        if settings.open_edges:
            keep |= self.counts == 0
        if getattr(settings, 'wireframe_edges', False):
            keep[:self.original_edge_count] |= True
        return np.flatnonzero(keep)

    def selected_edges(self, view_matrix, perspective, settings):
        return self.vertices[self.edges[self.selected_indices(view_matrix,perspective,settings)]]


class Geometry:
    # The sequence job lends this runtime handle to each RENDER capture. The
    # ordinary attribute dictionary is the mesh snapshot exported by v1 tools.
    __slots__ = ('object_incidence_cache', 'visibility_refit_cache', '__dict__', '__weakref__')

    def __init__(self, context, *, connectivity_cache=None):
        job=self.capture_steps(context, connectivity_cache=connectivity_cache)
        while True:
            try:next(job)
            except StopIteration as done:
                self.__dict__.update(done.value.__dict__);break

    @classmethod
    def capture_steps(cls,context,*,connectivity_cache=None,viewport_holdout_members=None,on_mesh_ready=None):
        from . import playback_cache
        result=cls.__new__(cls);result.meshes=[];result.capture_seconds=0.
        graph=context.evaluated_depsgraph_get()
        replay=playback_cache.active_frame(context.scene)
        result.reference_points=(replay.overlay['points'] if replay is not None and replay.overlay is not None else
            {obj.name:np.array(obj.evaluated_get(graph).matrix_world.translation,np.float64) for obj in context.view_layer.objects})
        objects=tuple(obj for obj in context.view_layer.objects if obj.type=='MESH'
            and obj.visible_get(view_layer=context.view_layer,viewport=context.space_data))
        names=tuple(replay.surface_rows[obj.as_pointer()].source.name if replay is not None else obj.name for obj in objects)
        result.object_identity=tuple(obj.as_pointer() for obj in objects)
        offset=1
        from .selector_capture import Context
        selector_context=Context()
        from . import holdout
        # A staged viewport job uses the same effective mask as its owner key,
        # including an empty tuple. Independent captures read the current mode.
        frozen_holdout = None if viewport_holdout_members is None else frozenset(viewport_holdout_members)
        use_holdout = frozen_holdout is None and holdout.viewport_enabled(context)
        def capture_object(obj):
            pointer = obj.as_pointer()
            surface=replay.surface_rows[pointer] if replay is not None else None
            return Mesh(obj,context.evaluated_depsgraph_get(),selector_context=selector_context,connectivity_cache=connectivity_cache,
                     selector_object=surface.source if surface else None,source_name=surface.source.name if surface else None,
                     material_blocks=surface.materials if surface else None,
                     material_names=tuple(mat.name if mat else '' for mat in surface.materials) if surface else None)

        for obj in objects:
            started=time.perf_counter()
            # No evaluated Mesh or depsgraph survives a yield. The owner checks
            # scene/layer/membership/epoch/holdout before each resume.
            pointer=obj.as_pointer()
            surface=replay.surface_rows[pointer] if replay is not None else None
            row=capture_object(obj)
            if frozen_holdout is None:
                row.holdout = bool(use_holdout and (surface.holdout if surface else
                                                     holdout.masked(obj, context.view_layer)))
            else:
                row.holdout = pointer in frozen_holdout
            row.face_offset=offset;offset+=len(row.triangles)
            if offset>=2**24:raise ValueError('Preview polygon identity exceeds exact float32 integer range')
            result.meshes.append(row);result.capture_seconds+=time.perf_counter()-started
            if on_mesh_ready is not None:
                on_mesh_ready(row, len(result.meshes) - 1)
            yield dict(stage='geometry',meshes_done=len(result.meshes),meshes_total=len(names))
        owner=getattr(on_mesh_ready,'__self__',None)
        finish_rows=getattr(owner,'finish_rows',None)
        if finish_rows is not None:
            yield from finish_rows(result.meshes,objects,capture_object)
        result.names=names
        result.holdout_signature=tuple(row.holdout for row in result.meshes)
        result.triangle_count=sum(len(row.triangles) for row in result.meshes)
        result.nonmanifold_count=sum(row.nonmanifold_count for row in result.meshes)
        return result

    def matches(self, context):
        from . import holdout, playback_cache
        objects=tuple(obj for obj in context.view_layer.objects
            if obj.type=='MESH' and obj.visible_get(view_layer=context.view_layer,viewport=context.space_data))
        replay = playback_cache.active_frame(context.scene)
        surfaces = [replay.surface_rows.get(obj.as_pointer()) if replay else None for obj in objects]
        use_holdout = holdout.viewport_enabled(context)
        return (self.names == tuple(row.source.name if row else obj.name for obj, row in zip(objects, surfaces))
                and getattr(self,'holdout_signature',None)==tuple(bool(use_holdout and
                    (row.holdout if row else holdout.masked(obj,context.view_layer))) for obj,row in zip(objects,surfaces))
                and getattr(self,'object_identity',None)==tuple(obj.as_pointer() for obj in objects))

    def segments(self, view_matrix, perspective, settings):
        rows = [row.selected_edges(view_matrix, perspective, settings) for row in self.meshes]
        return np.concatenate(rows) if rows else np.empty((0, 2, 3), dtype=np.float32)

    def segment_records(self, view_matrix, perspective, settings, *, authored=None):
        rows=[];supports=[]
        for row in self.meshes:
            ids=row.selected_indices(view_matrix,perspective,settings)
            if authored is not None:
                pen = np.zeros(len(ids),bool)
                if settings.marked_edges:
                    pen |= row.marks[ids]
                if settings.open_edges:
                    pen |= row.counts[ids]==0
                if getattr(settings,'wireframe_edges',False):
                    pen |= ids < row.original_edge_count
                authored.append(pen)
            rows.append(row.vertices[row.edges[ids]])
            tags=np.where(row.triangle_supports[ids]>=0,row.triangle_supports[ids]+row.face_offset,0)
            supports.append(tags.astype(np.float32))
        return ((np.concatenate(rows),np.concatenate(supports)) if rows else
                (np.empty((0,2,3),np.float32),np.empty((0,2),np.float32)))


def project_segments(segments, matrix, width, height, *, with_parameters=False,padding=0.):
    """Homogeneous clip against all six planes, including crossing the near plane."""
    if not len(segments):
        empty=np.empty((0, 2, 3), dtype=np.float32)
        return (empty,np.empty(0,np.int64),np.empty((0,2))) if with_parameters else empty
    points = np.concatenate((segments.astype(np.float64), np.ones((*segments.shape[:2], 1))), axis=2)
    clip = points @ np.asarray(matrix, dtype=np.float64).T
    start, delta = clip[:, 0], clip[:, 1] - clip[:, 0]
    lower, upper = np.zeros(len(start)), np.ones(len(start))
    alive = np.isfinite(clip).all(axis=(1, 2))
    for axis in range(3):
        for sign in (-1, 1):
            extent=1.+2.*padding/(width if axis==0 else height) if axis<2 else 1.
            a = start[:, 3]*extent + sign * start[:, axis]
            d = delta[:, 3]*extent + sign * delta[:, axis]
            parallel = d == 0.0
            alive &= ~(parallel & (a < 0.0))
            bound = np.divide(-a, d, out=np.zeros_like(a), where=~parallel)
            lower = np.where(d > 0.0, np.maximum(lower, bound), lower)
            upper = np.where(d < 0.0, np.minimum(upper, bound), upper)
    alive &= upper >= lower
    first = start[alive] + delta[alive] * lower[alive, None]
    last = start[alive] + delta[alive] * upper[alive, None]
    valid = (first[:, 3] > 0.0) & (last[:, 3] > 0.0)
    result = np.stack((first[valid, :3] / first[valid, 3, None],
                       last[valid, :3] / last[valid, 3, None]), axis=1)
    result[:, :, :2] = (result[:, :, :2] + 1.0) * np.array([width, height]) * 0.5
    result=result.astype(np.float32)
    if with_parameters:
        indices=np.flatnonzero(alive)[valid]
        return result,indices,np.stack((lower[indices],upper[indices]),axis=1)
    return result
