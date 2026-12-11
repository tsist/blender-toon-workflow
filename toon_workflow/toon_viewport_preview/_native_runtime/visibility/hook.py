# SPDX-License-Identifier: GPL-3.0-or-later
"""Scope the prototype BVH and Vulkan renderer to an isolated draw process."""

from collections import OrderedDict
from contextlib import ExitStack, contextmanager
import ctypes as ct
from pathlib import Path
import re
from threading import Lock, RLock, get_ident
from time import perf_counter
from unittest.mock import patch

import numpy as np


class _Mesh(ct.Structure):
    _fields_ = [('vertices', ct.c_void_p), ('triangles', ct.c_void_p),
                ('vertex_count', ct.c_uint32), ('triangle_count', ct.c_uint32),
                ('face_offset', ct.c_uint32)]


class _Statistics(ct.Structure):
    _fields_ = [('gather_seconds', ct.c_double), ('tree_seconds', ct.c_double),
                ('cost_ratio', ct.c_double), ('retained_bytes', ct.c_uint64),
                ('node_count', ct.c_uint32), ('thread_count', ct.c_uint32), ('mode', ct.c_uint32)]


def _bind(dll, name, result, *arguments):
    target = getattr(dll, 'toon_outline_visibility_' + name)
    target.restype = result
    target.argtypes = arguments
    return target


class _Native:
    def __init__(self, dll, workers):
        if isinstance(dll, (Path, str)):
            dll = ct.CDLL(str(Path(dll).resolve(strict=True)))
        self.dll = dll
        self._create = _bind(dll, 'create', ct.c_void_p, ct.c_uint32)
        self._destroy = _bind(dll, 'destroy', None, ct.c_void_p)
        self._clear = _bind(dll, 'clear', None, ct.c_void_p)
        self._cancel = _bind(dll, 'cancel', None, ct.c_void_p)
        self._node_rows = _bind(dll, 'node_rows', ct.c_uint32, ct.c_uint32, ct.c_uint32)
        self._build = _bind(dll, 'build', ct.c_int, ct.c_void_p, ct.POINTER(_Mesh),
                            ct.c_uint32, ct.c_uint32, ct.c_void_p, ct.c_uint32,
                            ct.c_void_p, ct.c_uint32, ct.POINTER(_Statistics))
        if not 0 <= workers <= 256:
            raise ValueError('Visibility worker count is out of range')
        self._state = self._create(workers)
        if not self._state:
            raise MemoryError('Could not initialize native visibility workers')
        self._lock = RLock()
        self._state_guard = Lock()
        self._mesh_key = None
        self.receipts = []

    @staticmethod
    def _input(meshes):
        arrays = []
        descriptors = (_Mesh * len(meshes))()
        identity = []
        total = 0
        for i, mesh in enumerate(meshes):
            vertices = np.require(mesh.vertices, dtype=np.float32, requirements=('C', 'A'))
            source_faces = np.asarray(mesh.triangles)
            if source_faces.dtype != np.int32 and (source_faces.dtype.kind not in 'iu' or
                    (source_faces.size and (source_faces.min() < 0 or source_faces.max() >= 2**31))):
                raise ValueError('Visibility face connectivity must contain valid integer indices')
            triangles = np.require(source_faces, dtype=np.int32, requirements=('C', 'A'))
            offset = int(mesh.face_offset)
            if (vertices.ndim != 2 or vertices.shape[1] != 3 or
                    triangles.ndim != 2 or triangles.shape[1] != 3 or
                    len(vertices) >= 2**32 or offset < 0 or offset + len(triangles) > 2**24):
                raise ValueError('Native visibility needs valid triangle and vertex columns')
            total += len(triangles)
            if total >= 2**24:
                raise ValueError('Visibility triangles exceed exact GLSL index precision')
            descriptors[i] = _Mesh(vertices.ctypes.data, triangles.ctypes.data,
                                   len(vertices), len(triangles), offset)
            arrays.extend((vertices, triangles))
            identity.append((getattr(mesh, 'instance_key', None), getattr(mesh, 'name', None),
                             getattr(mesh, 'holdout', False), offset))
        return arrays, descriptors, tuple(identity), total

    def build_steps(self, meshes, leaf_size=8, *, refit_cache=None):
        if not 1 <= leaf_size <= 256:
            raise ValueError('Native visibility leaf size is out of range')
        yield dict(stage='visibility-native-submit')
        start = perf_counter()
        # Keep the borrowed arrays alive across the GIL-free DLL call.
        arrays, descriptors, mesh_key, total = self._input(meshes)
        if not total:
            self.clear()
            return np.empty((0, 4), np.float32), np.empty((0, 4), np.float32)
        node_rows = self._node_rows(total, leaf_size)
        if not node_rows:
            raise ValueError('Visibility nodes exceed exact GLSL index precision')
        nodes = np.empty((node_rows, 4), np.float32)
        triangles = np.empty((3 * total, 4), np.float32)
        stats = _Statistics()
        with self._lock:
            if not self._state:
                raise RuntimeError('Native visibility context has been closed')
            if mesh_key != self._mesh_key:
                self._clear(self._state)
                self._mesh_key = mesh_key
            native_start = perf_counter()
            status = self._build(self._state, descriptors, len(descriptors), leaf_size,
                                 nodes.ctypes.data, len(nodes), triangles.ctypes.data, len(triangles),
                                 ct.byref(stats))
            end = perf_counter()
            del arrays
            if status == -1:
                raise ValueError('Native visibility received invalid geometry or output extents')
            if status == -3:
                raise MemoryError('Native visibility could not allocate build storage')
            if status != 0:
                raise RuntimeError(f'Native visibility interrupted or failed ({status})')
            modes = ('median', 'refit', 'median_after_cost_guard')
            self.receipts.append(dict(
                mode=modes[stats.mode], seconds=end-start, input_seconds=native_start-start,
                native_seconds=end-native_start, gather_seconds=stats.gather_seconds,
                tree_seconds=stats.tree_seconds, nodes=stats.node_count, triangles=total,
                threads=stats.thread_count, retained_bytes=stats.retained_bytes,
                surface_cost_ratio=stats.cost_ratio if stats.mode and np.isfinite(stats.cost_ratio) else None))
            event = dict(stage='visibility-native-' + modes[stats.mode], **self.receipts[-1])
        yield event
        return nodes, triangles

    def clear(self):
        with self._lock:
            if self._state:
                self._clear(self._state)
                self._mesh_key = None

    def cancel(self):
        # The call can occur while another thread is inside build_steps.
        with self._state_guard:
            if self._state:
                self._cancel(self._state)

    def close(self):
        with self._lock, self._state_guard:
            if self._state:
                self._destroy(self._state)
                self._state = None
                self._mesh_key = None


def _primitive_box(source):
    original = '''vec3 a=first.xyz;
                vec3 e1=tableValue(triangleWorld,triangle*3+1).xyz-a;
                vec3 e2=tableValue(triangleWorld,triangle*3+2).xyz-a;'''
    replacement = '''vec3 a=first.xyz;
                vec3 b=tableValue(triangleWorld,triangle*3+1).xyz;
                vec3 c=tableValue(triangleWorld,triangle*3+2).xyz;
                vec3 e1=b-a;
                vec3 e2=c-a;'''
    hit = 'if(t>=0.0 && t<limit){'
    if source.count(original) != 1 or source.count(hit) != 1:
        raise ValueError('Frozen Vulkan primitive bounds anchors have changed')
    return source.replace(original, replacement).replace(
        hit, 'if(t>=0.0 && t<limit && boxHit(origin,direction,min(a,min(b,c)),max(a,max(b,c)),limit)){')


_EYE_BOUNDS = re.compile(r'^const vec3 managedEyeBounds(Min|Max)=vec3\(([^\n]+)\);$', re.M)


def _eye_shader_and_rows(eye, snapshot):
    source = eye._glsl(snapshot)
    values = {}

    def bounds(match):
        values[match[1]] = [float(x) for x in match[2].split(',')]
        row = int(match[1] == 'Max')
        return ('#define managedEyeBounds' + match[1] +
                f' managedEyeTriangleRow(managedEyeTriangleCount,{row}).xyz')

    source, matched = _EYE_BOUNDS.subn(bounds, source)
    if matched != 2 or set(values) != {'Min', 'Max'}:
        raise ValueError('Frozen managed-eye texture bounds anchors have changed')
    rows = eye._triangle_rows(snapshot)
    packed = np.zeros((len(rows) + 2, 4), np.float32)
    packed[:-2] = rows
    packed[-2:, :3] = [values['Min'], values['Max']]
    return source, packed


def _put(cache, key, value, limit):
    cache[key] = value
    if len(cache) > limit:
        cache.popitem(last=False)
    return value


class _GpuScope:
    def __init__(self):
        self.thread = get_ident()
        self.shaders = OrderedDict()
        self.renderers = OrderedDict()
        self.classes = OrderedDict()
        self.stats = dict(shader_builds=0, shader_hits=0, shader_seconds=0.,
                          renderer_builds=0, renderer_hits=0, renderer_seconds=0.)

    def close(self):
        self.renderers.clear()
        self.classes.clear()
        self.shaders.clear()


class Prototype:
    def __init__(self, dll, pencil, adapter, workers):
        self._native = _Native(dll, workers)
        self._scope = None
        self._drawing = pencil('drawing')
        self._visibility = pencil('visibility')
        self._median = pencil('median_visibility')
        self._eye = adapter('eye_overlay_lines') if adapter else None
        self._pixel = adapter('pixel_coverage') if adapter else None
        self._material = adapter('line_material_colors') if adapter else None
        self.receipts = self._native.receipts
        self.gpu_receipts = []

    def _active_scope(self):
        scope = self._scope
        return scope if scope is not None and scope.thread == get_ident() else None

    @property
    def gpu_counts(self):
        scope = self._active_scope()
        return dict(scope.stats) if scope else None

    @contextmanager
    def gpu_scope(self):
        """Use inside one RenderEngine callback with one current GPU context."""
        if self._scope is not None:
            raise RuntimeError('Only one prototype Vulkan context can own the draw cache')
        scope = self._scope = _GpuScope()
        try:
            yield scope
        finally:
            if self._active_scope() is not scope:
                raise RuntimeError('Destroy visibility resources on their owning drawing thread')
            self.gpu_receipts.append(dict(scope.stats))
            scope.close()
            self._scope = None

    def clear(self):
        self._native.clear()

    def cancel(self):
        self._native.cancel()

    def close(self):
        self._native.close()

    @contextmanager
    def hooks(self):
        drawing = self._drawing
        base_renderer = drawing.Renderer
        raw_shader = drawing._shader
        raw_init = base_renderer.__init__
        stable_bind = base_renderer.bind_geometry_steps
        stable_eye = self._eye.renderer if self._eye else None
        stable_pixel = self._pixel.renderer_class if self._pixel else None
        stable_material = self._material.renderer_class if self._material else None

        def shader(inputs, constants, vertex, fragment, interface=None, samplers=(),
                   depth_write=False, camera_block=False):
            scope = self._active_scope()
            if scope is None:
                return raw_shader(inputs, constants, vertex, fragment, interface,
                                  samplers, depth_write, camera_block)
            key = (tuple(inputs), tuple(constants), vertex, fragment, tuple(interface or ()),
                   tuple(samplers), depth_write, camera_block)
            if key in scope.shaders:
                scope.shaders.move_to_end(key)
                scope.stats['shader_hits'] += 1
                return scope.shaders[key]
            start = perf_counter()
            result = raw_shader(inputs, constants, vertex, fragment, interface,
                                samplers, depth_write, camera_block)
            scope.stats['shader_builds'] += 1
            scope.stats['shader_seconds'] += perf_counter() - start
            return _put(scope.shaders, key, result, 16)

        def new_renderer(cls, *args, **kwargs):
            scope = self._active_scope()
            if scope is None or args or kwargs:
                return object.__new__(cls)
            key = (cls, drawing.brush_engine.compact_raster_enabled())
            if key in scope.renderers:
                scope.renderers.move_to_end(key)
                scope.stats['renderer_hits'] += 1
                return scope.renderers[key]
            result = object.__new__(cls)
            result._toon_reuse_key = key
            return result

        def init_renderer(renderer, *args, **kwargs):
            scope = self._active_scope()
            key = getattr(renderer, '_toon_reuse_key', None)
            if scope is not None and key is not None and scope.renderers.get(key) is renderer:
                renderer._median_visibility = None
                return
            start = perf_counter()
            raw_init(renderer, *args, **kwargs)
            if scope is not None and key is not None:
                scope.stats['renderer_builds'] += 1
                scope.stats['renderer_seconds'] += perf_counter() - start
                if not getattr(type(renderer), '_toon_ephemeral_ink_uv', False):
                    _put(scope.renderers, key, renderer, 6)

        def bind_geometry(renderer, geometry):
            if self._active_scope() is None:
                return (yield from stable_bind(renderer, geometry))
            if renderer.geometry_owner is geometry:
                return
            tables = getattr(geometry, 'visibility_bvh', None)
            if tables is not None and tables is getattr(renderer.geometry_owner, 'visibility_bvh', None):
                renderer.geometry_owner = geometry
                return
            prefetch = getattr(renderer, '_median_visibility', None)
            if tables is None and prefetch is not None:
                tables = yield from prefetch.take_steps(geometry)
            if tables is None:
                tables = yield from self._native.build_steps(geometry.meshes)
            nodes, triangles = tables
            triangle_texture = renderer._alpha_texture(triangles)
            yield dict(stage='visibility-upload', table='triangles')
            node_texture = renderer._alpha_texture(nodes)
            yield dict(stage='visibility-upload', table='nodes')
            geometry.visibility_bvh = tables
            renderer.geometry_owner = geometry
            renderer.triangle_world = triangle_texture
            renderer.bvh_nodes = node_texture
            renderer.node_count = len(nodes) // 2

        def renderer_class(kind, base, factory, **options):
            scope = self._active_scope()
            if options.get('uv_runtime') is not None:
                result = factory(base, **options)
                result._toon_ephemeral_ink_uv = True
                return result
            if scope is None:
                return factory(base, **options)
            key = (kind, base)
            if key in scope.classes:
                scope.classes.move_to_end(key)
                return scope.classes[key]
            return _put(scope.classes, key, factory(base, **options), 12)

        def pixel(base):
            return renderer_class('pixel', base, stable_pixel)

        def material(base, *, uv_runtime=None):
            return renderer_class('ink', base, stable_material, uv_runtime=uv_runtime)

        def eye_renderer(snapshot, *, base_renderer=None):
            scope = self._active_scope()
            if scope is None:
                return stable_eye(snapshot, base_renderer=base_renderer)
            base = drawing.Renderer if base_renderer is None else base_renderer
            source, rows = _eye_shader_and_rows(self._eye, snapshot)
            key = ('eye', base, source)
            if key in scope.classes:
                scope.classes.move_to_end(key)
                eye_class = scope.classes[key]
            else:
                eye = self._eye

                class EyeRenderer(base):
                    def build_line_shader(self, inputs, constants, vertex, fragment, interface, samplers, **options):
                        marker = 'fragColor=vec4(rgb*alpha,alpha);'
                        if fragment.count(marker) != 1 or fragment.count('void main(){') != 1:
                            raise ValueError('Frozen managed-eye fragment anchors have changed')
                        fragment = fragment.replace('void main(){', source + '\nvoid main(){', 1)
                        fragment = fragment.replace(marker, 'if(depthRange.z<0.5){rgb=managedEye(rgb,point);}\n' + marker, 1)
                        return super().build_line_shader(inputs, constants, vertex, fragment, interface,
                                                         [*samplers, 'managedEyeTriangles'], **options)

                    def bind_line_samplers(self, shader):
                        super().bind_line_samplers(shader)
                        shader.uniform_sampler('managedEyeTriangles', self._toon_eye_texture)

                    def render_steps(self, geometry, matrix, projected, settings, width, height, scale, supports,
                                     *, world=None, layers=None, depth=None):
                        selected = eye._source_layers(layers, self._toon_eye_snapshot)
                        yield from super().render_steps(geometry, matrix, projected, settings, width, height, scale,
                                                        supports, world=world, layers=selected, depth=depth)

                eye_class = _put(scope.classes, key, EyeRenderer, 12)
            renderer = eye_class()
            renderer._toon_eye_snapshot = snapshot
            renderer._toon_eye_texture = renderer._alpha_texture(rows)
            return renderer

        with ExitStack() as patches:
            for module in (drawing, self._visibility, self._median):
                patches.enter_context(patch.object(module, 'build_bvh_steps', self._native.build_steps))
            patches.enter_context(patch.object(drawing, 'VISIBILITY_GLSL', _primitive_box(drawing.VISIBILITY_GLSL)))
            patches.enter_context(patch.object(drawing, '_shader', shader))
            patches.enter_context(patch.object(base_renderer, 'build_line_shader', staticmethod(shader)))
            patches.enter_context(patch.object(base_renderer, '__new__', staticmethod(new_renderer)))
            patches.enter_context(patch.object(base_renderer, '__init__', init_renderer))
            patches.enter_context(patch.object(base_renderer, 'bind_geometry_steps', bind_geometry))
            if self._eye:
                patches.enter_context(patch.object(self._eye, 'renderer', eye_renderer))
                patches.enter_context(patch.object(self._pixel, 'renderer_class', pixel))
                patches.enter_context(patch.object(self._material, 'renderer_class', material))
            yield self


@contextmanager
def installed(dll, pencil, adapter=None, *, workers=0):
    """Install CPU BVH/refit and optional scoped draw reuse on the loaded 57 backend."""
    prototype = Prototype(dll, pencil, adapter, workers)
    try:
        with prototype.hooks():
            yield prototype
    finally:
        prototype.close()
