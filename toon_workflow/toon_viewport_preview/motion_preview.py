# SPDX-License-Identifier: GPL-3.0-or-later
"""Draw current visible contours while the authored stroke pass refines.

Only the interaction pass uses this depth/identity buffer. Saved line layers,
brushes and camera exports continue to use the authored stroke pipeline.
"""
import gpu
import hashlib
from collections import OrderedDict
import numpy as np
from gpu_extras.batch import batch_for_shader

from . import holdout
from .drawing import _gpu_state


def _surface_shader():
    info = gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0, 'VEC3', 'position')
    info.push_constant('MAT4', 'transform')
    info.push_constant('VEC4', 'eyeDepth')
    info.push_constant('FLOAT', 'objectId')
    varying = gpu.types.GPUStageInterfaceInfo('toon_motion_surface')
    varying.smooth('FLOAT', 'distanceToEye')
    info.vertex_out(varying)
    info.fragment_out(0, 'VEC4', 'result')
    info.vertex_source("""
        void main() {
            vec4 point = vec4(position, 1.0);
            gl_Position = transform * point;
            distanceToEye = dot(eyeDepth, point);
        }
    """)
    info.fragment_source("""
        void main() { result = vec4(objectId, distanceToEye, 0.0, 1.0); }
    """)
    return gpu.shader.create_from_info(info)


def _contour_shader():
    info = gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0, 'VEC2', 'position')
    info.push_constant('VEC4', 'rect')
    info.push_constant('VEC4', 'ink')
    info.push_constant('VEC4', 'options')
    info.push_constant('VEC4', 'paper')
    info.sampler(0, 'FLOAT_2D', 'surfaces')
    info.fragment_out(0, 'VEC4', 'result')
    info.vertex_source("void main() { gl_Position = vec4(position, 0.0, 1.0); }")
    info.fragment_source("""
        vec2 surfaceAt(ivec2 point, ivec2 size) {
            return texelFetch(surfaces, clamp(point, ivec2(0), size - 1), 0).rg;
        }
        float depthStep(float a, float b) {
            // Reciprocal eye depth is affine on a projected planar triangle.
            return options.z > 0.5 ? (b - a) * (a / max(b, 1.e-6)) : b - a;
        }
        float edgeAt(vec2 center, ivec2 point, ivec2 offset, ivec2 size) {
            if (center.x == 0.0) return 0.0;
            vec2 n = surfaceAt(point + offset, size);
            if (n.x != center.x) {
                return float(n.x == 0.0 || n.y > center.y || (n.y == center.y && center.x < n.x));
            }
            vec2 before = surfaceAt(point - offset, size);
            vec2 after = surfaceAt(point + 2 * offset, size);
            float a = before.x == center.x ? abs(depthStep(center.y, before.y)) : 0.0;
            float b = after.x == n.x ? abs(depthStep(n.y, after.y)) : 0.0;
            float residual = depthStep(center.y, n.y) - 2.25 * max(a, b);
            float footprint = options.w * (options.z > 0.5 ? max(center.y, 1.e-6) : 1.0);
            return smoothstep(2.0, 5.0, residual / max(footprint, 1.e-8));
        }
        float coverAt(vec2 center, ivec2 point, int radius, ivec2 size) {
            float x = max(edgeAt(center, point, ivec2(radius, 0), size),
                          edgeAt(center, point, ivec2(-radius, 0), size));
            float y = max(edgeAt(center, point, ivec2(0, radius), size),
                          edgeAt(center, point, ivec2(0, -radius), size));
            return max(x, y);
        }
        void main() {
            ivec2 size = textureSize(surfaces, 0);
            vec2 local = gl_FragCoord.xy - rect.xy;
            ivec2 point = ivec2(floor(local * vec2(size) / rect.zw));
            vec2 center = surfaceAt(point, size);
            float radius = clamp(options.x * float(size.x) / rect.z, 0.0, 12.0);
            int at = max(1, int(floor(radius)));
            float cover = coverAt(center, point, at, size);
            if (radius > float(at) && cover < 1.0) {
                cover = max(cover, fract(radius) * coverAt(center, point, at + 1, size));
            }
            cover *= min(1.0, radius);
            float a = clamp(ink.a * cover, 0.0, 1.0);
            vec4 line = vec4(ink.rgb * a, a);
            vec4 bg = paper;
            if (options.y == 1.0) {
                float checker = mod(floor(local.x / 12.0) + floor(local.y / 12.0), 2.0);
                bg = vec4(vec3(mix(0.82, 0.94, checker)), 1.0);
            }
            result = line + vec4(bg.rgb * bg.a, bg.a) * (1.0 - a);
        }
    """)
    return gpu.shader.create_from_info(info)


def _mesh_batch(shader, mesh, previous):
    positions = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get('co', positions.ravel())
    mesh.calc_loop_triangles()
    indices = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
    if not len(indices):
        return None
    mesh.loop_triangles.foreach_get('vertices', indices.ravel())
    # A depsgraph revision can affect one bone while most objects stay static.
    # Equal counts do not prove equal topology for a modifier animation.
    stamp = hashlib.blake2b(digest_size=16)
    stamp.update(positions)
    stamp.update(indices)
    signature = (len(positions), len(indices), stamp.digest())
    if previous is not None and signature == previous[0]:
        return previous
    return signature, batch_for_shader(shader, 'TRIS', {'position': positions}, indices=indices)


class MotionPreview:
    def __init__(self):
        self.surface = _surface_shader()
        self.contour = _contour_shader()
        self.screen = batch_for_shader(self.contour, 'TRIS', {
            'position': [(-1, -1), (3, -1), (-1, 3)],
        })
        self.target_size = None
        self.framebuffer = self.surfaces = self.depth = None
        self.batches = {}
        self.replay_batches = OrderedDict()
        self.replay_bytes = 0
        self.scene_key = None
        self.surface_key = None
        self.frame_count = 0
        from .motion_marks import MotionMarks
        self.marks = MotionMarks()

    def _targets(self, width, height):
        if self.target_size == (width, height):
            return
        self.framebuffer = self.depth = self.surfaces = None
        self.surfaces = gpu.types.GPUTexture((width, height), format='RG32F')
        self.depth = gpu.types.GPUTexture((width, height), format='DEPTH_COMPONENT32F')
        self.framebuffer = gpu.types.GPUFrameBuffer(depth_slot=self.depth, color_slots=self.surfaces)
        self.target_size = (width, height)
        self.surface_key = None

    def _replay_batch(self, row):
        key = (row.data.as_pointer(), id(row.positions), id(row.triangles))
        cached = self.replay_batches.get(key)
        if cached is not None:
            self.replay_batches.move_to_end(key)
            return cached[0]
        if not len(row.triangles):
            return None
        batch = (key, batch_for_shader(self.surface, 'TRIS', {'position': row.positions}, indices=row.triangles))
        cost = row.positions.nbytes + row.triangles.nbytes
        limit = 384 * 1024 * 1024
        if cost <= limit:
            while self.replay_bytes + cost > limit:
                _, (_, released) = self.replay_batches.popitem(last=False)
                self.replay_bytes -= released
            self.replay_batches[key] = (batch, cost)
            self.replay_bytes += cost
        return batch

    def draw(self, context, members, epoch, settings, mode, background=None, *, plan=None,
             draw_marks=True, replay=None, defer_mark_rebuild=False):
        region, view = context.region, context.region_data
        width, height = region.width, region.height
        self._targets(width, height)
        graph = context.evaluated_depsgraph_get()
        source_key = (epoch, members, replay.number) if replay is not None else (epoch, members)
        masked_mode = holdout.viewport_enabled(context)
        view_key = (source_key, tuple(v for row in view.perspective_matrix for v in row), masked_mode)
        if self.surface_key != view_key:
            if self.scene_key != source_key:
                live = {}
                for pointer, data_pointer, name in members:
                    if replay is not None:
                        row = replay.surface_rows.get(pointer)
                        if row is not None:
                            batch = self._replay_batch(row)
                            if batch is not None:
                                live[pointer] = batch
                        continue
                    obj = context.view_layer.objects.get(name)
                    if obj is None:
                        continue
                    evaluated = obj.evaluated_get(graph)
                    mesh = evaluated.data
                    if mesh is None:
                        continue
                    batch = _mesh_batch(self.surface, mesh, self.batches.get(pointer))
                    if batch is not None:
                        live[pointer] = batch
                self.batches = live
                self.scene_key = source_key
            with _gpu_state(width, height), self.framebuffer.bind():
                gpu.state.viewport_set(0, 0, width, height)
                gpu.state.depth_test_set('LESS_EQUAL')
                gpu.state.depth_mask_set(True)
                gpu.state.blend_set('NONE')
                self.framebuffer.clear(color=(0, 0, 0, 0), depth=1.0)
                self.surface.bind()
                for i, (pointer, _, name) in enumerate(members, start=1):
                    batch = self.batches.get(pointer)
                    if batch is None:
                        continue
                    if replay is None:
                        obj = context.view_layer.objects.get(name)
                        world = obj.evaluated_get(graph).matrix_world
                        masked = masked_mode and holdout.masked(obj, context.view_layer)
                    else:
                        row = replay.surface_rows[pointer]
                        world = row.world
                        masked = masked_mode and row.holdout
                    self.surface.uniform_float('transform', view.perspective_matrix @ world)
                    self.surface.uniform_float('eyeDepth', -(view.view_matrix @ world)[2])
                    self.surface.uniform_float('objectId', 0.0 if masked else float(i))
                    batch[1].draw(self.surface)
            self.surface_key = view_key
            self.frame_count += 1
        viewport = gpu.state.viewport_get()
        blend, depth = gpu.state.blend_get(), gpu.state.depth_test_get()
        try:
            gpu.state.blend_set('ALPHA_PREMULT')
            gpu.state.depth_test_set('NONE')
            self.contour.bind()
            self.contour.uniform_sampler('surfaces', self.surfaces)
            self.contour.uniform_float('rect', viewport)
            color = settings.line_color
            alpha = settings.opacity * (color[3] if len(color) == 4 else 1.0)
            if settings.visibility == 'HIDDEN' or (settings.style_mode == 'BASIC' and not settings.silhouette):
                alpha = 0.
            if settings.style_mode == 'PRESET' and settings.groups and not any(g.enabled for g in settings.groups):
                alpha = 0.
            width_px = settings.line_width * (settings.width_multiplier if settings.style_mode == 'PRESET' else 1.0)
            self.contour.uniform_float('ink', (*color[:3], alpha))
            checker = mode == 'LINES' and not (background and background.get('enabled'))
            pixel_footprint = 2.0 / (height * max(1.e-8, abs(view.window_matrix[1][1])))
            self.contour.uniform_float('options', (width_px, float(checker), float(view.is_perspective), pixel_footprint))
            bg = (0, 0, 0, 0) if mode == 'OVERLAY' else (1, 1, 1, 1)
            if mode != 'OVERLAY' and background and background.get('enabled'):
                bg = background['rgba']
            self.contour.uniform_float('paper', bg)
            self.screen.draw(self.contour)
        finally:
            gpu.state.depth_test_set(depth)
            gpu.state.blend_set(blend)
        if draw_marks:
            # Preserve marks when the contour has no visible ink. Existing
            # current marks can still draw without building a replacement.
            defer_mark_rebuild = defer_mark_rebuild and alpha > 0. and width_px > 0.
            self.marks.draw(context, graph, members, source_key, settings, self.surfaces, viewport,
                            plan=plan, replay=replay, defer_rebuild=defer_mark_rebuild)
