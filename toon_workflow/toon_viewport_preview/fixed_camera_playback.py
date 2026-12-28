# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional fixed-view replay of actual native author viewport pixels."""

from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import current_thread, main_thread
from time import monotonic
import traceback

import bpy
from bpy.app.handlers import persistent
from bpy.props import IntProperty
import gpu
from gpu_extras.batch import batch_for_shader
import numpy as np

from . import _playback_memory, _playback_source_guard, playback_cache, viewport_scope


_MIB = 1024**2
_MAX_BYTES = 256 * _MIB
_GPU_RESERVE_MIB = 1024
_SINGLE_VIEW_REASON = '固定机位要求此窗口只有一个三维视口，也可使用 Mesh 回放'
_LINKED_WINDOW_REASON = '固定机位需要独立主窗口，联动子窗可使用 Mesh 回放'
_session = None
_last = {'state': 'IDLE'}
_draw_handle = None
_inside_tick = False
_registered = []
_callbacks = []
_pending_restores = {}
_SESSION_ERRORS = (AttributeError, TypeError, ValueError, RuntimeError, ReferenceError, OSError, MemoryError)
_EXIT_ON_PRESS = ('ESC', 'Z', 'LEFTMOUSE', 'MIDDLEMOUSE', 'RIGHTMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE',
                  'G', 'R', 'S', 'TAB', 'X', 'DEL', 'H', 'F3', 'A',
                  'NUMPAD_0', 'NUMPAD_1', 'NUMPAD_2', 'NUMPAD_3', 'NUMPAD_4', 'NUMPAD_5',
                  'NUMPAD_6', 'NUMPAD_7', 'NUMPAD_8', 'NUMPAD_9', 'NUMPAD_PLUS', 'NUMPAD_MINUS')
_EXIT_ON_GESTURE = ('TRACKPADPAN', 'TRACKPADZOOM', 'MOUSESMARTZOOM')


def _ptr(value):
    return value.as_pointer() if value is not None else 0


def _owner(context):
    return tuple(map(_ptr, (context.window, context.screen, context.area, context.space_data)))


def _layout_issue(window, window_manager):
    # Blender switches scenes for a parent and all its linked child windows.
    if window.parent is not None or any(other.parent == window for other in window_manager.windows):
        return _LINKED_WINDOW_REASON
    if window.screen is None or sum(area.type == 'VIEW_3D' for area in window.screen.areas) != 1:
        return _SINGLE_VIEW_REASON
    return None


def _shared_author(window, window_manager, source):
    return any(other != window and other.scene == source for other in window_manager.windows)


def _matrix(value):
    return tuple(component for row in value for component in row)


def _geometry(space, region):
    view = space.region_3d
    return (_ptr(region), region.width, region.height, bpy.context.preferences.system.dpi,
            view.view_perspective, _matrix(view.view_matrix), _matrix(view.window_matrix),
            space.clip_start, space.clip_end)


_UI_FIELDS = {'TOOLS': 'show_region_toolbar', 'UI': 'show_region_ui', 'HEADER': 'show_region_header',
              'TOOL_HEADER': 'show_region_tool_header', 'ASSET_SHELF': 'show_region_asset_shelf',
              'ASSET_SHELF_HEADER': 'show_region_asset_shelf', 'HUD': 'show_region_hud'}


_UI_ATTRIBUTES = tuple(dict.fromkeys(_UI_FIELDS.values()))


def _ui_state(space):
    prefs = bpy.context.preferences
    return (prefs.system.use_region_overlap, prefs.apps.show_regions_visibility_toggle,
            *(getattr(space, field, None) for field in _UI_ATTRIBUTES))


def _covering_regions(area, region):
    for panel in area.regions:
        if panel == region or min(panel.width, panel.height) < 3:
            continue
        width = min(region.x + region.width, panel.x + panel.width) - max(region.x, panel.x)
        height = min(region.y + region.height, panel.y + panel.height) - max(region.y, panel.y)
        if min(width, height) > 2:
            yield panel.type


def _display(space, scene):
    shading = space.shading
    color = scene.view_settings
    return (shading.type, shading.use_scene_lights, shading.use_scene_world,
            shading.use_scene_lights_render, shading.use_scene_world_render, shading.studio_light,
            shading.studiolight_rotate_z, shading.studiolight_intensity,
            shading.background_type, tuple(shading.background_color), shading.use_compositor,
            scene.render.engine, scene.render.film_transparent, _ptr(scene.world), _ptr(scene.camera),
            scene.display_settings.display_device, color.view_transform, color.look, color.exposure, color.gamma)


def _line_options(scene, screen, area, space):
    from . import addon
    settings = getattr(scene, addon.PROP)
    return (settings.enabled, viewport_scope.enabled(screen, area, space), settings.display_mode,
            addon._style_signature(settings), _ptr(settings.preset_text), addon._retry_source(settings))


def _mesh_active():
    return playback_cache.status()['state'] in {'BUILDING', 'READY', 'ACTIVE'}


def _frame(scene):
    return int(scene.frame_current), float(scene.frame_subframe)


def _host_minimum(total, size):
    # Fixed-view playback spools images one at a time; it never clones author meshes.
    # Preserve the measured workstation reserve plus readback, float upload and staging.
    reserve = min(_playback_memory.author_reserve(total), 2816 * _MIB)
    rgba_bytes = size[0] * size[1] * 4
    return reserve + max(64 * _MIB, 10 * rgba_bytes)


def _display_to_overlay_codes():
    # Blender 5.3 samples the sRGB overlay attachment as linear, then encodes
    # opaque overlays with a 1/2.2 power in gpu_shader_display_transform_frag.
    # The input file already contains the final window bytes in bottom-up order.
    window = np.arange(256, dtype=np.float64) / 255
    linear = window ** 2.2
    srgb = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)
    return (np.rint(255 * srgb) / 255).astype(np.float32)


_OVERLAY_UPLOAD = _display_to_overlay_codes()


def owned():
    return _session is not None


def status():
    job = _session
    return dict(_last) if job is None else dict(state=job.state, first=job.frames.start,
        last=job.frames.stop-1, captured=len(job.files), loaded=len(job.textures), total=len(job.frames),
        reason=job.reason, bytes=job.bytes, current=job.current)


class _GPUHeadroom:
    """Use an asynchronous NVIDIA host reading on this Windows prototype."""

    def __init__(self):
        self.command = shutil.which('nvidia-smi')
        if self.command is None or 'NVIDIA' not in gpu.platform.vendor_get().upper():
            raise ValueError('当前固定机位回放需要可读取的 NVIDIA 显存余量')
        self.process = None
        self.free = None
        self.updated = 0.
        self.launched = 0.
        self.resident_at_launch = self.resident_at_sample = 0

    def sample(self, now, resident_bytes):
        if self.process is not None:
            if self.process.poll() is None:
                if now - self.launched > 3.:
                    raise RuntimeError('显存余量检测超时')
                return self.free
            text, _ = self.process.communicate()
            status = self.process.returncode
            self.process = None
            rows = text.split()
            if status or not rows or not all(row.isdecimal() for row in rows):
                raise RuntimeError('无法核对显存余量')
            self.free, self.updated = min(map(int, rows)), now
            self.resident_at_sample = self.resident_at_launch
        if now - self.updated > 2.:
            self.process = subprocess.Popen([self.command, '--query-gpu=memory.free',
                '--format=csv,noheader,nounits'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            self.launched = now
            self.resident_at_launch = resident_bytes
        return self.free

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
            self.process.communicate()
            self.process = None


def _dependencies(layer, scene, structure=None):
    pending = [scene, scene.world, scene.camera, getattr(scene, 'compositing_node_group', None)]
    for obj in layer.objects:
        pending.extend((obj, obj.data, getattr(obj.data, 'shape_keys', None)))
        pending.extend(slot.material for slot in obj.material_slots)
        if structure is not None:
            structure.append(tuple((_ptr(mod), mod.type, _playback_source_guard._fields(mod))
                                   for mod in obj.modifiers))
    watched, properties = set(), []
    while pending:
        item = pending.pop()
        if item is None or _ptr(item) in watched:
            continue
        watched.add(_ptr(item))
        if isinstance(item, bpy.types.Material):
            fields = playback_cache._MATERIAL_FIELDS
        elif isinstance(item, bpy.types.Light):
            fields = playback_cache._LIGHT_FIELDS
        elif isinstance(item, bpy.types.World):
            fields = playback_cache._WORLD_FIELDS
        else:
            fields = ()
        properties.extend((item, field) for field in fields if hasattr(item, field))
        keys = getattr(item, 'animation_data', None)
        if keys is not None:
            pending.append(keys.action)
        pending.append(getattr(item, 'node_tree', None))
        if structure is not None and hasattr(item, 'links'):
            structure.append(tuple((_ptr(link.from_socket), _ptr(link.to_socket), link.is_muted)
                                   for link in item.links))
        for node in getattr(item, 'nodes', ()):
            pending.extend((getattr(node, 'node_tree', None), getattr(node, 'image', None)))
            properties.append((node, 'mute'))
            # Value/RGB constants are authored on output sockets.
            for socket in (*node.inputs, *node.outputs):
                if hasattr(socket, 'default_value'):
                    value = socket.default_value
                    if isinstance(value, (int, float, bool, str)) or hasattr(value, '__iter__'):
                        properties.append((socket, 'default_value'))
    return watched, tuple(properties)


class _Session:
    def __init__(self, context, frames):
        self.window = context.window
        self.screen = context.screen
        self.area = context.area
        self.region = next(region for region in self.area.regions if region.type == 'WINDOW')
        self.region_id = _ptr(self.region)
        self.space = context.space_data
        self.owner = _owner(context)
        self.source, self.layer = context.scene, context.view_layer
        self.filepath = bpy.data.filepath
        self.frames = frames
        self.source_time = _frame(self.source)
        self.size = self.region.width, self.region.height
        self.bytes = self.size[0] * self.size[1] * 4 * len(frames)
        if min(self.size) <= 0 or self.bytes > _MAX_BYTES:
            raise ValueError('固定机位画面超出 256 MiB 上限，请缩短帧段')
        self.headroom = _GPUHeadroom()
        self.temp = tempfile.TemporaryDirectory(prefix='toon-fixed-view-')
        if shutil.disk_usage(self.temp.name).free < self.bytes + 32 * _MIB:
            raise ValueError('固定机位临时磁盘空间不足')
        self.saved_display = (self.space.shading.type, self.space.overlay.show_overlays, self.space.show_gizmo)
        self.source_ui = _ui_state(self.space)
        self.capture_ui = {}
        self.capture_ui_state = None
        self.waiting_for_layout = True
        self.expected_view = _geometry(self.space, self.region)
        self.expected_display = _display(self.space, self.source)
        self.expected_proxy_display = None
        self.line_options = _line_options(self.source, self.screen, self.area, self.space)
        self.line_enabled = all(self.line_options[:2])
        self.watched, self.properties = _dependencies(self.layer, self.source)
        self.initial_author = self.sampled_author = self.author_state()
        self.next_author_check = 0.
        self.phase_deadline = monotonic() + 12.
        self.state, self.reason = 'BUILDING', None
        self.pending, self.line_drawn, self.current = None, None, None
        self.native_draw_ready = False
        self.draw_serial = 0
        self.capture_token = None
        self.mutating = False
        self.files, self.textures = {}, {}
        self.preview = self.preview_camera = self.preview_camera_data = None
        self.shader = self.quad = None
        self.exit_keymap = None
        self.exit_items = []
        self.author_restored = False
        self.requested_time = None
        self.restore_frame = None
        self.restore_view_layer = False
        self.restore_shading = None
        self.restore_time_done = False
        self.missed_preview_frame = None
        self.restored_display_fields = set()

    def author_state(self):
        # Take snapshots at a single evaluated time. Comparing all captured
        # poses to frame one would reject legitimate animation and drivers.
        structure = []
        watched, properties = _dependencies(self.layer, self.source, structure)
        return (_playback_source_guard.signature(self.layer), tuple(structure),
                playback_cache._author_visibility(self.source, self.layer, self.space),
                watched, tuple((_ptr(block), name) for block, name in properties),
                playback_cache._shared_values(properties),
                _line_options(self.source, self.screen, self.area, self.space))

    def check_author(self):
        if self.author_state() != self.sampled_author:
            raise RuntimeError('作者场景、材质或描边已变化')

    def check_owner(self):
        wm = bpy.context.window_manager
        if self.preview is None:
            if self.window.scene != self.source or self.window.view_layer != self.layer:
                raise RuntimeError('已离开作者场景或切换了视图层')
            if _shared_author(self.window, wm, self.source):
                raise RuntimeError('另一窗口正在使用同一作者场景')
        elif (self.window.scene != self.preview or self.window.view_layer != self.preview.view_layers[0]
              or _shared_author(self.window, wm, self.preview)
              or _shared_author(self.window, wm, self.source)
              or _frame(self.source) != self.source_time):
            raise RuntimeError('固定机位的预览场景、窗口或视图层已变化')
        elif self.preview_changed():
            raise RuntimeError('固定机位预览场景内容已改变')

    def preview_changed(self):
        root = self.preview.collection
        camera = self.preview_camera
        return (bool(len(root.children)) or len(root.objects) != int(camera is not None)
                or self.preview.camera != camera
                or (camera is not None and (root.objects[0] != camera or camera.data != self.preview_camera_data)))

    def live_window(self):
        wm = bpy.context.window_manager
        return next((window for window in wm.windows if _ptr(window) == self.owner[0]), None) if wm else None

    def owns_area(self):
        window = self.live_window()
        return (window is not None and _ptr(window.screen) == self.owner[1]
                and any(_ptr(area) == self.owner[2] and _ptr(area.spaces.active) == self.owner[3]
                        and any(_ptr(region) == self.region_id for region in area.regions)
                        for area in window.screen.areas))

    @contextmanager
    def mutation(self):
        self.mutating = True
        try:
            yield
        finally:
            self.mutating = False

    def update_local_settings(self, *, restore=False, selected_shading=None):
        if self.owns_area():
            with bpy.context.temp_override(window=self.window, area=self.area, region=self.region):
                if restore:
                    self.restore_local_display(self.space, selected_shading)
                else:
                    self.space.overlay.show_overlays = False
                    self.space.show_gizmo = False
                    if self.state == 'BUILDING':
                        for kind in tuple(_covering_regions(self.area, self.region)):
                            field = _UI_FIELDS.get(kind)
                            if field and getattr(self.space, field, False):
                                self.capture_ui[field] = True
                                setattr(self.space, field, False)
                        # Blender applies region visibility after this operator returns.
                        self.capture_ui_state = self.source_ui[:2] + tuple(
                            False if field in self.capture_ui else original
                            for field, original in zip(_UI_ATTRIBUTES, self.source_ui[2:]))

    def canvas_valid(self):
        return _geometry(self.space, self.region) == self.expected_view

    def check_resources(self, now):
        total, available = _playback_memory.physical_memory()
        if available is None or available < _host_minimum(total, self.size):
            raise RuntimeError('可用主机内存不足，已恢复实时')
        resident = len(self.textures) * self.size[0] * self.size[1] * 4
        free = self.headroom.sample(now, resident)
        # The asynchronous sample already excludes textures resident before its query.
        outstanding = self.bytes - self.headroom.resident_at_sample
        if free is not None and free * _MIB < _GPU_RESERVE_MIB * _MIB + outstanding:
            raise RuntimeError('可用显存不足，已恢复实时')
        return free is not None

    def record(self, context):
        self.draw_serial += 1
        self.capture_token = None
        if bpy.app.is_job_running('SHADER_COMPILATION'):
            self.native_draw_ready = False
            self.line_drawn = None
            return
        if not self.native_draw_ready:
            self.native_draw_ready = True
            self.line_drawn = None
            self.area.tag_redraw()
            return
        if self.line_enabled and self.line_drawn != self.pending:
            return
        self.line_drawn = None
        view = _geometry(self.space, self.region)
        if view != self.expected_view:
            raise RuntimeError('固定机位或画幅发生变化')
        x, y, width, height = gpu.state.viewport_get()
        if (width, height) != self.size:
            raise RuntimeError('实际 GPU 画幅变更')
        # EEVEE's active POST_PIXEL framebuffer can contain only transparent overlays.
        # Read the composited window on the next timer tick after this exact draw.
        self.capture_token = (self.draw_serial, self.pending, self.region.x, self.region.y, width, height)

    def store_window_frame(self):
        token = self.capture_token
        if token is None or bpy.app.is_job_running('SHADER_COMPILATION'):
            return
        if self.window.scene != self.source or _frame(self.source) != (self.pending, 0.) or not self.canvas_valid():
            raise RuntimeError('采集期间作者帧或机位已变化')
        if any(getattr(self.space, _UI_FIELDS.get(kind, ''), True)
               for kind in _covering_regions(self.area, self.region)):
            return
        x, y, width, height = self.region.x, self.region.y, self.region.width, self.region.height
        if token != (self.draw_serial, self.pending, x, y, width, height):
            return
        # Blender exposes bottom-up, fully opaque RGBA8 in display space.
        pixels = self.window.screenshot(region=((x, y), (x + width, y + height)), use_alpha=False)
        if pixels.shape != (height, width, 4) or pixels.format != 'B':
            raise RuntimeError('原生窗口像素尺寸或格式与采集帧不符')
        if self.capture_token != token or _frame(self.source) != (self.pending, 0.):
            return
        path = Path(self.temp.name) / f'{self.pending}.rgba'
        with path.open('xb') as stream:
            stream.write(pixels.cast('B'))
        self.files[self.pending] = path
        self.pending = self.capture_token = None

    def capture_tick(self, now):
        # Check before accepting pixels AND before advancing from a stored
        # frame. Author edits can arrive between those two timer callbacks.
        if self.pending is None or self.capture_token is not None:
            # Flush edits from the previous UI event BEFORE entering the
            # frame_set mutation. Otherwise a mesh edit and the next regular
            # pose can arrive in one dependency update and look identical.
            self.layer.update()
            if self.state != 'BUILDING':
                return
            self.check_author()
        if self.pending is not None:
            self.store_window_frame()
            if self.pending is None:
                return
            if now > self.phase_deadline:
                if now >= self.compile_deadline or not bpy.app.is_job_running('SHADER_COMPILATION'):
                    raise RuntimeError('等待当前原生画面或描边超时')
                self.phase_deadline = min(now + 14., self.compile_deadline)
            self.area.tag_redraw()
            return
        if len(self.files) == len(self.frames):
            with self.mutation():
                self.source.frame_set(self.source_time[0], subframe=self.source_time[1])
                self.layer.update()
                self.update_local_settings(restore=True)
            self.sampled_author = self.initial_author
            self.check_author()
            self.state = 'READY'
            return
        self.pending = self.frames[len(self.files)]
        self.phase_deadline = now + 14.
        self.compile_deadline = now + 120.
        self.native_draw_ready = False
        self.capture_token = None
        self.line_drawn = None
        with self.mutation(), bpy.context.temp_override(window=self.window, area=self.area, region=self.region):
            self.source.frame_set(self.pending)
            self.layer.update()
        self.sampled_author = self.author_state()
        if self.sampled_author[-1][:3] != self.line_options[:3]:
            raise RuntimeError('固定机位采集期间切换了描边显示方式')
        self.area.tag_redraw()

    def load_texture(self, number):
        path = self.files[number]
        width, height = self.size
        if path.stat().st_size != width * height * 4:
            raise RuntimeError('固定机位临时帧尺寸不符')
        pixels = np.fromfile(path, dtype=np.uint8).reshape(height, width, 4)
        # Window.screenshot(use_alpha=False) guarantees alpha=255, whose code is 1.
        source = _OVERLAY_UPLOAD[pixels]
        buffer = gpu.types.Buffer('FLOAT', source.shape, source)
        texture = gpu.types.GPUTexture(self.size, format='RGBA8', data=buffer)
        texture.filter_mode(False)
        self.textures[number] = texture

    def use_preview(self, context):
        issue = _layout_issue(self.window, context.window_manager)
        if issue is not None:
            raise ValueError(issue)
        self.check_owner()
        # Flush same-turn edits outside mutation before entering the proxy.
        self.layer.update()
        if _session is not self or self.state != 'READY':
            raise ValueError(self.reason or '固定机位画面已失效')
        self.check_author()
        if not self.canvas_valid() or _display(self.space, self.source) != self.expected_display:
            raise ValueError('作者机位或显示设置已变化')
        with self.mutation(), bpy.context.temp_override(window=self.window, area=self.area, region=self.region):
            preview = self.preview = bpy.data.scenes.new('Toon · 固定机位预览')
            # A SOLID viewport still uses Workbench. Keeping the author's engine
            # makes Blender offer both native shading choices in the toolbar.
            preview.render.engine = self.source.render.engine
            playback_cache._copy_settings(self.source.render, preview.render,
                ('fps', 'fps_base', 'resolution_x', 'resolution_y', 'resolution_percentage', 'pixel_aspect_x', 'pixel_aspect_y'))
            preview.frame_start, preview.frame_end = self.frames.start, self.frames.stop-1
            preview.sync_mode = self.source.sync_mode
            if self.space.region_3d.view_perspective == 'CAMERA':
                graph = context.evaluated_depsgraph_get()
                camera = self.source.camera.evaluated_get(graph)
                data = self.preview_camera_data = camera.data.original.copy()
                playback_cache._copy_settings(camera.data, data,
                    ('type', 'lens', 'sensor_fit', 'sensor_width', 'sensor_height', 'shift_x', 'shift_y', 'clip_start', 'clip_end', 'ortho_scale'))
                data.animation_data_clear()
                proxy = self.preview_camera = bpy.data.objects.new('Toon · 固定机位', data)
                proxy.hide_select = True
                preview.collection.objects.link(proxy)
                proxy.matrix_world = camera.matrix_world
                preview.camera = proxy
            preview.frame_set(min(max(self.source.frame_current, self.frames.start), self.frames.stop-1))
            self.window.scene = preview
            self.space.shading.type = 'SOLID'
        self.update_local_settings()
        self.expected_proxy_display = _display(self.space, self.source)
        self.phase_deadline = monotonic() + 20.
        self.state = 'UPLOADING'
        self.install_exit_keys(context)
        self.area.tag_redraw()

    def install_exit_keys(self, context):
        addon_keys = context.window_manager.keyconfigs.addon
        if addon_keys is None:
            raise RuntimeError('当前窗口无法接入固定机位退出键')
        self.exit_keymap = addon_keys.keymaps.new(name='3D View', space_type='VIEW_3D', region_type='WINDOW')
        for keys, value in ((_EXIT_ON_PRESS, 'PRESS'), (_EXIT_ON_GESTURE, 'ANY')):
            for key in keys:
                item = self.exit_keymap.keymap_items.new(
                    'toon_viewport.exit_fixed_view_input', key, value, any=True, head=True)
                self.exit_items.append(item)

    def remove_exit_keys(self):
        if self.exit_keymap is not None:
            for item in self.exit_items:
                try:
                    self.exit_keymap.keymap_items.remove(item)
                except (ReferenceError, RuntimeError):
                    pass
            self.exit_items.clear()
            self.exit_keymap = None

    def display(self, context):
        self.check_owner()
        if (context.scene != self.preview or self.space.shading.type != 'SOLID'
                or self.space.overlay.show_overlays or self.space.show_gizmo or not self.canvas_valid()):
            raise RuntimeError('固定机位或预览显示已变化')
        if self.expected_proxy_display != _display(self.space, self.source):
            raise RuntimeError('作者显示、灯光或颜色管理设置已变化')
        if _ui_state(self.space) != self.source_ui:
            raise RuntimeError('视口工具或面板布局已变化，恢复作者场景')
        from . import addon
        if self.line_options[-1] != addon._retry_source(getattr(self.source,addon.PROP)):
            raise RuntimeError('固定机位描边样式文档已变化，恢复作者场景')
        if self.line_options[:2] != (self.source.toon_viewport_preview.enabled,
                viewport_scope.enabled(self.screen, self.area, self.space)):
            raise RuntimeError('固定机位只能播放已经采样的描边开关状态')
        if self.state == 'UPLOADING':
            for number in list(self.frames)[len(self.textures):len(self.textures)+2]:
                self.load_texture(number)
            if len(self.textures) != len(self.frames):
                self.area.tag_redraw()
                return
            self.state = 'ACTIVE'
        frame, subframe = _frame(context.scene)
        if subframe != 0 or frame not in self.textures:
            raise RuntimeError('当前帧缺少固定机位画面，已恢复实时')
        if self.shader is None:
            coords = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
            self.shader = gpu.shader.from_builtin('IMAGE')
            self.quad = batch_for_shader(self.shader, 'TRIS', {'pos': coords, 'texCoord': coords},
                                         indices=((0, 1, 2), (2, 3, 0)))
        depth, blend = gpu.state.depth_test_get(), gpu.state.blend_get()
        try:
            gpu.state.depth_test_set('NONE')
            gpu.state.blend_set('NONE')
            with gpu.matrix.push_pop():
                gpu.matrix.scale(self.size)
                self.shader.uniform_sampler('image', self.textures[frame])
                self.quad.draw(self.shader)
            self.current = frame
        finally:
            gpu.state.depth_test_set(depth)
            gpu.state.blend_set(blend)

    def service(self):
        now = monotonic()
        if not self.owns_area() or bpy.data.filepath != self.filepath:
            raise RuntimeError('固定机位窗口或工程已离开')
        issue = _layout_issue(self.window, bpy.context.window_manager)
        if issue is not None:
            raise RuntimeError(issue)
        self.check_owner()
        if self.state in {'UPLOADING', 'ACTIVE'} and self.space.shading.type != 'SOLID':
            raise RuntimeError('已选择原生着色，恢复作者视口')
        can_continue = self.check_resources(now)
        if not can_continue:
            return
        if self.state == 'UPLOADING' and now > self.phase_deadline:
            raise RuntimeError('固定机位纹理上传超时')
        if self.state in {'READY', 'UPLOADING', 'ACTIVE'} and now >= self.next_author_check:
            self.next_author_check = now + .25
            self.check_author()
        if self.state == 'BUILDING':
            if _display(self.space, self.source) != self.expected_display or not self.canvas_valid():
                raise RuntimeError('作者机位或显示设置已变化')
            if _ui_state(self.space) != self.capture_ui_state:
                if self.waiting_for_layout and now < self.phase_deadline:
                    self.area.tag_redraw()
                    return
                raise RuntimeError('采集期间视口面板布局已变化')
            self.waiting_for_layout = False
            self.capture_tick(now)

    def restore_local_display(self, space, selected_shading, completed=None):
        shading, overlays, gizmos = self.saved_display
        requested = ((space.shading, 'type', shading if selected_shading is None else selected_shading),
                     (space.overlay, 'show_overlays', overlays), (space, 'show_gizmo', gizmos),
                     *((space, field, shown) for field, shown in self.capture_ui.items()))
        failures = []
        settled = True
        for block, field, value in requested:
            if completed is not None and field in completed:
                continue
            try:
                if getattr(block, field) != value:
                    setattr(block, field, value)
                if getattr(block, field) == value:
                    if field in self.capture_ui:
                        self.capture_ui.pop(field)
                    if completed is not None:
                        completed.add(field)
                else:
                    settled = False
            except (AttributeError, TypeError, RuntimeError, ReferenceError, ValueError) as error:
                failures.append(f'{field}: {error}')
        if failures:
            raise RuntimeError('视口部分设置恢复失败（' + '，'.join(failures) + '）')
        return settled

    def restore_target(self):
        # An inactive SpaceView3D's region flags can address the active editor.
        # Only write fields when this exact author screen and space are active.
        wm = bpy.context.window_manager
        if wm is not None:
            for window in wm.windows:
                if _ptr(window.screen) != self.owner[1]:
                    continue
                for area in window.screen.areas:
                    if _ptr(area) != self.owner[2] or _ptr(area.spaces.active) != self.owner[3]:
                        continue
                    region = next((item for item in area.regions if item.type == 'WINDOW'), None)
                    if region is not None:
                        return window, area, region, area.spaces.active
        return None

    def original_space_exists(self):
        return any(_ptr(screen) == self.owner[1] and any(
            _ptr(area) == self.owner[2] and any(_ptr(space) == self.owner[3] for space in area.spaces)
            for area in screen.areas) for screen in bpy.data.screens)

    def restore_author(self, restore_time=True):
        if self.author_restored:
            return True
        with self.mutation():
            window = self.live_window()
            target = self.restore_target()
            in_preview = window is not None and self.preview is not None and window.scene == self.preview
            if self.restore_frame is None:
                self.restore_frame = self.requested_time or (_frame(self.preview) if in_preview else self.source_time)
                self.restore_view_layer = in_preview
                if target is not None:
                    current_mode = target[-1].shading.type
                    proxy_mode = 'SOLID' if in_preview else self.saved_display[0]
                    if current_mode != proxy_mode:
                        self.restore_shading = current_mode
            if in_preview:
                # Playback owns the proxy clock only. A second author
                # window or a seek may have taken over the original clock.
                if (_shared_author(window, bpy.context.window_manager, self.source)
                        or _frame(self.source) != self.source_time):
                    self.restore_time_done = True
                if restore_time and not self.restore_time_done:
                    playback_cache._stage_author_time(self.source, *self.restore_frame)
                window.scene = self.source
            owner_attached = window is not None and window.scene == self.source
            if owner_attached and self.restore_view_layer and window.view_layer != self.layer:
                window.view_layer = self.layer
            if restore_time and not self.restore_time_done:
                # An explicit scene switch is not a request to leave the
                # author file parked on a sampler's intermediate frame. Never
                # force another window off its own timeline to do this.
                if owner_attached or not _shared_author(window, bpy.context.window_manager, self.source):
                    if _frame(self.source) != self.restore_frame:
                        if owner_attached:
                            frame, subframe = self.restore_frame
                            self.source.frame_set(frame, subframe=subframe)
                        else:
                            playback_cache._stage_author_time(self.source, *self.restore_frame)
                self.restore_time_done = True
            target = self.restore_target()
            if target is None:
                self.author_restored = not self.original_space_exists()
            else:
                target_window, area, region, space = target
                with bpy.context.temp_override(window=target_window, area=area, region=region):
                    self.author_restored = self.restore_local_display(space, self.restore_shading,
                                                                      self.restored_display_fields)
                    area.tag_redraw()
            return self.author_restored

    def remove_preview_data(self):
        wm = bpy.context.window_manager
        if self.preview is not None and wm is not None:
            # Duplicating a window can also duplicate its temporary Scene
            # reference. Never leave a preview attached across save_pre.
            for window in tuple(wm.windows):
                if window.scene == self.preview:
                    window.scene = self.source
                    window.view_layer = self.layer
            if any(window.scene == self.preview for window in wm.windows):
                raise RuntimeError('固定机位临时场景仍在使用中')
        if self.preview is None:
            return True
        members = tuple(v for v in (self.preview_camera, self.preview_camera_data) if v is not None)
        # A save can follow an edit before any draw or dependency notification.
        # Never remove a linked camera (or the objects using its data) globally.
        try:
            preserve = (not playback_cache._stop_preview_playback(self.preview)
                        or self.preview_changed() or playback_cache._preview_in_use(bpy.data, self.preview, members))
        except (ReferenceError, RuntimeError, TypeError, ValueError, AttributeError):
            preserve = True
        if preserve:
            try:
                self.preview.name = 'Toon · 固定机位恢复'
                self.reason = '预览内容已改变或仍被引用，已保留在 ' + self.preview.name
            except (ReferenceError, RuntimeError, TypeError):
                self.reason = '预览数据已改变，请检查场景列表'
        else:
            try:
                bpy.data.batch_remove(ids=(self.preview, *members))
            except (ReferenceError, RuntimeError, ValueError, TypeError):
                traceback.print_exc()
                return False
        self.preview = self.preview_camera = self.preview_camera_data = None
        return True

    def close(self, restore_time=True):
        playback_cache._stop_preview_playback(self.preview)
        self.textures.clear()
        self.shader = self.quad = None
        restored, removed = False, False
        try:
            for finish in (self.remove_exit_keys, lambda: bpy.msgbus.clear_by_owner(self),
                           self.headroom.close, self.temp.cleanup):
                try:
                    finish()
                except Exception:
                    traceback.print_exc()
            try:
                restored = self.restore_author(restore_time)
            finally:
                removed = self.remove_preview_data()
        finally:
            if not restored or not removed:
                _pending_restores[self] = restore_time, 0
                if not bpy.app.timers.is_registered(_finish_restores):
                    bpy.app.timers.register(_finish_restores, first_interval=.15)


def _finish_restores():
    for job, (restore_time, failures) in tuple(_pending_restores.items()):
        try:
            try:
                restored = job.restore_author(restore_time)
            finally:
                removed = job.remove_preview_data()
        except Exception:
            traceback.print_exc()
            restored = removed = False
        if restored and removed:
            _pending_restores.pop(job, None)
        elif not removed:
            failures += 1
            if failures >= 3:
                _pending_restores.pop(job, None)
                _last.update(state='INVALID', reason='临时预览未能完全释放，请检查场景列表')
            else:
                _pending_restores[job] = restore_time, failures
        elif failures:
            # Waiting on an inactive editor is not a failed deletion.
            _pending_restores[job] = restore_time, 0
    return .25 if _pending_restores else None


def retire(reason):
    if _session is not None and _session.state != 'INVALID':
        _session.state, _session.reason = 'INVALID', str(reason)
        # Leave frame/depsgraph and draw callbacks before changing a window's
        # scene, but do not wait out the normal 35 ms service interval on a miss.
        if not _inside_tick and bpy.app.timers.is_registered(_tick):
            bpy.app.timers.unregister(_tick)
            bpy.app.timers.register(_tick, first_interval=0.)


def _start_runtime():
    global _draw_handle
    if _draw_handle is None:
        _draw_handle = bpy.types.SpaceView3D.draw_handler_add(_draw, (), 'WINDOW', 'POST_PIXEL')
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=.035)


def _stop_runtime():
    global _draw_handle
    handle, _draw_handle = _draw_handle, None
    try:
        if handle is not None:
            bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
    finally:
        # An executing Blender timer removes itself by returning None.
        if not _inside_tick and bpy.app.timers.is_registered(_tick):
            bpy.app.timers.unregister(_tick)


def close(restore_time=True):
    global _last, _session
    job, _session = _session, None
    try:
        _stop_runtime()
    finally:
        if job is not None:
            try:
                job.close(restore_time=restore_time)
            finally:
                _last = dict(state='INVALID' if job.reason else 'IDLE', reason=job.reason)


def note_line(context):
    job = _session
    if job is not None and job.state == 'BUILDING' and not job.mutating and job.owner == _owner(context):
        job.line_drawn = context.scene.frame_current


def line_changed(scene, *, force=False):
    job = _session
    if job is not None and not job.mutating and job.source == scene:
        try:
            if not force and _line_options(scene, job.screen, job.area, job.space) == job.sampled_author[-1]:
                return
        except _SESSION_ERRORS:
            pass
        retire('描边设置已变化')


def _edited(job):
    if _session is job and not job.mutating:
        if job.state == 'BUILDING':
            # Queued RNA traffic from frame_set can arrive after mutation.
            # The exact sampled values are checked before capture/advance.
            return
        retire('作者姿态或材质属性已修改')


def _subscribe(job):
    for block, name in job.properties:
        try:
            bpy.msgbus.subscribe_rna(key=block.path_resolve(name, False), owner=job,
                                     args=(job,), notify=_edited)
        except (TypeError, ValueError):
            pass
    for name, fields in (
        ('Object', ('location', 'rotation_euler', 'rotation_quaternion', 'scale', 'hide_viewport')),
        ('PoseBone', ('location', 'rotation_euler', 'rotation_quaternion', 'scale')),
        ('ShapeKey', ('value', 'mute')),
        ('Keyframe', ('co', 'handle_left', 'handle_right')),
        ('AnimData', ('action', 'action_slot')),
    ):
        rna = getattr(bpy.types, name)
        for field in fields:
            if rna.bl_rna.properties.get(field) is not None:
                bpy.msgbus.subscribe_rna(key=(rna, field), owner=job, args=(job,), notify=_edited)


def _draw():
    job = _session
    context = bpy.context
    if job is None or job.mutating or job.state == 'INVALID':
        return
    try:
        window = job.live_window()
        if window is None:
            return
        issue = _layout_issue(window, context.window_manager)
        if issue is not None:
            retire(issue)
            return
        if job.owner != _owner(context) or context.region != job.region:
            return
        if job.state == 'BUILDING' and job.pending is not None and _frame(context.scene) == (job.pending, 0.):
            if context.scene != job.source:
                raise RuntimeError('原生作者场景已变化')
            job.record(context)
        elif job.state in {'UPLOADING', 'ACTIVE'}:
            job.display(context)
    except _SESSION_ERRORS as error:
        retire(error)


def _tick():
    global _inside_tick
    _inside_tick = True
    try:
        try:
            if _session is not None and _session.state != 'INVALID':
                _session.service()
        except _SESSION_ERRORS as error:
            retire(error)
        if _session is None or _session.state == 'INVALID':
            try:
                close()
            except Exception:
                traceback.print_exc()
            return None
        return .035
    finally:
        _inside_tick = False


@persistent
def _graph(scene, graph):
    job = _session
    if job is None or job.mutating or job.state == 'INVALID':
        return
    if any(_ptr(change.id.original) in job.watched for change in graph.updates):
        # Sampling and display mutations are synchronous and excluded above.
        # The remaining graph deltas include geometry and node rewiring that
        # have no reliable RNA edit notification.
        retire('作者数据或材质已修改')


@persistent
def _before_file_event(*_):
    try:
        close(restore_time=True)
    finally:
        if _pending_restores:
            _finish_restores()


@persistent
def _before_data_reset(*_):
    try:
        close(restore_time=True)
    finally:
        _pending_restores.clear()
        if bpy.app.timers.is_registered(_finish_restores):
            bpy.app.timers.unregister(_finish_restores)


@persistent
def _frame_before(scene, *_):
    job = _session
    if job is not None and not job.mutating and job.state != 'INVALID':
        if scene == job.source:
            # A deliberate author scrub supersedes the original restore
            # point. Internal sampling and explicit cancel keep source_time.
            job.requested_time = _frame(scene)
            retire('作者时间轴已变化')
        elif scene == job.preview and (scene.frame_subframe != 0 or scene.frame_current not in job.frames):
            job.missed_preview_frame = _frame(scene)
            retire('当前帧缺少固定机位画面，已恢复实时')


@persistent
def _frame_after(scene, *_):
    job = _session
    if (job is None or job.mutating or job.state != 'INVALID' or job.preview != scene
            or job.missed_preview_frame != _frame(scene) or current_thread() is not main_thread()
            or bpy.app.is_job_running('RENDER')
            or (bpy.context.screen is not None and bpy.context.screen.is_animation_playing)):
        return
    # Evaluation of the empty playback scene has finished. Return its window
    # before the pending redraw; delete proxy IDs only in the service timer.
    try:
        job.restore_author()
    except _SESSION_ERRORS:
        traceback.print_exc()


def _supported(context):
    space, area, scene = context.space_data, context.area, context.scene
    return (not bpy.app.background and not owned() and not _mesh_active() and area is not None
            and area.type == 'VIEW_3D' and space is not None and scene is not None
            and all(job.owner[1:] != _owner(context)[1:] for job in _pending_restores)
            and context.mode == 'OBJECT' and _layout_issue(context.window, context.window_manager) is None
            and not _shared_author(context.window, context.window_manager, scene)
            and not context.screen.is_animation_playing
            and space.shading.type in {'MATERIAL', 'RENDERED'} and scene.render.engine == 'BLENDER_EEVEE'
            and space.region_3d is not None and len(space.region_quadviews) == 0
            and not space.use_local_camera and space.local_view is None)


class TOONVIEWPORT_OT_prepare_fixed_view(bpy.types.Operator):
    bl_idname = 'toon_viewport.prepare_fixed_view'
    bl_label = '准备固定机位画面'
    bl_description = '采集当前原生材质或渲染预览，只在同一固定机位播放'
    first: IntProperty(name='起始帧', min=1, max=1048574)
    last: IntProperty(name='结束帧', min=1, max=1048574)

    @classmethod
    def poll(cls, context):
        return _supported(context)

    def invoke(self, context, event):
        self.first = max(1, context.scene.frame_current)
        self.last = max(self.first, min(context.scene.frame_end, self.first+7))
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        self.layout.prop(self, 'first')
        self.layout.prop(self, 'last')

    def execute(self, context):
        global _session
        try:
            if not self.first <= self.last <= self.first+119:
                raise ValueError('请选择最多 120 个连续正整数帧')
            scene, space = context.scene, context.space_data
            if any(_line_options(scene, context.screen, context.area, space)[:2]):
                from . import addon
                line = getattr(scene, addon.PROP)
                if line.enabled and line.display_mode != 'OVERLAY':
                    raise ValueError('固定机位需要原生底图叠加模式')
            context.view_layer.update()
            _session = _Session(context, range(self.first, self.last+1))
            _subscribe(_session)
            _session.update_local_settings()
            _start_runtime()
            return {'FINISHED'}
        except _SESSION_ERRORS as error:
            close()
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}


class TOONVIEWPORT_OT_play_fixed_view(bpy.types.Operator):
    bl_idname = 'toon_viewport.play_fixed_view'
    bl_label = '进入固定机位回放'

    @classmethod
    def poll(cls, context):
        return (_session is not None and _session.state == 'READY' and _session.owner == _owner(context)
                and context.scene == _session.source and context.mode == 'OBJECT'
                and _layout_issue(context.window, context.window_manager) is None
                and not context.screen.is_animation_playing)

    def execute(self, context):
        try:
            _session.use_preview(context)
            return {'FINISHED'}
        except _SESSION_ERRORS as error:
            retire(error)
            close()
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}


class TOONVIEWPORT_OT_exit_fixed_view_input(bpy.types.Operator):
    bl_idname = 'toon_viewport.exit_fixed_view_input'
    bl_label = '回到实时视口继续操作'

    @classmethod
    def poll(cls, context):
        job = _session
        return (job is not None and job.state in {'UPLOADING', 'ACTIVE'}
                and _owner(context) == job.owner and context.region == job.region)

    def invoke(self, context, event):
        job = _session
        retire('已恢复实时视口')
        # Release the hotkey itself outside this keymap dispatch.
        if not playback_cache._stop_preview_playback(job.preview):
            return {'FINISHED'}
        try:
            job.restore_author()
        except _SESSION_ERRORS:
            return {'CANCELLED'}
        return {'FINISHED'} if event.type == 'ESC' else {'FINISHED', 'PASS_THROUGH'}


class TOONVIEWPORT_OT_close_fixed_view(bpy.types.Operator):
    bl_idname = 'toon_viewport.close_fixed_view'
    bl_label = '退出固定机位回放'

    @classmethod
    def poll(cls, context):
        return _session is not None and _session.owner == _owner(context)

    def execute(self, context):
        close()
        return {'FINISHED'}


class TOONVIEWPORT_PT_fixed_view(bpy.types.Panel):
    bl_idname = 'TOONVIEWPORT_PT_fixed_view'
    bl_parent_id = 'TOONVIEWPORT_PT_playback_cache'
    bl_label = '固定机位回放'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = '二维描边'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        if _session is not None and _session.owner != _owner(context):
            layout.label(text='固定机位画面由另一视口持有')
            return
        info = status()
        if info['state'] in {'BUILDING', 'READY', 'UPLOADING', 'ACTIVE'}:
            if info['state'] == 'READY':
                layout.operator(TOONVIEWPORT_OT_play_fixed_view.bl_idname, icon='PLAY')
            elif info['state'] == 'BUILDING':
                layout.progress(factor=info['captured']/info['total'],
                                text=f'采集原生画面 {info["captured"]}/{info["total"]}')
            elif info['state'] == 'UPLOADING':
                layout.progress(factor=info['loaded']/info['total'],
                                text=f'准备纹理 {info["loaded"]}/{info["total"]}')
            else:
                layout.label(text=f'当前帧 {info["current"]}')
            layout.operator(TOONVIEWPORT_OT_close_fixed_view.bl_idname, icon='CANCEL')
            return
        issue = _layout_issue(context.window, context.window_manager)
        if issue is not None:
            if issue == _LINKED_WINDOW_REASON:
                layout.label(text='固定机位需要独立主窗口', icon='INFO')
                layout.label(text='请用「新建主窗口」或 Mesh 回放')
            else:
                layout.label(text='固定机位需要单个三维视口', icon='INFO')
                layout.label(text='该窗口可使用 Mesh 回放')
            return
        if info.get('reason'):
            layout.label(text=info['reason'], icon='INFO')
        if _shared_author(context.window, context.window_manager, context.scene):
            layout.label(text='另一窗口共用此场景，逐帧采集会联动', icon='INFO')
        layout.operator(TOONVIEWPORT_OT_prepare_fixed_view.bl_idname, icon='TIME')


CLASSES = (TOONVIEWPORT_OT_prepare_fixed_view, TOONVIEWPORT_OT_play_fixed_view, TOONVIEWPORT_OT_exit_fixed_view_input,
           TOONVIEWPORT_OT_close_fixed_view, TOONVIEWPORT_PT_fixed_view)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
        _registered.append(cls)
    handlers = bpy.app.handlers
    specs = ((handlers.depsgraph_update_post, _graph), (handlers.frame_change_pre, _frame_before),
             (handlers.frame_change_post, _frame_after),
             (handlers.save_pre, _before_file_event),
             (handlers.load_pre, _before_data_reset), (handlers.undo_pre, _before_data_reset),
             (handlers.redo_pre, _before_data_reset), (handlers.exit_pre, _before_data_reset))
    for collection, callback in specs:
        collection.append(callback)
        _callbacks.append((collection, callback))


def unregister():
    try:
        close()
    finally:
        if _pending_restores:
            _finish_restores()
            _pending_restores.clear()
        if bpy.app.timers.is_registered(_finish_restores):
            bpy.app.timers.unregister(_finish_restores)
        for collection, callback in reversed(_callbacks):
            if callback in collection:
                collection.remove(callback)
        _callbacks.clear()
        for cls in reversed(_registered):
            bpy.utils.unregister_class(cls)
        _registered.clear()
