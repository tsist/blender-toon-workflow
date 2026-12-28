# SPDX-License-Identifier: GPL-3.0-or-later
"""UI and main-thread lifecycle for optional playback cache sessions."""

import traceback

import bpy
from bpy.app.handlers import persistent
from bpy.props import IntProperty

from . import fixed_camera_playback, playback_cache, viewport_scope


_MIB = 1024 * 1024
_installed = False
_capture_overlay = None
_owner_view = None
_callbacks = []
_classes = []
_busy = False


def _view_key(context):
    window, area, space = context.window, context.area, context.space_data
    if window is None or area is None or area.type != 'VIEW_3D' or space is None or space.type != 'VIEW_3D':
        return None
    return window.as_pointer(), area.as_pointer(), space.as_pointer()


def _owner_area():
    manager = bpy.context.window_manager
    if _owner_view is None or manager is None:
        return None
    window_id, area_id, space_id = _owner_view
    for window in manager.windows:
        if window.as_pointer() != window_id or window.screen is None:
            continue
        return next((area for area in window.screen.areas if area.type == 'VIEW_3D' and
                     area.as_pointer() == area_id and area.spaces.active.as_pointer() == space_id), None)
    return None


def _redraw():
    manager = bpy.context.window_manager
    if manager is not None:
        for window in manager.windows:
            if window.screen is None:
                continue
            for area in window.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()


def _can_prepare(context):
    scene, screen, area, space = context.scene, context.screen, context.area, context.space_data
    settings = getattr(scene, 'toon_viewport_preview', None)
    key = _view_key(context)
    return (not fixed_camera_playback.owned() and key is not None and screen is not None and not screen.is_animation_playing and
            context.mode == 'OBJECT' and settings is not None and settings.enabled and
            viewport_scope.enabled(screen, area, space) and
            playback_cache.status()['state'] not in {'BUILDING', 'ACTIVE'} and
            (_owner_view is None or key == _owner_view))


def _can_activate(context):
    return (_owner_view is not None and _view_key(context) == _owner_view and
            playback_cache.status()['state'] == 'READY' and _can_prepare(context))


def begin(context, first, last, *, budget_bytes=None):
    """Start preparing on the owner's next timer tick from any VIEW_3D operator."""
    global _owner_view
    if not _installed or not _can_prepare(context):
        raise playback_cache.Unsupported('请在启用二维描边的原三维视口停止播放后操作')
    if budget_bytes is None:
        budget_bytes = playback_cache.settings()['default_bytes']
    from . import addon
    result = playback_cache.begin(context, first, last, capture_overlay=_capture_overlay,
                                  budget_bytes=budget_bytes, release_view=addon._retire_view_states)
    _owner_view = _view_key(context)
    _redraw()
    return result


def activate(context):
    if not _can_activate(context):
        raise playback_cache.Unsupported('请在准备缓存的三维视口停止播放并回到物体模式')
    result = playback_cache.activate(context)
    _redraw()
    return result


def close(*, restore_time=True):
    global _owner_view
    had_owner = _owner_view is not None
    try:
        return playback_cache.close(restore_time=restore_time)
    finally:
        _owner_view = None
        if had_owner:
            _redraw()


def _timer():
    global _owner_view, _busy
    if not _installed:
        return None
    if _busy:
        return 0.05
    before = playback_cache.status()
    if before['state'] == 'IDLE' and _owner_view is None:
        return 0.15
    _busy = True
    try:
        if _owner_view is not None and _owner_area() is None:
            playback_cache.invalidate('已离开准备缓存的三维视口，恢复实时')
        after = playback_cache.service()
        if after['state'] == 'BUILDING':
            after = playback_cache.advance()  # Exactly one source-frame capture per tick.
        if after['state'] in {'IDLE', 'INVALID'}:
            _owner_view = None
        if before != after:
            _redraw()
        return 0.025 if after['state'] == 'BUILDING' else 0.10
    except Exception as error:
        traceback.print_exc()
        playback_cache.invalidate(str(error))
        close()
        return 0.15
    finally:
        _busy = False


@persistent
def on_playback_pre(scene, *_):
    playback_cache.playback_started(scene, bpy.context.window)


@persistent
def on_playback_post(*_):
    playback_cache.playback_stopped()


@persistent
def on_frame_before(scene, *unused):
    playback_cache.frame_before(scene, *unused)


@persistent
def on_graph_changed(scene, graph):
    # A dependency-graph handler only marks the session invalid. The timer
    # switches window scenes and restores the author frame outside evaluation.
    playback_cache.depsgraph_changed(scene, graph)


@persistent
def on_save_pre(*unused):
    close(restore_time=True)


@persistent
def on_load_pre(*unused):
    close(restore_time=False)
    playback_cache.playback_stopped()


@persistent
def on_history_pre(*unused):
    close(restore_time=False)


@persistent
def on_exit_pre(*unused):
    close(restore_time=False)


class TOONVIEWPORT_OT_prepare_playback_cache(bpy.types.Operator):
    bl_idname = 'toon_viewport.prepare_playback_cache'
    bl_label = '准备播放缓存'
    bl_description = '临时预缓存一个短帧段；可以取消，工程文件不保留缓存'
    bl_options = {'REGISTER'}

    first: IntProperty(name='起始帧', min=-1048574, max=1048574)
    last: IntProperty(name='结束帧', min=-1048574, max=1048574)
    memory_mib: IntProperty(name='预算上限（MiB）', default=playback_cache.DEFAULT_BYTES // _MIB,
                            description='预缓存使用的内存上限，启动时会根据可用内存调整',
                            min=32, max=playback_cache.MAX_BYTES // _MIB)

    @classmethod
    def poll(cls, context):
        return _can_prepare(context)

    def invoke(self, context, event):
        scene = context.scene
        lower = scene.frame_preview_start if scene.use_preview_range else scene.frame_start
        upper = scene.frame_preview_end if scene.use_preview_range else scene.frame_end
        if not self.properties.is_property_set('first'):
            self.first = min(max(scene.frame_current, lower), upper)
        if not self.properties.is_property_set('last'):
            self.last = max(self.first, min(upper, self.first + min(7, playback_cache.MAX_FRAMES - 1)))
        return context.window_manager.invoke_props_dialog(self)

    def draw(self, context):
        layout = self.layout
        layout.prop(self, 'first')
        layout.prop(self, 'last')
        layout.prop(self, 'memory_mib')

    def execute(self, context):
        try:
            begin(context, self.first, self.last, budget_bytes=self.memory_mib * _MIB)
        except (ValueError, RuntimeError, ReferenceError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class TOONVIEWPORT_OT_activate_playback_cache(bpy.types.Operator):
    bl_idname = 'toon_viewport.activate_playback_cache'
    bl_label = '进入缓存预览'
    bl_description = '用已完成的帧段拖动时间轴或播放'

    @classmethod
    def poll(cls, context):
        return _can_activate(context)

    def execute(self, context):
        try:
            activate(context)
        except (ValueError, RuntimeError, ReferenceError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class TOONVIEWPORT_OT_close_playback_cache(bpy.types.Operator):
    bl_idname = 'toon_viewport.close_playback_cache'
    bl_label = '退出播放缓存'
    bl_description = '取消准备或退出缓存播放，并释放临时帧'

    @classmethod
    def poll(cls, context):
        return (_owner_view is not None and _view_key(context) == _owner_view and
                playback_cache.status()['state'] in {'BUILDING', 'READY', 'ACTIVE'})

    def execute(self, context):
        try:
            close(restore_time=True)
        except (RuntimeError, ReferenceError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class TOONVIEWPORT_PT_playback_cache(bpy.types.Panel):
    bl_idname = 'TOONVIEWPORT_PT_playback_cache'
    bl_parent_id = 'TOONVIEWPORT_PT_preview'
    bl_label = '播放预缓存'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = '二维描边'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        info = playback_cache.status()
        state = info['state']
        if _owner_view is not None and _view_key(context) != _owner_view:
            layout.label(text='缓存由另一个视口持有', icon='INFO')
            return
        if state in {'BUILDING', 'READY', 'ACTIVE'}:
            first, last = info['first'], info['last']
            layout.label(text=f'{first}–{last} 帧 · {info["bytes"] / _MIB:.0f} / {info["budget_bytes"] / _MIB:.0f} MiB')
            requested_budget = info.get('requested_budget_bytes', info['budget_bytes'])
            if info['budget_bytes'] < requested_budget and state != 'ACTIVE':
                layout.label(text=f'按可用内存调整预算 · 上限 {requested_budget / _MIB:.0f} MiB', icon='INFO')
            if info.get('shading_limit') == 'SOLID':
                layout.label(text='此缓存仅适用于实体视图', icon='INFO')
            if info.get('partial'):
                layout.label(text=f'已保留完整帧 {first}–{last}，原目标到 {info["requested_last"]} 帧', icon='INFO')
            if state == 'BUILDING':
                done, total = info['ready_frames'], info['total_frames']
                layout.progress(factor=done / total, text=f'已准备 {done}/{total} 帧')
                if (info.get('estimated_total_bytes') or 0) > info['budget_bytes']:
                    layout.label(text=f'全段预计 {info["estimated_total_bytes"] / _MIB:.0f} MiB', icon='INFO')
                layout.operator('toon_viewport.close_playback_cache', text='取消准备', icon='CANCEL')
            elif state == 'READY':
                layout.operator('toon_viewport.activate_playback_cache', icon='PLAY')
                layout.operator('toon_viewport.close_playback_cache', text='释放缓存', icon='TRASH')
            else:
                layout.label(text=f'缓存播放 · 第 {info["frame"]} 帧', icon='TIME')
                layout.operator('toon_viewport.close_playback_cache', text='恢复实时', icon='LOOP_BACK')
            return
        if state == 'INVALID' and info.get('reason'):
            layout.label(text=info['reason'], icon='INFO')
        layout.operator('toon_viewport.prepare_playback_cache', icon='TIME')


CLASSES = (TOONVIEWPORT_OT_prepare_playback_cache, TOONVIEWPORT_OT_activate_playback_cache,
           TOONVIEWPORT_OT_close_playback_cache, TOONVIEWPORT_PT_playback_cache)


def register(*, capture_overlay=None):
    """Call after the parent preview panel and its scene property are registered."""
    global _installed, _capture_overlay
    if _installed:
        return
    if capture_overlay is not None and not callable(capture_overlay):
        raise TypeError('Optional overlay capture route must be callable')
    _capture_overlay = capture_overlay
    try:
        for cls in CLASSES:
            bpy.utils.register_class(cls)
            _classes.append(cls)
        handlers = bpy.app.handlers
        for collection, callback in ((handlers.frame_change_pre, on_frame_before),
                                     (handlers.animation_playback_pre, on_playback_pre),
                                     (handlers.animation_playback_post, on_playback_post),
                                     (handlers.depsgraph_update_post, on_graph_changed),
                                     (handlers.save_pre, on_save_pre), (handlers.load_pre, on_load_pre),
                                     (handlers.undo_pre, on_history_pre), (handlers.redo_pre, on_history_pre),
                                     (handlers.exit_pre, on_exit_pre)):
            collection.append(callback)
            _callbacks.append((collection, callback))
        fixed_camera_playback.register()
        _installed = True
        if not bpy.app.background:
            bpy.app.timers.register(_timer, first_interval=0.025, persistent=True)
    except Exception:
        unregister()
        raise


def unregister():
    global _installed, _capture_overlay
    _installed = False
    _capture_overlay = None
    fixed_camera_playback.unregister()
    if bpy.app.timers.is_registered(_timer):
        bpy.app.timers.unregister(_timer)
    try:
        # The post-playback handler must observe animation_cancel. Removing
        # it first leaves a stale owner on the second in-use check, which
        # would keep an unmodified, stopped preview as a recovery scene.
        if _owner_view is not None or playback_cache.status()['state'] != 'IDLE':
            close(restore_time=True)
    finally:
        for collection, callback in reversed(_callbacks):
            if callback in collection:
                collection.remove(callback)
        _callbacks.clear()
        playback_cache.playback_stopped()
        for cls in reversed(_classes):
            bpy.utils.unregister_class(cls)
        _classes.clear()
