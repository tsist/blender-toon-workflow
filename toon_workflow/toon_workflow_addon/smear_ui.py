# SPDX-License-Identifier: GPL-3.0-or-later
"""Sidebar for shot binding, motion presets and frame-local adjustments."""

from math import isclose
import re

import bpy
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty, IntProperty,
                       PointerProperty, StringProperty)

from .._ui_kit import primary_button, prop_column, status_banner
from . import smear_analysis as analysis, smear_workflow
from .smear_geometry import deform_bones
from .smear_presets import PRESETS

PROP = 'toon_smear_ui'
OP = 'toon_smear.edit'
_DEFAULT_PRESET = 'ARC'
_PRESET_ITEMS = tuple((name, data['label'], data['description']) for name, data in PRESETS.items()) + (
    ('CUSTOM', '自定义', '单独调整姿势数、取样间隔、强度和分析阈值'),)
_POSE_FIELDS = ('poses', 'spacing', 'strength')
_THRESHOLD_FIELDS = ('speed', 'screen')
_DEFAULT_POSE = PRESETS[_DEFAULT_PRESET]['settings']
_DEFAULT_THRESHOLDS = PRESETS[_DEFAULT_PRESET]['thresholds']
_registered = False
_classes_registered = []
_descriptor = None


def _preset_changed(ui, _context):
    preset = PRESETS.get(ui.preset)
    if preset and not ui.loading:
        _assign_profile(ui, preset['settings'], preset['thresholds'], ui.preset)


def _profile_changed(ui, _context):
    if not ui.loading and ui.preset != 'CUSTOM':
        ui.preset = 'CUSTOM'


def _assign_profile(ui, settings, thresholds, preset):
    ui.loading = True
    try:
        for name, value in {**settings, **thresholds}.items():
            setattr(ui, name, value)
        ui.preset = preset
    finally:
        ui.loading = False


def _mesh_poll(entry, obj):
    if obj.type != 'MESH' or obj.get('toon_smear_generated'):
        return False
    rig = getattr(entry.id_data, PROP).armature
    return rig is None or _bound_mesh(obj, rig)


class TOONSMEAR_PG_mesh(bpy.types.PropertyGroup):
    mesh: PointerProperty(type=bpy.types.Object, name='网格', poll=_mesh_poll)


class TOONSMEAR_PG_settings(bpy.types.PropertyGroup):
    shot_id: StringProperty(name='镜头名称', default='镜头 01')
    armature: PointerProperty(type=bpy.types.Object, name='角色骨架',
                              poll=lambda self, obj: obj.type == 'ARMATURE')
    camera: PointerProperty(type=bpy.types.Object, name='镜头相机',
                            poll=lambda self, obj: obj.type == 'CAMERA')
    bone: StringProperty(name='手或脚')
    proximal: StringProperty(name='前臂或小腿')
    root: StringProperty(name='角色根骨')
    meshes: CollectionProperty(type=TOONSMEAR_PG_mesh)
    start: IntProperty(name='开始帧', default=1)
    end: IntProperty(name='结束帧', default=24)
    preset: EnumProperty(name='动作预设', items=_PRESET_ITEMS, default=_DEFAULT_PRESET, update=_preset_changed)
    poses: IntProperty(name='姿势数', description='包含当前姿势', default=_DEFAULT_POSE['poses'], min=2, max=3,
                       update=_profile_changed)
    spacing: IntProperty(name='间隔（帧）', default=_DEFAULT_POSE['spacing'], min=1, update=_profile_changed)
    strength: FloatProperty(name='强度', description='调高时，历史姿势的颜色更接近原材质',
                            default=_DEFAULT_POSE['strength'], min=0, max=1, update=_profile_changed)
    speed: FloatProperty(name='相对位移（骨长）', description='按 24 帧/秒折算的每帧相对位移，占末端骨长度的比例',
                         default=_DEFAULT_THRESHOLDS['speed'], min=0.000001, update=_profile_changed)
    screen: FloatProperty(name='画面间距（短边比例）', default=_DEFAULT_THRESHOLDS['screen'], min=0.000001,
                          max=1, precision=3, update=_profile_changed)
    binding_details: BoolProperty(name='镜头绑定')
    advanced: BoolProperty(name='微调预设')
    frame_poses: IntProperty(name='姿势数', default=_DEFAULT_POSE['poses'], min=2, max=3)
    frame_spacing: IntProperty(name='间隔（帧）', default=_DEFAULT_POSE['spacing'], min=1)
    frame_strength: FloatProperty(name='强度', default=_DEFAULT_POSE['strength'], min=0, max=1)
    edit_shot: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    edit_frame: IntProperty(options={'HIDDEN', 'SKIP_SAVE'})
    message: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    message_kind: StringProperty(default='INFO', options={'HIDDEN', 'SKIP_SAVE'})
    loading: BoolProperty(options={'HIDDEN', 'SKIP_SAVE'})


def _settings(ui, fields=_POSE_FIELDS, prefix=''):
    return {name: getattr(ui, prefix + name) for name in fields}


def _config(scene, ui):
    cam = ui.camera or scene.camera
    if not ui.armature or not cam:
        raise ValueError('请选择角色骨架和镜头相机')
    settings = _settings(ui)
    thresholds = _settings(ui, _THRESHOLD_FIELDS)
    preset = ui.preset
    # Read older panel values without replacing any saved custom settings.
    baseline = PRESETS.get(preset)
    if baseline and (not _matches(settings, baseline['settings']) or not _matches(thresholds, baseline['thresholds'])):
        preset = 'CUSTOM'
    return dict(armature=ui.armature.name, camera=cam.name, bone=ui.bone, proximal=ui.proximal, root=ui.root,
                start=ui.start, end=ui.end, meshes=[entry.mesh.name for entry in ui.meshes if entry.mesh],
                preset=preset, settings=settings, thresholds=thresholds)


def _matches(first, second):
    return all(isclose(value, second[key], rel_tol=1e-6, abs_tol=1e-8)
               if isinstance(value, float) else value == second[key] for key, value in first.items())


def _changed(scene, ui, shot):
    if not ui.armature or not (ui.camera or scene.camera):
        return True
    values = _config(scene, ui)
    settings = values.pop('settings')
    thresholds = values.pop('thresholds')
    return (any(value != shot.get(key, 'CUSTOM') for key, value in values.items())
            or not _matches(settings, shot['settings']) or not _matches(thresholds, shot['thresholds']))


def _load(ui, scene, shot):
    ui.shot_id = shot['id']
    for name in ('armature', 'camera'):
        setattr(ui, name, scene.objects.get(shot[name]))
    for name in ('bone', 'proximal', 'root', 'start', 'end'):
        setattr(ui, name, shot[name])
    preset = shot.get('preset', 'CUSTOM')
    _assign_profile(ui, shot['settings'], shot['thresholds'], preset if preset in PRESETS else 'CUSTOM')
    ui.meshes.clear()
    for name in shot['meshes']:
        ui.meshes.add().mesh = scene.objects.get(name)
    ui.binding_details = False
    ui.edit_shot = ''


def _bound_mesh(obj, armature):
    return any(mod.type == 'ARMATURE' and mod.object == armature and mod.use_vertex_groups
               and mod.show_viewport and mod.show_render for mod in obj.modifiers)


_BONE_SIDE = re.compile(r'([._-][lr])$', re.IGNORECASE)
_TERMINAL_NAMES = ('hand', 'wrist', 'palm', 'foot', 'ankle', '手掌', '手腕', '脚掌', '脚踝', '足部')
_NEIGHBOR_NAMES = ('forearm', 'lowerarm', 'shin', 'calf', 'lowerleg', '前臂', '小臂', '小腿')
_ROOT_NAMES = {'root', 'master', 'global', '根骨', '根骨骼', '全ての親'}


def _bone_key(name):
    lowered = name.casefold()
    side = _BONE_SIDE.search(lowered)
    base = lowered[:side.start()] if side else lowered
    base = re.sub(r'^(def[-_]|mch[-_]|org[-_]|形变-|机制-)', '', base)
    base = re.sub(r'(?:(?:[-_]?(?:fk|ik|control|ctrl))|[-_]目标|控制器)+$', '', base)
    return (re.sub(r'[._-]', '', base), side.group()[1:] if side else '')


def _find_terminal(rig, chosen):
    if chosen.use_deform:
        return chosen
    key, side = _bone_key(chosen.name)
    if key not in _TERMINAL_NAMES:
        raise ValueError('请选择手掌或脚的蒙皮骨骼，或名称对应的动画控制骨')
    matches = [bone for bone in rig.data.bones if bone.use_deform and _bone_key(bone.name) == (key, side)]
    if len(matches) != 1:
        raise ValueError('无法从该控制骨唯一确认蒙皮骨骼。请在镜头绑定中直接选择')
    return matches[0]


def _find_neighbors(terminal):
    ancestors = terminal.parent_recursive
    proximal = next((bone for bone in ancestors if _bone_key(bone.name)[0] in _NEIGHBOR_NAMES), None)
    if proximal is None:
        proximal = next((bone for bone in ancestors if bone.use_deform and _bone_key(bone.name)[0] not in _ROOT_NAMES), None)
    root = next((bone for bone in reversed(ancestors) if _bone_key(bone.name)[0] in _ROOT_NAMES), None)
    return proximal, root


def _mesh_has_weights(obj, names):
    indexes = {group.index for group in obj.vertex_groups if group.name in names}
    return bool(indexes) and any(
        any(weight.group in indexes and weight.weight > 0 for weight in vertex.groups)
        for vertex in obj.data.vertices
    )


def _shot_range(scene):
    frame = scene.frame_current
    start, end = scene.frame_start, scene.frame_end
    if scene.use_preview_range and scene.frame_preview_start <= frame <= scene.frame_preview_end:
        start, end = scene.frame_preview_start, scene.frame_preview_end
    markers = sorted((item for item in scene.timeline_markers if item.camera and not item.camera.hide_render),
                     key=lambda item: item.frame)
    camera = scene.camera
    if markers:
        active = [item for item in markers if item.frame <= frame]
        binding = max(active, key=lambda item: item.frame) if active else markers[0]
        camera = binding.camera
        start = max(start, binding.frame) if active else start
        after = next((item.frame for item in markers if item.frame > frame), None)
        if after is not None:
            end = min(end, after - 1)
    if camera is None:
        raise ValueError('当前镜头没有相机')
    if start > end:
        raise ValueError('播放头旁没有可用的镜头帧范围')
    return start, end, camera


def _auto_bind(context, ui):
    rig = context.pose_object or context.object
    if rig is None or rig.type != 'ARMATURE':
        raise ValueError('先选中骨架，再选一根手掌或脚的骨骼')
    chosen = rig.data.bones.active
    if chosen is None:
        raise ValueError('请在姿态模式选中手掌或脚的骨骼')
    terminal = _find_terminal(rig, chosen)
    proximal, root = _find_neighbors(terminal)
    distal, lower_limb = deform_bones(terminal, proximal)
    weights = distal | lower_limb
    meshes = [obj for obj in context.view_layer.objects if obj.type == 'MESH' and not obj.hide_render
              and not obj.get('toon_smear_generated') and _bound_mesh(obj, rig) and _mesh_has_weights(obj, weights)]
    if not meshes:
        raise ValueError('所选骨骼附近没有找到参与渲染的蒙皮网格')
    scene = context.scene
    start, end, camera = _shot_range(scene)
    ui.armature, ui.camera = rig, camera
    ui.bone, ui.proximal, ui.root = terminal.name, proximal.name if proximal else '', root.name if root else ''
    ui.start, ui.end = start, end
    ui.meshes.clear()
    for obj in sorted(meshes, key=lambda obj: obj.name.casefold()):
        ui.meshes.add().mesh = obj
    ui.binding_details = False
    ui.edit_shot = ''
    return terminal.name, len(meshes)


def _new_shot(scene, ui):
    existing = {shot['id'] for shot in analysis.list_shots(scene)}
    number = 1
    while f'镜头 {number:02}' in existing:
        number += 1
    ui.shot_id = f'镜头 {number:02}'
    ui.armature = ui.camera = None
    ui.bone = ui.proximal = ui.root = ui.edit_shot = ''
    ui.meshes.clear()
    ui.start, ui.end = scene.frame_start, scene.frame_end
    ui.binding_details = False
    ui.advanced = False
    _assign_profile(ui, _DEFAULT_POSE, _DEFAULT_THRESHOLDS, _DEFAULT_PRESET)


def _stage_frame(ui, shot, frames, frame):
    override = shot['overrides'].get(str(frame), {})
    settings = frames.get(frame, {**shot['settings'], **override.get('settings', {})})
    for name, value in settings.items():
        if name in _POSE_FIELDS:
            setattr(ui, 'frame_' + name, value)
    ui.edit_shot, ui.edit_frame = ui.shot_id, frame


def _navigate(scene, ui, action, shot):
    frames = analysis.effective_frames(shot)
    frame = scene.frame_current
    if action != 'read':
        choices = [value for value, row in frames.items() if row['strength'] > 0]
        if not choices:
            raise ValueError('本镜头还没有可见的拖影帧')
        if action == 'previous':
            frame = next((value for value in reversed(choices) if value < frame), choices[-1])
        else:
            frame = next((value for value in choices if value > frame), choices[0])
        scene.frame_set(frame)
    if not shot['start'] <= frame <= shot['end']:
        raise ValueError('请先切到镜头区间内')
    _stage_frame(ui, shot, frames, frame)


_ACTION_HINTS = {
    'new': '新建一套镜头拖影设置',
    'load': '读入已保存的镜头设置',
    'auto_bind': '从当前骨骼识别角色、末端骨、蒙皮网格和镜头范围',
    'analyze': '按当前预设分析整段动作并生成拖影，保留已有手调',
    'previous': '跳到上一帧有拖影的位置',
    'next': '跳到下一帧有拖影的位置',
    'read': '读取当前帧的设置，再逐帧调整姿势数、取样间隔或强度',
    'ADD': '保存本帧设置，在这一帧加入拖影',
    'EDIT': '保存对这一帧的手工调整',
    'REMOVE': '排除当前帧，重新分析后仍保持排除',
    'RESET': '撤销这一帧的手调，恢复自动分析的决定',
    'enable': '启用此镜头的拖影',
    'disable': '暂停此镜头的拖影',
}


class TOONSMEAR_OT_edit(bpy.types.Operator):
    bl_idname = OP
    bl_label = '编辑动作拖影'
    bl_options = {'REGISTER', 'UNDO'}
    action: StringProperty(options={'SKIP_SAVE'})
    index: IntProperty(options={'SKIP_SAVE'})
    shot_id: StringProperty(options={'SKIP_SAVE'})

    @classmethod
    def description(cls, _context, properties):
        return _ACTION_HINTS.get(properties.action, cls.bl_label)

    def invoke(self, context, event):
        if self.action in {'new', 'load'}:
            scene = context.scene
            ui = getattr(scene, PROP)
            if ui.shot_id.strip():
                try:
                    shot = analysis.load_shot(scene, ui.shot_id)
                except ValueError:
                    return self.execute(context)
                if shot and _changed(scene, ui, shot):
                    return context.window_manager.invoke_confirm(
                        self, event, title='切换镜头', message='本镜头还有未分析的设置', confirm_text='放弃更改')
        return self.execute(context)

    def execute(self, context):
        scene = context.scene
        ui = getattr(scene, PROP)
        ui.message = ''
        try:
            return self._run(context, ui)
        except (TypeError, ValueError, RuntimeError, KeyError) as exc:
            ui.message, ui.message_kind = str(exc), 'ERROR'
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}

    def _run(self, context, ui):
        action = self.action
        scene = context.scene
        if action == 'mesh_add':
            ui.meshes.add()
        elif action == 'mesh_remove':
            if not 0 <= self.index < len(ui.meshes):
                raise ValueError('找不到要移除的网格')
            ui.meshes.remove(self.index)
        elif action == 'new':
            _new_shot(scene, ui)
        elif action == 'auto_bind':
            bone, count = _auto_bind(context, ui)
            ui.message, ui.message_kind = f'已找到 {bone} 和 {count} 个蒙皮网格', 'OK'
        elif action == 'load':
            shot = analysis.load_shot(scene, self.shot_id or ui.shot_id)
            if shot is None:
                raise ValueError('找不到已保存的镜头')
            _load(ui, scene, shot)
        else:
            self._write_or_navigate(context, ui, action)
        return {'FINISHED'}

    def _write_or_navigate(self, context, ui, action):
        scene = context.scene
        shot = analysis.load_shot(scene, ui.shot_id)
        request = dict(operation=action, shot_id=ui.shot_id)
        if action == 'analyze':
            request['config'] = _config(scene, ui)
        elif action in {'previous', 'next', 'read', 'ADD', 'EDIT', 'REMOVE', 'RESET', 'enable', 'disable'}:
            if shot is None:
                raise ValueError('请先分析并生成此镜头的拖影')
            if action in {'previous', 'next', 'read', 'ADD', 'EDIT', 'REMOVE', 'RESET'} and _changed(scene, ui, shot):
                raise ValueError('镜头设置已改动。重新分析后即可按帧调整')
            if action in {'previous', 'next', 'read'}:
                _navigate(scene, ui, action, shot)
                return
            if action in {'ADD', 'EDIT', 'REMOVE', 'RESET'}:
                frame = scene.frame_current
                request.update(operation='override', frame=frame, mode=action)
                if action in {'ADD', 'EDIT'}:
                    if (ui.edit_shot, ui.edit_frame) != (ui.shot_id, frame):
                        raise ValueError('播放头已经移动。请先读取当前帧的设置')
                    request['settings'] = _settings(ui, prefix='frame_')
        result = smear_workflow.execute(context, request)
        saved = result['shot']
        if action in {'analyze', 'ADD', 'EDIT', 'REMOVE', 'RESET'}:
            _stage_frame(ui, saved, analysis.effective_frames(saved), scene.frame_current)
        if action == 'analyze':
            baked = result.get('bake', {})
            frames = baked.get('frames', result['frames'])
            skips = baked.get('skipped', [])
            note = f'已生成 {len(frames)} 帧拖影' if frames else '本次分析未生成拖影帧'
            if skips:
                note += f'，跳过 {len({row["frame"] for row in skips})} 帧'
            ui.message, ui.message_kind = note, 'OK' if frames else 'INFO'


def _button(layout, label, action, *, icon='NONE', depress=False):
    op = layout.operator(OP, text=label, icon=icon, depress=depress)
    op.action = action
    return op


class TOONSMEAR_MT_shots(bpy.types.Menu):
    bl_idname = 'TOONSMEAR_MT_shots'
    bl_label = '拖影镜头'

    def draw(self, context):
        ui = getattr(context.scene, PROP)
        layout = self.layout
        try:
            shots = analysis.list_shots(context.scene)
        except ValueError as exc:
            layout.label(text=str(exc), icon='ERROR')
            return
        for shot in shots:
            icon = 'RADIOBUT_ON' if shot['id'] == ui.shot_id else 'RADIOBUT_OFF'
            _button(layout, shot['id'], 'load', icon=icon).shot_id = shot['id']
        if shots:
            layout.separator()
        _button(layout, '新建镜头', 'new', icon='ADD')


def _draw_binding(layout, ui, saved):
    body = layout.box()
    header = body.row(align=True)
    header.prop(ui, 'binding_details', icon='DISCLOSURE_TRI_DOWN' if ui.binding_details else 'DISCLOSURE_TRI_RIGHT',
                emboss=False)
    _button(header, '用所选骨骼', 'auto_bind', icon='BONE_DATA')
    if not ui.binding_details:
        if ui.bone and ui.armature:
            summary = body.row(align=True)
            summary.label(text=ui.bone, icon='BONE_DATA')
            summary.label(text=f'{ui.start}–{ui.end} 帧', icon='TIME')
        return
    column = prop_column(body, align=True)
    if not saved:
        column.prop(ui, 'shot_id')
    for name in ('armature', 'camera'):
        column.prop(ui, name)
    for name in ('bone', 'proximal', 'root'):
        if ui.armature:
            column.prop_search(ui, name, ui.armature.data, 'bones')
        else:
            column.prop(ui, name)
    span = body.row(align=True)
    span.prop(ui, 'start', text='从')
    span.prop(ui, 'end', text='到')
    for index, entry in enumerate(ui.meshes):
        row = body.row(align=True)
        row.prop(entry, 'mesh', text='网格' if index == 0 else '')
        _button(row, '', 'mesh_remove', icon='X').index = index
    _button(body, '添加蒙皮网格', 'mesh_add', icon='ADD')


def _draw_profile(layout, ui):
    box = layout.box()
    box.prop(ui, 'preset', text='预设')
    box.prop(ui, 'advanced', icon='DISCLOSURE_TRI_DOWN' if ui.advanced else 'DISCLOSURE_TRI_RIGHT',
             emboss=False)
    if ui.advanced or ui.preset == 'CUSTOM':
        column = prop_column(box, align=True)
        column.prop(ui, 'strength', slider=True)
        for name in ('poses', 'spacing', 'speed', 'screen'):
            column.prop(ui, name)
        return
    box.label(text=f'{ui.poses} 个姿势  ·  间隔 {ui.spacing} 帧  ·  强度 {ui.strength:.0%}', icon='KEYFRAME')


def _draw_frames(layout, context, ui, shot, dirty):
    scene = context.scene
    frames = analysis.effective_frames(shot)
    visible_count = sum(row['strength'] > 0 for row in frames.values())
    frame = scene.frame_current
    override = shot['overrides'].get(str(frame))
    settings = frames.get(frame)
    box = layout.box()
    row = box.row(align=True)
    changes = sum(shot['start'] <= int(key) <= shot['end'] for key in shot['overrides'])
    summary = f'{visible_count} 帧拖影 · {changes} 处手调' if changes else f'{visible_count} 帧拖影'
    row.label(text=summary, icon='KEYFRAME_HLT')
    _button(row, '已启用' if shot['enabled'] else '已关闭', 'disable' if shot['enabled'] else 'enable',
            icon='HIDE_OFF' if shot['enabled'] else 'HIDE_ON', depress=shot['enabled'])
    if dirty:
        box.label(text='重新分析后可编辑单帧', icon='INFO')
        return

    nav = box.row(align=True)
    controls = nav.row(align=True)
    controls.enabled = bool(visible_count)
    _button(controls, '', 'previous', icon='TRIA_LEFT')
    _button(controls, '', 'next', icon='TRIA_RIGHT')
    nav.label(text=f'第 {frame} 帧')

    if not shot['start'] <= frame <= shot['end']:
        box.label(text='播放头在此镜头以外', icon='INFO')
        return
    pending = (ui.edit_shot, ui.edit_frame) == (ui.shot_id, frame)
    flag = override.get('mode') if override else None
    title = {'REMOVE': '手动排除', 'ADD': '手动加入', 'EDIT': '手动调整'}.get(flag)
    if title is None:
        title = '自动候选' if settings else '没有拖影'
    controls = box.row(align=True)
    controls.label(text=title, icon='KEYFRAME' if settings else 'KEYFRAME_HLT' if override else 'DOT')
    if not pending:
        _button(controls, '编辑本帧' if settings else '设置本帧', 'read', icon='GREASEPENCIL')
    if pending:
        knobs = prop_column(box, align=True)
        knobs.prop(ui, 'frame_poses')
        knobs.prop(ui, 'frame_spacing')
        knobs.prop(ui, 'frame_strength', slider=True)
        row = box.row(align=True)
        _button(row, '保存本帧' if settings else '补入本帧', 'EDIT' if settings else 'ADD',
                icon='CHECKMARK' if settings else 'ADD')
        if settings:
            _button(row, '排除此帧', 'REMOVE', icon='REMOVE')
        if override:
            _button(row, '', 'RESET', icon='LOOP_BACK')


def draw_contents(layout, context):
    scene = context.scene
    ui = getattr(scene, PROP)
    try:
        saved = analysis.load_shot(scene, ui.shot_id) if ui.shot_id.strip() else None
    except ValueError as exc:
        status_banner(layout, context, str(exc), kind='ERROR')
        return
    dirty = _changed(scene, ui, saved) if saved else False

    row = layout.row(align=True)
    row.menu(TOONSMEAR_MT_shots.bl_idname, text=ui.shot_id or '镜头', icon='CAMERA_DATA')
    _button(row, '', 'new', icon='ADD')
    if dirty:
        _button(row, '', 'load', icon='LOOP_BACK').shot_id = ui.shot_id

    ready = bool(ui.shot_id.strip() and ui.armature and ui.bone and (ui.camera or scene.camera)
                 and any(entry.mesh for entry in ui.meshes) and ui.start <= ui.end)
    if not ready and not saved:
        status_banner(layout, context, '在姿态模式选中手掌或脚，再点击「用所选骨骼」。')
    _draw_binding(layout, ui, saved)
    _draw_profile(layout, ui)
    action = primary_button(layout, OP, '重新分析并预览' if saved else '分析并预览',
                            icon='FILE_REFRESH' if saved else 'PLAY', enabled=ready)
    action.action = 'analyze'
    if ui.message:
        status_banner(layout, context, ui.message, kind=ui.message_kind)
    if saved:
        _draw_frames(layout, context, ui, saved, dirty)


_CLASSES = (TOONSMEAR_PG_mesh, TOONSMEAR_PG_settings, TOONSMEAR_OT_edit, TOONSMEAR_MT_shots)


def register():
    global _registered, _descriptor
    if _registered:
        return
    if hasattr(bpy.types.Scene, PROP):
        raise RuntimeError('拖影面板的场景属性已经存在')
    try:
        for cls in _CLASSES:
            bpy.utils.register_class(cls)
            _classes_registered.append(cls)
        setattr(bpy.types.Scene, PROP, PointerProperty(type=TOONSMEAR_PG_settings))
        _descriptor = bpy.types.Scene.bl_rna.properties[PROP].as_pointer()
    except Exception:
        unregister()
        raise
    _registered = True


def unregister():
    global _registered, _descriptor
    if _descriptor is not None:
        prop = bpy.types.Scene.bl_rna.properties.get(PROP)
        if prop is None or prop.as_pointer() != _descriptor:
            raise RuntimeError('拖影面板的场景属性已由外部更改')
        delattr(bpy.types.Scene, PROP)
        _descriptor = None
    while _classes_registered:
        bpy.utils.unregister_class(_classes_registered[-1])
        _classes_registered.pop()
    _registered = False
