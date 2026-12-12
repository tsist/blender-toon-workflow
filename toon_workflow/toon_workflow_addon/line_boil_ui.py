"""Hand-redrawn ink controls embedded in the Toon lines workspace."""

import bpy
from bpy.props import EnumProperty, FloatProperty, IntProperty, StringProperty

from . import line_boil


PROP = line_boil.PROP
_registered = False
_classes_registered = []
_descriptor = None
_SCOPES = (('groups', '线组', ''), ('objects', '物体', ''), ('materials', '材质', ''))
_TITLES = {key: label for key, label, _ in _SCOPES}


class TOONBOIL_OT_SetWeight(bpy.types.Operator):
    bl_idname = 'toon_line_boil.set_weight'
    bl_label = '添加手绘重描控制'
    bl_options = {'REGISTER', 'UNDO'}

    scope: EnumProperty(items=_SCOPES)
    target: StringProperty(name='名称', maxlen=256)
    scale: FloatProperty(name='倍率', min=0.0, max=2.0, default=1.0)

    def invoke(self, context, _event):
        if self.scope == 'objects' and context.object is not None:
            self.target = context.object.name
        if self.scope == 'materials' and context.object is not None and context.object.active_material:
            self.target = context.object.active_material.name
        return context.window_manager.invoke_props_dialog(self, width=320)

    def draw(self, context):
        if self.scope == 'objects':
            self.layout.prop_search(self, 'target', context.scene, 'objects', text='物体')
        elif self.scope == 'materials':
            self.layout.prop_search(self, 'target', bpy.data, 'materials', text='材质')
        elif hasattr(context.scene, 'toon_viewport_preview'):
            self.layout.prop_search(self, 'target', context.scene.toon_viewport_preview, 'groups', text='线组')
        else:
            self.layout.prop(self, 'target', text='线组')
        self.layout.prop(self, 'scale')

    def execute(self, context):
        try:
            weights = line_boil._override_map(getattr(getattr(context.scene, PROP), self.scope))
            weights[self.target] = self.scale
            line_boil.execute(context.scene, {'operation': 'update', 'patch': {self.scope: weights}})
        except (ValueError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


class TOONBOIL_OT_RemoveWeight(bpy.types.Operator):
    bl_idname = 'toon_line_boil.remove_weight'
    bl_label = '移除手绘重描控制'
    bl_options = {'REGISTER', 'UNDO'}

    scope: EnumProperty(items=_SCOPES)
    target: StringProperty(maxlen=256)

    def execute(self, context):
        weights = line_boil._override_map(getattr(getattr(context.scene, PROP), self.scope))
        weights.pop(self.target, None)
        line_boil.execute(context.scene, {'operation': 'update', 'patch': {self.scope: weights}})
        return {'FINISHED'}


class TOONBOIL_OT_Command(bpy.types.Operator):
    bl_idname = 'toon_line_boil.command'
    bl_label = '编辑手绘重描设置'
    bl_options = {'REGISTER', 'UNDO'}

    operation: EnumProperty(items=(('apply_preset', '套用预设分区', ''), ('reset', '恢复默认', ''),
                            ('hold', '添加停笔区间', ''), ('unhold', '移除停笔区间', ''),
                            ('restart', '从当前帧重新起拍', ''), ('unrestart', '移除重新起拍帧', ''),
                            ('key', '插入强度关键帧', ''), ('remove_key', '移除强度关键帧', '')))
    start: IntProperty(name='首帧', min=-line_boil.FRAME_LIMIT, max=line_boil.FRAME_LIMIT)
    end: IntProperty(name='末帧', min=-line_boil.FRAME_LIMIT, max=line_boil.FRAME_LIMIT)
    frame: IntProperty(min=-line_boil.FRAME_LIMIT, max=line_boil.FRAME_LIMIT)

    def invoke(self, context, event):
        if self.operation == 'hold':
            self.start = self.end = context.scene.frame_current
            return context.window_manager.invoke_props_dialog(self, width=305)
        if self.operation == 'reset':
            return context.window_manager.invoke_confirm(self, event, title='恢复手绘重描默认设置',
                                                          message='清除本场景的手绘重描设置与强度关键帧。')
        return self.execute(context)

    def draw(self, _context):
        self.layout.prop(self, 'start')
        self.layout.prop(self, 'end')

    def execute(self, context):
        request = {'operation': self.operation}
        if self.operation in {'hold', 'unhold'}:
            request.update(start=self.start, end=self.end)
        if self.operation in {'restart', 'unrestart'}:
            request['frame'] = self.frame if self.operation == 'unrestart' else context.scene.frame_current
        try:
            line_boil.execute(context.scene, request)
        except (ValueError, RuntimeError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        return {'FINISHED'}


def _command(layout, action, text, icon='NONE'):
    operator = layout.operator('toon_line_boil.command', text=text, icon=icon)
    operator.operation = action
    return operator


def _draw_timing(layout, settings, scene):
    timing = layout.box()
    timing.label(text='换画与停笔')
    timing.prop(settings, 'cadence')
    timing.prop(settings, 'cycle')
    timing.prop(settings, 'start_frame')
    drawing = line_boil.drawing_at(scene.frame_current + scene.frame_subframe, settings.cadence,
                                   int(settings.cycle), settings.start_frame,
                                   [(row.start, row.end) for row in settings.holds],
                                   [row.frame for row in settings.restarts])
    timing.label(text=f'当前笔形编号 {drawing}')
    _command(timing, 'hold', '添加停笔区间', 'PAUSE')
    for hold in settings.holds:
        row = timing.row(align=True)
        row.label(text=f'第 {hold.start}–{hold.end} 帧停笔')
        operator = _command(row, 'unhold', '', 'X')
        operator.start, operator.end = hold.start, hold.end
    _command(timing, 'restart', '从当前帧重新起拍', 'LOOP_BACK')
    for restart in settings.restarts:
        row = timing.row(align=True)
        row.label(text=f'第 {restart.frame} 帧重新起拍')
        _command(row, 'unrestart', '', 'X').frame = restart.frame


def _draw_weights(layout, settings, scope, labels):
    rows = layout.column(align=True)
    add = rows.operator('toon_line_boil.set_weight', text='添加' + _TITLES[scope] + '控制', icon='ADD')
    add.scope = scope
    for item in getattr(settings, scope):
        row = rows.row(align=True)
        row.label(text=labels.get(item.target, item.target))
        row.prop(item, 'scale', text='')
        remove = row.operator('toon_line_boil.remove_weight', text='', icon='X')
        remove.scope, remove.target = scope, item.target


def draw_contents(layout, context):
    scene = context.scene
    settings = getattr(scene, PROP)
    preset = getattr(getattr(scene, 'toon_viewport_preview', None), 'style_mode', 'BASIC') == 'PRESET'
    layout.prop(settings, 'enabled', toggle=True)
    if preset:
        _command(layout, 'apply_preset', '一键套用重描分区', 'CHECKMARK')
    if not settings.enabled:
        return
    ink = layout.column(align=True)
    row = ink.row(align=True)
    row.prop(settings, 'amount')
    _command(row, 'key', '', 'KEY_HLT')
    _command(row, 'remove_key', '', 'KEY_DEHLT')
    for field in ('amplitude', 'pressure', 'wavelength', 'seed'):
        ink.prop(settings, field)
    _draw_timing(layout, settings, scene)
    controls = layout.box()
    controls.label(text='局部控制')
    regions = line_boil.group_regions(scene) if preset else []
    if preset:
        controls.prop(settings, 'auto_preset')
        controls.prop(settings, 'protect_unknown')
        manual = line_boil._override_map(settings.groups)
        for region in regions:
            if region['id'] in manual or region['label'] in manual:
                continue
            scale = region['scale'] if settings.auto_preset else None
            if scale is None:
                source = '未识别' if settings.auto_preset else '尚未套用分区'
                status = source + ('，已保护' if settings.protect_unknown else '，使用全局强度')
            else:
                status = f"{region['role']} · {scale:.0%}"
            controls.label(text=f"{region['label']} · {status}")
        _draw_weights(controls, settings, 'groups', {row['id']: row['label'] for row in regions})
    else:
        controls.prop(settings, 'basic_scale')
    _draw_weights(controls, settings, 'objects', {})
    _draw_weights(controls, settings, 'materials', {})
    mesh = context.object.data if context.object is not None and context.object.type == 'MESH' else None
    row = controls.row(align=True)
    if mesh is not None and mesh.color_attributes:
        row.prop_search(settings, 'mask', mesh, 'color_attributes')
    else:
        row.prop(settings, 'mask')
    if settings.mask:
        row.prop(settings, 'mask_channel', text='')
    controls.prop(settings, 'reduced_intersection')
    controls.prop(settings, 'smear_scale')
    _command(layout, 'reset', '恢复手绘重描默认设置', 'LOOP_BACK')


_CLASSES = (TOONBOIL_OT_SetWeight, TOONBOIL_OT_RemoveWeight, TOONBOIL_OT_Command)


def register():
    global _registered
    if _registered:
        return
    try:
        for cls in _CLASSES:
            bpy.utils.register_class(cls)
            _classes_registered.append(cls)
    except Exception:
        unregister()
        raise
    _registered = True


def unregister():
    global _registered
    while _classes_registered:
        bpy.utils.unregister_class(_classes_registered[-1])
        _classes_registered.pop()
    _registered = False
