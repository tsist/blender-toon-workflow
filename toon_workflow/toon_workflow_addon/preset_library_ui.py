# SPDX-License-Identifier: GPL-3.0-or-later
"""Unified Blender 5.3 Toon Preset Library UI (Material & Outline Presets together)."""
import bpy
from bpy.props import EnumProperty, FloatProperty, PointerProperty, StringProperty

from . import preset_library_53 as core


PROP = 'toon53_preset_library_ui'
_registered = False
_classes_registered = []
_descriptor = None
_ENUM_CACHE = {'outline': [], 'material_lib': [], 'material_tpl': []}


def _outline_items(self, context):
    items = []
    for row in core.list_outline_presets():
        tag = '[内置] ' if row['builtin'] else '[自定义] '
        desc = (row['notes'][0] if row['notes'] else row['name'])[:160]
        items.append((row['preset_id'], tag + row['name'], desc))
    if not items:
        items = [('NONE', '（无可用描边预设）', '')]
    _ENUM_CACHE['outline'] = items
    return items


def _material_lib_items(self, context):
    items = []
    for row in core.list_material_presets():
        tag = '[内置] ' if row['builtin'] else '[自定义] '
        items.append((row['preset_id'], tag + row['name'], f"包含 {row['template_count']} 个材质模板"))
    if not items:
        items = [('NONE', '（无可用材质预设库）', '')]
    _ENUM_CACHE['material_lib'] = items
    return items


def _material_tpl_items(self, context):
    lib_id = getattr(self, 'material_library', '')
    items = []
    for row in core.list_material_presets():
        if row['preset_id'] == lib_id:
            for tpl in row['templates']:
                items.append((tpl['template_id'], tpl['name'], tpl.get('mode', '')))
            break
    if not items:
        items = [('NONE', '（请先选择材质预设库）', '')]
    _ENUM_CACHE['material_tpl'] = items
    return items


def _on_shot_scale_change(self, context):
    scene = getattr(context, 'scene', None)
    if scene is None or not hasattr(scene, 'toon_viewport_preview'):
        return
    mapping = {
        'STANDARD': 1.0,
        'CLOSEUP_BOLD': 1.08,
        'FAR_GROUP': 0.88,
        'PORTRAIT_COMP': 0.75,
    }
    if self.shot_scale_preset in mapping:
        val = mapping[self.shot_scale_preset]
        self.shot_scale = val
        if scene.toon_viewport_preview.style_mode == 'PRESET':
            scene.toon_viewport_preview.width_multiplier = val


class TOON53_PG_preset_library(bpy.types.PropertyGroup):
    outline_preset: EnumProperty(
        name='描边预设',
        description='选择内置 MYGO/MU 或自定义保存的描边预设',
        items=_outline_items,
        options=set(),
    )
    distance_mode: EnumProperty(
        name='景别距离策略',
        items=[
            ('PRESET', '跟随预设默认', '使用该预设内置的景别距离策略'),
            ('BOUNDED', '防挤占/防消失曲线（精修）', '1.6m-9.0m 有界衰减：特写不挤占阴影、远景不断线'),
            ('FAST_RELATIVE', '纯相对线宽（高速批渲）', '关闭 4px CPU 边细分，全身/远景批渲提速约 2.5 倍'),
        ],
        default='PRESET',
        options=set(),
    )
    shot_scale_preset: EnumProperty(
        name='景别倍率',
        items=[
            ('STANDARD', '标准 16:9（1.00x）', '1920x1080 标准 MYGO 像素宽'),
            ('CLOSEUP_BOLD', '特写强调（1.08x）', '大特写轻微加重轮廓存在感'),
            ('FAR_GROUP', '远景群像（0.88x）', '多人远景略收细避免线团糊化'),
            ('PORTRAIT_COMP', '竖屏 9:16 补偿（0.75x）', '抵消 RELATIVE 竖屏 4:3 基准放大'),
            ('CUSTOM', '自定义倍率', '手动指定 width_multiplier'),
        ],
        default='STANDARD',
        update=_on_shot_scale_change,
        options=set(),
    )
    shot_scale: FloatProperty(
        name='线宽倍率',
        default=1.0, min=0.25, max=4.0,
        description='非破坏性全局描边倍率（直接映射到 width_multiplier）',
        options=set(),
    )
    ink_mode: EnumProperty(
        name='线色适配',
        items=[
            ('AUTO_FROM_BASE', '按角色材质底色自动派生（推荐）', '新 MU 角色自动生成色相一致的 MYGO 暗化描边色'),
            ('EXPLICIT_PALETTE', '使用预设锁定色板', '直接套用预设记录的参考线色'),
        ],
        default='AUTO_FROM_BASE',
        options=set(),
    )
    save_outline_id: StringProperty(name='新描边预设 ID', default='mu_custom_outline')
    save_outline_name: StringProperty(name='新描边预设名称', default='MU 自定义描边预设')

    material_library: EnumProperty(
        name='材质预设库',
        description='与描边预设统一管理的内置/自定义三渲二材质预设库',
        items=_material_lib_items,
        options=set(),
    )
    material_template: EnumProperty(
        name='材质预设项',
        description='选择要应用到当前活动材质槽的三渲二材质模板',
        items=_material_tpl_items,
        options=set(),
    )
    save_material_id: StringProperty(name='新材质库 ID', default='mu_custom_material')
    save_material_name: StringProperty(name='新材质库名称', default='MU 自定义材质预设')

    message: StringProperty(name='预设状态', options={'SKIP_SAVE'})


def _settings(context):
    return getattr(context.scene, PROP)


class TOON53_OT_outline_preset_apply(bpy.types.Operator):
    bl_idname = 'toon53.outline_preset_apply'
    bl_label = '一键套用描边预设'
    bl_description = '自动识别角色 7 类语义部件并套用选定描边预设（含 360° 透发防穿帮与线色适配）'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = _settings(context)
        try:
            if s.outline_preset == 'NONE':
                raise ValueError('当前没有可用的描边预设')
            res = core.apply_outline_preset(
                context.scene,
                preset_id=s.outline_preset,
                distance_mode=s.distance_mode,
                shot_scale=s.shot_scale,
                ink_mode=s.ink_mode,
            )
            s.message = (
                f"已套用 {res['preset_id']}：{res['group_count']} 线组 | "
                f"{res['distance_mode']} | 线色 {res['ink_policies']} 条"
            )
            self.report({'INFO'}, s.message)
            return {'FINISHED'}
        except (ValueError, RuntimeError) as exc:
            s.message = f'套用失败：{exc}'
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class TOON53_OT_outline_preset_detect(bpy.types.Operator):
    bl_idname = 'toon53.outline_preset_detect'
    bl_label = '扫描角色描边部件'
    bl_description = '只读扫描当前场景中的头发/肤色/睫毛/眉眼/服装部件与顶点色控制层'
    bl_options = {'REGISTER'}

    def execute(self, context):
        s = _settings(context)
        try:
            det = core.detect_character_roles(context.scene)
            active = ', '.join(det['active_roles']) or '未检出'
            s.message = f"检出 {len(det['active_roles'])} 类角色部件：[{active[:48]}] | 遮罩 {len(det['occluder_materials'])}"
            self.report({'INFO'}, s.message)
            return {'FINISHED'}
        except (ValueError, RuntimeError) as exc:
            s.message = f'扫描失败：{exc}'
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class TOON53_OT_outline_preset_save(bpy.types.Operator):
    bl_idname = 'toon53.outline_preset_save'
    bl_label = '保存当前为描边预设'
    bl_description = '将当前场景的 Pencil+ 4 描边设置保存为可复用的自定义插件预设'
    bl_options = {'REGISTER'}

    def execute(self, context):
        s = _settings(context)
        try:
            res = core.save_outline_preset(
                context.scene,
                preset_id=s.save_outline_id,
                name=s.save_outline_name,
                paired_material_preset=s.material_library if s.material_library != 'NONE' else '',
            )
            s.message = f"已保存描边预设：{res['name']} ({res['roles']} 线组)"
            self.report({'INFO'}, s.message)
            return {'FINISHED'}
        except (ValueError, RuntimeError) as exc:
            s.message = f'保存失败：{exc}'
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class TOON53_OT_outline_preset_inspect(bpy.types.Operator):
    bl_idname = 'toon53.outline_preset_inspect'
    bl_label = '体检描边预设状态'
    bl_description = '检查当前线组数、pixel_box.v1、coverage_extent_factor 与防穿帮遮罩状态'
    bl_options = {'REGISTER'}

    def execute(self, context):
        s = _settings(context)
        try:
            rep = core.inspect_outline_preset(context.scene)
            if rep['status'] == 'empty':
                s.message = '当前场景尚未应用受管描边预设'
            else:
                s.message = (
                    f"线组={rep['group_count']} | cov={rep['coverage_factors']} | "
                    f"距离衰减笔刷={rep['distance_reduction_brushes']} | 防穿帮={rep['anti_bleed_containers']}"
                )
            self.report({'INFO'}, s.message)
            return {'FINISHED'}
        except (ValueError, RuntimeError) as exc:
            s.message = f'体检失败：{exc}'
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class TOON53_OT_material_preset_apply(bpy.types.Operator):
    bl_idname = 'toon53.material_preset_apply'
    bl_label = '套用材质预设到活动槽'
    bl_description = '从统一三渲二预设库套用所选材质预设到当前活动材质槽'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = _settings(context)
        try:
            if s.material_library == 'NONE' or s.material_template == 'NONE':
                raise ValueError('请先选择有效的材质预设库与预设项')
            res = core.apply_material_preset(context, s.material_library, s.material_template)
            s.message = f"已套用材质预设：{res.get('material') or s.material_template}"
            self.report({'INFO'}, s.message)
            return {'FINISHED'}
        except (ValueError, RuntimeError) as exc:
            s.message = f'材质套用失败：{exc}'
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class TOON53_OT_material_preset_save(bpy.types.Operator):
    bl_idname = 'toon53.material_preset_save'
    bl_label = '导出活动槽为材质预设'
    bl_description = '将当前受管三渲二材质槽保存到插件用户材质预设库'
    bl_options = {'REGISTER'}

    def execute(self, context):
        s = _settings(context)
        try:
            res = core.save_material_preset(context, s.save_material_id, s.save_material_name)
            s.message = f"已保存材质预设：{res['preset_id']}"
            self.report({'INFO'}, s.message)
            return {'FINISHED'}
        except (ValueError, RuntimeError) as exc:
            s.message = f'材质保存失败：{exc}'
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


def draw_outline_preset_box(layout, context, *, show_save=False):
    """Draw Outline Preset controls (used in LINES stage and unified preset manager)."""
    s = _settings(context)
    box = layout.box()
    box.label(text='三渲二预设库 · 角色描边预设（MYGO / MU）', icon='PRESET')
    col = box.column(align=True)
    col.prop(s, 'outline_preset')
    col.prop(s, 'distance_mode')
    col.prop(s, 'shot_scale_preset')
    if s.shot_scale_preset == 'CUSTOM':
        col.prop(s, 'shot_scale')
    col.prop(s, 'ink_mode')
    row = box.row(align=True)
    row.operator(TOON53_OT_outline_preset_apply.bl_idname, text='一键套用描边预设', icon='CHECKMARK')
    row.operator(TOON53_OT_outline_preset_detect.bl_idname, text='扫描部件', icon='VIEWZOOM')
    row2 = box.row(align=True)
    row2.operator(TOON53_OT_outline_preset_inspect.bl_idname, text='自检状态', icon='INFO')
    if show_save:
        save_box = box.box()
        save_box.label(text='保存当前场景为新描边预设（写入用户预设目录）')
        save_box.prop(s, 'save_outline_id')
        save_box.prop(s, 'save_outline_name')
        save_box.operator(TOON53_OT_outline_preset_save.bl_idname, icon='FILE_TICK')
    if s.message:
        box.label(text=s.message[:96], icon='INFO')


def draw_material_preset_box(layout, context, *, show_save=False):
    """Draw unified Material + Paired Outline Preset controls (used in SHADING stage)."""
    s = _settings(context)
    box = layout.box()
    box.label(text='三渲二预设库 · 材质与描边统一管理', icon='PRESET')
    col = box.column(align=True)
    col.prop(s, 'material_library')
    col.prop(s, 'material_template')
    row = box.row(align=True)
    row.operator(TOON53_OT_material_preset_apply.bl_idname, text='套用材质预设', icon='MATERIAL')
    row.operator(TOON53_OT_outline_preset_apply.bl_idname, text='联动套用描边预设', icon='MOD_LINEART')
    if show_save:
        save_box = box.box()
        save_box.label(text='保存活动材质槽到用户预设库')
        save_box.prop(s, 'save_material_id')
        save_box.prop(s, 'save_material_name')
        save_box.operator(TOON53_OT_material_preset_save.bl_idname, icon='FILE_TICK')
    if s.message:
        box.label(text=s.message[:96], icon='INFO')


def draw_contents(layout, context):
    """Full advanced section showing both Material and Outline preset management together."""
    draw_material_preset_box(layout, context, show_save=True)
    draw_outline_preset_box(layout, context, show_save=True)


_CLASSES = (
    TOON53_PG_preset_library,
    TOON53_OT_outline_preset_apply,
    TOON53_OT_outline_preset_detect,
    TOON53_OT_outline_preset_save,
    TOON53_OT_outline_preset_inspect,
    TOON53_OT_material_preset_apply,
    TOON53_OT_material_preset_save,
)


def register():
    global _registered, _descriptor
    if _registered:
        return
    if hasattr(bpy.types.Scene, PROP):
        raise RuntimeError('三渲二预设库 Scene 属性已属于其它注册')
    try:
        for cls in _CLASSES:
            bpy.utils.register_class(cls)
            _classes_registered.append(cls)
        setattr(bpy.types.Scene, PROP, PointerProperty(type=TOON53_PG_preset_library))
        _descriptor = bpy.types.Scene.bl_rna.properties[PROP].as_pointer()
        _registered = True
    except Exception:
        unregister()
        raise


def unregister():
    global _registered, _descriptor
    descriptor = bpy.types.Scene.bl_rna.properties.get(PROP)
    if descriptor is not None and descriptor.as_pointer() != _descriptor:
        raise RuntimeError('三渲二预设库 Scene 属性已被外部替换')
    if descriptor is not None:
        delattr(bpy.types.Scene, PROP)
    _descriptor = None
    for cls in reversed(_classes_registered):
        bpy.utils.unregister_class(cls)
    _classes_registered.clear()
    _registered = False
