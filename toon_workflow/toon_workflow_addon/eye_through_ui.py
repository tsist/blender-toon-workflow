# SPDX-License-Identifier: GPL-3.0-or-later
"""Embedded Blender 5.3 Eye-Through-Hair (眉眼透发) quick-add & advanced workstation UI."""
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty

from . import eye_through_53 as core
from .host_compat import is_supported_host


PROP = 'toon53_eye_through_ui'
_registered = False
_classes_registered = []
_descriptor = None


def _on_opacity_change(self, context):
    scene = getattr(context, 'scene', None)
    if scene is None or core.STATE_KEY not in scene:
        return
    try:
        core.update_opacity(scene, self.through_opacity)
    except Exception:
        pass


class TOON53_PG_eye_through(bpy.types.PropertyGroup):
    mode: EnumProperty(
        name='眼透模式',
        items=[
            (core.MODE_SINGLE_VL, '单层实时视口（推荐）',
             '前发切 BLENDED(无重叠) + 特征双 Shader AOV + 5.3 原生合成器实时透发'),
            (core.MODE_DUAL_VL, '双视图层生产隔离',
             '保留前发 DITHERED，建独立透发视图层做生产级深度隔离合成'),
        ],
        default=core.MODE_SINGLE_VL,
        options=set(),
    )
    through_opacity: FloatProperty(
        name='透发强度',
        description='透过前发显示的眉眼半透明不透明度（拖动实时刷新视口）',
        default=0.66, min=0.0, max=1.0, subtype='FACTOR',
        update=_on_opacity_change,
        options=set(),
    )
    include_brow: BoolProperty(name='眉毛', default=True, options=set())
    include_eyeshadow: BoolProperty(name='眼影/双眼皮', default=True, options=set())
    include_upper_lash: BoolProperty(name='上睫毛', default=True, options=set())
    include_eyes: BoolProperty(name='虹膜/眼白', default=False, options=set())
    sync_pencil4: BoolProperty(
        name='同步 Pencil+ 4 双通道透发线',
        description='自动配置 VISIBLE/HIDDEN 独立柔化透发笔刷与 360° 防穿帮遮罩（根治眉线断线与眼影黑点）',
        default=True,
        options=set(),
    )
    hidden_size_ratio: FloatProperty(
        name='透发线宽倍率', default=0.84, min=0.30, max=1.20, options=set(),
    )
    hidden_opacity_ratio: FloatProperty(
        name='透发融合倍率', default=0.68, min=0.10, max=1.00, options=set(),
    )
    hidden_color_lift: FloatProperty(
        name='透发线色提浅', default=0.22, min=0.0, max=0.60, options=set(),
    )
    viewport_compositor: EnumProperty(
        name='视口合成器',
        items=[
            ('ALWAYS', '始终实时显示', '在 3D 视口任意视角下实时显示眉眼透发'),
            ('CAMERA', '仅相机视图', '仅在相机视角下显示视口合成器'),
            ('DISABLED', '不更改视口设置', '保持当前 3D 视口合成器开关不变'),
        ],
        default='ALWAYS',
        options=set(),
    )
    front_hair_override: PointerProperty(
        name='指定前发材质',
        description='留空则自动探测场景中的前发/刘海材质',
        type=bpy.types.Material,
    )
    head_object: PointerProperty(
        name='头骨参照体',
        description='用于计算正面方位角门控，防止背面/纯侧视角穿帮（留空自动探测）',
        type=bpy.types.Object,
    )
    head_fwd_axis: EnumProperty(
        name='头部前向轴',
        items=[(a, a, '') for a in ('-Y', 'Z', 'Y', '-Z', 'X', '-X')],
        default='-Y',
        options=set(),
    )
    message: StringProperty(name='状态', options={'SKIP_SAVE'})


def _settings(context):
    return getattr(context.scene, PROP)


def _selected_roles(settings):
    roles = set()
    if settings.include_brow:
        roles.add('brow')
    if settings.include_eyeshadow:
        roles.add('eyeshadow')
    if settings.include_upper_lash:
        roles.add('upper_lash')
    if settings.include_eyes:
        roles.add('eye')
    return roles


class TOON53_OT_eye_through_quick_setup(bpy.types.Operator):
    bl_idname = 'toon53.eye_through_quick_setup'
    bl_label = '一键添加 5.3 眉眼透发'
    bl_description = '自动识别前发与眉眼材质，一键配置 5.3 实时单层眼透与 Pencil+ 4 双通道防穿帮描边'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        scene = getattr(context, 'scene', None)
        return bool(scene and is_supported_host(bpy.app.version) and scene.render.engine == 'BLENDER_EEVEE')

    def execute(self, context):
        scene = context.scene
        s = _settings(context)
        try:
            res = core.quick_setup(
                scene,
                mode=s.mode,
                through_opacity=s.through_opacity,
                include_eyes=s.include_eyes,
                sync_pencil4=s.sync_pencil4,
                enable_viewport_compositor=s.viewport_compositor,
            )
            p4_msg = f"，线组 {len(res['pencil4'].get('groups', []))} 个" if res['pencil4'].get('synced') else ''
            s.message = f"已一键启用({res['mode']})：前发 {len(res['front_hair_materials'])}，特征 {len(res['feature_materials'])}{p4_msg}"
            self.report({'INFO'}, s.message)
            return {'FINISHED'}
        except (ValueError, RuntimeError) as exc:
            s.message = f'失败：{exc}'
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class TOON53_OT_eye_through_detect(bpy.types.Operator):
    bl_idname = 'toon53.eye_through_detect'
    bl_label = '自动扫描前发与眉眼材质'
    bl_description = '只读扫描当前场景中的前发、眉毛、眼影、睫毛与防穿帮遮罩材质'
    bl_options = {'REGISTER'}

    def execute(self, context):
        s = _settings(context)
        try:
            det = core.detect_candidates(context.scene, include_eyes=s.include_eyes)
            if det['head_object'] and s.head_object is None:
                s.head_object = bpy.data.objects.get(det['head_object'])
                s.head_fwd_axis = det['head_fwd_axis']
            fh = ', '.join(det['front_hair_materials']) or '未检出'
            feats = ', '.join(f['material'] for f in det['feature_specs']) or '未检出'
            s.message = f"前发[{fh}] | 特征({len(det['feature_specs'])})[{feats[:38]}] | 遮罩 {len(det['occluder_materials'])}"
            self.report({'INFO'}, s.message)
            return {'FINISHED'}
        except (ValueError, RuntimeError) as exc:
            s.message = f'扫描失败：{exc}'
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class TOON53_OT_eye_through_apply(bpy.types.Operator):
    bl_idname = 'toon53.eye_through_apply'
    bl_label = '按当前设置应用 / 更新眉眼透发'
    bl_description = '按选定模式、特征勾选与双通道线稿比率配置或更新 Blender 5.3 眉眼透发'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        scene = getattr(context, 'scene', None)
        return bool(scene and is_supported_host(bpy.app.version) and scene.render.engine == 'BLENDER_EEVEE')

    def execute(self, context):
        scene = context.scene
        s = _settings(context)
        try:
            det = core.detect_candidates(scene, include_eyes=s.include_eyes)
            roles = _selected_roles(s)
            features = [f for f in det['feature_specs'] if f['role'] in roles]
            fh_list = [s.front_hair_override.name] if s.front_hair_override else det['front_hair_materials']
            head_obj = s.head_object if s.head_object else det['head_object']
            head_axis = s.head_fwd_axis if s.head_object else det['head_fwd_axis']
            res = core.apply_eye_through(
                scene,
                mode=s.mode,
                front_hair_materials=fh_list,
                feature_specs=features,
                occluder_materials=det['occluder_materials'],
                head_object=head_obj,
                head_fwd_axis=head_axis,
                through_opacity=s.through_opacity,
                enable_viewport_compositor=s.viewport_compositor,
                sync_pencil4=s.sync_pencil4,
                hidden_size_ratio=s.hidden_size_ratio,
                hidden_opacity_ratio=s.hidden_opacity_ratio,
                hidden_color_lift=s.hidden_color_lift,
            )
            s.message = f"已更新({res['mode']})：强度 {res['through_opacity']:.2f} | 遮罩 {res['occluder_count']}"
            self.report({'INFO'}, s.message)
            return {'FINISHED'}
        except (ValueError, RuntimeError) as exc:
            s.message = f'应用失败：{exc}'
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class TOON53_OT_eye_through_inspect(bpy.types.Operator):
    bl_idname = 'toon53.eye_through_inspect'
    bl_label = '体检眉眼透发状态'
    bl_description = '检查前发混合模式、AOV、5.3 合成器、Pencil+ 4 双通道与 native_surface_witness'
    bl_options = {'REGISTER'}

    def execute(self, context):
        s = _settings(context)
        rep = core.inspect_eye_through(context.scene)
        if rep['compositor_effect'] and rep['compositor_effect'].get('through_opacity') is not None:
            s.through_opacity = rep['compositor_effect']['through_opacity']
        w = rep['native_surface_witness']
        ok_w = sum(1 for v in w.values() if v)
        p4_hid = len(rep['pencil4'].get('hidden_enabled_groups', []))
        s.message = (
            f"模式={rep['mode'] or '未托管'} | AOV材质={len(rep['aov_feature_materials'])} | "
            f"双通道线组={p4_hid} | 见证={ok_w}/{len(w)}"
        )
        self.report({'INFO'}, s.message)
        return {'FINISHED'}


class TOON53_OT_eye_through_remove(bpy.types.Operator):
    bl_idname = 'toon53.eye_through_remove'
    bl_label = '无损移除并还原原材质'
    bl_description = '移除 5.3 眼透 AOV、合成器与辅助视图层，并还原前发渲染模式与 Pencil+ 4 线设置'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        scene = getattr(context, 'scene', None)
        return bool(scene and core.STATE_KEY in scene)

    def execute(self, context):
        s = _settings(context)
        try:
            res = core.remove_eye_through(context.scene)
            s.message = f"已无损还原：前发 {len(res['restored_front_hair'])}，特征 {len(res['cleaned_features'])}"
            self.report({'INFO'}, s.message)
            return {'FINISHED'}
        except (ValueError, RuntimeError) as exc:
            s.message = f'移除失败：{exc}'
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


def draw_contents(layout, context):
    if not is_supported_host(bpy.app.version):
        layout.label(text='眉眼透发需要 Blender 5.3+ 宿主', icon='INFO')
        return
    s = _settings(context)
    box = layout.box()
    box.label(text='Blender 5.3 眉眼透发（实时 / 双层）', icon='HIDE_OFF')
    box.prop(s, 'mode')
    box.prop(s, 'through_opacity', slider=True)
    row = box.row(align=True)
    row.operator(TOON53_OT_eye_through_quick_setup.bl_idname, text='一键添加眉眼透发', icon='SHADERFX')
    row.operator(TOON53_OT_eye_through_detect.bl_idname, text='扫描材质', icon='VIEWZOOM')

    feat = box.box()
    feat.label(text='透发目标特征')
    grid = feat.grid_flow(columns=2, align=True)
    grid.prop(s, 'include_brow')
    grid.prop(s, 'include_eyeshadow')
    grid.prop(s, 'include_upper_lash')
    grid.prop(s, 'include_eyes')
    feat.prop(s, 'front_hair_override')
    feat.prop(s, 'head_object')
    if s.head_object is not None:
        feat.prop(s, 'head_fwd_axis')
    feat.prop(s, 'viewport_compositor')

    line = box.box()
    line.prop(s, 'sync_pencil4')
    if s.sync_pencil4:
        col = line.column(align=True)
        col.prop(s, 'hidden_size_ratio')
        col.prop(s, 'hidden_opacity_ratio')
        col.prop(s, 'hidden_color_lift')

    ops = box.row(align=True)
    ops.operator(TOON53_OT_eye_through_apply.bl_idname, text='应用/更新')
    ops.operator(TOON53_OT_eye_through_inspect.bl_idname, text='自检')
    if core.STATE_KEY in context.scene:
        box.operator(TOON53_OT_eye_through_remove.bl_idname, icon='LOOP_BACK')
    if s.message:
        box.label(text=s.message, icon='INFO')


_CLASSES = (
    TOON53_PG_eye_through,
    TOON53_OT_eye_through_quick_setup,
    TOON53_OT_eye_through_detect,
    TOON53_OT_eye_through_apply,
    TOON53_OT_eye_through_inspect,
    TOON53_OT_eye_through_remove,
)


def register():
    global _registered, _descriptor
    if _registered:
        return
    if hasattr(bpy.types.Scene, PROP):
        raise RuntimeError('5.3 眉眼透发 Scene 属性已属于其它注册')
    try:
        for cls in _CLASSES:
            bpy.utils.register_class(cls)
            _classes_registered.append(cls)
        setattr(bpy.types.Scene, PROP, PointerProperty(type=TOON53_PG_eye_through))
        _descriptor = bpy.types.Scene.bl_rna.properties[PROP].as_pointer()
        _registered = True
    except Exception:
        unregister()
        raise


def unregister():
    global _registered, _descriptor
    descriptor = bpy.types.Scene.bl_rna.properties.get(PROP)
    if descriptor is not None and descriptor.as_pointer() != _descriptor:
        raise RuntimeError('5.3 眉眼透发 Scene 属性已被外部替换')
    if descriptor is not None:
        delattr(bpy.types.Scene, PROP)
    _descriptor = None
    for cls in reversed(_classes_registered):
        bpy.utils.unregister_class(cls)
    _classes_registered.clear()
    _registered = False
