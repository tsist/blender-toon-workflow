# SPDX-License-Identifier: GPL-3.0-or-later
"""Foldable controls in the existing Toon lines workspace. The CLI uses this same service."""
import struct
import zlib
from pathlib import Path

import bpy
from bpy.props import BoolProperty,CollectionProperty,EnumProperty,FloatProperty,FloatVectorProperty
from bpy.props import IntProperty,PointerProperty,StringProperty

from . import motion_service as service
from . import motion_stack as stack
from . import motion_style as styles

PROP='toon_screen_smear'
_registered=False
_classes_registered=[]
_descriptor=None
_ENUM_CACHE={}
_BUILTINS=[(k,v[0],v[1],i+1) for i,(k,v) in enumerate(styles.LOOKS.items())]
_ROLE_ITEMS=[(k,n,'') for k,n in styles.ROLE_NAMES.items()]+[('OFF','不发笔','只保留原画和遮挡关系')]
_SCOPES=[('roles','指定类别',''),('only','仅对列表生效',''),('protect_objects','保护物体',''),('protect_materials','保护材质','')]


def _items(owner,context):
    # Keep dynamic enum labels alive, and stable across save/reopen and later additions.
    try:
        names=tuple(sorted(service.read_state(owner.id_data)['library']))
    except Exception:
        return _BUILTINS
    if names not in _ENUM_CACHE:
        items=list(_BUILTINS)
        for name in names:
            code=(zlib.crc32(name.encode('utf8'))&0x3fffffff)+1024
            items.append((name,'自存 · '+name,'工程内预设',code))
        _ENUM_CACHE[names]=items
    return _ENUM_CACHE[names]


def _store_fields(owner,settings):
    for key,value in settings.items():
        setattr(owner,key,value)


def _select_style(owner,context):
    library=service.read_state(owner.id_data)['library']
    if owner.recipe:
        data=styles.compose(preset=owner.recipe,library=library)
        _store_fields(owner,data[owner._scope])


def _pick_suite(panel,context):
    if not panel.suite:
        return
    state=service.read_state(panel.id_data)
    data=styles.compose(preset=panel.suite,library=state['library'])
    for role in styles.ROLES:
        owner=getattr(panel,role.lower())
        owner.recipe=panel.suite
        _store_fields(owner,data[role])


def _group(role):
    record=styles.suite('CEL')[role]
    attrs={
        'recipe':EnumProperty(name='分区预设',items=_items,default=1,update=_select_style),
        'enabled':BoolProperty(name='启用本类',default=True),
        'brush':EnumProperty(name='笔触构成',items=_BUILTINS,default='CEL'),
        'stop':EnumProperty(name='停下后',items=[(k,v,'') for k,v in styles.STOPS.items()],default='CUT'),
    }
    descriptions={
        'threshold':'折算到 540 行、24 帧每秒的像素位移。低于此速度时不出笔',
        'ramp':'从起画到满幅所需的额外速度',
        'curve':'小于 1 时较早增强，大于 1 时强调峰值',
        'strength':'等比例调节线与色面的强度',
        'length':'沿已观测轨迹向前回溯的帧跨度。遇到反向、遮挡或切镜会截短',
        'line':'以 540 行画面为准的像素宽度，设 0 只留色面',
        'stretch':'沿运动轨迹拉开二维画面中的角色轮廓。0 保留原轮廓并使用扫弧，三维姿态始终不变',
        'width':'以 540 行画面为准的色面笔宽',
        'fill':'设 0 只留速度线',
        'ink_hold':'只在本分区当前可见区域保留较深的原画。1 适合希望保留指尖墨线的近景',
        'density':'设 0 关闭速度线。数值越大笔触越密',
        'seed':'固定种子，在乱序跳帧时保持同一笔形',
    }
    for key,(label,default,lo,hi) in styles.FIELDS.items():
        prop=IntProperty if type(default) is int else FloatProperty
        attrs[key]=prop(name=label,description=descriptions.get(key,label),default=record[key],
                        min=lo,max=hi,options=set())
    for key,(label,default) in styles.COLORS.items():
        attrs[key]=FloatVectorProperty(name=label,size=3,subtype='COLOR',default=record[key],
                                      min=0.,max=1.,options=set())
    return type('TOONINK_PG_'+role.title(),(bpy.types.PropertyGroup,),
                {'__annotations__':attrs,'__module__':__name__,'_scope':role})


_GROUPS={role:_group(role) for role in styles.ROLES}


class TOONINK_PG_Target(bpy.types.PropertyGroup):
    scope: EnumProperty(items=_SCOPES)
    target: StringProperty(name='目标')
    role: EnumProperty(items=_ROLE_ITEMS,default='OBJECT')


class TOONINK_PG_Settings(bpy.types.PropertyGroup):
    suite: EnumProperty(name='画风套装',items=_items,default=1,update=_pick_suite)
    scene: PointerProperty(type=_GROUPS['SCENE'])
    character: PointerProperty(type=_GROUPS['CHARACTER'])
    object: PointerProperty(type=_GROUPS['OBJECT'])
    custom_range: BoolProperty(name='指定帧段',description='关闭时使用时间轴起止帧')
    start: IntProperty(name='起始',default=1,min=-1048572,max=1048572)
    end: IntProperty(name='结束',default=24,min=-1048572,max=1048572)
    camera: StringProperty(name='机位',description='留空跟随场景相机与切镜标记')
    protect_face: BoolProperty(name='自动保护五官',description='匹配现有物体名称和材质名称，抑制五官自己的拖影',default=True)
    targets: CollectionProperty(type=TOONINK_PG_Target)
    scope: EnumProperty(items=_SCOPES,name='覆盖方式')
    pick: StringProperty(name='选择物体')
    pick_mat: StringProperty(name='选择材质')
    role: EnumProperty(items=_ROLE_ITEMS,default='OBJECT',name='归入')
    custom_name: StringProperty(name='另存名称',default='我的画风',maxlen=60)
    preset_path: StringProperty(name='预设 JSON',subtype='FILE_PATH')
    import_alias: StringProperty(name='导入别名',description='留空保留名称',maxlen=60)
    report: StringProperty(options={'SKIP_SAVE'})
    review_path: StringProperty(name='审片目录',subtype='DIR_PATH',options={'SKIP_SAVE'})
    action_info: StringProperty(options={'SKIP_SAVE'})
    review_all: BoolProperty(name='整段输出',default=False)
    compare: BoolProperty(name='同时输出原片',default=True)


def _setting(obj,key):
    value=getattr(obj,key)
    if key in styles.COLORS:
        return list(value)
    if key in styles.FIELDS and type(styles.FIELDS[key][1]) is float:
        # RNA stores endpoints as single precision. Canonicalize the endpoint
        # itself only. Never widen validation of external requests or presets.
        for limit in styles.FIELDS[key][2:]:
            if value==struct.unpack('f',struct.pack('f',limit))[0]:
                return limit
    return value


def _collect(panel):
    result={}
    for role in styles.ROLES:
        obj=getattr(panel,role.lower())
        result[role]={k:_setting(obj,k) for k in styles.DEFAULTS}
    return result


def _options(panel,scene):
    options=dict(start=panel.start if panel.custom_range else scene.frame_start,
                 end=panel.end if panel.custom_range else scene.frame_end,camera=panel.camera,
                 protect_face=panel.protect_face,roles={},only=[],protect_materials=[],protect_objects=[])
    for entry in panel.targets:
        if entry.scope=='roles':
            options['roles'][entry.target]=entry.role
        else:
            options[entry.scope].append(entry.target)
    return options


def sync(scene):
    panel=getattr(scene,PROP)
    state=service.read_state(scene)
    settings=state['settings']
    options=service.options_for(scene,state['options'],{})
    library=state['library']
    chosen=next((name for name,data in library.items() if data==settings),None)
    if chosen:
        panel.suite=chosen
    elif all(settings[k]['brush']==settings['SCENE']['brush'] for k in styles.ROLES):
        panel.suite=settings['SCENE']['brush']
    for role in styles.ROLES:
        props=getattr(panel,role.lower())
        props.recipe=chosen or next((name for name,data in library.items() if data[role]==settings[role]),
                                    settings[role]['brush'])
        _store_fields(props,settings[role])
    panel.start=options['start']
    panel.end=options['end']
    panel.custom_range=(panel.start,panel.end)!=(scene.frame_start,scene.frame_end)
    panel.camera=options['camera']
    panel.protect_face=options['protect_face']
    panel.targets.clear()
    for scope,_,_ in _SCOPES:
        for name in options[scope]:
            entry=panel.targets.add()
            entry.scope=scope;entry.target=name
            if scope=='roles':
                entry.role=options['roles'][name]


class TOONINK_OT_Target(bpy.types.Operator):
    bl_idname='toon_ink.target'
    bl_label='调整作用范围'
    bl_options={'UNDO'}
    index: IntProperty(default=-1)
    selected: BoolProperty(default=False)

    def execute(self,context):
        panel=getattr(context.scene,PROP)
        if self.index>=0:
            if self.index>=len(panel.targets):
                return {'CANCELLED'}
            panel.targets.remove(self.index)
            return {'FINISHED'}
        if self.selected:
            if panel.scope=='protect_materials':
                names={o.active_material.name for o in context.selected_objects if o.active_material}
            else:
                names={o.name for o in context.selected_objects if o.type not in {'LIGHT','EMPTY','ARMATURE','CAMERA'}}
        else:
            names={panel.pick_mat if panel.scope=='protect_materials' else panel.pick}
        if not names or not all(names):
            self.report({'WARNING'},'先选一个目标')
            return {'CANCELLED'}
        for name in sorted(names):
            entry=next((q for q in panel.targets if q.scope==panel.scope and q.target==name),None)
            if entry is None:
                entry=panel.targets.add()
                entry.scope=panel.scope
                entry.target=name
            entry.role=panel.role
        return {'FINISHED'}


class TOONINK_OT_Command(bpy.types.Operator):
    bl_idname='toon_ink.command'
    bl_label='二维拖影与速度线'
    bl_description='作用于已保存的本地工作副本。自动核对镜头，必要时预计算'
    bl_options={'UNDO'}
    operation: StringProperty(default='apply')

    def execute(self,context):
        sc=context.scene
        panel=getattr(sc,PROP)
        wm=context.window_manager
        op=self.operation
        if op=='camera':
            stack.enable_camera_preview(context,True)
            return {'FINISHED'}
        if op=='restore':
            sync(sc)
            return {'FINISHED'}
        if not bpy.data.filepath:
            self.report({'ERROR'},'请先另存工作副本，以便在旁边建立镜头缓存')
            return {'CANCELLED'}
        try:
            if op=='quick':
                request=dict(operation='apply',preset=panel.suite)
            elif op=='refresh':
                request=dict(operation='apply',refresh=True,patch=_collect(panel))
            else:
                request=dict(operation=op)
            if op in ('apply','save_preset','export_preset'):
                request['patch']=_collect(panel)
            if request['operation'] in ('apply','analyze','precompute'):
                request['options']=_options(panel,sc)
            if op in ('save_preset','export_preset'):
                request['name']=panel.custom_name
            if op in ('import_preset','export_preset'):
                if not panel.preset_path:
                    raise ValueError('先选择预设 JSON 文件')
                request['path']=str(Path(bpy.path.abspath(panel.preset_path)).resolve())
            if op=='import_preset' and panel.import_alias.strip():
                request['name']=panel.import_alias.strip()
            if op=='original':
                request=dict(operation='preview',source_only=True,options=_options(panel,sc),
                             frames='ALL' if panel.review_all else [sc.frame_current])
            if op=='preview':
                request.update(frames='ALL' if panel.review_all else [sc.frame_current],compare=panel.compare)
            opts=request.get('options',{})
            wm.progress_begin(opts.get('start',0),max(opts.get('start',0)+1,opts.get('end',100)))
            result=service.execute(context,request,progress=wm.progress_update)
            if op in ('quick','apply','refresh'):
                if op=='quick':
                    _pick_suite(panel,context)
                stack.enable_camera_preview(context,True)
                panel.report=('沿用运动缓存' if result['reused_motion'] else '已采集运动')+' · '+str(result['active_frames'])+' 帧有笔触'
            elif op in ('analyze','precompute','inspect'):
                summ=result.get('summary',result.get('observed',{}).get('summary',{}))
                counts=summ.get('counts',{})
                panel.report='  '.join(styles.ROLE_NAMES[k]+str(counts.get(k,0)) for k in styles.ROLES)
                status=result.get('cache',result.get('observed',{}).get('cache',{}))
                panel.action_info='运动 {}  画面 {}'.format(*(status.get(k,{}).get('status','EMPTY') for k in ('motion','art')))
                if result.get('requires_apply'):
                    panel.report='已有画层已过期，请应用画风'
            elif op in ('preview','original'):
                panel.review_path=result['preview']['folder']
                panel.report='已输出 '+str(len(result['preview']['frames']))+' 帧'
            elif op in ('save_preset','import_preset','export_preset'):
                panel.report={'save_preset':'已另存到工程预设','import_preset':'已导入到套装列表','export_preset':'已导出 JSON'}[op]
            elif op=='clear':
                panel.report='已移除效果，保留预设与磁盘文件'
                panel.action_info=''
            else:
                panel.report='已启用' if op=='enable' else '已关闭'
            self.report({'INFO'},panel.report or '操作完成')
        except Exception as exc:
            panel.report='请检查操作报告'
            self.report({'ERROR'},str(exc))
            return {'CANCELLED'}
        finally:
            wm.progress_end()
            for area in context.screen.areas:
                area.tag_redraw()
        return {'FINISHED'}


def _button(layout,op,text,icon='NONE'):
    btn=layout.operator('toon_ink.command',text=text,icon=icon)
    btn.operation=op


def _fold(layout,key,label,closed=True):
    head,body=layout.panel('TOON_ink_'+key,default_closed=closed)
    head.label(text=label)
    return body


def _props(layout,owner,*fields):
    col=layout.column(align=True)
    for name in fields:
        col.prop(owner,name)


def _role(layout,panel,role):
    obj=getattr(panel,role.lower())
    heading,box=layout.panel('TOON_ink_'+role,default_closed=True)
    heading.prop(obj,'enabled',text='')
    heading.label(text=styles.ROLE_NAMES[role]+' · '+styles.LOOKS[obj.brush][0])
    if box is None:
        return
    box.enabled=obj.enabled
    _props(box,obj,'recipe','strength','length')
    if role=='CHARACTER' and obj.brush=='SAKUGA':
        box.prop(obj,'stretch')
    for suffix,label,keys in (
            ('trigger','速度响应',('threshold','ramp','curve')),
            ('shape','笔触与色面',('brush','fill','width','sharpness','ink_hold','dye','tint')),
            ('ink','速度线与配色',('line','density','ink','edge','accent','scatter','seed')),
            ('tail','停止与消散',('stop',))):
        sub=_fold(box,role+'_'+suffix,label)
        if sub is not None:
            _props(sub,obj,*keys)
            if suffix=='tail' and obj.stop!='CUT':
                sub.prop(obj,'duration')


def draw_contents(layout,context):
    sc=context.scene
    p=getattr(sc,PROP)
    try:
        state=service.read_state(sc)
        effect=stack.find(sc,state['owner'])
    except Exception as exc:
        layout.label(text=str(exc),icon='ERROR')
        return
    if not bpy.data.filepath:
        layout.label(text='先另存工作副本，再计算镜头',icon='INFO')
    layout.prop(p,'suite',text='')
    row=layout.row(align=True);row.scale_y=1.25
    _button(row,'quick','一键套用整套','PLAY')
    if effect:
        active=effect.enable_for_render or effect.enable_for_preview
        _button(row,'disable' if active else 'enable','关闭' if active else '开启',
                'HIDE_OFF' if active else 'HIDE_ON')
    row=layout.row(align=True)
    _button(row,'apply','应用分区调整','CHECKMARK')
    _button(row,'camera','相机预览','CAMERA_DATA')
    if state.get('art'):
        applied=state['settings']
        names=[applied[r]['brush'] if applied[r]['enabled'] else '关' for r in styles.ROLES]
        if len(set(names))>1:
            layout.label(text='已应用 · '+' / '.join(names))
    if p.report:
        layout.label(text=p.report[:56],icon='INFO')
    setup=_fold(layout,'scope','镜头、对象与保护')
    if setup is not None:
        setup.prop_search(p,'camera',sc,'objects',text='相机')
        if not p.camera:
            setup.label(text='跟随场景机位和切镜标记')
        setup.prop(p,'custom_range')
        if p.custom_range:
            row=setup.row(align=True);row.prop(p,'start');row.prop(p,'end')
        setup.prop(p,'protect_face')
        if state.get('summary'):
            n=len(state['summary']['guard'])+len(state['summary']['guard_materials'])
            setup.label(text='已保护 '+str(n)+' 项物体或材质')
        setup.prop(p,'scope')
        if p.scope=='protect_materials':
            setup.prop_search(p,'pick_mat',bpy.data,'materials')
        else:
            setup.prop_search(p,'pick',sc,'objects')
        if p.scope=='roles':
            setup.prop(p,'role')
        row=setup.row(align=True)
        row.operator('toon_ink.target',text='加入列表',icon='ADD')
        row.operator('toon_ink.target',text='加入所选').selected=True
        for i,item in enumerate(p.targets):
            row=setup.row(align=True)
            tag=next(t[1] for t in _SCOPES if t[0]==item.scope)
            row.label(text=tag+' · '+item.target)
            if item.scope=='roles':
                row.prop(item,'role',text='')
            row.operator('toon_ink.target',text='',icon='X').index=i
    for role in styles.ROLES:
        _role(layout,p,role)
    presets=_fold(layout,'presets','创建与交换预设')
    if presets is not None:
        presets.prop(p,'custom_name')
        _button(presets,'save_preset','另存到画风套装','ADD')
        presets.prop(p,'preset_path')
        presets.prop(p,'import_alias')
        row=presets.row(align=True)
        _button(row,'import_preset','导入')
        _button(row,'export_preset','导出新文件')
        _button(presets,'restore','还原已应用的设置','LOOP_BACK')
    control=_fold(layout,'cache','预计算与审片')
    if control is not None:
        row=control.row(align=True)
        _button(row,'analyze','分析镜头')
        _button(row,'precompute','预计算运动')
        _button(control,'inspect','检查缓存文件')
        if p.action_info:
            control.label(text=p.action_info)
        _button(control,'refresh','强制更新运动与画面','FILE_REFRESH')
        control.prop(p,'review_all')
        _button(control,'original','只输出原片 PNG','IMAGE_DATA')
        if state.get('art'):
            control.prop(p,'compare')
            _button(control,'preview','输出审片 PNG','RENDER_STILL')
        if p.review_path:
            control.prop(p,'review_path')
        if effect:
            _button(control,'clear','移除本效果，保留缓存','X')


_CLASSES=(TOONINK_PG_Target,*_GROUPS.values(),TOONINK_PG_Settings,TOONINK_OT_Target,TOONINK_OT_Command)


def register():
    global _registered,_descriptor
    if _registered:
        return
    if hasattr(bpy.types.Scene,PROP):
        raise RuntimeError('已有其他版本的二维拖影设置')
    try:
        for cls in _CLASSES:
            bpy.utils.register_class(cls)
            _classes_registered.append(cls)
        setattr(bpy.types.Scene,PROP,PointerProperty(type=TOONINK_PG_Settings))
        _descriptor=bpy.types.Scene.bl_rna.properties[PROP].as_pointer()
    except Exception:
        unregister()
        raise
    _registered=True


def unregister():
    global _registered,_descriptor
    prop=bpy.types.Scene.bl_rna.properties.get(PROP)
    if _descriptor is not None:
        if prop is None or prop.as_pointer()!=_descriptor:
            raise RuntimeError('二维拖影属性已由其他模块接管')
        delattr(bpy.types.Scene,PROP)
        _descriptor=None
    while _classes_registered:
        bpy.utils.unregister_class(_classes_registered[-1])
        _classes_registered.pop()
    _ENUM_CACHE.clear()
    _registered=False
