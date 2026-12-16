# SPDX-License-Identifier: GPL-3.0-or-later
"""An isolated compositor effect. The first color socket receives the existing stack."""
from pathlib import Path
from contextlib import contextmanager

TAG='toon_screen_smear_owner'
IMAGE='ToonInkSequence'
OVER='ToonInkOver'
SCALE='ToonInkSize'
WARP='ToonWarpSequence'
WARP_SCALE='ToonWarpSize'
MASK='ToonWarpMask'
MAP='ToonWarpUV'
MIX='ToonWarpMix'
WARP_TAG='toon_screen_smear_warp'


def _warp_path(first):
    return Path(first).with_name('warp_000001.exr')


def find(scene,owner):
    if not owner:
        return None
    matches=[fx for fx in scene.compositor_effects if fx.node_group and fx.node_group.get(TAG)==owner]
    if len(matches)>1:
        raise ValueError('有多个同源拖影效果，请先在场景效果栈解决重复引用')
    return matches[0] if matches else None


def _nodes(g,warp):
    types={IMAGE:'CompositorNodeImage',OVER:'CompositorNodeAlphaOver',SCALE:'CompositorNodeScale'}
    if warp:
        types.update({WARP:'CompositorNodeImage',WARP_SCALE:'CompositorNodeScale',
                      MASK:'CompositorNodeSeparateColor',MAP:'CompositorNodeMapUV',MIX:'ShaderNodeMix'})
    for name,kind in types.items():
        n=g.nodes.get(name)
        if not n or n.bl_idname!=kind or (kind=='CompositorNodeImage' and not n.image):
            raise ValueError('拖影节点已被单独改动，请保留原工程并在副本重新应用')
    return g.nodes


def _sequence_info(node):
    import bpy
    path=Path(bpy.path.abspath(node.image.filepath,library=node.image.library)).resolve()
    return dict(sequence=str(path),first=node.frame_start,duration=node.frame_duration,
                offset=node.frame_offset,source=node.image.source,alpha=node.image.alpha_mode,
                auto=node.use_auto_refresh,cyclic=node.use_cyclic)


def inspect_stack(scene,owner):
    fx=find(scene,owner)
    if not fx:
        return None
    g=fx.node_group
    warp=bool(g.get(WARP_TAG) or g.nodes.get(WARP))
    nodes=_nodes(g,warp)
    info=dict(name=fx.name,render=bool(fx.enable_for_render),preview=bool(fx.enable_for_preview),
              compositor=scene.render.use_compositing,scale=nodes[SCALE].inputs['Type'].default_value,
              links=len(g.links),users=g.users,**_sequence_info(nodes[IMAGE]))
    if warp:
        info.update({'warp_'+k:v for k,v in _sequence_info(nodes[WARP]).items()})
        info.update(warp_colorspace=nodes[WARP].image.colorspace_settings.name,
                    warp_interpolation=nodes[MAP].inputs['Interpolation'].default_value)
    return info


def _connections(nodes,source,output,warp):
    color=source.outputs[0]
    if warp:
        uv=nodes[WARP_SCALE].outputs['Image']
        mix=nodes[MIX]
        # In 5.3 RGBA uses A_Color, B_Color and Result_Color (other types share their labels).
        yield nodes[WARP].outputs['Image'],nodes[WARP_SCALE].inputs['Image']
        yield uv,nodes[MAP].inputs['UV']
        yield uv,nodes[MASK].inputs['Image']
        yield color,nodes[MAP].inputs['Image']
        yield nodes[MASK].outputs['Alpha'],mix.inputs[0]
        yield color,mix.inputs[6]
        yield nodes[MAP].outputs['Image'],mix.inputs[7]
        color=mix.outputs[2]
    yield color,nodes[OVER].inputs['Background']
    yield nodes[IMAGE].outputs['Image'],nodes[SCALE].inputs['Image']
    yield nodes[SCALE].outputs['Image'],nodes[OVER].inputs['Foreground']
    yield nodes[OVER].outputs[0],output.inputs[0]


def _settings(node,inputs):
    return all(node.inputs[name].default_value==v for name,v in inputs.items())


def verify(scene,owner,first,start,end,warp=False):
    actual=inspect_stack(scene,owner)
    timing=dict(first=start-1,duration=end-start+3,offset=0,auto=True,cyclic=False,source='SEQUENCE')
    expected=dict(timing,alpha='PREMUL',scale='Render Size')
    if warp:
        expected.update({'warp_'+k:v for k,v in timing.items()})
        expected.update(warp_alpha='CHANNEL_PACKED',warp_colorspace='Non-Color',warp_interpolation='Bilinear')
    if (not actual or Path(actual['sequence'])!=Path(first).resolve() or
            ('warp_sequence' in actual)!=warp or
            (warp and Path(actual['warp_sequence'])!=_warp_path(first).resolve()) or
            any(actual[k]!=v for k,v in expected.items())):
        raise ValueError('拖影序列路径、帧范围或格式已修改，请重新应用')
    g=find(scene,owner).node_group
    nodes=g.nodes
    source=next((n for n in nodes if n.bl_idname=='NodeGroupInput'),None)
    output=next((n for n in nodes if n.bl_idname=='NodeGroupOutput' and n.is_active_output),None)
    edge={'Extension X':'Clip','Extension Y':'Clip'}
    scale={**edge,'Type':'Render Size','Frame Type':'Stretch'}
    if (not source or not output or source.outputs[0].type!='RGBA' or output.inputs[0].type!='RGBA' or
            any(n.mute for n in nodes) or nodes[IMAGE].image.get(TAG)!=owner or
            not _settings(nodes[SCALE],dict(scale,Interpolation='Bilinear')) or
            not _settings(nodes[OVER],{'Type':'Over','Factor':1.0,'Straight Alpha':False})):
        raise ValueError('效果节点已被替换或旁路，请重新应用')
    if warp:
        mix=nodes[MIX]
        if (not g.get(WARP_TAG) or nodes[WARP].image.get(TAG)!=owner or
                nodes[WARP].image.use_half_precision or nodes[MASK].mode!='RGB' or
                not _settings(nodes[WARP_SCALE],dict(scale,Interpolation='Nearest')) or
                not _settings(nodes[MAP],edge) or
                mix.data_type!='RGBA' or mix.blend_type!='MIX' or not mix.clamp_factor or mix.clamp_result):
            raise ValueError('二维拉伸的采样或混合设置已改变，请重新应用')
    links=list(_connections(nodes,source,output,warp))
    if len(links)!=len(g.links) or not all(
            any(l.from_socket==lhs and l.to_socket==rhs and l.is_valid and not l.is_muted for l in g.links)
            for lhs,rhs in links):
        raise ValueError('拖影合成连线已改变，请重新应用')
    return actual


def _release(group):
    import bpy
    if not group or group.users or not group.get(TAG) or group.library:
        return
    owner=group.get(TAG)
    images={n.image for n in group.nodes if n.bl_idname=='CompositorNodeImage' and n.image}
    bpy.data.node_groups.remove(group)
    for img in images:
        if not img.users and not img.library and img.get(TAG)==owner:
            bpy.data.images.remove(img)


@contextmanager
def edit(scene,owner,property_name):
    """Retain the previous datablocks until the new scene state and links have passed validation."""
    old=find(scene,owner)
    prior=old.node_group if old else None
    prior_flags=(old.enable_for_render,old.enable_for_preview) if old else None
    flags=(scene.camera,scene.render.use_compositing)
    saved=scene.get(property_name)
    original={e.as_pointer() for e in scene.compositor_effects}
    pending=[]
    try:
        yield pending
    except Exception:
        if old and prior and any(f.node_group==prior or f.node_group and f.node_group.get(TAG)==owner
                                 for f in scene.compositor_effects):
            replaced=old.node_group
            old.node_group=prior
            old.enable_for_render,old.enable_for_preview=prior_flags
            if replaced!=prior:
                _release(replaced)
        for fx in list(scene.compositor_effects):
            if fx.as_pointer() not in original and fx.node_group and fx.node_group.get(TAG):
                created=fx.node_group
                scene.compositor_effects.remove(fx)
                _release(created)
        scene.camera,scene.render.use_compositing=flags
        if saved is not None:
            scene[property_name]=saved
        elif property_name in scene:
            del scene[property_name]
        raise
    else:
        if pending and old:
            scene.compositor_effects.remove(old)
        _release(prior)


def allow_enable(scene,owner):
    own=find(scene,owner)
    if not scene.render.use_compositing and any(
            e!=own and e.node_group and (e.enable_for_preview or e.enable_for_render)
            for e in scene.compositor_effects):
        raise ValueError('原工程已关闭合成，开启会连带启用已有效果。请先在副本中核对其他效果和文件输出')


def restore_switch(scene,state):
    if state.pop('restore_compositor',False):
        if not any(f.node_group and f.node_group.get(TAG)!=state['owner'] and
                   (f.enable_for_render or f.enable_for_preview) for f in scene.compositor_effects):
            scene.render.use_compositing=False


def _sequence(group,name,path,start,end,location):
    import bpy
    warp=name==WARP
    node=group.nodes.new('CompositorNodeImage')
    node.name=name
    node.location=location
    node.width=230
    node.label='采样位置与遮罩 · UV / A' if warp else '拖影与速度线 · 线性预乘'
    # Load independently so a style change never reuses decoded frames.
    node.image=bpy.data.images.load(str(path),check_existing=False)
    img=node.image
    img[TAG]=group[TAG]
    img.name=('拉伸序列 · ' if warp else '拖影序列 · ')+group[TAG][:8]
    img.source='SEQUENCE'
    img.alpha_mode='CHANNEL_PACKED' if warp else 'PREMUL'
    if warp:
        img.colorspace_settings.name='Non-Color'
        img.use_half_precision=False
    node.frame_start=start-1
    node.frame_duration=end-start+3
    node.frame_offset=0
    node.use_auto_refresh=True
    node.use_cyclic=False


def _scale(group,name,location):
    node=group.nodes.new('CompositorNodeScale')
    node.name=name
    node.location=location
    node.inputs['Type'].default_value='Render Size'
    node.inputs['Frame Type'].default_value='Stretch'
    # Never filter UV against an unpainted neighbor whose packed coordinates are zero.
    node.inputs['Interpolation'].default_value='Nearest' if name==WARP_SCALE else 'Bilinear'


def _add_warp(group,first,start,end):
    group[WARP_TAG]=True
    _sequence(group,WARP,_warp_path(first),start,end,(-1220,420))
    _scale(group,WARP_SCALE,(-930,420))
    sep=group.nodes.new('CompositorNodeSeparateColor')
    sep.name=MASK
    sep.location=(-630,430)
    sep.label='拉伸遮罩'
    uv=group.nodes.new('CompositorNodeMapUV')
    uv.name=MAP
    uv.location=(-630,750)
    uv.label='原画反向采样'
    uv.inputs['Interpolation'].default_value='Bilinear'
    mix=group.nodes.new('ShaderNodeMix')
    mix.name=MIX
    mix.location=(-345,610)
    mix.label='按遮罩拉伸原画'
    mix.data_type='RGBA'
    mix.blend_type='MIX'
    mix.clamp_factor=True
    mix.clamp_result=False


def attach(scene,owner,first,start,end,enabled=True,warp=False):
    import bpy
    existing=find(scene,owner)
    old=existing.node_group if existing else None
    flags=(existing.enable_for_render,existing.enable_for_preview) if existing else None
    prior=scene.render.use_compositing
    allow_enable(scene,owner)
    group=bpy.data.node_groups.new('拖影 · '+owner[:8],'CompositorNodeTree')
    group[TAG]=owner
    fx=None
    try:
        group.interface.new_socket(name='Image',in_out='INPUT',socket_type='NodeSocketColor')
        group.interface.new_socket(name='Image',in_out='OUTPUT',socket_type='NodeSocketColor')
        source=group.nodes.new('NodeGroupInput')
        source.location=(-1220,830) if warp else (-630,230)
        output=group.nodes.new('NodeGroupOutput')
        output.location=(320,210)
        source.label='原镜头'
        output.label='合成结果'
        _sequence(group,IMAGE,first,start,end,(-630,-40))
        _scale(group,SCALE,(-345,-40))
        if warp:
            _add_warp(group,first,start,end)
        over=group.nodes.new('CompositorNodeAlphaOver')
        over.name=OVER;over.location=(20,210);over.label='原画上叠加'
        for lhs,rhs in _connections(group.nodes,source,output,warp):
            group.links.new(lhs,rhs)
        fx=existing if existing else scene.compositor_effects.new('二维拖影 · '+owner[:8])
        fx.node_group=group
        fx.enable_for_render=enabled
        fx.enable_for_preview=enabled
        scene.render.use_compositing=True
        return verify(scene,owner,first,start,end,warp=warp)
    except Exception:
        if fx and old:
            fx.node_group=old
            fx.enable_for_render,fx.enable_for_preview=flags
        elif fx:
            scene.compositor_effects.remove(fx)
        scene.render.use_compositing=prior
        _release(group)
        raise


def set_enabled(scene,owner,on):
    fx=find(scene,owner)
    if not fx:
        raise ValueError('请先应用一次画风')
    if on:
        allow_enable(scene,owner)
    fx.enable_for_render=on
    fx.enable_for_preview=on
    if on:
        scene.render.use_compositing=True


def enable_camera_preview(context,focus=False):
    areas=0
    if context.screen:
        for area in context.screen.areas:
            if area.type!='VIEW_3D' or (focus and context.area and context.area.type=='VIEW_3D' and area!=context.area):
                continue
            space=area.spaces.active
            space.shading.use_compositor='CAMERA'
            if focus:
                space.region_3d.view_perspective='CAMERA'
                space.shading.type='RENDERED'
                space.shading.use_scene_lights_render=True
                space.shading.use_scene_world_render=True
                space.shading.render_pass='COMBINED'
            area.tag_redraw()
            areas+=1
    return areas
