# SPDX-License-Identifier: GPL-3.0-or-later
"""One public, strict service for the sidebar and saved-file worker."""
from pathlib import Path
from contextlib import nullcontext
import copy
import json
import os
import uuid

from . import motion_cache as cache
from . import motion_scan as scanner
from . import motion_stack as stack
from . import motion_style as style
from .motion_contract import ART_FIELDS, FIELDS, READ_ONLY, check_request
from .motion_source import digest,override,restore_time

KEY='toon_screen_smear_v1'
PROTOCOL='toon-screen-smear.scene/1'


def read_state(scene):
    if KEY not in scene:
        return dict(schema=PROTOCOL,library={},settings=style.suite('CEL'),options={},owner='',enabled=False)
    raw=scene[KEY]
    if not isinstance(raw,str):
        raise ValueError('无法读取场景中的拖影设置')
    state=json.loads(raw)
    if state.get('schema')!=PROTOCOL:
        raise ValueError('不支持的拖影设置版本')
    state['settings']=style.validate(state['settings'])
    for name,entry in state['library'].items():
        style.check_name(name)
        state['library'][name]=style.validate(entry)
    return state


def write_state(scene,state):
    scene[KEY]=json.dumps(state,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))


def options_for(scene,current,request):
    patch=request.get('options',{})
    settings=dict(start=scene.frame_start,end=scene.frame_end,camera='',protect_face=True,roles={},
                  only=[],protect_objects=[],protect_materials=[])
    for change in (current,patch):
        if type(change) is not dict or set(change)-set(settings):
            raise ValueError('未知镜头选项，允许字段 '+', '.join(settings))
        settings.update(copy.deepcopy(change))
    if type(settings['camera']) is not str or type(settings['protect_face']) is not bool:
        raise ValueError('camera 需要名称，protect_face 需要布尔值')
    lo,hi=settings['start'],settings['end']
    if type(lo) is not int or type(hi) is not int or not -1048572<=lo<=hi<=1048572:
        raise ValueError('请指定递增的整数起止帧')
    for key in ('only','protect_objects','protect_materials'):
        seq=settings[key]
        if type(seq) is not list or not all(type(n) is str and n.strip() for n in seq) or len(set(seq))!=len(seq):
            raise ValueError('应提供不重复的名称列表 '+key)
        settings[key]=sorted(seq)
    roles=settings['roles']
    if type(roles) is not dict or any(type(n) is not str or not n.strip() or r not in (*style.ROLES,'OFF')
                                      for n,r in roles.items()):
        raise ValueError('roles 应从物体名映射到 SCENE、CHARACTER、OBJECT 或 OFF')
    return settings


def link(path,base):
    path=Path(path).resolve()
    try:
        return '//'+Path(os.path.relpath(path,base)).as_posix()
    except ValueError:
        return str(path)


def resolve(ref,base):
    value=ref['path']
    if value.startswith('//'):
        return (Path(base)/value[2:]).resolve()
    p=Path(value)
    if not p.is_absolute():
        raise ValueError('缓存路径无效')
    return p.resolve()


def reference(path,base):
    return dict(path=link(path,base),sha256=digest(path))


def locate(state,base,which):
    if which not in state:
        return None,None
    ref=state[which]
    file=resolve(ref,base)
    content=cache.checked(file,ref['sha256'],cache.MOTION if which=='motion' else cache.ART)
    return file,content


_MOTION_TEXT='toon_motion_manifest'


def _motion_anchor(scene):
    import bpy
    text=scene.get(_MOTION_TEXT)
    if isinstance(text,bpy.types.Text) and not text.library and text.get(_MOTION_TEXT):
        return text


def _anchor_motion(scene,state,base):
    """Use a native external JSON text reference only until an image sequence exists.

    Blender rebases ID filepaths on Save As. The serialized Scene property alone
    is opaque to that operation. Never write back to the external JSON.
    """
    import bpy
    old=_motion_anchor(scene)
    ref=state.get('motion') if not state.get('art') else None
    if _MOTION_TEXT in scene and old is None and scene.get(_MOTION_TEXT) is not None:
        raise ValueError('场景中已有同名的自定义运动引用')
    if ref:
        target=resolve(ref,base)
        if (old and old.get(_MOTION_TEXT)==ref['sha256'] and old.filepath and
                Path(bpy.path.abspath(old.filepath)).resolve()==target):
            return
        native_base=Path(bpy.data.filepath).parent if bpy.data.filepath else None
        new=bpy.data.texts.load(str(target),internal=False)
        try:
            new.name='二维运动清单 · '+ref['sha256'][:8]+'.json'
            new.use_fake_user=False
            new.use_module=False
            new[_MOTION_TEXT]=ref['sha256']
            new.filepath=link(target,native_base) if native_base else str(target)
            scene[_MOTION_TEXT]=new
        except Exception:
            if not new.users:
                bpy.data.texts.remove(new,do_unlink=False)
            raise
    elif _MOTION_TEXT in scene:
        del scene[_MOTION_TEXT]
    if old and not old.users and not old.is_dirty:
        bpy.data.texts.remove(old,do_unlink=False)


def reconcile(scene,state,base):
    """After native Save As, follow a verified manifest, or the rebased image sequence."""
    import bpy
    if state.get('motion') and not state.get('art'):
        anchor=_motion_anchor(scene)
        record=state['motion']
        if anchor and anchor.filepath and anchor.get(_MOTION_TEXT)==record['sha256']:
            current=Path(bpy.path.abspath(anchor.filepath)).resolve()
            if (current.name=='motion.json' and current!=resolve(record,base) and
                    current.is_file() and not current.is_symlink() and digest(current)==record['sha256']):
                record['path']=link(current,base)
        return
    if not state.get('art') or not state.get('owner'):
        return
    fx=stack.find(scene,state['owner'])
    node=fx.node_group.nodes.get(stack.IMAGE) if fx else None
    if not node or not getattr(node,'image',None):
        return
    img=node.image
    native=Path(bpy.path.abspath(img.filepath,library=img.library)).resolve().parent/'look.json'
    old=resolve(state['art'],base)
    if native==old or not native.is_file() or native.is_symlink() or digest(native)!=state['art']['sha256']:
        return
    if state.get('motion') and state['motion']['path'].startswith('//') and state['art']['path'].startswith('//'):
        prior=resolve(state['motion'],base)
        new=(native.parent/os.path.relpath(prior,old.parent)).resolve()
        if new.is_file() and not new.is_symlink() and digest(new)==state['motion']['sha256']:
            state['motion']['path']=link(new,base)
    state['art']['path']=link(native,base)


def other_scenes(current,old_base,new_base,remap=False):
    """Rebase only scene-local serialized links. Linked scenes belong to their source libraries."""
    import bpy
    witnesses={}
    for sc in bpy.data.scenes:
        if sc==current or sc.library or sc.override_library or KEY not in sc:
            continue
        data=read_state(sc)
        reconcile(sc,data,old_base)
        resolved={}
        for key in ('motion','art'):
            if key not in data:
                continue
            file=resolve(data[key],old_base)
            resolved[key]=str(file)
            if remap:
                data[key]['path']=link(file,new_base)
        if remap:
            write_state(sc,data)
        witnesses[sc.name]=dict(identity=scanner.sha(data),paths=resolved)
    return witnesses


def _check(state,base,scan=None,options=None):
    status={}
    for key in ('motion','art'):
        if not state.get(key):
            status[key]={'status':'EMPTY'}
            continue
        try:
            path,data=locate(state,base,key)
            status[key]=dict(status='OK',manifest=str(path),sha256=state[key]['sha256'],
                             count=len(data['frames']),start=data['start'],end=data['end'])
            if key=='motion':
                status[key]['signature']=data['signature']
                if scan and data['signature']!=scan['signature']:
                    status[key]['status']='STALE'
            else:
                status[key].update(warp='warp_zero' in data,
                                   warped_frames=sum(1 for row in data['frames'] if row.get('warped')))
                if scan and data['key']!=cache.art_key(scan,options or state['options'],state['settings']):
                    status[key]['status']='STALE'
        except (OSError,ValueError,KeyError,TypeError) as error:
            status[key]=dict(status='INVALID',error=str(error))
    return status


def inspect(context,state,base,*,check=True):
    sc=context.scene
    effect=stack.inspect_stack(sc,state['owner'])
    report=dict(context={'scene':sc.name,'view_layer':context.view_layer.name,'frame':sc.frame_current,
                         'subframe':sc.frame_subframe},
            engine=sc.render.engine,camera=sc.camera.name if sc.camera else None,
            range=[sc.frame_start,sc.frame_end],settings=state['settings'],presets=sorted(state['library']),
            options=options_for(sc,state['options'],{}),stack=effect,identity=scanner.sha(state),
            active=bool(effect and effect['render'] and effect['compositor']),
            summary=state.get('summary',{}))
    if check:
        report['cache']=_check(state,base)
    return report


def summary(scan,opts):
    roles,guard,mats=scanner.assign(scan,opts)
    return dict(cameras=scan['cameras'],cuts=scan['camera_cuts'],fps=scan['fps'],engine=scan['engine'],
                range=[scan['start'],scan['end']],output=scan['output'],geometry=scan['geometry'],
                signature=scan['signature'],guard=sorted(guard),guard_materials=sorted(mats),
                counts={key:list(roles.values()).count(key) for key in (*style.ROLES,'OFF')})


def _scan(context,opts):
    manual=_checked_camera(context.scene,opts)
    return scanner.scan(context,opts['start'],opts['end'],manual.name if manual else '')


def _artwork(state,request):
    return style.compose(state['settings'],request.get('preset'),request.get('mix'),request.get('patch'),state['library'])


def _require_ready(ctx,state,base):
    if not state.get('art') or not state.get('motion'):
        raise ValueError('请先应用画风')
    motion,source=locate(state,base,'motion')
    art,images=locate(state,base,'art')
    # Check what F12 will actually render, not a forced camera substitution.
    scan=_scan(ctx,dict(state['options'],camera=''))
    if source['signature']!=scan['signature'] or cache.art_key(scan,state['options'],state['settings'])!=images['key']:
        raise ValueError('镜头或画风已修改，请重新应用以更新相应缓存')
    stack.verify(ctx.scene,state['owner'],art.parent/'ink_000001.exr',scan['start'],scan['end'],
                 warp='warp_zero' in images)
    return scan


def _checked_camera(sc,opts):
    if not opts['camera']:
        return
    camera=sc.objects.get(opts['camera'])
    if camera is None or camera.type!='CAMERA':
        raise ValueError('机位不存在 '+opts['camera'])
    markers=sorted((m for m in sc.timeline_markers if m.camera and not m.camera.hide_render),
                   key=lambda m:m.frame)
    if markers:
        before=[m for m in markers if m.frame<=opts['start']]
        active=[before[-1] if before else markers[0]]
        active.extend(m for m in markers if opts['start']<m.frame<=opts['end'])
        if any(m.camera!=camera for m in active):
            raise ValueError('指定机位与区间内切镜标记不一致，请留空机位跟随场景，或在副本拆分镜头')
        # On a matching marked shot Blender owns the camera, including adjacent samples.
        return None
    return camera


def _set_camera(sc,opts):
    camera=_checked_camera(sc,opts)
    if camera:
        sc.camera=camera


def _store_preset(state,name,settings):
    name=style.check_name(name)
    if name in state['library']:
        raise ValueError('工程中已存在同名预设，请换名另存')
    state['library'][name]=style.validate(settings)


def _detach(scene,state,pending,retain_motion=False):
    stack.restore_switch(scene,state)
    pending.append(True)
    for key in (('art',) if retain_motion else ('art','motion','summary')):
        state.pop(key,None)
    state.update(enabled=False,owner='')


def execute(context,request,destination=None,progress=None):
    """Update one scene only. Files are immutable and named uniquely next to the candidate."""
    operation=check_request(request)
    sc=context.scene
    state=read_state(sc)
    if operation in READ_ONLY:
        return _execute(context,request,destination,progress,state,[])
    if sc.library or sc.override_library or sc.is_evaluated:
        raise ValueError('需要可编辑的本地场景副本')
    with stack.edit(sc,state['owner'],KEY) as pending:
        result=_execute(context,request,destination,progress,state,pending)
        if operation in ('precompute','apply','clear'):
            import bpy
            folder=Path(destination).resolve() if destination else Path(bpy.data.filepath).parent
            _anchor_motion(sc,state,folder)
        return result


def _execute(context,request,destination,progress,state,pending):
    import bpy
    sc=context.scene
    operation=request['operation']
    old_base=Path(bpy.data.filepath).parent if bpy.data.filepath else None
    base=Path(destination).resolve() if destination else old_base
    if not base or not base.is_absolute() or not base.is_dir():
        raise ValueError('请先保存工作副本，缓存写在副本旁')
    if old_base is None:
        old_base=base
    reconcile(sc,state,old_base)
    previous=copy.deepcopy(state)
    opts=options_for(sc,state['options'],request)
    report={'operation':operation}
    if operation=='inspect':
        return dict(report,observed=inspect(context,state,old_base))
    if operation=='analyze':
        scan=_scan(context,opts)
        report.update(analysis=scan,summary=summary(scan,opts),cache=_check(state,old_base,scan,opts))
        report['roles']=scanner.assign(scan,opts)[0]
        return report
    if operation=='preview':
        if request.get('source_only'):
            return dict(report,preview=render_review(context,dict(state,options=opts),request,base))
        if state.get('art'):
            fx=stack.find(sc,state['owner'])
            if fx and not (sc.render.use_compositing and fx.enable_for_render):
                raise ValueError('效果或场景合成已关闭。请先启用效果，或仅输出原片（source_only）。')
        scan=_require_ready(context,state,old_base)
        return dict(report,preview=render_review(context,state,request,base),signature=scan['signature'])
    if operation=='export_preset':
        record=style.save_file(request['path'],request['name'],_artwork(state,request))
        return dict(report,exported=request['path'],name=record['name'],sha256=digest(request['path']))
    # Blender remaps native Image links on Save As.
    for key in ('motion','art'):
        if key in state:
            state[key]['path']=link(resolve(previous[key],old_base),base)
    if operation=='clear':
        _detach(sc,state,pending)
    elif operation=='save_preset':
        _store_preset(state,request['name'],_artwork(state,request))
    elif operation=='import_preset':
        name,settings=style.read_file(request['path'])
        _store_preset(state,request.get('name',name),settings)
    elif operation in ('enable','disable'):
        if operation=='enable':
            _require_ready(context,previous,old_base)
        state['enabled']=operation=='enable'
        if state['enabled'] and not sc.render.use_compositing:
            state['restore_compositor']=True
        stack.set_enabled(sc,state['owner'],state['enabled'])
        if not state['enabled']:
            stack.restore_switch(sc,state)
    else:
        settings=_artwork(state,request)
        if operation=='apply':
            stack.allow_enable(sc,state['owner'])
        original_camera=sc.camera
        try:
            _set_camera(sc,opts)
            scan=_scan(context,opts)
            state['summary']=summary(scan,opts)
            prior=None
            reason='未采集' if not previous.get('motion') else '主动刷新'
            if not request.get('refresh') and previous.get('motion'):
                try:
                    source_path,prior=locate(previous,old_base,'motion')
                    if prior['signature']!=scan['signature']:
                        prior=None
                        reason='镜头输入改变'
                except (OSError,ValueError,KeyError,TypeError) as exc:
                    reason='运动缓存不可用 '+str(exc)
            report.update(reused_motion=prior is not None,reason='复用已核对的运动数据' if prior else reason)
            if not prior:
                source_path,prior=cache.record(context,scan,opts,base)
                after=_scan(context,opts)
                if scan['signature']!=after['signature']:
                    raise ValueError('采集前后镜头求值不一致，先检查模拟缓存和动画约束')
            report['capture_count']=0 if report['reused_motion'] else len(prior['frames'])
            state.update(options=opts,motion=reference(source_path,base))
            if operation=='precompute':
                sc.camera=original_camera
                if previous.get('art'):
                    invalid=not report['reused_motion'] or previous.get('options')!=opts
                    if not invalid:
                        try:
                            _require_ready(context,previous,old_base)
                        except (OSError,TypeError,ValueError,KeyError):
                            invalid=True
                    if invalid:
                        _detach(sc,state,pending,retain_motion=True)
                        report['requires_apply']=True
            else:
                art=None
                if previous.get('art') and report['reused_motion']:
                    try:
                        art_path,record=locate(previous,old_base,'art')
                        if record['key']==cache.art_key(scan,opts,settings):
                            art=record
                    except (OSError,ValueError,KeyError,TypeError):
                        pass
                report.update(reused_art=art is not None)
                if art is None:
                    art_path,art=cache.make_layer(source_path,scan,opts,settings,base,progress)
                owner=state['owner'] or uuid.uuid4().hex
                if not sc.render.use_compositing:
                    state['restore_compositor']=True
                stretch='warp_zero' in art
                stack.attach(sc,owner,art_path.parent/'ink_000001.exr',scan['start'],scan['end'],warp=stretch)
                nodes=stack.find(sc,owner).node_group.nodes
                node=nodes[stack.IMAGE]
                first=art_path.parent/'ink_000001.exr'
                node.image.filepath=link(first,old_base) if bpy.data.filepath else str(first)
                if stretch:
                    uv=art_path.parent/'warp_000001.exr'
                    nodes[stack.WARP].image.filepath=link(uv,old_base) if bpy.data.filepath else str(uv)
                stack.verify(sc,owner,first,scan['start'],scan['end'],warp=stretch)
                state.update(owner=owner,art=reference(art_path,base),settings=settings,enabled=True)
                stack.enable_camera_preview(context,focus=False)
                report['active_frames']=sum(1 for frame in art['frames'] if frame['painted'])
        except Exception:
            if sc.camera!=original_camera:
                sc.camera=original_camera
            raise
    write_state(sc,state)
    report['observed']=inspect(context,state,base)
    return report


def _safe_stack(scene):
    """A review must never trigger unrelated File Output path writes."""
    checked=set()
    def visit(group):
        if not group or group.as_pointer() in checked:
            return
        checked.add(group.as_pointer())
        for node in group.nodes:
            if node.mute:
                continue
            if node.bl_idname=='CompositorNodeOutputFile':
                raise ValueError('当前合成含独立文件输出节点。预览前请在副本中旁路该输出，避免改写已有文件')
            if node.type=='GROUP':
                visit(node.node_tree)
    for effect in scene.compositor_effects:
        if effect.enable_for_render:
            visit(effect.node_group)


def render_review(context,state,request,base):
    import bpy
    sc=context.scene
    frames=request.get('frames',[sc.frame_current])
    if frames=='ALL':
        frames=list(range(state['options']['start'],state['options']['end']+1))
    if (type(frames) is not list or not frames or any(type(i) is not int or abs(i)>1048574 for i in frames)
            or len(set(frames))!=len(frames)):
        raise ValueError('frames 使用不重复的整数帧列表或 ALL')
    if sc.render.use_compositing:
        _safe_stack(sc)
    fx=stack.find(sc,state['owner'])
    raw=request.get('source_only',False)
    root=Path(base)/('review_'+uuid.uuid4().hex[:12])
    root.mkdir()
    result={'folder':str(root),'frames':frames,'fps':sc.render.fps/sc.render.fps_base,
            'view_transform':sc.view_settings.view_transform}
    # The preview pass renders the saved effect, with the scene's own display transform.
    # Avoid changing the scene image settings for interactive previews.
    r=sc.render
    with restore_time(sc),override(r,use_sequencer=False,use_file_extension=True,filepath=r.filepath), \
         (override(fx,enable_for_render=fx.enable_for_render) if fx else nullcontext()):
        if raw:
            _set_camera(sc,state['options'])
        fmt=r.image_settings
        values={k:getattr(fmt,k) for k in ('media_type','file_format','color_mode','color_depth')}
        try:
            fmt.media_type='IMAGE';fmt.file_format='PNG';fmt.color_mode='RGBA';fmt.color_depth='8'
            modes=[('source',False)] if raw else [('result',bool(fx.enable_for_render))]
            if request.get('compare'):
                modes.insert(0,('source',False))
            for name,on in modes:
                if fx:
                    fx.enable_for_render=on
                dest=root/name;dest.mkdir()
                paths=[]
                for frame in frames:
                    sc.frame_set(frame)
                    file=dest/f'{name}_{frame:06d}.png'
                    r.filepath=str(file)
                    if bpy.ops.render.render(write_still=True,scene=sc.name)!= {'FINISHED'} or not file.is_file():
                        raise RuntimeError('预览渲染失败 '+str(frame))
                    paths.append(str(file))
                result[name]=paths
        finally:
            for key,val in values.items():
                if getattr(fmt,key)!=val:
                    setattr(fmt,key,val)
    return result
