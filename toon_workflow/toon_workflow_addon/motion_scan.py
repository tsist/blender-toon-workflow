# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only input witnesses and automatic object / region assignment for motion ink."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from . import motion_subdiv
from .motion_source import digest,restore_time,check_capture

CAPTURE_VERSION=2
FACE=re.compile(r'透发|透過|五官|眉|睫|眼|瞳|虹膜|鼻|嘴|口腔|口型|口线|唇|牙|舌|顔|脸|目元|眉毛|eyebrow|eyelid|eyelash|eye|brow|lashes|iris|pupil|nose|mouth|teeth|tongue|lip(?:s|[._ -]|$)|(?:^|[_. -])face(?:$|[_. -])',re.I)
CHARACTER=re.compile(r'人物|角色|手指|手掌|身体|头发|髪|肌着|袖口|前臂|骨架|(?:^|[_. -])(?:character|hero|palm|fingers?|hands?|forearm|arm|head|legs?|feet|foot|jacket|cloth|sleeve|torso|hair|glove)(?:$|[_. -])',re.I)
ENVIRONMENT=re.compile(r'布景|背景|街景|环境|远景|前景|(?:^|[_. -])(?:env|environment|building|sky|ground|city|road|landscape|scenery|background|foreground|terrain|bg|floor)(?:$|[_. -])',re.I)


def sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                        separators=(',',':'),allow_nan=False).encode('utf8')).hexdigest()


def _update(h,*values):
    h.update(json.dumps(values,ensure_ascii=False,separators=(',',':'),
                        allow_nan=False).encode('utf8')+b'\n')


def _mesh(mesh):
    h=hashlib.sha256()
    for rows,attr,order,dtype in ((mesh.vertices,'co',3,'<f4'),(mesh.loops,'vertex_index',1,'<i4'),
                               (mesh.polygons,'loop_total',1,'<i4'),(mesh.polygons,'material_index',1,'<i4')):
        data=np.empty(len(rows)*order,dtype)
        if data.size:
            rows.foreach_get(attr,data)
        h.update(data.tobytes())
    return h.hexdigest()


def _matrix(m):
    return [round(float(n),6) for row in m for n in row]


def _attributes(mesh,reference=None):
    """UVs and paint attributes affect the sampled color even without any point motion."""
    h=hashlib.sha256()
    for layer in mesh.uv_layers:
        _update(h,layer.name,layer.active_render)
        data=np.empty(2*len(layer.uv),'<f4')
        if data.size:
            layer.uv.foreach_get('vector',data)
        if reference:
            data=motion_subdiv.stable(data,reference.get(layer.name))
        h.update(data.tobytes())
    for layer in mesh.color_attributes:
        _update(h,layer.name,layer.domain,layer.data_type)
        data=np.empty(4*len(layer.data),'<f4')
        if data.size:
            layer.data.foreach_get('color',data)
        h.update(data.tobytes())
    return h.hexdigest()


def _image(image,assets,user=None):
    import bpy
    # Read every *used* sequence member, including changes to timing on the node.
    # The evaluated ImageUser holds Blender's frame number, including offsets/cycles.
    source=[image.name,image.source,image.colorspace_settings.name,image.alpha_mode]
    animated=user is not None and image.source in ('MOVIE','SEQUENCE')
    if animated:
        source.append([user.frame_start,user.frame_offset,user.frame_duration,
                       user.use_cyclic,user.use_auto_refresh,user.frame_current])
    if image.packed_file:
        key=('packed',image.as_pointer())
        if key not in assets:
            assets[key]=hashlib.sha256(image.packed_file.data).hexdigest()
        source.append(assets[key])
    elif image.filepath and image.source in ('FILE','MOVIE','SEQUENCE'):
        path=(image.filepath_from_user(image_user=user) if animated and image.source=='SEQUENCE'
              else bpy.path.abspath(image.filepath,library=image.library))
        file=Path(path).resolve()
        key=('file',file)
        if key not in assets:
            assets[key]=digest(file) if file.is_file() else ['missing',str(file)]
        source.append(assets[key])
    else:
        source.append([Path(image.filepath).name,list(image.size)])
    return source


def _fields(owner,names):
    result=[]
    for key in names:
        value=getattr(owner,key,None)
        if isinstance(value,(bool,float,int,str)):
            result.append((key,value))
    return result


def _render_layers(layer,graph):
    """Collection visibility, layer holdouts and membership can bypass viewport evaluation."""
    entries=[]
    restricted=False
    todo=[(layer.layer_collection,())]
    while todo:
        lc,parents=todo.pop()
        col=lc.collection
        path=parents+(col.name,)
        flags=(col.evaluated_get(graph).hide_render,lc.exclude,lc.holdout,lc.indirect_only)
        restricted|=any(flags)
        entries.append((path,flags,col))
        todo.extend((sub,path) for sub in lc.children)
    if restricted:
        return sorted((path,flags,sorted(o.name for o in col.objects)) for path,flags,col in entries)
    return []


# These modifiers do not supply their own UV maps. Bevel merges interpolated corners
# by summing single-precision UVs. Identical originals can differ by an ULP on reload.
_DEFORM_ONLY={'BEVEL','ARMATURE','CAST','CURVE','LATTICE','DISPLACE','SHRINKWRAP',
              'SIMPLE_DEFORM','SMOOTH','CORRECTIVE_SMOOTH','LAPLACIANSMOOTH','WARP',
              'WAVE','WEIGHTED_NORMAL','NORMAL_EDIT'}
_MOD_FIELDS=('type','show_render','show_viewport','render_levels','levels','subdivision_type',
             'use_creases','uv_smooth','width','width_pct','offset_type','segments','profile',
             'profile_type','limit_method','angle_limit','affect','vertex_group','material',
             'use_clamp_overlap','loop_slide','harden_normals','miter_outer','miter_inner',
             'mark_seam','mark_sharp','vmesh_method','spread','face_strength_mode')
_LIGHT_FIELDS=('type','exposure','normalize','use_shadow','use_temperature','temperature',
               'shadow_soft_size','angle','shape','size','size_y','spread','spot_size',
               'spot_blend','use_soft_falloff','use_custom_distance','cutoff_distance',
               'diffuse_factor','specular_factor','volume_factor','transmission_factor')


def _render_state(eo):
    flags=[k for k in ('visible_camera','visible_diffuse','visible_glossy','visible_shadow',
                        'visible_transmission','visible_volume_scatter') if not getattr(eo,k,True)]
    flags.extend(k for k in ('is_holdout','is_shadow_catcher') if getattr(eo,k,False))
    return flags,[_fields(mod,_MOD_FIELDS) for mod in eo.modifiers]


def _shading(owner,assets,seen=None):
    tree=getattr(owner,'node_tree',None)
    if not tree:
        return ''
    if seen is None:
        seen=set()
    if tree.as_pointer() in seen:
        return ''
    seen.add(tree.as_pointer())
    values=[]
    for node in tree.nodes:
        fields=[node.name,node.bl_idname,node.mute]
        for inp in node.inputs:
            if inp.is_linked or not hasattr(inp,'default_value'):
                continue
            v=inp.default_value
            if isinstance(v,(int,float,str)):
                fields.append(v)
            elif hasattr(v,'name'):
                fields.append(v.name)
            elif hasattr(v,'__len__'):
                fields.append(list(v))
        if getattr(node,'image',None):
            fields.append(_image(node.image,assets,getattr(node,'image_user',None)))
        if node.bl_idname in ('ShaderNodeRGB','ShaderNodeValue'):
            v=node.outputs[0].default_value
            fields.append(list(v) if hasattr(v,'__len__') else v)
        if hasattr(node,'color_ramp'):
            ramp=node.color_ramp
            fields.append([ramp.interpolation,ramp.color_mode,ramp.hue_interpolation,
                           [(e.position,list(e.color)) for e in ramp.elements]])
        for k in ('operation','blend_type','interpolation','attribute_name'):
            if hasattr(node,k):
                fields.append(getattr(node,k))
        if getattr(node,'node_tree',None):
            fields.append(_shading(node,assets,seen))
        values.append(fields)
    return sha([values,[(l.from_node.name,l.from_socket.identifier,l.to_node.name,l.to_socket.identifier)
                         for l in tree.links]])


def _hierarchy(o):
    tags=[]
    arm=False
    while o:
        tags.append(o.name)
        tags.extend(c.name for c in o.users_collection)
        arm|=o.type=='ARMATURE' or any(m.type=='ARMATURE' and m.object for m in o.modifiers)
        o=o.parent
    return ' '.join(dict.fromkeys(tags)),arm


def assign(scan,options):
    roles={}
    guard=set(options.get('protect_objects',[]))
    materials=set(options.get('protect_materials',[]))
    if options.get('protect_face',True):
        guard.update(scan['protected'])
        materials.update(scan['guard_materials'])
        # Protect the face material only. It can share its mesh with both hands.
        materials.update(m for m in scan['materials'] if '面部' in m)
    selected=options.get('only',[])
    for name,info in scan['objects'].items():
        role=options.get('roles',{}).get(name,info['role'])
        if selected and name not in selected:
            role='OFF'
        roles[name]=role
    valid=set(roles)
    unknown=(set(options.get('roles',{}))|set(selected)|guard)-valid
    if unknown:
        raise ValueError('对象不在当前视图层中 '+', '.join(sorted(unknown)[:12]))
    bad=materials-set(scan['materials'])
    if bad:
        raise ValueError('找不到受保护材质 '+', '.join(sorted(bad)[:12]))
    return roles,guard,materials


def _focus(camera):
    """Match the active input to BKE_camera_object_dof_distance."""
    dof=camera.dof
    optical=_fields(dof,('aperture_fstop','aperture_blades','aperture_rotation','aperture_ratio'))
    target=dof.focus_object
    if target is None:
        return optical,dof.focus_distance
    bone=target.pose.bones.get(dof.focus_subtarget) if target.pose and dof.focus_subtarget else None
    world=target.matrix_world
    if bone:
        world=world@bone.matrix
    return optical,list(world.translation)


def _drawn_geometry(eo,graph):
    """Inspect the evaluated surface only. It is temporary and never linked."""
    shape=None
    try:
        mesh=eo.to_mesh(depsgraph=graph)
        if mesh is not None:
            shape=(_mesh(mesh),_attributes(mesh))
    finally:
        eo.to_mesh_clear()
    data=eo.data
    return (shape,_fields(data,('render_resolution_u','render_resolution_v','resolution_u',
            'resolution_v','bevel_resolution','threshold','render_resolution')),
            [slot.material.name if slot.material else None for slot in eo.material_slots],
            list(eo.color))


def scan(context,start,end,camera=None):
    """Hash time samples separately from any post/effect settings. Never edit meshes or actions."""
    import bpy
    sc=context.scene; layer=context.view_layer
    check_capture(sc)
    # Make newly linked objects visible to the first scan as well as the second.
    layer.update()
    if not sc.camera and not camera:
        raise ValueError('场景没有有效相机')
    if camera and (camera not in sc.objects or sc.objects[camera].type!='CAMERA'):
        raise ValueError('找不到机位 '+camera)
    render=sc.render
    info=dict(version=CAPTURE_VERSION,host=bpy.app.build_hash.decode(),scene=sc.name,layer=layer.name,
              start=start,end=end,engine=render.engine,
              output=[render.resolution_x,render.resolution_y,render.resolution_percentage,
                      render.pixel_aspect_x,render.pixel_aspect_y],
              fps=render.fps/render.fps_base,transparent=render.film_transparent,
              samples=sc.eevee.taa_render_samples if render.engine=='BLENDER_EEVEE' else sc.cycles.samples,
              filter=render.filter_size)
    objects={}
    materials={}
    assets={}
    first={}
    base_attributes={}
    use_source_uv=set()
    subsurf={}
    changed=set()
    protected=set()
    original=hashlib.sha256()
    scene_hash=hashlib.sha256()
    evaluated=hashlib.sha256()
    cams=[]
    surfaces=[o for o in sorted(layer.objects,key=lambda o:o.name)
              if o.type in ('MESH','CURVE','SURFACE','FONT','META','CURVES','POINTCLOUD','VOLUME','GREASEPENCIL','LIGHT','EMPTY')]
    for ob in surfaces:
        if ob.type=='MESH':
            _update(original,ob.name,ob.data.name,_mesh(ob.data))
            if ob.modifiers:
                base_attributes[ob.name]=_attributes(ob.data)
                kinds={m.type for m in ob.modifiers}
                if 'BEVEL' in kinds and kinds<=_DEFORM_ONLY:
                    use_source_uv.add(ob.name)
                elif 'SUBSURF' in kinds:
                    ref=motion_subdiv.reference(ob)
                    if ref:
                        subsurf[ob.name]=ref
        if ob.type in ('LIGHT','EMPTY'):
            continue
        group,arm=_hierarchy(ob)
        names=[s.material.name for s in ob.material_slots if s.material]
        for slot in ob.material_slots:
            if slot.material:
                materials[slot.material.name]=slot.material
        if FACE.search(ob.name):
            protected.add(ob.name)
        objects[ob.name]=dict(role='AUTO',character=bool(arm or CHARACTER.search(group)),
                    environment=bool(ENVIRONMENT.search(group)),type=ob.type,materials=names,
                    users=[ob.users,getattr(ob.data,'users',0)],data=ob.data.name if ob.data else '')
    if base_attributes:
        _update(scene_hash,'source_attributes',sorted(base_attributes.items()))
    with restore_time(sc):
        # The vector channel also depends on adjacent evaluations just outside the segment.
        for frame in range(start-1,end+2):
            sc.frame_set(frame)
            if camera:
                sc.camera=sc.objects[camera]
            graph=context.evaluated_depsgraph_get()
            restriction=_render_layers(layer,graph)
            if restriction:
                _update(scene_hash,'layer_visibility',restriction)
            cam=sc.camera.evaluated_get(graph)
            lens=cam.data
            if lens.type not in ('ORTHO','PERSP'):
                raise ValueError('本版只处理透视或正交相机')
            _update(scene_hash,frame,cam.name,_matrix(cam.matrix_world),lens.type,
                lens.lens,lens.ortho_scale,lens.shift_x,lens.shift_y,lens.clip_start,lens.clip_end,
                lens.sensor_fit,lens.sensor_width,lens.sensor_height)
            if lens.dof.use_dof:
                _update(scene_hash,'dof',_focus(lens))
            if frame==start-1:
                previous_camera=cam.name
            elif frame==end+1:
                next_camera=cam.name
            else:
                cams.append(cam.name)
            for ob in surfaces:
                eo=ob.evaluated_get(graph)
                flags,mods=_render_state(eo)
                if flags or mods:
                    _update(scene_hash,'render_properties',ob.name,flags,mods)
                geom=_mesh(eo.data) if eo.type=='MESH' else ''
                state=(_matrix(eo.matrix_world),geom,bool(eo.hide_render))
                _update(evaluated,frame,ob.name,*state)
                if ob.name not in first:
                    first[ob.name]=state
                if start<=frame<=end and state!=first[ob.name]:
                    changed.add(ob.name)
                if eo.type=='MESH':
                    reference=motion_subdiv.match(eo,subsurf.get(ob.name))
                    attributes=(base_attributes[ob.name] if ob.name in use_source_uv
                                else _attributes(eo.data,reference))
                    _update(scene_hash,ob.name,attributes,list(eo.color),
                            [slot.material.name if slot.material else None for slot in eo.material_slots])
                if eo.type in ('FONT','CURVE','SURFACE','META') and not eo.hide_render:
                    _update(scene_hash,'drawn_geometry',ob.name,_drawn_geometry(eo,graph))
                if eo.type=='LIGHT':
                    _update(scene_hash,ob.name,list(eo.data.color),eo.data.energy,_fields(eo.data,_LIGHT_FIELDS),
                            _shading(eo.data,assets))
            for key,mat in sorted(materials.items()):
                em=mat.evaluated_get(graph)
                _update(scene_hash,key,list(em.diffuse_color),_shading(em,assets))
            if sc.world:
                world=sc.world.evaluated_get(graph)
                _update(scene_hash,world.name,list(world.color),_shading(world,assets))
    for key,item in objects.items():
        item['animated']=key in changed
        item['role']=('CHARACTER' if item.pop('character') else
                      'SCENE' if item['environment'] or key not in changed else 'OBJECT')
        item.pop('environment')
    geometry=dict(original=original.hexdigest(),evaluated=evaluated.hexdigest())
    if next_camera!=cams[-1]:
        info['cut_after']=True
    changes=[start+i for i,(old,new) in enumerate(zip([previous_camera]+cams,cams)) if old!=new]
    info.update(cameras=list(dict.fromkeys(cams)),camera_cuts=changes,
                inputs=scene_hash.hexdigest(),geometry=geometry,materials=sorted(materials),
                protected=sorted(protected),guard_materials=sorted(n for n in materials if FACE.search(n)),objects=objects)
    # Usage counters are inspected, but do not influence the rendered picture.
    hashable={**info,'objects':{n:{k:v for k,v in rec.items() if k!='users'} for n,rec in objects.items()}}
    info['signature']=sha(hashable)
    # A name like "palm" can describe set dressing. An unrigged, static
    # object sharing all its materials with multiple static scenery meshes
    # belongs to the set. Only the artwork assignment changes, never capture.
    scenery={}
    for item in objects.values():
        if item['role']=='SCENE' and not item['animated'] and item['type']=='MESH':
            for mat in set(item['materials']):
                scenery[mat]=scenery.get(mat,0)+1
    for name,item in objects.items():
        if (item['role']=='CHARACTER' and not item['animated'] and item['materials']
                and all(scenery.get(mat,0)>=2 for mat in item['materials'])
                and not _hierarchy(layer.objects[name])[1]):
            item['role']='SCENE'
    return info
