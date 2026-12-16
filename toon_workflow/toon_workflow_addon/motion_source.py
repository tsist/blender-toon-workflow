# SPDX-License-Identifier: GPL-3.0-or-later
"""Camera-relative motion / beauty acquisition. No geometry changes, no frame handlers."""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import re

import numpy as np


def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def lookup_exr(path, layer):
    """Blender 5.3 writes separate EXR parts by default, or one interleaved part."""
    import OpenEXR
    with OpenEXR.File(str(path), separate_channels=True) as source:
        channels = {key: ch.pixels for part in source.parts for key, ch in part.channels.items()
                    if key.startswith(layer + '.')}
        def read(prefix, elements):
            try:
                data = [channels[layer+'.'+prefix+'.'+e] for e in elements]
            except KeyError as exc:
                raise ValueError('缺少必要渲染通道 '+str(exc)) from exc
            return np.stack(data, axis=-1) if len(data)>1 else data[0].copy()
        color = read('Combined', 'RGBA').astype('f')
        vec = read('Vector', 'XYZW').astype('f')
        # EXR rows go down. XY points back, ZW is current minus next.
        vec *= (1,-1,-1,1)
        depth = read('Depth', 'Z').astype('f')
        if not np.isfinite(color).all():
            raise ValueError('主图存在无穷大或非数')
        depth[~np.isfinite(depth)] = 1e10
        vec[(~np.isfinite(vec)).any(axis=2) | (np.abs(vec)>4*max(depth.shape)).any(axis=2)] = 0
        def matte(pass_name):
            # IDs are bit patterns, never half precision or colors.
            hdr = source.header()
            names = {}
            for key, val in hdr.items():
                if key.endswith('/name') and val == layer+'.'+pass_name:
                    ids = json.loads(hdr[key[:-4]+'manifest'])
                    for name, bits in ids.items():
                        value=int(bits,16)
                        exponent=min(254,max(1,(value>>23)&255))
                        names[(value & 0x807fffff) | (exponent<<23)] = name
            rgba=read(pass_name+'00','rgba')
            if rgba.dtype != np.float32:
                raise ValueError('Cryptomatte 应为 32 位浮点')
            first=rgba[:,:,1]>=rgba[:,:,3]
            best=np.where(first,rgba[:,:,0],rgba[:,:,2]).view(np.uint32)
            coverage=np.maximum(rgba[:,:,1],rgba[:,:,3])
            if pass_name=='CryptoObject':
                other=np.where(first,rgba[:,:,2],rgba[:,:,0]).view(np.uint32)
                weight=np.minimum(rgba[:,:,1],rgba[:,:,3])
                return best,coverage,names,other,weight
            return best,coverage,names
        obj,alpha,objects,alt_obj,alt_coverage=matte('CryptoObject')
        mat,_,materials=matte('CryptoMaterial')
        if (obj!=0).any() and not objects:
            raise ValueError('无法解析 EXR 物体身份清单')
        return dict(color=color, depth=depth, vector=vec, obj=obj, mat=mat,
                    coverage=alpha, objects=objects, materials=materials,
                    alt_obj=alt_obj, alt_coverage=alt_coverage)


def write_rgba(path,pixels,*,full=False):
    import OpenEXR
    path=Path(path)
    if os.path.lexists(path):
        raise FileExistsError(str(path))
    if pixels.shape[-1] != 4 or not np.isfinite(pixels).all():
        raise ValueError('无效拖影缓冲区')
    values={k:np.ascontiguousarray(pixels[...,i].clip(-65504,65504),dtype=np.float32 if full else np.float16)
            for i,k in enumerate('RGBA')}
    OpenEXR.File({'compression':OpenEXR.ZIP_COMPRESSION},values).write(str(path))


@contextmanager
def override(owner, **values):
    before={k:getattr(owner,k) for k in values}
    try:
        for key,value in values.items():
            setattr(owner,key,value)
        yield
    finally:
        for key,value in before.items():
            if getattr(owner,key)!=value:
                setattr(owner,key,value)


@contextmanager
def restore_time(scene):
    frame=scene.frame_current
    sub=scene.frame_subframe
    camera=scene.camera
    try:
        yield
    finally:
        scene.frame_set(frame,subframe=sub)
        if scene.camera != camera:
            scene.camera=camera


def check_capture(scene):
    """Reject unsupported output modes before consulting an existing motion cache."""
    r=scene.render
    if r.use_border or r.use_multiview:
        raise ValueError('请使用未裁切的单视图镜头')
    if r.engine not in ('BLENDER_EEVEE','CYCLES'):
        raise ValueError('采集需要 EEVEE 或 Cycles')


@contextmanager
def capture_settings(scene,layer):
    check_capture(scene)
    r=scene.render
    fmt=r.image_settings
    # Switching media type may also change the format, depth and channel selector.
    # Restore these in outer-to-inner RNA menu order.
    values={k:getattr(fmt,k) for k in ('media_type','file_format','color_mode','color_depth',
                                      'exr_codec','use_exr_interleave','use_preview','color_management')}
    with restore_time(scene), override(r, use_motion_blur=False, use_compositing=False,
                use_sequencer=False, use_file_extension=True, filepath=r.filepath), \
         override(layer, use_pass_combined=True,use_pass_z=True, use_pass_vector=True,
                 use_pass_cryptomatte_object=True,use_pass_cryptomatte_material=True,
                 pass_cryptomatte_depth=2):
        try:
            fmt.media_type='MULTI_LAYER_IMAGE'
            fmt.file_format='OPEN_EXR_MULTILAYER'
            fmt.color_mode='RGBA'
            fmt.color_depth='32'
            fmt.exr_codec='ZIP'
            fmt.use_exr_interleave=False
            fmt.use_preview=False
            fmt.color_management='FOLLOW_SCENE'
            yield
        finally:
            for key,val in values.items():
                if getattr(fmt,key)!=val:
                    setattr(fmt,key,val)


def capture(context,folder,frames,camera=None):
    import bpy
    s=context.scene
    layer=context.view_layer
    entries=[]
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    with capture_settings(s,layer):
        for frame in frames:
            s.frame_set(frame)
            if camera:
                s.camera=s.objects[camera]
            layer.update()
            target=folder/f'source_{frame:06d}.exr'
            if target.exists():
                raise FileExistsError(str(target))
            s.render.filepath=str(target)
            if bpy.ops.render.render(write_still=True, scene=s.name, layer=layer.name) != {'FINISHED'}:
                raise RuntimeError('采集中断，帧 '+str(frame))
            shot=lookup_exr(target,layer.name)
            speed=np.linalg.norm(shot['vector'][...,:2],axis=2)
            item=dict(frame=frame, file=target.name, camera=s.camera.name,
                      sha256=digest(target), pixels=int((speed>1).sum()), peak=round(float(speed.max()),2),
                      size=list(reversed(speed.shape)))
            entries.append(item)
            print('Motion', frame, item['pixels'],item['peak'],flush=True)
    return entries
