# SPDX-License-Identifier: GPL-3.0-or-later
"""Create-only, portable frame caches. A paint pass cannot overwrite a motion pass."""
from collections import deque
import json
import os
from pathlib import Path
import uuid

import numpy as np

from .motion_scan import assign,sha
from .motion_source import capture,digest,lookup_exr,write_rgba
from .motion_paint import classify,paint
from .motion_stretch import enabled as warp_enabled

MOTION='toon-screen-smear.motion/1'
ART='toon-screen-smear.frames/1'
PAINTER='1.5.1'
ART_REVISION=19
ARC_REVISION=3


def _revision(settings):
    return ART_REVISION if warp_enabled(settings) else ARC_REVISION


def _commit(directory, filename, payload):
    result=Path(directory)/filename
    with result.open('x',encoding='utf8') as f:
        json.dump(payload,f,ensure_ascii=False,indent=2,allow_nan=False)
    return result


def checked(path,checksum,schema):
    path=Path(path)
    if path.name!=('motion.json' if schema==MOTION else 'look.json'):
        raise ValueError('缓存清单文件名无效')
    if not path.is_file() or path.is_symlink() or digest(path)!=checksum:
        raise ValueError('缓存缺失或已变更 '+str(path))
    payload=json.loads(path.read_text(encoding='utf8'))
    if payload.get('schema')!=schema:
        raise ValueError('缓存格式不匹配')
    if schema==ART:
        zero=path.parent/'ink_000000.exr'
        if not zero.is_file() or zero.is_symlink() or digest(zero)!=payload['zero']:
            raise ValueError('透明边界帧缺失或被替换 '+str(zero))
        if 'warp_zero' in payload:
            zero=path.parent/'warp_000000.exr'
            if not zero.is_file() or zero.is_symlink() or digest(zero)!=payload['warp_zero']:
                raise ValueError('拉伸边界帧缺失或被替换 '+str(zero))
        if warp_enabled(payload['settings'])!=('warp_zero' in payload):
            raise ValueError('轮廓拉伸与画风设置不符')
    rows=payload['frames']
    if len(rows)!=payload['end']-payload['start']+(1 if schema==MOTION else 3):
        raise ValueError('缓存帧数不匹配')
    for n,row in enumerate(rows):
        number=n+payload['start']-(schema==ART)
        expected=f'source_{number:06d}.exr' if schema==MOTION else f'ink_{n+1:06d}.exr'
        if row['frame']!=number or row['file']!=expected:
            raise ValueError('缓存序列不连续')
        source=path.parent/expected
        if not source.is_file() or source.is_symlink() or digest(source)!=row['sha256']:
            raise ValueError('缓存帧缺失或被替换 '+str(source))
        if schema==ART and 'warp_zero' in payload:
            name=f'warp_{n+1:06d}.exr'
            if row.get('warp_file')!=name:
                raise ValueError('轮廓拉伸序列不连续')
            warp=path.parent/name
            if not warp.is_file() or warp.is_symlink() or digest(warp)!=row['warp_sha256']:
                raise ValueError('拉伸帧缺失或被替换 '+str(warp))
    return payload


def record(context,scan,options,destination):
    folder=Path(destination)/('motion_'+uuid.uuid4().hex[:12])
    rows=capture(context,folder,range(scan['start'],scan['end']+1),options.get('camera'))
    if any(row['size']!=rows[0]['size'] for row in rows):
        raise ValueError('镜头内画幅发生改变，请分段处理')
    data=dict(schema=MOTION,start=scan['start'],end=scan['end'],signature=scan['signature'],
              scene=scan['scene'],layer=scan['layer'],fps=scan['fps'],frames=rows,
              size=rows[0]['size'],geometry=scan['geometry'],cuts=scan['camera_cuts'])
    return _commit(folder,'motion.json',data),data


def art_key(scan,options,settings):
    roles,guard,materials=assign(scan,options)
    return sha([PAINTER,_revision(settings),scan['signature'],options,settings,
                roles,sorted(guard),sorted(materials)])


def make_layer(path,scan,options,settings,destination,progress=None):
    roles,guard,materials=assign(scan,options)
    folder=Path(destination)/('ink_'+uuid.uuid4().hex[:12])
    folder.mkdir(parents=True,exist_ok=False)
    count=max((int(np.ceil(look['length']*1.4))+(0 if look['stop']=='CUT' else look['duration']))
              for look in settings.values())
    history=deque(maxlen=max(1,count))
    entries=[]
    stretch=warp_enabled(settings)
    def save(i,rgba,marks,warp=None):
        target=folder/f'ink_{len(entries)+1:06d}.exr'
        write_rgba(target,rgba)
        active=rgba[...,3]>.01
        rec=dict(frame=i,file=target.name,sha256=digest(target),marks=marks)
        if stretch:
            if warp is None:
                warp=blank
            uv=folder/f'warp_{len(entries)+1:06d}.exr'
            write_rgba(uv,warp,full=True)
            region=warp[...,3]>.01
            rec.update(warp_file=uv.name,warp_sha256=digest(uv),warped=int(region.sum()))
            active|=region
        entries.append(dict(rec,painted=int(active.sum())))
    for frame in range(scan['start'],scan['end']+1):
        raw=lookup_exr(Path(path).parent/f'source_{frame:06d}.exr',scan['layer'])
        raw=classify(raw,roles,guard,materials,restricted=bool(options.get('only')))
        if not entries:
            blank=np.zeros_like(raw['color'])
            # Frame 0 is the out-of-range fallback for noncyclic sequences before the first.
            write_rgba(folder/'ink_000000.exr',blank)
            if stretch:
                write_rgba(folder/'warp_000000.exr',blank,full=True)
            save(frame-1,blank,{})
        if frame in scan['camera_cuts']:
            history.clear()
            raw['vector'][...,:2]=0
        if frame+1 in scan['camera_cuts'] or (frame==scan['end'] and scan.get('cut_after')):
            raw['vector'][...,2:]=0
        history.appendleft(raw)
        warp=np.zeros_like(blank) if stretch else None
        effect,info=paint(list(history),settings,scan['fps'],warp=warp)
        save(frame,effect,info,warp)
        if progress:
            progress(frame)
    save(scan['end']+1,blank,{})
    data=dict(schema=ART,key=art_key(scan,options,settings),start=scan['start'],end=scan['end'],
              frames=entries,roles=roles,guard=sorted(guard),guard_materials=sorted(materials),
              settings=settings,options=options,zero=digest(folder/'ink_000000.exr'))
    data.update(painter=PAINTER,revision=_revision(settings))
    if stretch:
        data['warp_zero']=digest(folder/'warp_000000.exr')
    return _commit(folder,'look.json',data),data
