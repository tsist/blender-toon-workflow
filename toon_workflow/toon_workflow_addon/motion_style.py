# SPDX-License-Identifier: GPL-3.0-or-later
"""Versioned artwork only. No frame numbers, subject names or camera state enter a preset."""
import copy
import json
import math
import os
from pathlib import Path

ROLES = ('SCENE','CHARACTER','OBJECT')
ROLE_NAMES = dict(SCENE='场景', CHARACTER='角色', OBJECT='物体')
LOOKS = {
    'CEL': ('赛璐璐 · 短锋', '清楚的原色短拖，少量弧线。适合日常肢体和道具。'),
    'MANGA': ('漫画 · 黑白排线', '高反差墨线和飞白，暗背景适当增加留白。'),
    'SAKUGA': ('动作作画 · 拉形', '顺着动作拉开角色的二维轮廓，场景与物体沿轨迹扫弧。'),
    'NEON': ('竞速 · 霓虹裂光', '长距离双色分束和短暂碎散，适合高速跟拍。'),
}
STOPS = {'CUT':'立即消失','SHRINK':'收缩','BREAK':'破碎','FADE':'淡出'}
SCHEMA = 'toon-screen-smear.look/1'
# key -> label, default, minimum, maximum. Density is relative, threshold and
# ramp normalize to 540 lines at 24 fps, widths are pixels at 540 lines.
FIELDS = {
    'threshold':('起画速度',10.,0.,250.),
    'ramp':('满幅增速',46.,1.,350.),
    'curve':('响应指数',1.12,.15,4.),
    'strength':('整体力度',.88,0.,2.),
    'length':('回溯跨度',1.22,.05,4.),
    'stretch':('轮廓拉伸',0.,0.,1.6),
    'fill':('色面浓度',.69,0.,1.),
    'width':('笔腹宽度',11.,.5,48.),
    'sharpness':('收锋',.8,.05,3.),
    'tint':('偏色比例',.03,0.,1.),
    'ink_hold':('保留深色轮廓',0.,0.,1.),
    'line':('速度线宽',1.55,0.,12.),
    'density':('速度线密度',.48,0.,3.),
    'accent':('副线力度',.32,0.,1.),
    'scatter':('长短变化',.65,0.,1.),
    'seed':('随机种子',617,0,999999),
    'duration':('消散帧数',2,1,8),
}
COLORS = {'ink':('主线色',[.008,.014,.033]),'edge':('副线色',[1.,.93,.73]),
          'dye':('色面偏色',[1.,.67,.20])}
DEFAULTS={**{k:v[1] for k,v in FIELDS.items()},**{k:v[1] for k,v in COLORS.items()},
          'brush':'CEL','stop':'CUT','enabled':True}
_RECIPES = {
    'CEL':{},
    'MANGA':dict(threshold=8.,ramp=32.,strength=1.,fill=.21,width=7.,tint=1.,
                 dye=[1.,.98,.91],ink=[.002,.002,.003],edge=[1.,1.,1.],line=2.35,
                 density=1.08,accent=.89,length=1.98,sharpness=1.22,scatter=.93),
    'SAKUGA':dict(threshold=13.,ramp=54.,curve=.8,strength=1.07,fill=.99,width=25.,
                  length=2.14,ink=[.014,.022,.054],line=2.85,density=.35,accent=.62,
                  sharpness=.49,scatter=.79,tint=.065,stop='SHRINK',duration=1),
    'NEON':dict(threshold=7.,ramp=26.,curve=.88,strength=1.,fill=.69,width=13.,
                tint=.68,dye=[1.,.022,.063],ink=[.028,.98,.93],edge=[1.,.74,.058],
                length=2.9,line=3.16,density=.71,accent=.95,sharpness=.57,
                scatter=.74,stop='BREAK',duration=2,seed=212),
}


def suite(name):
    if not isinstance(name,str) or name not in LOOKS:
        raise ValueError('未知套装 '+str(name))
    base={**DEFAULTS,**_RECIPES[name],'brush':name}
    settings={role:copy.deepcopy(base) for role in ROLES}
    scene=settings['SCENE']
    scene.update(threshold=base['threshold']*.36,ramp=base['ramp']*.62,
                 width=base['width']*.72,length=min(4.,base['length']*1.35),
                 density=base['density']*.72,line=base['line']*.83,fill=base['fill']*.85)
    settings['CHARACTER'].update(threshold=base['threshold']*1.42)
    if name=='SAKUGA':
        # The real upstream surface provides its colour, including highlights.
        settings['CHARACTER'].update(stretch=1.,tint=0.)
    settings['OBJECT'].update(ramp=base['ramp']*.8)
    return settings


def validate_patch(patch):
    if type(patch) is not dict or set(patch)-set(DEFAULTS):
        raise ValueError('画风字段无效 '+str(set(patch)-set(DEFAULTS) if isinstance(patch,dict) else ''))
    for key,val in patch.items():
        if key in FIELDS:
            _,default,lo,hi=FIELDS[key]
            types=(int,) if type(default) is int else (int,float)
            ok=type(val) in types and lo<=val<=hi and math.isfinite(val)
        elif key in COLORS:
            ok=type(val) is list and len(val)==3 and all(type(v) in (float,int) and 0<=v<=1 for v in val)
        elif key=='enabled':
            ok=type(val) is bool
        else:
            ok=type(val) is str and val in (LOOKS if key=='brush' else STOPS)
        if not ok:
            raise ValueError('画风参数无效 '+key)
    return copy.deepcopy(patch)


def validate(settings):
    if type(settings) is not dict or set(settings)!=set(ROLES):
        raise ValueError('需要 SCENE、CHARACTER、OBJECT 三类画风')
    result={}
    for key in ROLES:
        # The first 1.5 work copies predate the optional darken blend.
        fields=validate_patch(settings[key])
        fields.setdefault('ink_hold',0.)
        # Pre-stretch artwork never warped the original plate.
        fields.setdefault('stretch',0.)
        if set(fields)!=set(DEFAULTS):
            raise ValueError('预设字段不完整 '+key)
        result[key]=fields
    return result


def compose(previous=None,preset=None,mix=None,patch=None,library=None):
    library=library or {}
    def lookup(name):
        if isinstance(name,str) and name in library:
            return validate(library[name])
        return suite(name)
    result=lookup(preset) if preset is not None else validate(previous) if previous else suite('CEL')
    if mix is not None:
        if type(mix) is not dict or set(mix)-set(ROLES):
            raise ValueError('混搭角色名无效')
        for role,name in mix.items():
            if name=='OFF':
                result[role]['enabled']=False
            else:
                result[role]=lookup(name)[role]
    if patch is not None:
        if type(patch) is not dict or set(patch)-set(ROLES)-{'ALL'}:
            raise ValueError('整段调整只接受 ALL、SCENE、CHARACTER、OBJECT')
        for role in ROLES:
            result[role].update(validate_patch(patch.get('ALL',{})))
            result[role].update(validate_patch(patch.get(role,{})))
    return validate(result)


def check_name(name):
    if (type(name) is not str or not name.strip() or len(name)>60 or name!=name.strip()
            or name in (*LOOKS,'OFF') or any(ord(c)<32 for c in name)):
        raise ValueError('请指定一个不与内置画风重名的预设名称')
    return name


def save_file(path,name,settings):
    path=Path(path)
    if not path.is_absolute() or path.suffix.lower()!='.json' or not path.parent.is_dir():
        raise ValueError('预设使用已有目录中新建的绝对 .json 文件名')
    if os.path.lexists(path):
        raise FileExistsError('预设已存在，请另存新文件')
    record=dict(schema=SCHEMA,name=check_name(name),settings=validate(settings))
    with path.open('x',encoding='utf8') as f:
        json.dump(record,f,ensure_ascii=False,indent=2,allow_nan=False)
    return record


def read_file(path):
    path=Path(path)
    if (not path.is_absolute() or path.suffix.lower()!='.json' or path.is_symlink()
            or not path.is_file() or path.stat().st_size>65536):
        raise ValueError('需要有效的本地预设 JSON')
    payload=json.loads(path.read_text(encoding='utf-8-sig'))
    if type(payload) is not dict or set(payload)!={'name','schema','settings'} or payload['schema']!=SCHEMA:
        raise ValueError('不支持的预设格式')
    return check_name(payload['name']),validate(payload['settings'])
