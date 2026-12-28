# SPDX-License-Identifier: GPL-3.0-or-later
"""Autonomous material line functions. Detached authors and triangle policies.

Color priority for a multi-category primitive follows the first enabled category
in CATEGORIES. Both support materials participate; lowest triangle ID wins color.
Every occluder participates: promotion never punches through an unrelated wall.
"""
import copy
import math
import numpy as np
from .selector_bindings import key, need, face_membership
from .material_arrays import distinct_names, unicode_column

SCHEMA='toon.viewport-line-functions.v1'
CATEGORIES=('outline','object','intersection','smooth','material','selected_edge','normal_angle','wireframe')
BITS=(1,2,4,8,16,32,64,128)
GATES=('disable_intersection','draw_hidden_lines','draw_hidden_lines_of_targets','mask_hidden_lines_of_targets')
LISTS=('materials','draw_objects','draw_materials','mask_objects','mask_materials')
_POLICY_ADDRESS_LIMIT=2**24
_CAPTURE_CACHE_BYTES=32*1024*1024

def default(identifier):
    return dict(id=identifier,**{k:False for k in GATES},**{k:[] for k in LISTS},
        overrides={k:dict(on=False,color=[0.,0.,0.],amount=1.) for k in CATEGORIES})

def records(document):
    ext=document['request'].get('line_functions')
    if ext is None:return None
    need(type(ext) is dict and {'schema','containers','masks'}<=set(ext)<={'schema','containers','masks','self_intersections'} and ext['schema']==SCHEMA,'Invalid line functions schema')
    need(type(ext['containers']) is list and len(ext['containers'])<=256,'Invalid line functions containers')
    ids=set();bindings=set()
    for row in ext['containers']:
        need(type(row) is dict and set(row)=={'id','overrides',*GATES,*LISTS},'Line function fields differ')
        need(type(row['id']) is str and 0<len(row['id'])<=128 and row['id'] not in ids,'Invalid/duplicate line function ID');ids.add(row['id'])
        need(all(type(row[k]) is bool for k in GATES),'Line function switches must be boolean')
        for name in LISTS:
            need(type(row[name]) is list and len(row[name])<=4096,'Invalid line function identity list')
            values=[key(r) for r in row[name]]
            need(len(values)==len(set(values)),'Duplicate line function identity')
            if name=='materials':
                need(not bindings.intersection(values),'Material bound to multiple line function containers');bindings.update(values)
        need(type(row['overrides']) is dict and set(row['overrides'])==set(CATEGORIES),'Invalid line function categories')
        for override in row['overrides'].values():
            need(type(override) is dict and set(override)=={'on','color','amount'} and type(override['on']) is bool,'Invalid color override')
            need(type(override['color']) is list and len(override['color'])==3 and all(type(v) in (float,int) and math.isfinite(v) and 0<=v<=1 for v in override['color']),'Invalid replacement color')
            need(type(override['amount']) in (float,int) and math.isfinite(override['amount']) and 0<=override['amount']<=1,'Invalid replacement amount')
    known={g['id'] for g in document['request']['boundary']['groups']};seen=set()
    need(type(ext['masks']) is list and len(ext['masks'])<=32,'Invalid hidden mask groups')
    for row in ext['masks']:
        need(type(row) is dict and set(row)=={'group','enabled'} and row['group'] in known and row['group'] not in seen and type(row['enabled']) is bool,'Invalid hidden mask group');seen.add(row['group'])
    self_seen=set()
    for row in ext.get('self_intersections',[]):
        need(type(row) is dict and set(row)=={'group','VISIBLE','HIDDEN'} and row['group'] in known and row['group'] not in self_seen and all(type(row[ch]) is bool for ch in ('VISIBLE','HIDDEN')),'Invalid per-channel self intersection');self_seen.add(row['group'])
    return copy.deepcopy(ext)

def visibility_active(document):
    """Only enabled visibility authors request a new channel classification.

    Color replacement, intersection qualification and self-intersection authors
    must retain the original Object/Outline intervals and preclassified flags.
    Holdout is captured from live geometry and combined by the caller.
    """
    ext=records(document)
    if ext is None:return False
    if any(row['enabled'] for row in ext['masks']):return True
    return any(_visibility_container(row) for row in ext['containers'])


def _visibility_container(row):
    return row['materials'] and (row['draw_hidden_lines']
        or row['draw_hidden_lines_of_targets'] and bool(row['draw_objects'] or row['draw_materials'])
        or row['mask_hidden_lines_of_targets'] and bool(row['mask_objects'] or row['mask_materials']))

def visibility_effective(geometry,plan,enabled_groups=None,*,checkpoint=None,_material_cache=None):
    """Resolve author targets against this Line's selected captured sources.

    Use the producer's existing selection predicate and canonical capture,
    including original objects and instance parents. Mere presence of an
    enabled rule for a different object must not replace CPU classification.
    This does not change any geometry, source predicate or visibility math.
    """
    ext=records(plan['raw']) if plan is not None else None
    if ext is None:return False
    containers=[row for row in ext['containers'] if _visibility_container(row)]
    if not containers and not any(row['enabled'] for row in ext['masks']):return False
    source_objects=set();source_materials=set();source_groups=set();occluder_materials=set()
    groups=[g for g in plan['groups'] if enabled_groups is None or g['id'] in enabled_groups]
    for mesh in geometry.meshes:
        if checkpoint is not None:checkpoint()
        meta=getattr(mesh,'selector_meta',None)
        need(meta is not None,'Visibility rules require captured selector identities')
        if len(mesh.triangles):
            materials=meta['materials']
            if containers or not unicode_column(materials):
                occluder_materials.update(distinct_names(materials,_material_cache))
        if getattr(mesh,'holdout',False):continue
        for group in groups:
            if not (group.get('visible_enabled',True) or group.get('hidden_enabled',True)):continue
            whole,faces=face_membership(mesh.name,mesh.face_material_names,group,meta)
            if not whole and not np.any(faces):continue
            source_groups.add(group['id']);source_objects.update(meta['objects'])
            materials=meta['materials']
            if containers or not unicode_column(materials):
                source_materials.update(distinct_names(materials,_material_cache) if whole else materials[faces])
    if not source_groups:return False
    def target(row,prefix):
        return bool(source_objects.intersection(key(ref) for ref in row[prefix+'_objects'])
            or source_materials.intersection(key(ref) for ref in row[prefix+'_materials']))
    for row in containers:
        if not occluder_materials.intersection(key(ref) for ref in row['materials']):continue
        if row['draw_hidden_lines']:return True
        if row['draw_hidden_lines_of_targets'] and target(row,'draw'):return True
        if row['mask_hidden_lines_of_targets'] and target(row,'mask'):return True
    all_groups={g['id']:g for g in plan.get('_all_groups',plan['groups'])}
    for row in ext['masks']:
        gid=row['group']
        if not row['enabled'] or gid not in all_groups or enabled_groups is not None and gid not in enabled_groups:continue
        if not source_groups-{gid}:continue
        for mesh in geometry.meshes:
            if not len(mesh.triangles):continue
            whole,faces=face_membership(mesh.name,mesh.face_material_names,all_groups[gid],mesh.selector_meta)
            if whole or np.any(faces):return True
    return False

def migrate(document,recipe,updates):
    from .style import compile_preset
    from .source_bindings import recover
    compile_preset(document,recipe)
    candidate=copy.deepcopy(document)
    ext=records(candidate) or dict(schema=SCHEMA,containers=[],masks=[])
    need(type(updates) is dict and set(updates)<={'containers','masks','remove','self_intersections'},'Invalid line function update')
    rows={r['id']:r for r in ext['containers']}
    for identifier in updates.get('remove',[]):
        need(identifier in rows,'Unknown line function container');del rows[identifier]
    for change in updates.get('containers',[]):
        need(type(change) is dict and 'id' in change,'Line function ID required')
        row=rows.get(change['id'],default(change['id']));row.update(copy.deepcopy(change));rows[change['id']]=row
    ext['containers']=list(rows.values())
    masks={r['group']:r for r in ext['masks']}
    for row in updates.get('masks',[]):masks[row['group']]=copy.deepcopy(row)
    ext['masks']=list(masks.values());candidate['request']['line_functions']=ext
    if 'self_intersections' in updates:
        self_rows={r['group']:r for r in ext.get('self_intersections',[])}
        for r in updates['self_intersections']:self_rows[r['group']]=copy.deepcopy(r)
        ext['self_intersections']=list(self_rows.values())
    records(candidate)
    plan=compile_preset(candidate,recipe)
    return candidate,plan,recover(candidate),dict(containers=len(rows),masks=len(masks),native_flags_changed=False)

def self_channels(document,gid,fallback):
    ext=records(document)
    row=next((r for r in ext.get('self_intersections',[]) if r['group']==gid),None) if ext else None
    return {ch:(row[ch] if row else bool(fallback)) for ch in ('VISIBLE','HIDDEN')}

def intersection_eligible(data,meshes,disabled):
    result=np.ones(len(data['world']),bool)
    for mi,mesh in enumerate(meshes):
        get=mesh.get if isinstance(mesh,dict) else lambda k:getattr(mesh,k)
        held=mesh.get('holdout',False) if isinstance(mesh,dict) else getattr(mesh,'holdout',False)
        if not disabled and not held:continue
        meta=get('selector_meta')
        for side in (0,1):
            ids=np.flatnonzero(data['references'][:,side,0]==mi)
            local=data['references'][ids,side,1]
            if held:result[ids]=False
            elif disabled:result[ids]&=~np.isin(meta['materials'][get('triangle_polygons')[local]],disabled)
    return result

class _TriangleIndex:
    """Geometry-owned triangle tags provide compact row and mask lookups."""

    def __init__(self,mesh_inputs):
        # Retain references to the detached input arrays for this capture.
        self.mesh_inputs=mesh_inputs
        self.stride=max((mesh.face_offset+len(polygons)
            for mesh,polygons,_,_ in mesh_inputs if len(polygons)),default=1)
        self.tags=np.zeros(self.stride,np.int32)
        self.rows=[((),None,False)]
        for mesh,polygons,materials,_ in mesh_inputs:
            if not len(polygons):continue
            from .material_arrays import uniform
            if uniform(materials):
                self.tags[mesh.face_offset:mesh.face_offset+len(polygons)] = len(self.rows)
                self.rows.append((tuple(mesh.selector_meta['objects']), str(materials[0]), bool(getattr(mesh,'holdout',False))))
                continue
            from .chain_compute import _material_indices
            unique,inverse=_material_indices(materials)
            start=len(self.rows)
            objects=tuple(mesh.selector_meta['objects'])
            held=bool(getattr(mesh,'holdout',False))
            self.rows.extend((objects,str(material),held) for material in unique)
            self.tags[mesh.face_offset:mesh.face_offset+len(polygons)]=inverse[polygons]+start
        self.tags.flags.writeable=False
        self.mask_cache=None

    def masks(self,groups):
        if not groups:
            self.mask_cache=None
            return {},None
        stamp=tuple((gid,_selector_stamp(group)) for gid,group in groups.items())
        if self.mask_cache is not None and stamp==self.mask_cache[0]:
            return self.mask_cache[1:]
        bit_by_group={gid:np.uint32(1<<i) for i,gid in enumerate(groups)}
        bits=np.zeros(self.stride,np.uint32)
        for mesh,polygons,_,face_names in self.mesh_inputs:
            selected=bits[mesh.face_offset:mesh.face_offset+len(polygons)]
            selected[:]=0
            for gid,group in groups.items():
                whole,faces=face_membership(mesh.name,face_names,group,mesh.selector_meta)
                bit=bit_by_group[gid]
                if whole:selected|=bit
                else:selected[faces[polygons]]|=bit
        bits.flags.writeable=False
        self.mask_cache=(stamp,bit_by_group,bits)
        return bit_by_group,bits


def _selector_stamp(group):
    selection=group.get('selection')
    if selection is not None:
        return tuple(tuple(selection[kind]) for kind in ('objects','collections','materials'))
    return tuple(group['object_ids']),tuple(group['material_names'])


def _triangle_index(geometry):
    inputs=[]
    stamp=[]
    for mesh in geometry.meshes:
        meta=getattr(mesh,'selector_meta',None)
        need(meta is not None,'Line functions require owning-thread identity capture')
        polygons,materials=mesh.triangle_polygons,meta['materials']
        names=getattr(mesh,'face_material_names',None)
        inputs.append((mesh,polygons,materials,names))
        stamp.append((id(mesh),id(polygons),id(materials),id(names),mesh.face_offset,mesh.name,
            tuple(meta['objects']),tuple(meta['collections']),bool(getattr(mesh,'holdout',False))))
    stamp=tuple(stamp)
    cached=getattr(geometry,'_line_function_capture',None)
    if cached is not None and stamp==cached[0]:
        return cached[1]
    index=_TriangleIndex(tuple(inputs))
    # The capture's arrays are detached for its lifetime. A new evaluation or
    # replaced identity array gets a new index. Keep at most one tag array and
    # one authored mask array, and leave per-view GPU policy tables uncached.
    if hasattr(geometry,'__dict__') and index.tags.nbytes*2<=_CAPTURE_CACHE_BYTES and len(index.rows)<=8192:
        geometry._line_function_capture=(stamp,index)
    elif cached is not None:
        del geometry._line_function_capture
    return index


class _PolicyBits:
    """Two boolean flags per triangle. Exact integers below 2**16 in RGBA32F."""
    __slots__=('texels',)
    def __init__(self, flags):
        count=len(flags)
        self.texels=np.zeros((max(1,(count+31)//32),4),np.float32)
        data=np.packbits(flags,bitorder='little')
        if len(data)&1:
            data=np.r_[data,np.uint8(0)]
        self.texels.ravel()[:len(data)//2]=data.view('<u2')


def live_texels(table):
    if isinstance(table,_PolicyBits):
        return table.texels
    # In-memory fallback producers can still return ordinary float tables.
    if len(table)==1 and not table[0].any():
        return table
    return _PolicyBits(np.asarray(table)[:,:2]>.5).texels


def _policy_table(index,rows,policies,mask_groups,checkpoint=None,*,live=False):
    if not policies:return np.zeros((1,4),np.float32)
    stride=index.stride
    need(len(policies)*stride<_POLICY_ADDRESS_LIMIT,'Line function GPU policy address exceeds exact float32 range')
    flags=(np.zeros((len(policies)*stride,2),np.bool_) if live else
           np.zeros((len(policies)*stride,4),np.float32))
    bit_by_group,bits=index.masks(mask_groups)
    held=np.asarray([row[3] for row in rows],bool)
    authored=[(i,row[2]) for i,row in enumerate(rows) if row[2]]
    targets={row['id']:{field:{key(ref) for ref in row[field]} for field in LISTS[1:]}
             for _,row in authored}
    # Different Lines can select identical decisions. Reuse complete flag
    # columns in this call only, never across frames or visibility edits.
    patterns={}
    for (objects,materials,group),offset in policies.items():
        if checkpoint is not None:checkpoint()
        promoted=np.zeros(len(rows),bool)
        masked=held.copy()
        obj,mat=set(objects),set(materials)
        for i,row in authored:
            refs=targets[row['id']]
            unconditional=row['draw_hidden_lines']
            promoted[i]=unconditional or row['draw_hidden_lines_of_targets'] and bool(
                obj&refs['draw_objects'] or mat&refs['draw_materials'])
            masked[i]|=not unconditional and row['mask_hidden_lines_of_targets'] and bool(
                obj&refs['mask_objects'] or mat&refs['mask_materials'])
        table=flags[offset:offset+stride]
        if live:
            own=bit_by_group.get(group,np.uint32(0))
            signature=(promoted.tobytes(),masked.tobytes(),int(own))
            previous=patterns.get(signature)
            if previous is not None:
                table[:]=previous
                continue
            if promoted.any():table[:,0]=promoted[index.tags]
            if masked.any():table[:,1]=masked[index.tags]
            if bits is not None:table[:,1]|=(bits&~own)!=0
            if len(rows)<=8192 and len(patterns)<32:patterns[signature]=table
            continue
        table[:,0]=promoted[index.tags]
        tag_masked=masked[index.tags]
        if bits is not None:
            own_bit=bit_by_group.get(group,np.uint32(0))
            tag_masked|=(bits&~own_bit)!=0
        table[:,1]=tag_masked
    return _PolicyBits(flags) if live else flags


def _policy_representatives(layer, supports, index, first, end):
    """Share a material decision only within equal ordered support/owner rows."""
    if end-first < 32 or supports.dtype.kind not in 'iuf':
        return range(first, end), None
    supports = supports[first:end]
    # The scalar contract also accepts unusual tag values. Keep its conversion
    # and error semantics when a batch is outside the normal capture format.
    if (not np.isfinite(supports).all() or np.any(supports < 0) or np.any(supports >= index.stride)
            or supports.dtype.kind == 'f' and not (supports == np.trunc(supports)).all()):
        return range(first, end), None
    keys = np.empty((end-first, 4), np.int64)
    ordered = np.sort(supports.astype(np.intp, copy=False), axis=1)
    keys[:, :2] = index.tags[ordered]
    for column, (name, default) in enumerate((('source_mesh_indices', -1), ('category_bits', 0)), 2):
        if name in layer:
            values = layer[name]
            if (type(values) is not np.ndarray or values.ndim != 1 or len(values) < end
                    or values.dtype.kind not in 'iu' or values.dtype.kind == 'u' and values.dtype.itemsize >= 8):
                return range(first, end), None
            keys[:, column] = values[first:end]
        else:
            keys[:, column] = default
    packed = keys.view(np.dtype((np.void, keys.strides[0]))).ravel()
    _, earliest, inverse = np.unique(packed, return_index=True, return_inverse=True)
    if len(earliest) == end-first:
        return range(first, end), None
    # The first occurrence assigns the policy's public GPU table offset.
    return np.sort(earliest) + first, earliest[inverse] + first


def apply(geometry,plan,layers,*,checkpoint=None):
    ext=records(plan['raw']) if plan is not None else None
    from .holdout import active
    if ext is None and not active(geometry):return layers
    resolved=(plan['_line_function_visibility'] if plan is not None and '_line_function_visibility' in plan
        else visibility_effective(geometry,plan,checkpoint=checkpoint))
    query_visibility=bool(active(geometry) or resolved)
    if ext is None:ext=dict(containers=[],masks=[])
    bound={key(ref):r for r in ext['containers'] for ref in r['materials']}
    groups={g['id']:g for g in plan.get('_all_groups',plan['groups'])} if plan is not None else {}
    masks={gid:groups[gid] for gid in sorted(r['group'] for r in ext['masks'] if r['enabled'])
           if gid in groups}
    # IDs follow the visibility triangle tags, including instance-specific offsets.
    index=_triangle_index(geometry)
    rows=[(objects,material,bound.get(material),held) for objects,material,held in index.rows]
    policies={}
    for layer in layers:
        if checkpoint is not None:checkpoint()
        count=len(layer['world']);rgb=np.tile(np.asarray(layer['color'],np.float32),(count,1))
        ids=np.full(count,-1,np.float32);disabled=np.zeros(count,bool)
        def decide(i,support):
            tags=(int(t) for t in sorted(set(support)))
            source=[rows[index.tags[tag]] for tag in tags if 0<=tag<index.stride and index.tags[tag]]
            source_objects={o for s in source for o in s[0]}
            mesh_index=int(layer['source_mesh_indices'][i]) if 'source_mesh_indices' in layer else -1
            if 0<=mesh_index<len(geometry.meshes):source_objects.update(geometry.meshes[mesh_index].selector_meta['objects'])
            objects=tuple(sorted(source_objects));materials=tuple(sorted({s[1] for s in source}))
            policy=(objects,materials,layer.get('group_id'))
            if query_visibility:ids[i]=policies.setdefault(policy,len(policies)*index.stride)
            bits=int(layer['category_bits'][i]) if 'category_bits' in layer else 0
            disabled[i]=bool(any(s[3] for s in source) or 0<=mesh_index<len(geometry.meshes) and getattr(geometry.meshes[mesh_index],'holdout',False) or bits&4 and any(s[2] and s[2]['disable_intersection'] for s in source))
            chosen=False
            for s in source:
                if not s[2]:continue
                for category,bit in zip(CATEGORIES,BITS):
                    override=s[2]['overrides'][category]
                    if bits&bit and override['on']:
                        rgb[i]=rgb[i]*(1-override['amount'])+np.asarray(override['color'])*override['amount'];chosen=True;break
                if chosen:break
        supports = layer['supports']
        if (type(layer) is dict and type(supports) is np.ndarray and supports.ndim == 2
                and supports.shape[1] == 2 and len(supports) <= count and rgb.shape == (count,3)):
            # Keep each existing cancellation point before reading its rows.
            batch_size = 256 if checkpoint is not None else 2048
            for first in range(0, len(supports), batch_size):
                if checkpoint is not None:checkpoint()
                end = min(len(supports), first + batch_size)
                representatives, remap = _policy_representatives(layer, supports, index, first, end)
                for i in representatives:
                    decide(i, supports[i])
                if remap is not None:
                    rgb[first:end] = rgb[remap]
                    ids[first:end] = ids[remap]
                    disabled[first:end] = disabled[remap]
        else:
            for i,support in enumerate(supports):
                if checkpoint is not None and i % 256 == 0:checkpoint()
                decide(i,support)
        # Zero Alpha preserves all source/phase identity and array alignment.
        layer['alphas']=layer['alphas'].copy();layer['alphas'][disabled]=0
        layer['widths']=layer['widths'].copy();layer['widths'][disabled]=0
        layer['rgb_endpoints']=np.repeat(rgb[:,None,:],2,axis=1);layer['line_function_policy']=ids
    packed=_policy_table(index,rows,policies,masks,checkpoint,live=bool(getattr(geometry,'live_profiles',None)))
    for layer in layers:layer['line_function_table']=packed
    return layers
