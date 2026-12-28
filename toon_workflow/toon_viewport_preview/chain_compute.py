# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure owned-array phase operation; no bpy/RNA/GPU imports or closures."""
from contextvars import ContextVar
import numpy as np

# Only the calling worker owns this frame. Keep wait handles outside
# the pure array payload, scope the join to this exact top-level request.
_ix_p_context = ContextVar('private_ix_p',default=None)
_pending_masks = ContextVar('pending_object_masks',default=None)
_prepared_contact = ContextVar('prepared_line_contacts',default=None)
from .material_arrays import phase_palette_columns
from .array_phase import boundary_snapshot as _array_boundary_snapshot
from .boundary_sources import BoundarySourceError, build_boundary_sources
from .device_boundary import LegacyRequired
from .phase_worker import compute_boundary_phases
from .intersection_chain_compute import compute_intersection_phases

def compute_snapshot(payload,checkpoint,*,_pose=None):
    if _pose is None:
        _pose={}
    batches=payload['plan'].get('line_batches')
    if batches is not None:
        results=[]
        pending=_pending_masks.get()
        staged=[] if pending is not None and pending[0] is payload else None
        for batch in batches:
            ids=set(batch['groups']);sub=dict(payload);plan=dict(payload['plan']);sub['plan']=plan
            plan.pop('line_batches',None);plan['groups']=[g for g in plan['groups'] if g['id'] in ids]
            raw=dict(plan['raw']);req=dict(raw['request']);raw['request']=req;plan['raw']=raw
            req['boundary_aliases']=[a for a in req.get('boundary_aliases',[]) if a['group'] in ids]
            weld=payload['weld_requests']
            sub['weld_requests']=({gid:r for gid,r in weld.items() if gid in ids} if isinstance(weld,dict)
                else [r for r in weld if r['group_id'] in ids])
            ix=dict(payload['intersection']);sub['intersection']=ix
            if ix.get('plan') is not None:
                ix['plan']=dict(ix['plan'],groups=[g for g in ix['plan']['groups'] if g['id'] in ids])
            if staged is None:
                results.append(compute_snapshot(sub,checkpoint,_pose=_pose))
            else:
                # Intersection ownership uses triangles, camera and rules,
                # independently of object-edge masks. Keep Line order.
                staged.append((sub,compute_intersection_phases(sub,checkpoint,_pose=_pose)))
        if staged is not None:
            ix_p=_ix_p_context.get()
            if ix_p is not None:ix_p.stage(staged)
            pending[1]()
            for sub,contacts in staged:
                token=_prepared_contact.set((sub,contacts))
                try:
                    results.append(compute_snapshot(sub,checkpoint,_pose=_pose))
                finally:
                    _prepared_contact.reset(token)
        result=dict(boundary={},intersection={},enabled_actuals=[],intersection_enabled_actuals=[],
            intersection_requested_actuals=[],reports=[],source_summary=dict(lines=len(results)),weld=None,
            intersection_status=dict(state='ready',reason='independent Line phase domains'),
            qualification='autonomous independent Lines')
        if payload.get('include_dash_metric',False):result.update(boundary_arc={},intersection_arc={})
        for row in results:
            for name in ('boundary','intersection','boundary_arc','intersection_arc'):
                if name in row:result[name].update(row[name])
            for name in ('enabled_actuals','intersection_enabled_actuals','intersection_requested_actuals'):
                result[name]=sorted(set(result[name])|set(row.get(name,[])))
            result['reports'].extend(row.get('reports',[]))
            if row['intersection_status']['state']=='pending':result['intersection_status']=row['intersection_status']
        return result
    include_arc=payload.get('include_dash_metric',False)
    if type(include_arc) is not bool:raise ValueError('include_dash_metric must be a boolean')
    controls=payload['controls']['brushes']
    checkpoint()
    if any(row['boundary_enabled'] for row in controls.values()):
        result=_compute_boundary_snapshot(payload,checkpoint,include_arc=include_arc,pose=_pose)
    else:
        result=dict(boundary={},enabled_actuals=[],reports=[],
                    source_summary=dict(boundary='not requested; source builder skipped'),weld=None)
        if include_arc:result['boundary_arc']={}
    staged=_prepared_contact.get()
    intersections=(staged[1] if staged is not None and staged[0] is payload else
                   compute_intersection_phases(payload,checkpoint,_pose=_pose))
    result.update(intersection=intersections['lookup'],
        intersection_enabled_actuals=intersections['enabled_actuals'],
        intersection_requested_actuals=intersections['requested_actuals'],
        intersection_status=intersections['status'],intersection_reports=intersections['reports'])
    if include_arc:result['intersection_arc']=intersections['arc_lookup']
    result['reports']=result['reports']+intersections['reports']
    result['qualification']='autonomous enabled source phase only; current authors remain on owning thread'
    checkpoint()
    return result


def _boundary_meshes(sources,checkpoint):
    meshes=[]
    for source in sources:
        checkpoint()
        if source.get('holdout',False):continue
        mesh=dict(source)
        names=mesh.pop('face_material_names')
        proof = mesh.pop('_phase_face_palette', None)
        columns = phase_palette_columns(proof, names)
        if columns is None:
            palette, indices = _material_indices(names)
            columns = palette.tolist(), indices
        mesh['face_material_palette'], mesh['face_material_ids'] = columns
        meshes.append(mesh)
    return meshes


def _material_indices(names):
    """Encode sorted material names, sorting short runs once on grouped meshes."""
    if type(names) is np.ndarray and names.ndim == 1 and len(names) >= 1024:
        if names.strides[0] == 0 and type(names[0]) in (str, np.str_):
            return names[:1], np.zeros(len(names), np.int32)
        # Geometry captures store strings. Preserve np.unique semantics for
        # other input types, including any user-defined object comparisons.
        if names.dtype.kind == 'U' or (names.dtype.kind == 'O' and all(type(name) is str for name in names)):
            from .material_arrays import _runs_ai
            starts = _runs_ai(names)
            if starts is None:starts = np.r_[0, np.flatnonzero(names[1:] != names[:-1]) + 1]
            if len(starts) * 4 < len(names):
                palette, run_ids = np.unique(names[starts], return_inverse=True)
                lengths = np.diff(np.r_[starts, len(names)])
                return palette, np.repeat(run_ids.astype(np.int32), lengths)
    palette, indices = np.unique(names, return_inverse=True)
    return palette, indices.astype(np.int32)


def _world_endpoint_ids(source, world, encoded):
    # Each original endpoint ID is the mesh and vertex index. In these
    # captured rows every reference to that vertex has the same world inputs.
    result = []
    for side, endpoint in enumerate(source):
        name = encoded.get(endpoint)
        if name is None:
            name = 'owned-world:' + ','.join(value.hex() for value in world[side].tolist())
            encoded[endpoint] = name
        result.append(name)
    return result


def _compute_boundary_snapshot(payload,checkpoint,*,include_arc=False,pose):
    controls=payload['controls']['brushes']
    if 'meshes' not in pose:
        pose['meshes']=_boundary_meshes(payload['meshes'],checkpoint)
    meshes=pose['meshes']
    if not meshes:
        result=dict(boundary={},reports=[],enabled_actuals=[],qualification='empty owned geometry; no source phase')
        if include_arc:result['boundary_arc']={}
        return result
    try:
        return _array_boundary_snapshot(payload, meshes, pose, checkpoint, include_arc=include_arc)
    except (LegacyRequired, BoundarySourceError):
        # The original path owns validation and diagnostics for unsupported inputs.
        pass
    built=build_boundary_sources(meshes=meshes,frame=payload['frame'],plan=payload['plan'],
        settings=payload['settings'],capture_id=payload['capture_id'],actual_registry=payload['actual_registry'],
        weld_requests=payload['weld_requests'],include_linker_sources=True,checkpoint=checkpoint,
        enabled_actuals={actual for actual,row in controls.items() if row['boundary_enabled']},
        projection_profile=('viewport_chain' if payload.get('viewport_chain_metric') else 'positive_w_unclipped'),_captured_rows=pose)
    table=built['sources'];rows=built['linker_sources'];selected=[];keys=[];rules={}
    world_endpoints = {}
    weld_domains = {}
    owned_brushes = payload.get('owned_brush_chains',{})
    fields = ('actual_brush_id', 'mesh_index', 'group_id', 'slot', 'channel', 'edge_index')
    columns = [table[field].tolist() for field in fields]
    for i,(row,actual,mesh_index,group_id,slot,channel,edge_index) in enumerate(zip(rows,*columns)):
        if i%256==0:checkpoint()
        control=controls.get(actual)
        if control is None or not control['boundary_enabled']:continue
        selected.append(row)
        keys.append((mesh_index,group_id,slot,channel,edge_index))
        owned=owned_brushes.get(actual,{})
        if owned.get('weld_edges') is True:
            # Exact world-position weld is an owned phase topology policy.
            # Mesh arrays, native weld flags and source IDs stay immutable.
            domain = row['domain']
            welded_domain = weld_domains.get(domain)
            if welded_domain is None:
                welded_domain = 'owned-weld|' + group_id + '|' + actual + '|' + channel
                weld_domains[domain] = welded_domain
            row['domain'] = welded_domain
            row['endpoint_ids'] = _world_endpoint_ids(row['endpoint_ids'], table['world'][i], world_endpoints)
        if row['domain'] not in rules:
            policy=dict(control['policy']);policy['min_length_px']*=payload['pixel_scale']
            rules[row['domain']]=dict(policy=policy,max_gap_px=control['max_gap_px']*payload['pixel_scale'])
        anchor=owned.get('seam_anchor')
        if anchor is not None:
            mesh=next((m for m in payload['meshes'] if m['mesh_index']==mesh_index),None)
            if mesh is not None and mesh['name']==anchor['object'] and edge_index==anchor['edge']:
                rules[row['domain']]['seam_anchor']=dict(source_id=row['source_id'],endpoint=anchor['endpoint'])
    planned=compute_boundary_phases(dict(sources=selected,domain_rules=rules),checkpoint,include_arc=include_arc)
    lookup={}
    if include_arc:arc_lookup={}
    for start in range(0,len(keys),256):
        checkpoint()
        batch=slice(start,start+256)
        batch_keys=keys[batch]
        parameters=planned['parameters'][batch].tolist()
        active=planned['active'][batch].tolist()
        lookup.update((key,(tuple(span),keep)) for key,span,keep in zip(batch_keys,parameters,active))
        if include_arc:
            arc_lookup.update((key,tuple(span)) for key,span in zip(batch_keys,planned['arc_px'][batch].tolist()))
    checkpoint()
    result=dict(boundary=lookup,enabled_actuals=[actual for actual,row in controls.items() if row['boundary_enabled']],reports=planned['reports'],source_summary=built['summary']['counts'],
        weld=dict(native=built['qualification']['weld'],owned_exact_world_actuals=[a for a,r in payload.get('owned_brush_chains',{}).items() if r.get('weld_edges') is True]),projection=built['qualification']['projection'],
        source_selection=built['qualification']['source_selection'],
        qualification='autonomous enabled boundary phase only; current authors remain on owning thread')
    if include_arc:result['boundary_arc']=arc_lookup
    return result
