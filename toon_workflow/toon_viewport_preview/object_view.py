# SPDX-License-Identifier: GPL-3.0-or-later
"""One owned immutable geometry/frame partition shared by phase and painting."""
import numpy as np
import copy
import json
import os
from typing import NamedTuple
from .edge_sources import object_active
from .resident_parent.owner import owner_for


def _classify(payload, checkpoint, parents_ready=None):
    from .object_adapter import classify
    snapshots, view, mvp, width, height, perspective, margin, domains, parent_owner = payload
    options = dict(margin_px=margin,parent_owner=parent_owner)
    if checkpoint is not None:
        options['checkpoint'] = checkpoint
    notification = {} if parents_ready is None else dict(parents_ready=parents_ready)
    result = classify(snapshots, view, mvp, width, height, perspective, **notification, **options)
    if domains is not None:
        result['merge_partition'] = classify(snapshots, view, mvp, width, height, perspective,
                                             merge_domains=domains, merge_outline=True, **options)
    return result


class _PreparedObject(NamedTuple):
    stamp: tuple
    payload: tuple | None
    cached: dict | None


def capture_row(mesh, *, readonly):
    row={name:getattr(mesh,name) for name in ('vertices','edges','original_edge_count','triangles',
         'triangle_polygons','normals','face_start','loop_vertex','face_material')}
    # Distinct instances of one source object remain distinct domains.
    # Direct viewport objects have unique names but no depsgraph instance key.
    key=getattr(mesh,'instance_key',None)
    row['instance_key']=key if key is not None else ('viewport-object',mesh.name)
    if hasattr(mesh,'loop_edge'):row['loop_edge']=mesh.loop_edge
    if hasattr(mesh,'selector_meta') and 'collections' in mesh.selector_meta:
        row['selector_meta']={'collections':copy.deepcopy(mesh.selector_meta['collections'])}
    if hasattr(mesh,'merge_domain'):row['merge_domain']=mesh.merge_domain
    if readonly:
        for name, value in row.items():
            if isinstance(value,np.ndarray):
                read_view=np.asarray(value).view()
                read_view.flags.writeable=False
                row[name]=read_view
    return row


def object_sources_active(plan):
    from .line_hierarchy import active_groups
    return any(object_active(group) for group in active_groups(plan))


def orthographic_margin(plan, pixel_scale, groups):
    active_ids = {group['id'] for group in groups}
    margin=max([g.get('line_options',{}).get('off_screen_distance') or 0. for g in groups]+[0.])
    active_actuals={a['brush_id'] for a in plan['raw']['request'].get('boundary_aliases',[]) if a['group'] in active_ids}
    effect_rows=plan['raw']['request'].get('brush_effects',{}).get('brushes',{})
    margin=max([margin]+[row.get('raster',{}).get('off_screen_distance',0.) for actual,row in effect_rows.items() if actual in active_actuals])*pixel_scale
    return margin


def prepare_input_steps(geometry,plan,view,mvp,width,height,perspective,*,pixel_scale=1.,readonly=False):
    """Extract the owning-thread Object input without starting classification."""
    from .line_hierarchy import active_groups
    if not object_sources_active(plan):
        return None
    hierarchy=plan['raw']['request'].get('line_hierarchy',{})
    domains=hierarchy.get('merge_domains',[])
    active_ids={g['id'] for g in active_groups(plan)}
    margin = orthographic_margin(plan, pixel_scale, active_groups(plan))
    merged=bool(domains and any(r['group'] in active_ids and (r['visible'] or r['hidden']) for r in hierarchy.get('merge_groups',[])))
    parent_owner = owner_for(geometry)
    # A live projection may resolve collapsed exact contacts to a single
    # screen point. Never feed its cached result to a strict camera job.
    from ._object_core.analytic_visibility import _live_projection
    stamp=(np.asarray(view,np.float64).tobytes(),np.asarray(mvp,np.float64).tobytes(),width,height,bool(perspective),
        json.dumps(domains,sort_keys=True),merged,margin,parent_owner is not None,_live_projection.get(),
        tuple((getattr(m,'merge_domain',None),tuple(getattr(m,'selector_meta',{}).get('collections',()))) for m in geometry.meshes))
    cached=getattr(geometry,'object_partition',None)
    if cached is not None and cached[0]==stamp:
        return _PreparedObject(stamp,None,cached[1])
    snapshots=[]
    ready_rows = getattr(geometry, 'capture_prepare_rows', None)
    for ordinal, mesh in enumerate(geometry.meshes):
        row = capture_row(mesh, readonly=readonly) if ready_rows is None else ready_rows[ordinal]
        snapshots.append(row)
        yield dict(stage='object-snapshot',object=mesh.name)
    # Mesh owns detached NumPy storage. New poses create new Mesh instances.
    # Keep their arrays alive until the worker returns, never pass RNA or a viewport.
    payload=(snapshots, np.array(view, dtype=np.float64, copy=True), np.array(mvp, dtype=np.float64, copy=True),
             width, height, bool(perspective), margin, copy.deepcopy(domains) if merged else None,parent_owner)
    if readonly:
        payload[1].flags.writeable=payload[2].flags.writeable=False
    return _PreparedObject(stamp,payload,None)


def classify_render(payload,checkpoint,parents_ready=None):
    result = _classify(payload, checkpoint, parents_ready)
    return result, {'interval_backend': 'cpu', 'parent_backend': 'cpu'}


def classify_observation(result, payload, interval_report):
    return dict(stage='object-classify', parents=sum(result['report']['parent_counts']), **interval_report)


def prepare_steps(geometry,plan,view,mvp,width,height,perspective,*,pixel_scale=1.,scheduler=None,owner=None,checkpoint=None):
    prepared=yield from prepare_input_steps(geometry,plan,view,mvp,width,height,perspective,pixel_scale=pixel_scale)
    if prepared is None:return None
    if prepared.cached is not None:return prepared.cached
    stamp,payload,_=prepared
    interval_report={}
    if scheduler is None and getattr(geometry,'evaluation',None)=='RENDER':
        result,interval_report=classify_render(payload,checkpoint)
    elif scheduler is None:
        result=_classify(payload, checkpoint)
    else:
        device_intervals = os.environ.get('TOON_VIEWPORT_DEVICE_INTERVALS') == '1'
        ticket=scheduler.request(owner, classify_render if device_intervals else _classify, payload)
        try:
            while True:
                ready,result=scheduler.poll(owner,ticket)
                if ready:
                    if device_intervals:
                        result,interval_report=result
                    break
                yield dict(stage='object-classify-wait')
        finally:
            scheduler.cancel(owner)
    geometry.object_partition=(stamp,result)
    yield classify_observation(result,payload,interval_report)
    return result


def partition_for(plan,group,channel,partition):
    if partition is None:return None
    row=next((r for r in plan['raw']['request'].get('line_hierarchy',{}).get('merge_groups',[])
        if r['group']==group['id']),None)
    if row and row['visible' if channel=='VISIBLE' else 'hidden']:
        return partition.get('merge_partition',partition)
    return partition


def predicates(mesh,index,view,perspective,prepared):
    from .edge_sources import predicates as base
    result=base(mesh,view,perspective)
    if prepared is not None:
        result.update(object_parent=prepared['parents'][index],object_open=prepared['opened'][index])
    return result
