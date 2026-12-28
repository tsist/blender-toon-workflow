# SPDX-License-Identifier: GPL-3.0-or-later
"""Explicit intersection-request styles on cached world-space segment sources."""
import numpy as np
from .intersection_sources import capture
from .style import map_triangle_points,size_scale,_validate_mapping,_number,_boolean,_color
from .coverage import options as coverage_options
from .sampling import options as sampling_options
from . import map_amount_controls as map_amount
from .intersection_ownership import support_context as _support_context

def _plan(plan):
    if 'viewport_intersection_plan' in plan:return plan['viewport_intersection_plan']
    raw=plan['raw']['request'].get('intersection')
    if raw is None:return None
    if raw.get('schema') not in ('toon-painted-intersection-image-request.v1','toon-painted-intersection-image-request.v3'):
        raise ValueError('Unsupported viewport intersection request schema')
    settings=raw['settings']
    if settings.get('point_policy','suppress')!='suppress':
        raise ValueError('Viewport intersection supports explicit point suppression only')
    _boolean(settings['self_intersection'],'intersection.self_intersection')
    policy=settings.get('support_policy','priority_front_side.v1')
    if policy not in ('priority_front_side.v1','priority_least_absolute_facing.v1'):
        raise ValueError('Unknown intersection support policy')
    controls={g['id']:g for g in plan['groups']}
    from . import ix_sources
    source_records=ix_sources.records(plan['raw'],for_drawing=True)
    aliases={x['group']:x['brush_id'] for x in plan['raw']['request'].get('intersection_aliases',[])}
    groups=[];ids=set();wire_filtered=False
    archived=plan['raw']['request'].get('group_lifecycle',{}).get('archived',{})
    sources=[g for g in raw['groups'] if g['id'] not in archived and g['id'] in controls]
    sources.extend(dict(id=gid) for gid,r in source_records.items()
                   if r['enabled'] and gid not in archived and gid in controls and gid not in {g['id'] for g in sources})
    for source in sources:
        gid=source['id']
        if gid in ids or gid not in controls:raise ValueError('Unbound or repeated intersection group')
        ids.add(gid)
        # Autonomous wire replaces this group's entire intersection source.
        # Retained disabled records restore the original intersection route.
        record=source_records.get(gid)
        explicit=record is not None and record['enabled']
        if (not explicit and controls[gid].get('wire_sources',{}).get('enabled') is True
                and controls[gid].get('edge_sources',{}).get('enabled') is not True):
            wire_filtered=True
            continue
        if explicit:
            bound=controls[gid]
            channels={ch:dict(enabled=route['enabled'],actual_brush=record['authors'][route['slot']]['actual'],
                brush=record['authors'][route['slot']]['brush'],slot=route['slot']) for ch,route in record['routes'].items()}
            groups.append(dict(id=gid,priority=bound['priority'],brush=channels['VISIBLE']['brush'],
                object_ids=bound['object_ids'],material_names=bound['material_names'],control=bound,
                visible_enabled=channels['VISIBLE']['enabled'],hidden_enabled=channels['HIDDEN']['enabled'],
                actual_brush=channels['VISIBLE']['actual_brush'],channels=channels,selection=bound.get('selection')))
            continue
        brush=source['brush']
        for name in ('width_map','alpha_map'):
            if brush[name] is not None:_validate_mapping(brush[name],'intersection.'+name)
        _number(brush['width_px'],'intersection.width_px',0)
        _number(brush['blend_amount'],'intersection.blend_amount',0,1)
        _color(brush['color'],'intersection.color')
        objects=[plan['bindings']['object'][x] for x in source['object_ids']]
        materials=[plan['bindings']['material'][x] for x in source['material_names']]
        bound=controls[gid]
        authored_order=('line_hierarchy' in plan['raw']['request'] or
            plan['raw']['request'].get('selector_bindings',{}).get('order') is not None)
        groups.append(dict(id=gid,priority=bound['priority'] if authored_order else source['priority'],brush=brush,
            object_ids=objects,material_names=materials,control=controls[gid],
            visible_enabled=_boolean(source['visible_enabled'],'intersection.visible'),
            hidden_enabled=_boolean(source['hidden_enabled'],'intersection.hidden'),
            actual_brush=aliases.get(gid,'intersection/'+gid),selection=bound.get('selection')))
    if wire_filtered and not groups:
        plan['viewport_intersection_plan']=None
        return None
    result=dict(groups=sorted(groups,key=lambda g:g['priority'],reverse=True),coverage=dict(**coverage_options(settings),
        **sampling_options(settings,sigma_key='postfilter_sigma')),
        self_intersection=settings['self_intersection'],policy=policy)
    from .line_functions import records,self_channels
    ext=records(plan['raw'])
    if ext:
        from .selector_bindings import key
        result['disabled_materials']=[key(ref) for row in ext['containers'] if row['disable_intersection'] for ref in row['materials']]
    if ext and ext.get('self_intersections'):
        result['channel_ownership']=True
        for group in result['groups']:group['self_channels']=self_channels(plan['raw'],group['id'],settings['self_intersection'])
    plan['viewport_intersection_plan']=result
    return result

def _weights(points,triangle):
    e=triangle[:,1]-triangle[:,0];f=triangle[:,2]-triangle[:,0]
    r=points-triangle[:,None,0]
    ee=np.einsum('ni,ni->n',e,e);ff=np.einsum('ni,ni->n',f,f);ef=np.einsum('ni,ni->n',e,f)
    er=np.einsum('nei,ni->ne',r,e);fr=np.einsum('nei,ni->ne',r,f)
    den=ee*ff-ef*ef
    u=(ff[:,None]*er-ef[:,None]*fr)/den[:,None]
    v=(ee[:,None]*fr-ef[:,None]*er)/den[:,None]
    weights=np.stack((1-u-v,u,v),axis=2)
    if not np.isfinite(weights).all():raise ValueError('Nonfinite intersection barycentrics')
    violation=float(max(0,-weights.min(),weights.max()-1)) if len(weights) else 0.
    # Construction is finite-f64. Project roundoff back into the support's closed attribute domain.
    weights=np.clip(weights,0,1);weights/=weights.sum(axis=2)[:,:,None]
    return weights,violation

def _support_weights(context, data, indices, sides, segments):
    return _weights(segments, data['triangles'][data['pair'][indices, sides]])


def intersection_parameters(edges,lengths,*,with_arc=False,arc_lengths=None,checkpoint=None):
    """Coincident topology-edge instances share phase; every source/support is retained."""
    from .strokes import chain_parameters
    canonical=np.sort(edges,axis=1)
    unique,first,inverse=np.unique(canonical,axis=0,return_index=True,return_inverse=True)
    if with_arc:cp,chains,arc=chain_parameters(unique,lengths[first],with_arc=True,
        arc_lengths=None if arc_lengths is None else arc_lengths[first],checkpoint=checkpoint)
    else:cp,chains=chain_parameters(unique,lengths[first],checkpoint=checkpoint)
    values=cp[inverse].copy()
    reverse=edges[:,0]!=canonical[:,0]
    values[reverse]=values[reverse,::-1]
    if with_arc:
        arcs=arc[inverse].copy();arcs[reverse]=arcs[reverse,::-1]
        return values,chains,len(edges)-len(unique),arcs
    return values,chains,len(edges)-len(unique)


def _chain_diagnostics(edges, checkpoint):
    from .strokes import _degree_two_chain_count

    # Counts are independent of edge order. Sort 64-bit undirected keys
    # instead of a structured array; retain the general path for wide IDs.
    if (edges.ndim==2 and edges.shape[1]==2 and edges.dtype.kind in 'iu'
            and (not edges.size or (edges.min()>=0 and edges.max()<2**32))):
        lo = np.minimum(edges[:,0],edges[:,1]).astype(np.uint64)
        hi = np.maximum(edges[:,0],edges[:,1]).astype(np.uint64)
        keys = np.unique((hi<<np.uint64(32)) | lo)
        unique = keys.view(np.uint32).reshape(-1,2)
    else:
        unique = np.unique(np.sort(edges, axis=1), axis=0)
    return _degree_two_chain_count(unique, checkpoint), len(edges) - len(unique)


def _legacy_chords(segments, projection, width, height):
    clip = np.concatenate((segments, np.ones((*segments.shape[:2], 1))), axis=2) @ np.asarray(projection, np.float64).T
    valid = clip[:, :, 3] != 0
    xy = np.divide(clip[:, :, :2], clip[:, :, 3, None], out=np.zeros_like(clip[:, :, :2]), where=valid[:, :, None])
    lengths = np.linalg.norm((xy[:, 1] - xy[:, 0]) * np.array([width, height]) * .5, axis=1)
    return clip, lengths


def add_layers(*args,**kwargs):
    steps=add_layers_steps(*args,**kwargs)
    while True:
        try:next(steps)
        except StopIteration as done:return done.value


def add_layers_steps(geometry,plan,view,projection,perspective,width,height,scale,settings,buckets,*,allow_capture=True,include_provenance=False,chain_phase=None,map_amounts=None,dash_patterns=None,dash_budget=None,_ownership_channel=None,checkpoint=None,_effects=None,_compiled=None,_support_cache=None):
    from .strokes import _styled_segments_steps,chain_parameters,_layer_provenance,_dash_for,_dash_metric_lengths,_admit_dash_layer
    if dash_budget is None:dash_budget=dict(sources=0,intervals=0,styled=0)
    compiled=_plan(plan) if _compiled is None else _compiled
    if compiled is None:return dict(enabled=False,reason='no intersection request')
    if compiled.get('channel_ownership') and _ownership_channel is None:
        if _support_cache is None:
            _support_cache = {}
        reports=[]
        for channel in ('VISIBLE','HIDDEN'):
            reports.append((yield from add_layers_steps(geometry,plan,view,projection,perspective,width,height,scale,settings,buckets,
                allow_capture=allow_capture,include_provenance=include_provenance,chain_phase=chain_phase,map_amounts=map_amounts,
                dash_patterns=dash_patterns,dash_budget=dash_budget,_ownership_channel=channel,checkpoint=checkpoint,
                _effects=_effects,_compiled=compiled if _effects is not None else None,
                _support_cache=_support_cache)))
        result=dict(reports[0]);result['rows']=[r for report in reports for r in report.get('rows',[])];result['channel_ownership']=True
        return result
    if _ownership_channel is not None:
        compiled=dict(compiled,groups=[dict(g) for g in compiled['groups']])
        for group in compiled['groups']:
            for ch,gate in (('VISIBLE','visible_enabled'),('HIDDEN','hidden_enabled')):
                if ch!=_ownership_channel:group[gate]=False
            if 'channels' in group:group['channels']={ch:dict(row,enabled=row['enabled'] and ch==_ownership_channel) for ch,row in group['channels'].items()}
    if not compiled['groups']:return dict(enabled=False,reason='wire groups replace intersection sources')
    amount_aliases={row['group']:row['brush_id'] for row in plan['raw']['request'].get('intersection_aliases',[])}
    if not getattr(settings,'intersection_enabled',True):return dict(enabled=False,reason='viewport switch')
    if chain_phase is not None and chain_phase.get('intersection_status',{}).get('state')=='pending':
        return dict(enabled=True,pending_geometry=True,
            reason=chain_phase['intersection_status']['reason'],phase_computed=False)
    reused=hasattr(geometry,'intersection_sources')
    if not reused and not allow_capture:
        return dict(enabled=True,pending_geometry=True,reason='following boundary preview; intersections refine after settling')
    if not reused:geometry.intersection_sources=capture(geometry.meshes)
    data=geometry.intersection_sources
    result=dict(data['stats'],enabled=True,cache_reused=reused,rows=[],
        support_policy=compiled['policy'],native_equivalent=False,attribute_weight_violation=0.)
    n=len(data['world'])
    if not n:return result
    context = _support_context(_support_cache, data, geometry.meshes, view, perspective,
                               (lambda: None) if checkpoint is None else checkpoint)
    owner, side = context.owners(compiled, (_ownership_channel,),
                                 (lambda: None) if checkpoint is None else checkpoint,
                                 strict_channel=True)[_ownership_channel]
    refs = data['references']
    controls = {group.name: group for group in settings.groups}
    for gi,g in enumerate(compiled['groups']):
        if checkpoint is not None:checkpoint()
        control=controls.get(g['id'])
        if control is not None and not control.enabled:continue
        ids, selected_sides = context.source_rows(owner, side, gi)
        if not len(ids):continue
        segments=data['world'][ids]
        selected=refs[ids,selected_sides]
        weights,violation=_support_weights(context,data,ids,selected_sides,segments)
        result['attribute_weight_violation']=max(result['attribute_weight_violation'],violation)
        if 'channels' in g:
            rows=yield from _channel_layers_steps(geometry,plan,g,ids,segments,selected,weights,data,
                projection,width,height,scale,settings,control,buckets,compiled['coverage'],
                include_provenance,chain_phase,map_amounts,dash_patterns,dash_budget,checkpoint,_effects=_effects)
            result['rows'].extend(rows)
            continue
        wm=np.ones((len(ids),2));am=wm.copy()
        brush=g['brush']
        amount=map_amount.factor(map_amounts,amount_aliases.get(g['id']))
        sample_brush=map_amount.consumer_brush(brush,amount)
        from . import brush_effects
        effect=(_effects if _effects is not None else brush_effects.records(plan['raw'])).get(g['actual_brush'])
        line_padding=plan.get('line_options',{}).get('off_screen_distance') or 0.
        sample_brush=dict(sample_brush,_source_alpha_curves=plan.get('_source_alpha_curves'),
            _projection_padding=max(line_padding,
            effect['raster']['off_screen_distance'] if effect else 0.)*scale)
        dash_pattern=_dash_for(dash_patterns,amount_aliases.get(g['id']),scale)
        for mi,m in enumerate(geometry.meshes):
            pick=np.flatnonzero(selected[:,0]==mi);local=selected[pick,1]
            if not len(pick):continue
            for name,target in (('width_map',wm),('alpha_map',am)):
                if name=='width_map' and amount==0:continue
                factors=map_triangle_points(brush[name],m.layers,m.triangles[local],
                    m.triangle_loops[local],weights[pick])
                target[pick]=map_amount.mix(factors,amount) if name=='width_map' else factors
        policy_on = chain_phase is not None and g['actual_brush'] in chain_phase.get('intersection_enabled_actuals', ())
        dash_arc = None
        edges = data['edges'][ids]
        if policy_on and dash_pattern is None:
            chains, duplicate_instances = _chain_diagnostics(edges, checkpoint)
        else:
            clip, lengths = _legacy_chords(segments, projection, width, height)
            if dash_pattern is None:
                cp, chains, duplicate_instances = intersection_parameters(edges, lengths, checkpoint=checkpoint)
            else:
                cp, chains, duplicate_instances, dash_arc = intersection_parameters(
                    edges, lengths, with_arc=True, arc_lengths=_dash_metric_lengths(clip, width, height, projection), checkpoint=checkpoint)
        bound=g['control'];units=plan['units']
        reference=plan['raw']['inputs']
        current_units=size_scale(bound['size_mode'],round(width/scale),round(height/scale),units,bound['initial_scale_ex'])
        reference_units=size_scale(bound['size_mode'],reference['width'],reference['height'],units,bound['initial_scale_ex'])
        if reference_units<=0:raise ValueError('Positive intersection reference unit scale required')
        px=brush['width_px']*current_units/reference_units*scale*settings.width_multiplier
        alpha=settings.opacity*brush['blend_amount']
        if control is not None:px*=control.width_scale;alpha*=control.opacity
        provenance=None
        if include_provenance:
            provenance=dict(source_indices=ids.astype(np.int64),
                source_mesh_indices=np.full(len(ids),-1,np.int32),
                source_kinds=np.full(len(ids),5,np.int8),category_bits=np.full(len(ids),4,np.uint16))
        if not policy_on:
            fragments=yield from _styled_segments_steps(segments,cp,wm,am,sample_brush,px,alpha,data['supports'][ids],projection,width,height,provenance=provenance,
                dash_pattern=dash_pattern,dash_arc=dash_arc,dash_budget=dash_budget,_native_routed=plan.get("_native_routed"))
            for channel,enabled in (('VISIBLE',g['visible_enabled']),('HIDDEN',g['hidden_enabled'])):
                if not enabled or settings.visibility not in (channel,'BOTH'):continue
                _admit_dash_layer(fragments,dash_pattern,dash_budget)
                key=(g['priority'],g['id'],g['actual_brush'],channel)
                layer=dict(**fragments,**compiled['coverage'],color=brush['color'],visibility=channel)
                if include_provenance:layer.update(_layer_provenance(g['id'],g['actual_brush'],g['priority'],control))
                buckets.setdefault(key,[]).append(layer)
                result['rows'].append(dict(group=g['id'],actual_brush=g['actual_brush'],channel=channel,
                    source_segments=len(ids),primitives=len(fragments['projected']),chains=chains,duplicate_topology_instances=duplicate_instances,width_px=float(px)))
        else:
            lookup=chain_phase['intersection']
            for channel,enabled in (('VISIBLE',g['visible_enabled']),('HIDDEN',g['hidden_enabled'])):
                if not enabled or settings.visibility not in (channel,'BOTH'):continue
                keys=[(g['id'],g['actual_brush'],channel,int(index)) for index in ids]
                if any(key not in lookup for key in keys):
                    raise ValueError('Current source phase result is incomplete for the captured intersection')
                entries=[lookup[key] for key in keys]
                parameters=np.asarray([entry[0] for entry in entries],np.float64)
                active=np.asarray([entry[1] for entry in entries],bool)
                if parameters.shape!=(len(ids),2) or not np.isfinite(parameters).all() or np.any((parameters<0)|(parameters>1)):
                    raise ValueError('Invalid full-source intersection phase')
                source_tags=None if provenance is None else {name:values[active] for name,values in provenance.items()}
                arcs=None
                if dash_pattern is not None:
                    arc_lookup=chain_phase.get('intersection_arc',{})
                    if any(key not in arc_lookup for key in keys):
                        raise ValueError('Full-source dash metric missing for captured intersection')
                    arcs=np.asarray([arc_lookup[key] for key in keys],np.float64)[active]
                fragments=yield from _styled_segments_steps(segments[active],parameters[active],wm[active],am[active],
                    sample_brush,px,alpha,data['supports'][ids][active],projection,width,height,provenance=source_tags,
                    dash_pattern=dash_pattern,dash_arc=arcs,dash_budget=dash_budget,_native_routed=plan.get("_native_routed"))
                _admit_dash_layer(fragments,dash_pattern,dash_budget)
                key=(g['priority'],g['id'],g['actual_brush'],channel)
                layer=dict(**fragments,**compiled['coverage'],color=brush['color'],visibility=channel)
                if include_provenance:layer.update(_layer_provenance(g['id'],g['actual_brush'],g['priority'],control))
                buckets.setdefault(key,[]).append(layer)
                result['rows'].append(dict(group=g['id'],actual_brush=g['actual_brush'],channel=channel,
                    source_segments=len(ids),styled_source_segments=int(np.count_nonzero(active)),
                    primitives=len(fragments['projected']),chains=chains,
                    duplicate_topology_instances=duplicate_instances,width_px=float(px),
                    phase_policy='caller-declared intersection topology; split/orientation/min; link0'))
    return result


def _channel_layers_steps(geometry,plan,group,ids,segments,selected,weights,data,projection,width,height,
                         scale,settings,control,buckets,coverage,include_provenance,chain_phase,
                         map_amounts,dash_patterns,dash_budget,checkpoint=None,*,_effects=None):
    """New explicit channels share the original geometry and style kernels."""
    from . import ix_sources
    from .strokes import _styled_segments_steps,_layer_provenance,_dash_for,_dash_metric_lengths,_admit_dash_layer
    legacy_chords = None
    edges = data['edges'][ids]
    bound=group['control'];reference=plan['raw']['inputs']
    current_units=size_scale(bound['size_mode'],round(width/scale),round(height/scale),plan['units'],bound['initial_scale_ex'])
    reference_units=size_scale(bound['size_mode'],reference['width'],reference['height'],plan['units'],bound['initial_scale_ex'])
    if reference_units<=0:raise ValueError('Positive intersection reference size required')
    rows=[]
    for channel,enabled,actual,brush in ix_sources.channel_rows(group):
        if checkpoint is not None:checkpoint()
        if not enabled or settings.visibility not in (channel,'BOTH'):continue
        amount=map_amount.factor(map_amounts,actual)
        sample_brush=map_amount.consumer_brush(brush,amount)
        from . import brush_effects
        effect=(_effects if _effects is not None else brush_effects.records(plan['raw'])).get(actual)
        line_padding=plan.get('line_options',{}).get('off_screen_distance') or 0.
        sample_brush=dict(sample_brush,_source_alpha_curves=plan.get('_source_alpha_curves'),
            _projection_padding=max(line_padding,
            effect['raster']['off_screen_distance'] if effect else 0.)*scale)
        pattern=_dash_for(dash_patterns,actual,scale)
        wm=np.ones((len(ids),2));am=wm.copy()
        for mi,mesh in enumerate(geometry.meshes):
            pick=np.flatnonzero(selected[:,0]==mi);local=selected[pick,1]
            if not len(pick):continue
            for name,target in (('width_map',wm),('alpha_map',am)):
                if name=='width_map' and amount==0:continue
                values=map_triangle_points(brush[name],mesh.layers,mesh.triangles[local],mesh.triangle_loops[local],weights[pick])
                target[pick]=map_amount.mix(values,amount) if name=='width_map' else values
        policy_on = chain_phase is not None and actual in chain_phase.get('intersection_enabled_actuals', ())
        arc = None
        if policy_on and pattern is None:
            chains, duplicates = _chain_diagnostics(edges, checkpoint)
        else:
            if legacy_chords is None:
                legacy_chords = _legacy_chords(segments, projection, width, height)
            clip, lengths = legacy_chords
            if pattern is None:
                cp, chains, duplicates = intersection_parameters(edges, lengths, checkpoint=checkpoint)
            else:
                cp, chains, duplicates, arc = intersection_parameters(
                    edges, lengths, with_arc=True, arc_lengths=_dash_metric_lengths(clip, width, height, projection), checkpoint=checkpoint)
        px=brush['width_px']*current_units/reference_units*scale*settings.width_multiplier
        alpha=settings.opacity*brush['blend_amount']
        if control is not None:px*=control.width_scale;alpha*=control.opacity
        provenance=None
        if include_provenance:provenance=dict(source_indices=ids.astype(np.int64),source_mesh_indices=np.full(len(ids),-1,np.int32),
            source_kinds=np.full(len(ids),5,np.int8),category_bits=np.full(len(ids),4,np.uint16))
        active=np.ones(len(ids),bool)
        if policy_on:
            keys=[(group['id'],actual,channel,int(index)) for index in ids]
            lookup=chain_phase['intersection']
            if any(key not in lookup for key in keys):raise ValueError('Incomplete independent intersection channel phase')
            entries=[lookup[key] for key in keys]
            cp=np.asarray([entry[0] for entry in entries],np.float64);active=np.asarray([entry[1] for entry in entries],bool)
            if cp.shape!=(len(ids),2) or not np.isfinite(cp).all() or np.any((cp<0)|(cp>1)):
                raise ValueError('Invalid independent intersection source phase')
            if pattern is not None:
                lookup=chain_phase.get('intersection_arc',{})
                if any(key not in lookup for key in keys):raise ValueError('Incomplete independent intersection dash arc')
                arc=np.asarray([lookup[key] for key in keys],np.float64)
        tags=None if provenance is None else {name:values[active] for name,values in provenance.items()}
        fragments=yield from _styled_segments_steps(segments[active],cp[active],wm[active],am[active],sample_brush,px,alpha,
            data['supports'][ids][active],projection,width,height,provenance=tags,dash_pattern=pattern,
            dash_arc=None if arc is None else arc[active],dash_budget=dash_budget,_native_routed=plan.get("_native_routed"))
        _admit_dash_layer(fragments,pattern,dash_budget)
        layer=dict(**fragments,**coverage,color=brush['color'],visibility=channel)
        if include_provenance:layer.update(_layer_provenance(group['id'],actual,group['priority'],control))
        buckets.setdefault((group['priority'],group['id'],actual,channel),[]).append(layer)
        row=dict(group=group['id'],slot=group['channels'][channel]['slot'],actual_brush=actual,channel=channel,
            source_segments=len(ids),styled_source_segments=int(np.count_nonzero(active)),primitives=len(fragments['projected']),
            chains=chains,duplicate_topology_instances=duplicates,width_px=float(px),source_profile=ix_sources.PROFILE)
        if policy_on:row['phase_policy']='caller-declared intersection topology; independent actual/channel split/orientation/min/gap'
        rows.append(row)
    return rows


def motion_plan(plan):
    """Keep independent Line owners, with priority local to each Line.

    The full renderer already consumes sliced plans. Never let a hair
    brush with a zero width map silence the skin Line at the same contact.
    Use the same route order on the device and in replay snapshots.
    """
    from .line_hierarchy import batches
    spec=_plan(plan)
    if not spec:return None
    lines=batches(plan)
    if lines is None:return spec
    groups=[]
    layer=0
    for line,ids in lines:
        if line.get('elements_only'):continue
        selected=[dict(g,_motion_layer=layer) for g in spec['groups'] if g['id'] in ids]
        if selected:
            groups.extend(selected)
            layer+=1
    return dict(spec,groups=groups)


def _motion_owners(spec,support,checkpoint):
    """Yield one bounded owner array at a time; no Line x segment grid."""
    from itertools import groupby
    ch='VISIBLE' if spec.get('channel_ownership') else None
    for _,entries in groupby(spec['groups'],lambda g:g.get('_motion_layer',0)):
        batch=list(entries)
        owner,_=support.owners(dict(spec,groups=batch),(ch,),checkpoint,strict_channel=True)[ch]
        for gi,group in enumerate(batch):
            yield group,owner==gi


def _motion_planes(picked):
    normals=np.cross(picked[:,:,1]-picked[:,:,0],picked[:,:,2]-picked[:,:,0])
    mag=np.linalg.norm(normals,axis=2)[:,:,None]
    normals=np.divide(normals,mag,out=np.zeros_like(normals),where=mag>0.)
    extra=np.zeros((len(picked),5,4),np.float32)
    extra[:,:2,:3]=normals
    extra[:,2:4,:3]=picked.mean(axis=2)
    return extra


class _MotionSides:
    """Overflow only. Keep the first drawable recipe for each facing."""
    def __init__(self,n):
        self.paint=np.zeros((n,2,4),np.float32)
        self.rgb=np.zeros((n,2,3),np.float32)
        self.scale=np.full((n,2),-1,np.int8)
        self.rules={}
        self.order=[]

    def add(self,ids,eligible,alive,w,a,rgb,bound,order):
        scale=self.scale[ids]
        new=(scale<0).all(axis=1)
        if new.any():
            self.order.append(ids[new] if order is None else ids[order[new[order]]])
        rule=(bound['size_mode'],bound['initial_scale_ex'])
        code=self.rules.setdefault(rule,len(self.rules))
        for side in (0,1):
            # When just one support matches, its brush has no facing test.
            source=np.where(eligible[:,side],side,1-side)
            take=np.flatnonzero((scale[:,side]<0)&alive[np.arange(len(ids)),source])
            rows=ids[take]
            self.scale[rows,side]=code
            self.paint[rows,side,:2]=w[take,source[take]]
            self.paint[rows,side,2:]=a[take,source[take]]
            self.rgb[rows,side]=rgb[take]

    def finish(self,data,ordinal,least,spans):
        if not self.order:return None
        ids=np.concatenate(self.order)
        n=len(ids)
        paint,rgb,scale=self.paint[ids],self.rgb[ids],self.scale[ids]
        # Keep missing paint transparent and use its counterpart's tint
        # and scale so no bogus second color or scale rule is emitted.
        row,side=np.nonzero(scale<0)
        rgb[row,side]=rgb[row,1-side]
        scale[row,side]=scale[row,1-side]
        color=np.any(rgb[:,0]!=rgb[:,1],axis=1)
        branch=color|(scale[:,0]!=scale[:,1])|np.any(paint[:,0]!=paint[:,1],axis=1)
        count=int(branch.sum())
        table=np.zeros((n*4+count*5,4),np.float32)
        packed=table[:n*4].reshape(n,4,4)
        packed[:,:2,:3]=data['world'][ids]
        packed[:,:2,3]=ordinal[data['references'][ids,:,0]]
        packed[:,2]=paint[:,0]
        packed[:,3,:3]=rgb[:,0]
        if count:
            packed[branch,3,3]=np.arange(count)+1
            extra=_motion_planes(data['triangles'][data['pair'][ids[branch]]])
            extra[:,4]=paint[branch,1]
            extra[color[branch],:3,3]=rgb[color,1]
            extra[:,3,3]=color[branch]
            table[n*4:]=extra.reshape(-1,4)
        if not np.isfinite(table).all():return None
        if spans is not None:
            if len(self.rules)==1:
                spans.append((n,*next(iter(self.rules))))
            else:
                # Sparse width addresses preserve draw order even if the
                # left and right rules alternate on every successive row.
                for rule,code in self.rules.items():
                    left=np.flatnonzero(scale[:,0]==code)
                    right=np.flatnonzero(scale[branch,1]==code)
                    if len(left) or len(right):
                        rows=np.concatenate((left*4+2,n*4+right*5+4)).astype(np.int32)
                        spans.append((len(left),*rule,rows))
        return table,least,n


def motion_table(geometry, plan, settings, amounts, patterns, members, dimensions, spans=None, *, _single=False):
    """Detach both ownership choices once, before any view-dependent culling.

    No previous camera, visible-run clipping or old raster pixels are used.
    For a fixed topology and pose the owner *group* is independent of view.
    Its support triangle, map weights and visibility can change on every orbit.
    """
    from .ix_sources import channel_rows
    data=geometry.intersection_sources
    if not 0<len(data['world'])<=65536:
        return None
    spec=motion_plan(plan)
    if not spec or not spec['groups'] or len(spec['groups'])>32:
        return None
    # An instance cannot be addressed by object name alone. Leave it to
    # the precise pass if it has no unique direct-view surface identity.
    numbers={name:j for j,(_,_,name) in enumerate(members,1)}
    meshes=geometry.meshes
    names=[m.name for m in meshes]
    if len(set(names))!=len(names) or any(name not in numbers for name in names):
        return None
    ordinal=np.asarray([0 if getattr(m,'holdout',False) else numbers[m.name] for m in meshes],np.int32)
    noop=lambda:None
    from .intersection_ownership import motion_supports
    support=motion_supports(data,meshes,noop)
    reference=plan['raw']['inputs']
    controls={g.name:g for g in settings.groups}
    output=[]
    span_rows=[]
    fallback=_MotionSides(len(data['world'])) if _single else None
    choices=[]
    extra_count=0
    from .motion_marks import InkPalette
    palette=InkPalette(plan,getattr(settings,'id_data',None),4)
    total=0
    for g,owned in _motion_owners(spec,support,noop):
        control=controls.get(g['id'])
        if control is not None and not control.enabled:
            continue
        _,enabled,actual,brush=next(row for row in channel_rows(g) if row[0]=='VISIBLE')
        if not enabled or not brush:
            continue
        # A dash must keep its authored phase. Never fill its intentional
        # gaps with a solid substitute on the way to the precise pass.
        pattern=(patterns or {}).get(actual)
        if pattern and pattern['mode']=='DASHED' and pattern['gap_length_px']>0:
            continue
        ids=np.flatnonzero(owned if fallback is None else owned&(fallback.scale<0).any(axis=1))
        if not len(ids):
            continue
        matches=support.matches(g,noop)[ids]
        refs=data['references'][ids,:,:2]
        objects=ordinal[refs[:,:,0]]
        world=data['world'][ids]
        tri=data['triangles'][data['pair'][ids]]
        bound=g['control']
        def unit(w,h):
            return size_scale(bound['size_mode'],w,h,plan['units'],bound['initial_scale_ex'])
        px=brush['width_px']*unit(*dimensions)/unit(reference['width'],reference['height'])
        alpha=settings.opacity*brush['blend_amount']
        if control is not None:
            px*=control.width_scale
            alpha*=control.opacity
        if px<=0. or alpha<=0.:
            continue
        amount=map_amount.factor(amounts,actual)
        width=np.full((len(ids),2,2),px,np.float64)
        opacity=np.full_like(width,alpha)
        if (amount and brush['width_map']) or brush['alpha_map']:
            side_i,side_j=np.nonzero(matches)
            chosen=refs[side_i,side_j]
            weights,_=_weights(world[side_i],tri[side_i,side_j])
            for mi in np.unique(chosen[:,0]):
                pick=np.flatnonzero(chosen[:,0]==mi)
                mesh=meshes[mi]
                local=chosen[pick,1]
                for name,values in (('width_map',width),('alpha_map',opacity)):
                    if not brush[name] or (name=='width_map' and not amount):
                        continue
                    factor=map_triangle_points(brush[name],mesh.layers,mesh.triangles[local],
                                               mesh.triangle_loops[local],weights[pick])
                    values[side_i[pick],side_j[pick]]*=map_amount.mix(factor,amount) if name=='width_map' else factor
        width[~matches]=0.
        opacity[~matches]=0.
        # A visible segment needs width and opacity on the same support.
        # Its two endpoints may legitimately taper in opposite directions.
        alive=(width>0.).any(axis=2)&(opacity>0.).any(axis=2)
        keep=(objects>0).all(axis=1)&alive.any(axis=1)
        if not keep.any():
            continue
        # Four texels describe an independent stroke. Only distinct
        # two-sided paint needs a second recipe and the two supporting
        # face planes. Keep all world coordinates and weights in float32.
        w=width[keep].astype(np.float32)
        a=opacity[keep].astype(np.float32)
        eligible=matches[keep]
        count=len(w)
        total+=count
        if fallback is None and total>65536:
            # Only additional Line layers can overflow this budget. Rebuild
            # once, in Line order, with one paint per drawable source. Never
            # cache a truncated prefix or spans from the abandoned attempt.
            return motion_table(geometry,plan,settings,amounts,patterns,members,
                                dimensions,spans,_single=True)
        if fallback is None:
            packed=np.zeros((count,4,4),np.float32)
            rgb=packed[:,3,:3]
        else:
            rgb=np.empty((count,3),np.float32)
        rgb[:]=brush['color'][:3]
        order=None
        if palette:
            sides=refs[keep].reshape(-1,2)
            codes=np.zeros(len(sides),np.int32)
            for mi in np.unique(sides[:,0]):
                hit=sides[:,0]==mi
                codes[hit]=palette.face_codes(meshes[mi],sides[hit,1])
            palette.apply(rgb,codes[::2],codes[1::2],g['id'])
            if count>1 and (np.any(codes[::2]!=codes[0]) or np.any(codes[1::2]!=codes[1])):
                order=np.lexsort((codes[1::2],codes[::2]))
        if fallback is not None:
            fallback.add(ids[keep],eligible,alive[keep],w,a,rgb,bound,order)
            continue
        branch=eligible.all(axis=1)&(np.any(w[:,0]!=w[:,1],axis=1)|np.any(a[:,0]!=a[:,1],axis=1))
        first=(~eligible[:,0]).astype(np.intp)
        idx=np.arange(count)
        packed[:,:2,:3]=world[keep]
        packed[:,:2,3]=objects[keep]
        packed[:,2,:2]=w[idx,first]
        packed[:,2,2:]=a[idx,first]
        if branch.any():
            picked=tri[np.flatnonzero(keep)[branch]]
            extra=_motion_planes(picked)
            extra[:,4,:2]=w[branch,1]
            extra[:,4,2:]=a[branch,1]
            packed[branch,3,3]=np.arange(len(picked))+extra_count+1
            extra_count+=len(picked)
            choices.append(extra.reshape(-1,4))
        if spans is not None:span_rows.append((count,bound['size_mode'],bound['initial_scale_ex']))
        if order is not None:
            # Match device draw order. Branch references remain absolute.
            packed=packed[order]
        output.append(packed.reshape(-1,4))
    if fallback is not None:
        return fallback.finish(data,ordinal,spec['policy']=='priority_least_absolute_facing.v1',spans)
    if output:
        count=sum(len(part) for part in output)//4
        table=np.concatenate([*output,*choices])
        if np.isfinite(table).all():
            if spans is not None:spans.extend(span_rows)
            return table,spec['policy']=='priority_least_absolute_facing.v1',count
