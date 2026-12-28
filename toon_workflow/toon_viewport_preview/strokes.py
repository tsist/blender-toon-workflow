# SPDX-License-Identifier: GPL-3.0-or-later
"""Editor boundary styles on real source edges, before clip/visibility cuts.

Chains are deterministic degree-two mesh paths. Native Pencil connection,
cross-object weld, intersection styling and exact AA are not claimed here.
"""
import numpy as np
from .geometry import project_segments
from .style import map_endpoints,curve_values,size_scale
from .coverage import options as coverage_options
from .sampling import options as sampling_options
from . import source_alpha, stream_index, tape
from . import map_amount_controls as map_amount
from . import dash_splitter
from . import source_routes


_PROVENANCE_DTYPES = {
    'source_indices': np.dtype(np.int64),
    'source_mesh_indices': np.dtype(np.int32),
    'source_kinds': np.dtype(np.int8),
    'category_bits': np.dtype(np.uint16),
}
_PROVENANCE_METADATA = ('group_id', 'actual_brush', 'priority', 'line_set_id',
                        'elements_only', 'classification')


def _validate_provenance(provenance, count):
    """Validate once at the optional source-array input boundary."""
    if provenance is None:return
    if not isinstance(provenance,dict) or set(provenance)!=set(_PROVENANCE_DTYPES):
        raise ValueError('Provenance must contain the four source arrays')
    for name,dtype in _PROVENANCE_DTYPES.items():
        value=provenance[name]
        if not isinstance(value,np.ndarray) or value.dtype!=dtype or value.shape!=(count,):
            raise ValueError('Provenance '+name+' must be a '+str(dtype)+' source-length array')


def _layer_provenance(group_id,actual_brush,priority,control,*,classification='autonomous_resolved_source_kind.v1'):
    return dict(group_id=group_id,actual_brush=actual_brush,priority=priority,
                line_set_id=getattr(control,'line_set_id',1),
                elements_only=getattr(control,'elements_only',False),
                classification=classification)


def _merge_provenance(rows,result,*,metadata=False):
    if not any(any(name in row for name in _PROVENANCE_DTYPES) for row in rows):return
    if any(not all(name in row for name in _PROVENANCE_DTYPES) for row in rows):
        raise ValueError('Cannot merge mixed or incomplete source provenance')
    if metadata:
        if any(any(name not in row or row[name]!=result.get(name)
                   for name in _PROVENANCE_METADATA) for row in rows):
            raise ValueError('Same actual brush layer has conflicting provenance metadata')
    for name in _PROVENANCE_DTYPES:
        result[name]=stream_index.continuous(rows,name)


def _ordered_chains(pairs,checkpoint=None):
    """Use the same paths for screen-space and interactive 3D arclengths."""
    links={}
    for edge,(a,b) in enumerate(pairs):
        if checkpoint is not None and edge % 256 == 0:checkpoint()
        links.setdefault(int(a),[]).append(edge);links.setdefault(int(b),[]).append(edge)
    remaining=set(range(len(pairs)))
    chains=[]
    def follow(vertex,edge):
        rows=[]
        while edge in remaining:
            if checkpoint is not None and len(rows) % 256 == 255:checkpoint()
            remaining.remove(edge)
            a,b=map(int,pairs[edge]);forward=a==vertex
            rows.append((edge,forward));vertex=b if forward else a
            if len(links[vertex])!=2:break
            candidates=[i for i in links[vertex] if i in remaining]
            if not candidates:break
            edge=min(candidates)
        chains.append(rows)
    for ordinal,vertex in enumerate(sorted(links)):
        if checkpoint is not None and ordinal % 256 == 0:checkpoint()
        if len(links[vertex])==2:continue
        for edge in links[vertex]:
            if edge in remaining:follow(vertex,edge)
    while remaining:
        if checkpoint is not None and len(chains) % 256 == 0:checkpoint()
        edge=min(remaining);follow(int(min(pairs[edge])),edge)
    return chains


def chain_parameters(pairs,lengths,*,with_arc=False,arc_lengths=None,checkpoint=None):
    """Full uncut path arclength; branch vertices end a path, loops use IDs."""
    if with_arc and len(pairs)>dash_splitter.Budget().max_sources:
        raise dash_splitter.DashBudgetError('legacy dash traversal source budget')
    chains=_ordered_chains(pairs,checkpoint)
    result=np.zeros((len(pairs),2),np.float64)
    arc=np.zeros((len(pairs),2),np.float64) if with_arc else None
    for ordinal,rows in enumerate(chains):
        if checkpoint is not None and ordinal % 256 == 0:checkpoint()
        total=sum(lengths[e] for e,_ in rows);position=0.0;arc_position=0.0
        for ordinal,(edge,forward) in enumerate(rows):
            if checkpoint is not None and ordinal % 256 == 255:checkpoint()
            span=(position/total,(position+lengths[edge])/total) if total>0 else (0.0,0.0)
            result[edge]=span if forward else span[::-1]
            if with_arc:
                length=lengths[edge] if arc_lengths is None else arc_lengths[edge]
                end=arc_position+length
                if not np.isfinite(end) or length>0 and end==arc_position:
                    raise dash_splitter.DashPrecisionError('legacy chain arc cannot advance finite prefix')
                arc[edge]=(arc_position,end) if forward else (end,arc_position)
                arc_position=end
            position+=lengths[edge]
    if with_arc:return result,len(chains),arc
    return result,len(chains)


def _dash_for(patterns,actual,scale):
    """Only caller-resolved explicit aliases receive a pattern."""
    row=None if patterns is None or actual is None else patterns.get(actual)
    if row is None or row['mode']=='SOLID' or row['gap_length_px']==0:return None
    return dict(mode=row['mode'],dash_length_px=row['dash_length_px']*scale,
                gap_length_px=row['gap_length_px']*scale)


def _degree_two_chain_count(pairs, checkpoint=None):
    """Count maximal paths and closed rings when the author owns the phase.

    A half-edge ends a path unless its vertex has exactly two incidences.
    Following paired incidences in both directions also handles a self-loop
    or a ring consisting of two parallel edges.
    """
    count = len(pairs)
    if not count:
        return 0
    if checkpoint is not None:
        checkpoint()
    vertices = pairs.reshape(-1)
    if (1024 <= count < 2**50 and vertices.dtype.kind in "iu"
            and int(vertices.min()) >= 0 and int(vertices.max()) < min(8 * count, 1000000)):
        vertices=vertices.astype(np.intp,copy=False)
        paired=np.flatnonzero(np.bincount(vertices)[vertices] == 2)
        paths=count-len(paired)//2
        if not len(paired):
            return paths
        stop=2*count
        totals=np.bincount(vertices,weights=np.arange(stop,dtype=np.float64))
        following=np.full(stop+1,stop,dtype=np.intp)
        following[paired ^ 1]=totals[vertices[paired]].astype(np.intp)-paired
    else:
        order = np.argsort(vertices, kind='stable')
        same = vertices[order[1:]] == vertices[order[:-1]]
        exactly_two = same.copy()
        exactly_two[1:] &= ~same[:-1]
        exactly_two[:-1] &= ~same[1:]
        positions = np.flatnonzero(exactly_two)
        paths = count - len(positions)
        if not len(positions):
            return paths
        left, right = order[positions], order[positions + 1]
        stop = 2 * count
        following = np.full(stop + 1, stop, dtype=np.intp)
        following[left ^ 1] = right
        following[right ^ 1] = left
    # Double the distance until every open traversal has reached its end.
    # Both orientations of a closed ring visit the same smallest edge ID.
    minimum = np.arange(stop + 1, dtype=np.intp) // 2
    distance = 1
    while distance < count:
        if checkpoint is not None:
            checkpoint()
        minimum = np.minimum(minimum, minimum[following])
        following = following[following]
        distance *= 2
    # One even half-edge per edge. Only the minimum edge on each
    # ring can be its own minimum after traversing the entire ring.
    rings = (following[:-1:2] != stop) & (minimum[:-1:2] == np.arange(count))
    return paths + int(np.count_nonzero(rings))


def _empty_fragments(provenance=None):
    result=dict(world=np.empty((0,2,3)),projected=np.empty((0,2,3),np.float32),
        supports=np.empty((0,2),np.float32),widths=np.empty((0,2),np.float32),
        alphas=np.empty((0,2),np.float32),alpha_references=[],alpha_source_ids=np.empty(0,np.int64))
    if provenance is not None:
        result.update({name:np.empty(0,dtype) for name,dtype in _PROVENANCE_DTYPES.items()})
    return result


def _dash_projection(clip, projection):
    # Split only over genuinely clipped source spans, but use the same
    # positive continuation for forward and inverse dash parameters.
    from ._object_core.analytic_visibility import _live_projection
    if projection is None or not _live_projection.get():
        return clip
    from .boundary_sources import viewport_metric_w
    w = viewport_metric_w(clip, projection)
    if np.shares_memory(w, clip):
        return clip
    result = clip.copy()
    result[:, :, 3] = w
    return result


def _dash_metric_lengths(clip,width,height,projection=None):
    """Validate complete sources before they can contribute any chain prefix."""
    clip = _dash_projection(clip, projection)
    if not np.isfinite(clip).all() or not np.all(clip[:,:,3]>0):
        raise ValueError('Dashed chains require finite complete positive-w sources')
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        xy=clip[:,:,:2]/clip[:,:,3,None]*np.array([width,height])*.5
        delta=xy[:,1]-xy[:,0]
        lengths=np.hypot(delta[:,0],delta[:,1])
    if not np.isfinite(lengths).all():
        raise dash_splitter.DashPrecisionError('nonfinite full-source dash metric')
    return lengths


def _admit_dash_layer(fragments,pattern,budget):
    if pattern is None:return
    count=budget.get('layer_fragments',0)+len(fragments['projected'])
    if count>dash_splitter.Budget().max_fragments_total:
        raise dash_splitter.DashBudgetError('frame final dash layer fragment budget')
    budget['layer_fragments']=count


def _dash_spans(segments,clip,arc,projection,width,height,pattern,budget,padding=0.):
    if arc is None:raise ValueError('Full-source pixel arc required for dashed sources')
    arc=np.asarray(arc)
    if arc.shape!=(len(segments),2) or arc.dtype.kind not in 'iuf' or not np.isfinite(arc).all():
        raise ValueError('Finite full-source dash arc endpoints required')
    if not np.isfinite(clip).all() or not np.all(clip[:,:,3]>0):
        raise ValueError('Dashed chains require finite complete positive-w sources')
    budget['sources']+=len(segments)
    if budget['sources']>dash_splitter.Budget().max_sources:
        raise dash_splitter.DashBudgetError('frame dash source budget')
    # Limit enumeration to the existing clip interval without resetting the
    # full-source chain metric. Fully clipped sources cannot contribute ink.
    unused,kept,source_u=project_segments(segments,projection,width,height,with_parameters=True,padding=padding)
    if not len(kept):return {}
    remaining=dash_splitter.Budget().max_fragments_total-budget['intervals']
    if remaining<=0:raise dash_splitter.DashBudgetError('frame dash interval budget')
    slices=dash_splitter.split_records(dict(source_u=source_u),arc[kept],clip[kept,:,3],pattern,
        budget=dash_splitter.Budget(max_fragments_total=remaining))
    if not isinstance(slices,dash_splitter.DashSlices):raise ValueError('Active dash pattern required')
    budget['intervals']+=len(slices.row_indices)
    result={}
    for row,q in zip(slices.row_indices,slices.screen_q):
        result.setdefault(int(kept[row]),[]).append(q)
    return result


def styled_segments(segments,parameters,width_map,alpha_map,brush,width_px,alpha_scale,supports,
                    projection,width,height,*,provenance=None,dash_pattern=None,dash_arc=None):
    """Shared boundary/intersection curve, clip and screen-parameter consumer."""
    _validate_provenance(provenance,len(segments))
    return _styled_segments(segments,parameters,width_map,alpha_map,brush,width_px,alpha_scale,
                            supports,projection,width,height,provenance=provenance,
                            dash_pattern=dash_pattern,dash_arc=dash_arc)


def _outside_padded_sides(segments,clip,projection,width,height,padding):
    """Reject only stable, complete sources outside one old padded side."""
    outside=np.zeros(len(segments),bool)
    if segments.dtype!=np.float64 or not len(segments):
        return outside
    if (not np.isfinite([width,height,padding]).all() or width<=0 or height<=0
            or not 0<=padding<=65536):
        return outside
    # The computed child endpoints are a reciprocal-w interpolation followed
    # by another world-to-clip transform. Use a conservative envelope for both
    # arithmetic paths, including cancellation in source-relative coordinates.
    with np.errstate(all='ignore'):
        world_extent=np.max(np.abs(segments),axis=1)
        clip_extent=world_extent@np.abs(projection[:,:3]).T+np.abs(projection[:,3])
        epsilon=512*np.finfo(np.float64).eps
        w=clip[:,:,3]
        stable=(np.isfinite(clip).all(axis=(1,2))&np.isfinite(clip_extent).all(axis=1)
                &(world_extent.max(axis=1)<1e100)&(clip_extent.max(axis=1)<1e100)
                &(w.min(axis=1)>np.maximum(epsilon*clip_extent[:,3],1e-100)))
        # Near/far crossings and equal plane contact stay on the old clip path.
        stable&=(w-np.abs(clip[:,:,2])>epsilon*(clip_extent[:,2]+clip_extent[:,3])[:,None]).all(axis=1)
        for axis,screen_extent in enumerate((width,height)):
            extent=1.+2.*padding/screen_extent
            error=epsilon*(extent*clip_extent[:,3]+clip_extent[:,axis])
            for sign in (-1,1):
                side=w*extent+sign*clip[:,:,axis]
                outside|=stable&(side< -error[:,None]).all(axis=1)
    return outside


def _continuous_spans(indices, parameters, brush):
    """Yield bounded batches of (source ordinal, screen-phase endpoints) in source order."""
    curves = [brush[key] for key in ('size_curve', 'alpha_curve') if brush[key] is not None]
    for curve in curves:
        curve_values(curve, np.empty(0))
    knots = np.unique(np.concatenate([np.linspace(0., 1., len(c)) for c in curves])) if curves else np.empty(0)
    with_midpoint = ((brush['size_curve'] is not None and brush['width_map'] is not None) or
                     (brush['alpha_curve'] is not None and brush['alpha_map'] is not None))
    block = max(1, 8192 // (len(knots) + 2))
    for start in range(0, len(indices), block):
        ids = indices[start:start + block]
        begin, end = parameters[ids].T
        cuts = np.zeros((len(ids), len(knots) + 2), np.float64)
        cuts[:, -1] = 1.
        if len(knots):
            phase = cuts[:, 1:-1]
            delta = (end - begin)[:, None]
            np.divide(knots - begin[:, None], delta, out=phase, where=delta != 0)
            phase[(phase <= 0.) | (phase >= 1.) | ~np.isfinite(phase)] = 0.
            cuts.sort(axis=1)
        row, column = np.nonzero(cuts[:, 1:] > cuts[:, :-1])
        lo, hi = cuts[row, column], cuts[row, column + 1]
        if with_midpoint:
            middle = (lo + hi) * .5
            q = np.column_stack((lo, middle, middle, hi)).reshape(-1, 2)
            row = np.repeat(row, 2)
            valid = q[:, 1] > q[:, 0]
            q, row = q[valid], row[valid]
        else:
            q = np.column_stack((lo, hi))
        yield ids[row], q


def _styled_segments(segments,parameters,width_map,alpha_map,brush,width_px,alpha_scale,supports,
                     projection,width,height,*,provenance=None,dash_pattern=None,dash_arc=None,dash_budget=None,
                     stage_counts=None):
    projection=np.asarray(projection,np.float64)
    clip=np.concatenate((segments,np.ones((*segments.shape[:2],1))),axis=2)@projection.T
    dash_on=dash_splitter._pattern(dash_pattern) is not None
    padding=brush.get('_projection_padding',0.)
    alpha_references=[]
    input_indices=range(len(segments))
    if dash_on:
        if dash_budget is None:dash_budget=dict(sources=0,intervals=0,styled=0)
        dash_clip = _dash_projection(clip, projection)
        dash_spans=_dash_spans(segments,dash_clip,dash_arc,projection,width,height,dash_pattern,dash_budget,padding=padding)
        if stage_counts is not None:stage_counts['parent_outside']=0
    else:
        refs=source_alpha.function_references(clip,parameters,alpha_map,brush['alpha_curve'],alpha_scale,width,height,
                                              _columns=brush.get('_source_alpha_curves'))
        if type(refs) is tuple:
            alpha_references,reference_ids=refs
        else:
            reference_ids=np.full(len(segments),-1,np.int64)
            for index,ref in enumerate(refs):
                if ref is not None:
                    reference_ids[index]=len(alpha_references)
                    alpha_references.append(ref)
        outside=_outside_padded_sides(segments,clip,projection,width,height,padding)
        if np.any(outside):
            # Keep existing type/shape rejection for curves, including fully
            # clipped groups. Nonfinite per-source data still goes through the
            # original style and projection logic.
            for name in ('size_curve','alpha_curve'):
                curve_values(brush[name],np.empty(0))
            outside&=((parameters>=0)&(parameters<=1)).all(axis=1)
            outside&=np.isfinite(width_map).all(axis=1)&np.isfinite(alpha_map).all(axis=1)
            input_indices=np.flatnonzero(~outside)
        if stage_counts is not None:stage_counts['parent_outside']=int(np.count_nonzero(outside))
    world_rows=[];width_rows=[];alpha_rows=[];support_rows=[];alpha_ids=[]
    source_rows=[] if provenance is not None else None
    if not dash_on:
        for ids,q in _continuous_spans(np.asarray(input_indices, np.int64), parameters, brush):
            w0,w1=clip[ids,0,3,None],clip[ids,1,3,None]
            u=q.copy()
            positive=(w0[:,0]>0)&(w1[:,0]>0)
            if positive.any():
                t=q[positive];a=w0[positive];b=w1[positive]
                u[positive]=(t/b)/((1-t)/a+t/b)
            phase=parameters[ids,:1]+q*(parameters[ids,1:]-parameters[ids,:1])
            width_rows.append((width_map[ids,:1]+u*(width_map[ids,1:]-width_map[ids,:1]))
                              *curve_values(brush['size_curve'],phase)*width_px)
            alpha_rows.append((alpha_map[ids,:1]+u*(alpha_map[ids,1:]-alpha_map[ids,:1]))
                              *curve_values(brush['alpha_curve'],phase)*alpha_scale)
            world_rows.append(segments[ids,:1]+u[:,:,None]*(segments[ids,1:]-segments[ids,:1]))
            support_rows.append(supports[ids])
            alpha_ids.append(reference_ids[ids])
            if source_rows is not None:source_rows.append(ids)
        input_indices=()
    for j in input_indices:
        if j not in dash_spans:continue
        c0,c1=parameters[j];cuts=[0.0,1.0]
        if c0!=c1:
            for key in ('size_curve','alpha_curve'):
                samples=brush[key]
                if samples is not None:
                    q=(np.linspace(0,1,len(samples))-c0)/(c1-c0)
                    cuts.extend(q[(q>0)&(q<1)].tolist())
        q=np.unique(cuts)
        if ((brush['size_curve'] is not None and brush['width_map'] is not None) or
            (brush['alpha_curve'] is not None and brush['alpha_map'] is not None)):
            q=np.unique(np.concatenate((q,(q[:-1]+q[1:])*.5)))
        pairs=[]
        for lo,hi in dash_spans[j]:
            cuts=np.concatenate(([lo],q[(q>lo)&(q<hi)],[hi]))
            pairs.append(np.column_stack((cuts[:-1],cuts[1:])))
        pairs=np.concatenate(pairs)
        q=pairs.reshape(-1)
        w0,w1=dash_clip[j,:,3]
        u=(q/w1)/((1-q)/w0+q/w1) if w0>0 and w1>0 else q
        phase=c0+q*(c1-c0)
        widths=(width_map[j,0]+u*(width_map[j,1]-width_map[j,0]))*curve_values(brush['size_curve'],phase)*width_px
        alphas=(alpha_map[j,0]+u*(alpha_map[j,1]-alpha_map[j,0]))*curve_values(brush['alpha_curve'],phase)*alpha_scale
        ref=source_alpha.function_reference(clip[j],parameters[j],alpha_map[j],
                    brush['alpha_curve'],alpha_scale,width,height)
        alpha_id=-1
        if ref is not None:
            alpha_id=len(alpha_references);alpha_references.append(ref)
        count=len(pairs)
        alpha_ids.append(np.full(count,alpha_id,np.int64))
        points=segments[j,0]+u[:,None]*(segments[j,1]-segments[j,0])
        dash_budget['styled']+=count
        if dash_budget['styled']>dash_splitter.Budget().max_fragments_total:
            raise dash_splitter.DashBudgetError('frame styled dash fragment budget')
        world_rows.append(points.reshape(-1,2,3));width_rows.append(widths.reshape(-1,2));alpha_rows.append(alphas.reshape(-1,2))
        support_rows.append(np.tile(supports[j],(count,1)))
        if source_rows is not None:source_rows.append(np.full(count,j,np.int64))
    if not world_rows:
        result=_empty_fragments(provenance)
        result['alpha_references']=alpha_references
        return result
    full=np.concatenate(world_rows);ws=np.concatenate(width_rows);aa=np.concatenate(alpha_rows)
    supports=np.concatenate(support_rows).astype(np.float32)
    projected,kept,source_u=project_segments(full,projection,width,height,with_parameters=True,padding=padding)
    clipped=full[kept,0,None,:]+source_u[:,:,None]*(full[kept,1]-full[kept,0])[:,None,:]
    subclip=np.concatenate((full[kept],np.ones((*full[kept].shape[:2],1))),axis=2)@np.asarray(projection,np.float64).T
    denom=(1-source_u)*subclip[:,0,3,None]+source_u*subclip[:,1,3,None]
    screen_u=np.divide(source_u*subclip[:,1,3,None],denom,out=source_u.copy(),where=denom!=0)
    widths=ws[kept,0,None]+screen_u*(ws[kept,1]-ws[kept,0])[:,None]
    alphas=aa[kept,0,None]+screen_u*(aa[kept,1]-aa[kept,0])[:,None]
    result=dict(projected=projected,world=clipped,supports=supports[kept],
                alpha_references=alpha_references,alpha_source_ids=np.concatenate(alpha_ids)[kept],
                widths=widths.astype(np.float32),alphas=alphas.astype(np.float32))
    if source_rows is not None:
        sources=np.concatenate(source_rows)[kept]
        result.update({name:values[sources] for name,values in provenance.items()})
    return result

def _merge(rows):
    result=rows[0].copy()
    if any(tuple(row['color'])!=tuple(result['color']) or row['visibility']!=result['visibility'] for row in rows[1:]):
        raise ValueError('Same actual brush layer has conflicting color or visibility')
    coverage=dict(**coverage_options(result),**sampling_options(result))
    if any(dict(**coverage_options(row),**sampling_options(row))!=coverage for row in rows[1:]):
        raise ValueError('Same actual brush layer has conflicting coverage or sampling settings')
    for name in ('projected','world','supports','widths','alphas'):
        result[name]=stream_index.continuous(rows,name)
    if all('preclassified' in row for row in rows):
        result['preclassified']=stream_index.continuous(rows,'preclassified')
    elif any('preclassified' in row for row in rows):
        result['preclassified']=np.concatenate([row.get('preclassified',np.zeros(len(row['projected']),bool)) for row in rows])
    result.update(source_alpha.merge(rows))
    _merge_provenance(rows,result,metadata=True)
    return result


def _styled_segments_steps(segments,parameters,width_map,alpha_map,brush,width_px,alpha_scale,
                           supports,projection,width,height,*,provenance=None,dash_pattern=None,dash_arc=None,dash_budget=None,_native_routed=None,_parent_clip=None):
    """Keep complete chain phases; yield only between independent source batches."""
    _validate_provenance(provenance,len(segments))
    rows=[]
    style=_native_routed.styled if _native_routed else _styled_segments
    if dash_budget is None:dash_budget=dict(sources=0,intervals=0,styled=0)
    for first in range(0,len(segments),128):
        end=min(first+128,len(segments))
        batch_provenance=None if provenance is None else {name:values[first:end] for name,values in provenance.items()}
        counts={}
        native_columns={} if _parent_clip is None else {"_parent_clip":_parent_clip[first:end]}
        rows.append(style(segments[first:end],parameters[first:end],
            width_map[first:end],alpha_map[first:end],brush,width_px,alpha_scale,
            supports[first:end],projection,width,height,provenance=batch_provenance,
            dash_pattern=dash_pattern,dash_arc=None if dash_arc is None else dash_arc[first:end],dash_budget=dash_budget,
            stage_counts=counts,**native_columns))
        yield dict(stage='style',sources_done=end,sources_total=len(segments),parent_candidates=end-first,
            parent_outside=counts['parent_outside'],emitted_primitives=len(rows[-1]['projected']))
    if not rows:
        result=dict(world=np.empty((0,2,3)),projected=np.empty((0,2,3),np.float32),
                    supports=np.empty((0,2),np.float32),widths=np.empty((0,2),np.float32),
                    alphas=np.empty((0,2),np.float32),alpha_references=[],
                    alpha_source_ids=np.empty(0,np.int64))
        if provenance is not None:
            result.update({name:np.empty(0,dtype) for name,dtype in _PROVENANCE_DTYPES.items()})
        return result
    result={name:np.concatenate([row[name] for row in rows])
            for name in ('world','projected','supports','widths','alphas')}
    result.update(source_alpha.merge(rows))
    _merge_provenance(rows,result)
    return result


def build_layers(*args,**kwargs):
    steps=build_layers_steps(*args,**kwargs)
    while True:
        try:next(steps)
        except StopIteration as done:return done.value


def _routed_mesh_steps(row,mesh_index,groups,aliases,overrides,plan,view,projection,perspective,width,height,scale,settings,
                       buckets,report,coverage,dash_budget,include_provenance,chain_phase,map_amounts,dash_patterns,object_partition,function_visibility=False,checkpoint=None,view_inputs=None):
    """Active autonomous wire groups plus unchanged legacy source semantics.

    This consumer keeps full source metrics and every existing author path;
    the default legacy producer below never enters it.
    """
    from . import edge_sources
    from . import object_view
    # Independent Lines select their own owners but share one evaluated view.
    # Only retain the input arrays for the lifetime of this style build.
    inputs = {} if view_inputs is None else view_inputs.setdefault(mesh_index, {})
    native_backend=plan.get("_native_routed")
    if 'kinds' not in inputs:
        shared=edge_sources.live_edges(row,view,perspective)
        if shared is None:
            inputs['kinds'] = row.categories(view, perspective)
            inputs['facing'] = row.facing(view, perspective) if len(row.normals) else np.empty(0, bool)
        else:
            _,inputs['kinds'],inputs['facing'],inputs['predicates']=shared
    predicates = None
    if any(g.get('edge_sources', {}).get('enabled') for g in groups):
        if 'predicates' not in inputs:
            inputs['predicates'] = edge_sources.predicates(row, view, perspective)
        predicates = inputs['predicates']
        if object_partition is not None:
            predicates = dict(predicates, object_parent=object_partition['parents'][mesh_index],
                              object_open=object_partition['opened'][mesh_index])
    # A single painting request owns these arrays. Preserve the object
    # partition distinction across Lines, including the no-predicate route.
    key = (predicates is not None, id(predicates.get('object_parent')) if predicates else 0,
           id(predicates.get('object_open')) if predicates else 0)
    mesh = inputs.get(key)
    if mesh is None:
        mesh=source_routes.MeshArrays(row.name,inputs['kinds'],row.counts,row.faces0,row.faces1,
            row.face_material_names,inputs['facing'],row.original_edge_count,row.virtual_edges,
            predicates,getattr(row,'selector_meta',None))
        inputs[key] = mesh
    actuals={(group['id'],slot):aliases.get((group['id'],slot),group['brush_meta'][slot]['uid'] or slot)
             for group in groups for slot in group['brush_slots']}
    routed=source_routes.select_plan(mesh,groups,actuals,
        {gid:control.enabled for gid,control in overrides.items()},
        source_categories=plan['settings'].get('source_categories',['selected','smoothing']),
        include_open=plan['settings'].get('include_open',True),visibility=settings.visibility,checkpoint=checkpoint,
        _route_selector=native_backend.route if native_backend else None)
    yield dict(stage='classify',object=row.name)
    chain_count=0;cross_eye=False
    for selection in routed.selections:
        if checkpoint is not None:checkpoint()
        group=groups[selection.group_index];control=overrides.get(group['id'])
        slot=selection.slot;ids=selection.ids;channel=selection.channel;actual=selection.actual
        brush=group['brushes'][slot]
        packet=tape.borrow(row,mesh_index,ids,projection)
        pairs=row.edges[ids] if packet is None else packet[0]
        traced_actual=aliases.get((group['id'],slot))
        amount=map_amount.factor(map_amounts,traced_actual)
        sample_brush=map_amount.consumer_brush(brush,amount)
        if plan.get('_source_alpha_curves') is not None:
            sample_brush=dict(sample_brush,_source_alpha_curves=plan['_source_alpha_curves'])
        dash_pattern=_dash_for(dash_patterns,traced_actual,scale)
        corners=np.where(selection.sides[:,None]==0,row.corners0[ids],row.corners1[ids])
        if packet is None:
            segments=row.vertices[pairs].astype(np.float64)
            clip=np.concatenate((segments,np.ones((*segments.shape[:2],1))),axis=2)@np.asarray(projection,np.float64).T
            cross_eye|=not bool(np.all(clip[:,:,3]>0))
        else:
            segments,clip=packet[1:]
        dash_arc=None
        policy_enabled=chain_phase is not None and actual in chain_phase.get('enabled_actuals',())
        if policy_enabled and dash_pattern is None:
            chains = tape.chains(pairs,checkpoint,_degree_two_chain_count)
        else:
            valid=np.abs(clip[:,:,3])>1e-12
            xy=np.divide(clip[:,:,:2],clip[:,:,3,None],out=np.zeros_like(clip[:,:,:2]),where=valid[:,:,None])
            xy*=np.array([width,height])*.5
            lengths=np.linalg.norm(xy[:,1]-xy[:,0],axis=1)
            if dash_pattern is None:
                cp,chains=chain_parameters(pairs,lengths,checkpoint=checkpoint)
            else:
                cp,chains,dash_arc=chain_parameters(pairs,lengths,with_arc=True,
                    arc_lengths=_dash_metric_lengths(clip,width,height,projection),checkpoint=checkpoint)
        chain_count+=chains
        wm=(np.ones((len(ids),2),np.float64) if amount==0 else
            map_amount.mix(map_endpoints(brush['width_map'],row.layers,pairs,corners),amount))
        am=map_endpoints(brush['alpha_map'],row.layers,pairs,corners)
        units=size_scale(group['size_mode'],round(width/scale),round(height/scale),
            plan['units'],group['initial_scale_ex'])*scale
        native=group['brush_meta'][slot]['native_size']
        px=native*units*group['coverage_extent_factor']*settings.width_multiplier
        alpha_scale=settings.opacity*brush['blend_amount']
        if control is not None:px*=control.width_scale;alpha_scale*=control.opacity
        selected_supports=row.triangle_supports[ids]
        tags=np.where(selected_supports>=0,selected_supports+row.face_offset,0)
        provenance=None
        partition_on=edge_sources.object_active(group)
        if include_provenance or partition_on:
            provenance=dict(source_indices=ids.astype(np.int64),source_mesh_indices=np.full(len(ids),mesh_index,np.int32),
                source_kinds=selection.source_kinds,category_bits=selection.category_bits)
        if not policy_enabled:
            fragments=yield from _styled_segments_steps(segments,cp,wm,am,sample_brush,px,alpha_scale,tags,projection,width,height,
                provenance=provenance,dash_pattern=dash_pattern,dash_arc=dash_arc,dash_budget=dash_budget,
                _native_routed=native_backend,_parent_clip=clip if native_backend else None)
        else:
            keys=[(mesh_index,group['id'],slot,channel,int(edge)) for edge in ids]
            lookup=chain_phase['boundary']
            if any(key not in lookup for key in keys):
                raise ValueError('Current source phase result is incomplete for the captured boundary')
            entries=[lookup[key] for key in keys]
            parameters=np.asarray([entry[0] for entry in entries],np.float64)
            active=np.asarray([entry[1] for entry in entries],bool)
            if parameters.shape!=(len(ids),2) or not np.isfinite(parameters).all() or np.any((parameters<0)|(parameters>1)):
                raise ValueError('Invalid full-source boundary phase')
            # The native consumer reads these frame-owned arrays. Full
            # activation needs no boolean gather. Keep dash and partial paths.
            take=(slice(None) if native_backend and dash_pattern is None and
                  active.dtype == np.bool_ and active.shape == (len(ids),) and active.all() else active)
            source_tags=None if provenance is None else {name:values[take] for name,values in provenance.items()}
            arcs=None
            if dash_pattern is not None:
                arc_lookup=chain_phase.get('boundary_arc',{})
                if any(key not in arc_lookup for key in keys):
                    raise ValueError('Full-source dash metric missing for captured boundary')
                arcs=np.asarray([arc_lookup[key] for key in keys],np.float64)[active]
            fragments=yield from _styled_segments_steps(segments[take],parameters[take],wm[take],am[take],sample_brush,
                px,alpha_scale,tags[take],projection,width,height,provenance=source_tags,dash_pattern=dash_pattern,
                dash_arc=arcs,dash_budget=dash_budget,_native_routed=native_backend,
                _parent_clip=clip[take] if native_backend else None)
        if partition_on:
            from .object_fragments import cut
            fragments=cut(fragments,row,mesh_index,channel,object_view.partition_for(plan,group,channel,object_partition),projection,width,height,
                line_functions=function_visibility,checkpoint=checkpoint,
                _select=native_backend.cut if native_backend else None)
            if not include_provenance:
                for name in _PROVENANCE_DTYPES:fragments.pop(name,None)
        _admit_dash_layer(fragments,dash_pattern,dash_budget)
        layer=dict(**fragments,**coverage,color=brush['color'],visibility=channel)
        if include_provenance:
            layer.update(_layer_provenance(group['id'],actual,group['priority'],control))
        buckets.setdefault((group['priority'],group['id'],actual,channel),[]).append(layer)
        details=dict(object=row.name,group=group['id'],slot=slot,actual_brush=actual,channel=channel,
            source_edges=len(ids),virtual_source_edges=int(np.count_nonzero(row.virtual_edges[ids])),
            primitives=len(fragments['projected']),chains=chains,width_px=float(px),
            source_profile=edge_sources.PROFILE if group.get('edge_sources',{}).get('enabled') else source_routes.PROFILE)
        if policy_enabled:
            details.update(styled_source_edges=int(np.count_nonzero(active)),phase_policy='autonomous full-source split/orientation/min')
        report.append(details)
    return chain_count,cross_eye


def build_layers_steps(geometry,plan,view,projection,perspective,width,height,scale,settings,*,allow_intersection_capture=True,include_provenance=False,chain_phase=None,map_amounts=None,dash_patterns=None,scheduler=None,owner=None,checkpoint=None,_effects=None,_view_inputs=None,source_filter=None,_material_cache=None,compact_brush_records=False,compact_source_alpha=False,_alpha_curves=None,_native_routed=None,
                       _paint=None,_line_visibility=None):
    from . import line_hierarchy, brush_effects, brush_engine
    effects = _paint.effects if _paint is not None else (
        brush_effects.records(plan['raw']) if _effects is None else _effects)
    if _native_routed is None and compact_source_alpha and source_filter is None and getattr(geometry,'evaluation',None)=='RENDER':
        from .native_routed import create
        _native_routed=create()
    if compact_source_alpha and _alpha_curves is None and source_filter is None:
        _alpha_curves = source_alpha.columns.Curves()
    batches = line_hierarchy.batches(plan) if _paint is None else _paint.lines
    if batches is not None:
        layers=[]; reports=[]
        view_inputs = {} if len(batches) > 1 else None
        material_cache = {} if _paint is None and len(batches) > 1 else None
        entries = ((line, line_hierarchy.slice_plan(plan, ids, scale=scale), None)
                   for line, ids in batches) if _paint is None else batches
        for line, sub, visibility in entries:
            parts,report=yield from build_layers_steps(geometry,sub,view,projection,perspective,width,height,scale,settings,
                allow_intersection_capture=allow_intersection_capture,include_provenance=include_provenance,
                chain_phase=chain_phase,map_amounts=map_amounts,dash_patterns=dash_patterns,scheduler=scheduler,owner=owner,checkpoint=checkpoint,_effects=effects,_view_inputs=view_inputs,source_filter=source_filter,_material_cache=material_cache,
                compact_brush_records=compact_brush_records,_alpha_curves=_alpha_curves,_native_routed=_native_routed,
                _line_visibility=visibility)
            for layer in parts:
                layer['line_id']=line['id']
                layer['elements_only']=bool(layer.get('elements_only',False) or line.get('elements_only',False))
            layers.extend(parts);reports.append(dict(line=line['id'],name=line['name'],priority=line['priority'],report=report))
        return layers,dict(lines=reports,layers=len(layers),native_equivalent=False,
            authority='independent resolved Lines; connected LineSets compete only within each Line')
    if effects:
        include_provenance=True
        # Compile-only copies carry the clip margin; source authors stay exact.
        aliases={(a['group'],a['slot']):a['brush_id'] for a in plan['raw']['request'].get('boundary_aliases',[])}
        padded = []
        for group in plan['groups']:
            brushes = dict(group['brushes'])
            for slot,brush in group['brushes'].items():
                effect=effects.get(aliases.get((group['id'],slot)))
                if effect:
                    brushes[slot] = dict(brush, _projection_padding=max(brush.get('_projection_padding',0.),
                                                                       effect['raster']['off_screen_distance']*scale))
            padded.append(dict(group, brushes=brushes))
        plan = dict(plan, groups=padded)
    from .holdout import active as holdout_active
    from .line_functions import visibility_effective
    function_visibility = _paint.visibility if _paint is not None else _line_visibility
    if function_visibility is None:
        function_visibility=visibility_effective(geometry,plan,{g.name for g in settings.groups if g.enabled},
                                                 checkpoint=checkpoint,_material_cache=_material_cache) or holdout_active(geometry)
    # Private per-call plan: painting consumes the same runtime source decision
    # without mutating the cached author plan or consulting Blender in workers.
    plan=dict(plan,_line_function_visibility=function_visibility,_source_alpha_curves=_alpha_curves,_native_routed=_native_routed)
    if function_visibility or 'line_functions' in plan['raw']['request']:include_provenance=True
    buckets={};report=[];chain_count=0;cross_eye=False
    dash_budget=dict(sources=0,intervals=0,styled=0)
    coverage=dict(**coverage_options(plan['settings']),**sampling_options(plan['settings']))
    overrides={item.name:item for item in settings.groups}
    groups=sorted(plan['groups'],key=lambda g:g['priority'],reverse=True)
    from . import object_view
    object_partition=yield from object_view.prepare_steps(geometry,plan,view,projection,width,height,perspective,
                                                        pixel_scale=scale,scheduler=scheduler,owner=owner,checkpoint=checkpoint)
    categories=set(plan['settings'].get('source_categories',['selected','smoothing']))
    aliases={(x['group'],x['slot']):x['brush_id'] for x in plan['raw']['request'].get('boundary_aliases',[])}
    wire_active=source_routes.active(groups)
    for mesh_index,row in enumerate(geometry.meshes):
        if checkpoint is not None:checkpoint()
        if getattr(row,'holdout',False):continue
        if wire_active:
            mesh_chains,mesh_cross_eye=yield from _routed_mesh_steps(row,mesh_index,groups,aliases,overrides,plan,view,projection,
                perspective,width,height,scale,settings,buckets,report,coverage,dash_budget,include_provenance,chain_phase,
                map_amounts,dash_patterns,object_partition,function_visibility,checkpoint=checkpoint,view_inputs=_view_inputs)
            chain_count+=mesh_chains;cross_eye|=mesh_cross_eye
            continue
        kinds=row.categories(view,perspective)
        yield dict(stage='classify',object=row.name)
        if 'smoothing' not in categories:kinds[kinds==3]=0
        if 'selected' not in categories:kinds[np.isin(kinds,[1,2,4])]=0
        if not plan['settings'].get('include_open',True):kinds[kinds==2]=0
        owner=np.full(len(row.edges),-1,np.int32)
        sides=np.zeros(len(row.edges),np.int8)
        facing=row.facing(view,perspective) if len(row.normals) else np.empty(0,bool)
        for gi,group in enumerate(groups):
            if checkpoint is not None:checkpoint()
            from .selector_bindings import face_membership
            object_match,faces=face_membership(row.name,row.face_material_names,group,getattr(row,'selector_meta',None))
            if len(row.face_material_names):
                m0=faces[row.faces0]&(row.counts>0)
                m1=faces[row.faces1]&(row.counts>0)
            else:m0=m1=np.zeros(len(row.edges),bool)
            if object_match:m0=m1=np.ones(len(row.edges),bool)
            match=(owner<0)&(m0|m1)&(kinds>0)
            owner[match]=gi
            # Existing autonomous policy: eligible front side then lowest face.
            prefer1=(~m0)&m1
            if len(facing):
                prefer1|=m1&facing[row.faces1]&(~facing[row.faces0])
            sides[match&prefer1]=1
        for gi,group in enumerate(groups):
            if checkpoint is not None:checkpoint()
            control=overrides.get(group['id'])
            if control is not None and not control.enabled:continue
            mask=owner==gi
            # A disabled source stays disabled; never fall back to base brush.
            if group['silhouette_enabled'] is False:mask&=kinds!=1
            if group['marked_enabled'] is False:mask&=kinds!=4
            if group['smoothing_enabled'] is False:mask&=kinds!=3
            slots=np.full(len(kinds),'brush',dtype=object)
            for kind,slot in ((1,'silhouette_brush'),(3,'smoothing_brush'),(4,'marked_brush')):
                if slot in group['brushes']:slots[kinds==kind]=slot
            for slot in group['brush_slots']:
                ids=np.flatnonzero(mask&(slots==slot))
                if not len(ids):continue
                brush=group['brushes'][slot];pairs=row.edges[ids]
                traced_actual=aliases.get((group['id'],slot))
                actual=traced_actual if traced_actual is not None else group['brush_meta'][slot]['uid'] or slot
                amount=map_amount.factor(map_amounts,traced_actual)
                sample_brush=map_amount.consumer_brush(brush,amount)
                if plan.get('_source_alpha_curves') is not None:
                    sample_brush=dict(sample_brush,_source_alpha_curves=plan['_source_alpha_curves'])
                dash_pattern=_dash_for(dash_patterns,traced_actual,scale)
                corners=np.where(sides[ids,None]==0,row.corners0[ids],row.corners1[ids])
                segments=row.vertices[pairs].astype(np.float64)
                clip=np.concatenate((segments,np.ones((*segments.shape[:2],1))),axis=2)@np.asarray(projection,np.float64).T
                valid=np.abs(clip[:,:,3])>1e-12
                cross_eye|=not bool(np.all(clip[:,:,3]>0))
                xy=np.divide(clip[:,:,:2],clip[:,:,3,None],out=np.zeros_like(clip[:,:,:2]),where=valid[:,:,None])
                xy*=np.array([width,height])*.5
                lengths=np.linalg.norm(xy[:,1]-xy[:,0],axis=1)
                dash_arc=None
                if dash_pattern is None:cp,chains=chain_parameters(pairs,lengths,checkpoint=checkpoint)
                else:cp,chains,dash_arc=chain_parameters(pairs,lengths,with_arc=True,
                    arc_lengths=_dash_metric_lengths(clip,width,height,projection),checkpoint=checkpoint)
                chain_count+=chains
                wm=(np.ones((len(ids),2),np.float64) if amount==0 else
                    map_amount.mix(map_endpoints(brush['width_map'],row.layers,pairs,corners),amount))
                am=map_endpoints(brush['alpha_map'],row.layers,pairs,corners)
                units=size_scale(group['size_mode'],round(width/scale),round(height/scale),
                    plan['units'],group['initial_scale_ex'])*scale
                native=group['brush_meta'][slot]['native_size']
                px=native*units*group['coverage_extent_factor']*settings.width_multiplier
                alpha_scale=settings.opacity*brush['blend_amount']
                if control is not None:px*=control.width_scale;alpha_scale*=control.opacity
                tags=np.where(row.triangle_supports[ids]>=0,row.triangle_supports[ids]+row.face_offset,0)
                provenance=None
                if include_provenance:
                    source_kinds=kinds[ids].astype(np.int8)
                    provenance=dict(source_indices=ids.astype(np.int64),
                        source_mesh_indices=np.full(len(ids),mesh_index,np.int32),source_kinds=source_kinds,
                        category_bits=np.select([np.isin(source_kinds,[1,2]),source_kinds==3,source_kinds==4],
                                                [1,8,32],default=0).astype(np.uint16))
                if chain_phase is None or actual not in chain_phase.get('enabled_actuals',()):
                    fragments=yield from _styled_segments_steps(segments,cp,wm,am,sample_brush,px,alpha_scale,tags,projection,width,height,provenance=provenance,
                        dash_pattern=dash_pattern,dash_arc=dash_arc,dash_budget=dash_budget,_native_routed=_native_routed)
                    for channel,enabled in (('VISIBLE',group['visible_enabled']),('HIDDEN',group['hidden_enabled'])):
                        if not enabled or settings.visibility not in (channel,'BOTH'):continue
                        _admit_dash_layer(fragments,dash_pattern,dash_budget)
                        key=(group['priority'],group['id'],actual,channel)
                        layer=dict(**fragments,**coverage,color=brush['color'],visibility=channel)
                        if include_provenance:layer.update(_layer_provenance(group['id'],actual,group['priority'],control))
                        buckets.setdefault(key,[]).append(layer)
                        report.append(dict(object=row.name,group=group['id'],slot=slot,actual_brush=actual,
                            channel=channel,source_edges=len(ids),virtual_source_edges=int(np.count_nonzero(row.virtual_edges[ids])),
                            primitives=len(fragments['projected']),chains=chains,width_px=float(px)))
                else:
                    lookup=chain_phase['boundary']
                    for channel,enabled in (('VISIBLE',group['visible_enabled']),('HIDDEN',group['hidden_enabled'])):
                        if not enabled or settings.visibility not in (channel,'BOTH'):continue
                        keys=[(mesh_index,group['id'],slot,channel,int(edge)) for edge in ids]
                        if any(key not in lookup for key in keys):
                            raise ValueError('Current source phase result is incomplete for the captured boundary')
                        entries=[lookup[key] for key in keys]
                        parameters=np.asarray([entry[0] for entry in entries],np.float64)
                        active=np.asarray([entry[1] for entry in entries],bool)
                        if parameters.shape!=(len(ids),2) or not np.isfinite(parameters).all() or np.any((parameters<0)|(parameters>1)):
                            raise ValueError('Invalid full-source boundary phase')
                        source_tags=None if provenance is None else {name:values[active] for name,values in provenance.items()}
                        arcs=None
                        if dash_pattern is not None:
                            arc_lookup=chain_phase.get('boundary_arc',{})
                            if any(key not in arc_lookup for key in keys):
                                raise ValueError('Full-source dash metric missing for captured boundary')
                            arcs=np.asarray([arc_lookup[key] for key in keys],np.float64)[active]
                        fragments=yield from _styled_segments_steps(segments[active],parameters[active],wm[active],am[active],
                            sample_brush,px,alpha_scale,tags[active],projection,width,height,provenance=source_tags,
                            dash_pattern=dash_pattern,dash_arc=arcs,dash_budget=dash_budget,_native_routed=_native_routed)
                        _admit_dash_layer(fragments,dash_pattern,dash_budget)
                        key=(group['priority'],group['id'],actual,channel)
                        layer=dict(**fragments,**coverage,color=brush['color'],visibility=channel)
                        if include_provenance:layer.update(_layer_provenance(group['id'],actual,group['priority'],control))
                        buckets.setdefault(key,[]).append(layer)
                        report.append(dict(object=row.name,group=group['id'],slot=slot,actual_brush=actual,
                            channel=channel,source_edges=len(ids),virtual_source_edges=int(np.count_nonzero(row.virtual_edges[ids])),
                            styled_source_edges=int(np.count_nonzero(active)),primitives=len(fragments['projected']),
                            chains=chains,width_px=float(px),phase_policy='autonomous full-source split/orientation/min'))
    from .intersection_strokes import add_layers_steps
    from .chain_compute import _ix_p_context
    ix_p=_ix_p_context.get()
    if ix_p is not None:
        from functools import partial
        add_layers_steps=partial(ix_p.paint,add_layers_steps)
    intersection_report=yield from add_layers_steps(geometry,plan,view,projection,perspective,width,height,scale,settings,buckets,allow_capture=allow_intersection_capture,include_provenance=include_provenance,chain_phase=chain_phase,map_amounts=map_amounts,
        dash_patterns=dash_patterns,dash_budget=dash_budget,checkpoint=checkpoint,_effects=effects,
        _support_cache=_view_inputs)
    # Same actual brush identity shares a max-alpha layer across mesh sources.
    order={(r['group_id'],r['brush_id']):r['order'] for r in plan['raw']['request'].get('layers',[])}
    def layer_order(key):
        priority,gid,actual,channel=key
        return (priority,order.get((gid,actual),1000),actual,channel=='VISIBLE')
    layers=[_merge(buckets[key]) for key in sorted(buckets,key=layer_order)]
    if source_filter is not None:
        layers = source_filter(layers)
    from . import line_functions
    layers=line_functions.apply(geometry,plan,layers,checkpoint=checkpoint)
    profiles = getattr(geometry, 'live_profiles', None)
    if profiles:
        # Compute axial cut bounds before the brush splits or quantizes rows
        # to GPU float32. Each child inherits the same full visible run.
        from ..toon_workflow_addon import pixel_coverage

        def apply_profile(layer):
            overrides = profiles.get(layer.get('group_id'))
            if overrides is None:
                return
            if (overrides['coverage_profile'] == pixel_coverage.PROFILE and
                    _dash_for(dash_patterns, layer.get('actual_brush'), scale) is not None):
                # A dash has real caps, not visibility cuts. Keep its own
                # footprint, while preserving the Line's shared filter.
                layer['post_filter_sigma'] = overrides['post_filter_sigma']
                # Preserve dotted/small dashes as authored. A long dash can
                # produce isolated remnants when occluded by another surface.
                dash=_dash_for(dash_patterns, layer.get('actual_brush'), scale)
                if dash['mode']=='DASHED' and dash['dash_length_px']>=8.:
                    layer['_live_long_dash']=True
            else:
                layer.update(overrides)

        for layer in layers:
            apply_profile(layer)
        layers = _interval_bh(pixel_coverage,geometry,layers)
    layers,brush_report=brush_engine.apply_layers(geometry,plan,layers,view,width,height,scale,projection=projection,checkpoint=checkpoint,effects=effects,
        compact_reduction=compact_brush_records)
    if profiles:
        for layer in layers:
            apply_profile(layer)
    return layers,dict(groups=len(groups),layers=len(layers),chains=chain_count,rows=report,
        authority='editor/boundary and explicit intersection request; autonomous viewport preview',
        intersections=intersection_report,brush_effects=brush_report,
        coverage_profiles=sorted({layer['coverage_profile'] for layer in layers}),
        coverage_sampling='per-sample actual-brush maximum, box mean, ordered channel over, Gaussian, visible over hidden',
        samples_per_axis=sorted({layer['samples_per_axis'] for layer in layers}),
        post_filter_sigma=sorted({layer['post_filter_sigma'] for layer in layers}),
        chain_policy='preview degree-two source mesh paths; unclipped projected arclength',
        eye_plane_chain_unverified=cross_eye,native_equivalent=False,
        autonomous_chain_phase=None if chain_phase is None else dict(reports=chain_phase.get('reports',[]),weld=chain_phase.get('weld'),
            count_scope='chains remains legacy source-slot diagnostic; enabled policy counts are in reports'),
        missing=['native intersection contacts/qualification','native chain/weld/phase','native curve evaluator','native coverage/AA/filter'])

_union_bh=None

def _candidate_bh(pc,geometry,layer):
    world=layer['world']
    n=len(world)
    if not (4096<=n<=4000000 and layer.get('coverage_profile')==pc.PROFILE and
            'preclassified' in layer and np.geterr()==pc._DEFAULT_NUMPY_ERRORS):
        return
    def valid(a,shape,dtype):
        return (type(a) is np.ndarray and a.shape==shape and a.dtype==dtype and
                a.flags.aligned and a.flags.c_contiguous and not a.dtype.metadata)
    flag=layer['preclassified']
    owners,edge,p=layer['source_mesh_indices'],layer['source_indices'],layer['projected']
    if not (valid(world,(n,2,3),np.float64) and valid(flag,(n,),np.bool_) and flag.all()
            and valid(owners,(n,),np.int32) and valid(edge,(n,),np.int64)
            and valid(p,(n,2,3),np.float32) and 0<=owners[0]<len(geometry.meshes)
            and (owners==owners[0]).all()):return
    mesh=geometry.meshes[int(owners[0])]
    if type(mesh.edges) is not np.ndarray or type(mesh.vertices) is not np.ndarray:return
    same=edge[1:]==edge[:-1]
    starts=np.r_[0,np.flatnonzero(~same)+1]
    distinct=edge[starts]
    if (len(starts)*4>n or len(np.unique(distinct))!=len(starts)
            or distinct.min()<0 or distinct.max()>=len(mesh.edges)):return
    parent=np.asarray(mesh.vertices[mesh.edges[distinct]],np.float64)
    if not valid(parent,(len(starts),2,3),np.float64):return
    delta=parent[:,1]-parent[:,0]
    length2=np.einsum('ij,ij->i',delta,delta)
    if not np.all(length2>0.):return
    extent=np.maximum(np.abs(parent[:,0]),np.abs(parent[:,1]))
    scale=np.maximum(np.maximum(extent[:,0],extent[:,1]),extent[:,2])
    tolerance=64*np.finfo(np.float64).eps*(1.+scale/np.sqrt(length2))
    if not np.isfinite(tolerance).all() or np.any(tolerance>=.5):return
    joined=same.copy()
    for j in range(3):joined&=world[:-1,1,j]==world[1:,0,j]
    seams=np.r_[0,np.flatnonzero(~joined)+1]
    if len(seams)*3>n:return
    origins=parent[:,0]
    counts=np.diff(starts,append=n)
    offsets=world[:,1]-np.repeat(origins,counts,axis=0)
    hi=np.einsum('ij,ij->i',offsets,np.repeat(delta,counts,axis=0))/np.repeat(length2,counts)
    lo=np.empty_like(hi)
    lo[1:]=hi[:-1]
    r=np.searchsorted(starts,seams,side='right')-1
    lo[seams]=np.einsum('ij,ij->i',world[seams,0]-origins[r],delta[r])/length2[r]
    if not (valid(starts,(len(starts),),np.int64) and valid(tolerance,starts.shape,np.float64)
            and valid(lo,(n,),np.float64) and valid(hi,(n,),np.float64)):return
    clips=np.empty((n,2),np.float32)
    bounds=np.empty((n,4),np.float32)
    if _union_bh(n,len(starts),*(a.ctypes.data for a in (starts,tolerance,lo,hi,p,clips,bounds)))!=1:return
    return dict(layer,_toon_interval_clip=clips,_toon_interval_bounds=bounds)

def _interval_bh(pc,geometry,layers):
    if _union_bh is None or not getattr(geometry,'live_profiles',None):
        return pc.interval_layers(geometry,layers)

    out=[]
    for layer in layers:

        try:
            result=_candidate_bh(pc,geometry,layer)
        except (KeyError,TypeError,IndexError,AttributeError,ValueError,OverflowError,RuntimeError,MemoryError,FloatingPointError):
            result=None

        out.append(result if result is not None else pc.interval_layers(geometry,[layer])[0])
    return out
