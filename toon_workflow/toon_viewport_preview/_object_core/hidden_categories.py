# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage-only opaque same-object/same-domain H/O/L hidden-category partition.

All ray/triangle/depth predicates come from the unchanged analytic kernel.
Intervals describe a.e. positive-measure interiors with closure endpoints;
there is no new isolated-point reject rule, epsilon or short-piece removal.
The adapter may supply ORTHO view depth or PERSP reciprocal clip-w.
"""
from __future__ import annotations
import copy
import time
import numpy as np
from .geometry import _camera_parameters, _require
from .visibility import _screen_interval
from .analytic_visibility import _ProjectedIndex, _triangle_intervals, _clip_positive, _front_intervals, visible_segments
from .contract import InputError
from .occlusion import _validate_sources, _source_span
from .intervals import union_intervals, _subtract_unioned, UnresolvedVisibility


def _intersection(left, right, limit):
    """Intersect existing disjoint float64 spans without new numerical roots."""
    result=[];i=j=0
    while i<len(left) and j<len(right):
        a,b=max(left[i][0],right[j][0]),min(left[i][1],right[j][1])
        if b>a:
            result.append((a,b))
            _require(len(result)<=limit,'Hidden category intersection exceeds max_pieces')
        if left[i][1]<=right[j][1]:i+=1
        else:j+=1
    return result


def _witness_cover(ids,lefts,rights,a,b,checkpoint=None):
    """Cover a proven union component with actual triangle subintervals.

    The geometric union has already been evaluated exhaustively. Keeping one
    covering proof avoids charging the render output budget for every redundant
    overlapping triangle. No source span, predicate or category is removed.
    """
    candidates=[]
    for ordinal,(identifier,lo,hi) in enumerate(zip(ids,lefts,rights)):
        if checkpoint is not None and ordinal % 256 == 255:
            checkpoint()
        left,right=max(a,float(lo)),min(b,float(hi))
        if right>left:
            candidates.append((left,right,int(identifier)))
    candidates.sort()
    cursor=a;position=0;result=[]
    while cursor<b:
        best=None
        while position<len(candidates) and candidates[position][0]<=cursor:
            left,right,identifier=candidates[position];position+=1
            if right>cursor and (best is None or (right,-identifier)>(best[0],-best[1])):
                best=(right,identifier)
        if best is None:raise UnresolvedVisibility('Hidden category covering witness has a gap')
        end=min(b,best[0]);result.append((best[1],cursor,end));cursor=end
    return result


def _hidden_partition(objects, edge_records, camera, *,
        surface_model='opaque_solid', identity_policy='object_id_only', merge=False,
        candidate_scope='current_m1_silhouette_open', grid_px=4,
        max_grid_refs=20_000_000, max_pairs=10_000_000, max_pieces=100_000,witness_profile='all',checkpoint=None,
        compact=False, batch_output=False, _owned_sources=False):
    """Return (complete records, stats), or raise without returning a partial.

    Caller supplies complete prepared geometry and current-M1 source records,
    including its actual local_surface_domain_both_sides and side-count proof.
    H=all non-support strict-front coverage; O=all non-support same-object or
    explicit same-domain
    camera-clipped coverage on either depth side. If local L then Hobject=H,
    otherwise Hobject=H intersect O. Houtline=H minus Hobject.

    Each hidden record has front occluder_witnesses proving H. An object record
    with L=False additionally has same_object_witnesses whose union proves O
    over that record. L=True uses the retained upstream local proof, never a
    fabricated non-support O witness. All emitted witness entries count toward
    the same cumulative record+witness budget. Visible records have category=None.
    """
    # The Object adapter built every identity from its just-validated
    # original triangle/edge columns. Public/raw callers keep the full proof.
    # Verify the per-projection geometry certificates even on the owned route.
    owned = _owned_sources and _owned_projection_is_certified(edge_records, checkpoint)
    # Source construction certifies rows, not the containing mesh table.
    _validate_sources(objects, () if owned else edge_records, checkpoint=checkpoint)
    _require(witness_profile in ('all','cover'),'Unknown hidden-category witness profile')
    _require(surface_model=='opaque_solid' and type(merge) is bool
             and candidate_scope=='current_m1_silhouette_open'
             and ((merge and identity_policy=='explicit_domain')
                  or (not merge and identity_policy=='object_id_only')),
             'Unsupported hidden category scope; only opaque current-M1 object or explicit domain identity')
    _require(type(grid_px) is int and 1<=grid_px<=256 and
             all(type(v) is int and v>0 for v in (max_grid_refs,max_pairs,max_pieces)),
             'Invalid hidden category budgets')
    _require(max_grid_refs<=20_000_000 and max_pairs<=10_000_000 and max_pieces<=100_000,
             'Hidden category budgets exceed v1 maximums')
    if not owned:
        for ordinal,edge in enumerate(edge_records):
            if checkpoint is not None and ordinal%128==0:checkpoint()
            local=edge.get('local_surface_domain_both_sides');counts=edge.get('local_surface_domain_side_counts')
            _require(type(local) is bool and isinstance(counts,dict),
                     'Current-M1 local projected support proof is required')
            _require(all(type(counts.get(k)) is int and counts[k]>=0 for k in ('positive','negative'))
                     and local==bool(counts['positive']>0 and counts['negative']>0),
                     'Local projected support flag and side counts disagree')
    cp=_camera_parameters(camera);margin=float(camera.get('margin_px',0))
    _require(np.isfinite(margin) and margin>=0,'Invalid hidden category viewport margin')
    stats=dict(method='projected_affine_H_O_L_hidden_categories_experimental',
        projected_tangent_policy=camera.get('projected_tangent_policy','reject'),
        policy=('same_domain_either_depth_with_local_projected_support' if merge
                else 'same_object_either_depth_with_local_projected_support'),edge_count=len(edge_records),
        triangle_count=0,grid_px=grid_px,grid_references=0,grid_bytes=0,pairs=0,
        support_pairs_excluded=0,world_degenerate_triangles=0,projected_zero_area_events=0,
        culled_triangles=0,exact_predicate_fallbacks=0,offscreen_rejected=0,zero_measure_sources=0,
        visible_records=0,hidden_records=0,hidden_object_records=0,hidden_outline_records=0,
        front_witness_intervals=0,same_object_witness_intervals=0,returned_piece_budget_used=0,
        index_seconds=0.,coverage_seconds=0.,partition_seconds=0.,no_physical_ray_offset=True,
        reference_kernel_equivalence=False,feature_acceptance='not_decided',
        witness_profile=witness_profile,
        endpoint_semantics='positive-measure a.e. interiors with closure endpoints',
        limitations=['Opaque current-M1 silhouette/open only',
                     'Explicit same-domain identity; merge=True' if merge else 'Exact object_id; merge=False',
                     'Local L is an upstream classifier proof, not recomputed here',
                     'No optical/layer-count/priority/style/RGBA or general feature qualification'])
    records=[];used=0
    metadata=None

    def record_native(edges, result, first, last, counts):
        nonlocal used
        visible_count, object_count, outline_count, front_count, same_count = map(int, counts)
        hidden_count = object_count + outline_count
        cost = visible_count + hidden_count + front_count + same_count
        if used + cost > max_pieces:
            return False
        if hidden_count:
            offsets = result.offsets[first:last + 1]
            interval_slice = slice(int(offsets[0]), int(offsets[-1]))
            categories = result.categories[interval_slice].tolist()
            intervals = result.intervals[interval_slice].tolist()
            if len(edges) == 1:
                edge = edges[0]
                records.extend((edge, 'object' if category == 1 else 'outline', a, b)
                               for category, (a, b) in zip(categories, intervals, strict=True))
            else:
                owners = np.repeat(np.arange(len(edges)), np.diff(offsets)).tolist()
                records.extend((edges[owner], 'object' if category == 1 else 'outline', a, b)
                               for owner, category, (a, b) in zip(owners, categories, intervals, strict=True))
        used += cost
        stats['visible_records'] += visible_count
        stats['hidden_records'] += hidden_count
        stats['hidden_object_records'] += object_count
        stats['hidden_outline_records'] += outline_count
        stats['front_witness_intervals'] += front_count
        stats['same_object_witness_intervals'] += same_count
        return True

    def prepare_batch(library, index, edges, starts, intervals, ids, lo, hi, flo, fhi, front, *, publish=True):
        nonlocal metadata
        if getattr(library, 'compact_hidden', None) is None:
            return None
        from .native_intervals import compact_hidden
        if metadata is None:
            metadata = (np.asarray([len(obj['arrays']['triangles']) for obj in objects], np.int64),
                        np.asarray([obj['arrays'].get('triangle_polygon') is not None for obj in objects], np.uint8))
        tick = time.perf_counter()
        result = compact_hidden(library, index, metadata, edges, starts, intervals, ids, lo, hi, flo, fhi, front,
                                max_pieces, checkpoint)
        if publish and result is not None and not result.failed.any() and record_native(
                edges, result, 0, len(edges), result.counts.sum(axis=0)):
            result = True
        stats['partition_seconds'] += time.perf_counter() - tick
        return result

    def append(index,edge,interval,ids,lo,hi,flo,fhi,front,coverage_started,*,blocked=None,visible_spans=None,
               prepared=None):
        nonlocal used
        if prepared is not None:
            result, row = prepared
            if not result.failed[row] and record_native([edge], result, row, row+1, result.counts[row]):
                stats['partition_seconds'] += time.perf_counter() - coverage_started
                return
        if not compact:
            xy,world,depth=(np.asarray(edge[k],dtype=np.float64) for k in ('xy','world','depth'))
        same=index.domain[ids]==index.domains[edge['object_id']]
        front_ids,front_lo,front_hi=ids[front],flo[front],fhi[front]
        same_ids,same_lo,same_hi=ids[same],lo[same],hi[same]
        H=union_intervals(zip(front_lo,front_hi),max_pieces=max_pieces) if blocked is None else blocked
        O=union_intervals(zip(same_lo,same_hi),max_pieces=max_pieces)
        stats['coverage_seconds']+=time.perf_counter()-coverage_started;tick=time.perf_counter()
        L=edge['local_surface_domain_both_sides']
        object_spans=H if L else _intersection(H,O,max_pieces)
        outline_spans=[span for lo,hi in H for span in _subtract_unioned(lo,hi,object_spans,max_pieces)]
        visible=(_subtract_unioned(float(interval[0]),float(interval[1]),H,max_pieces)
                 if visible_spans is None else visible_spans)
        pieces=[(a,b,None) for a,b in visible]+[(a,b,'object') for a,b in object_spans]+[(a,b,'outline') for a,b in outline_spans]
        pieces.sort(key=lambda value:(value[0],value[1],value[2] or ''))
        for a,b,category in pieces:
            start,end=_source_span(edge,a,b)
            front_count=same_count=0
            front_witnesses=[];same_witnesses=[]
            def collect(effective_ids,lefts,rights,target,role,prior):
                count=0
                witnesses=(_witness_cover(effective_ids,lefts,rights,a,b,checkpoint) if witness_profile=='cover'
                    else zip(effective_ids,lefts,rights))
                for effective_id,wa,wb in witnesses:
                    left,right=max(a,float(wa)),min(b,float(wb))
                    if right<=left:continue
                    wu0,wu1=_source_span(edge,left,right)
                    oi=int(index.source_object_index[effective_id]);ti=int(index.source_triangle_index[effective_id])
                    mapping=objects[oi]['arrays'].get('triangle_polygon')
                    polygon=None if mapping is None else int(mapping[ti])
                    if not compact:
                        witness=dict(object_id=objects[oi]['id'],source_object_index=oi,
                            source_triangle_index=ti,u0=wu0,u1=wu1,role=role)
                        if polygon is not None:witness['source_polygon_index']=polygon
                        target.append(witness)
                    count+=1
                    _require(used+1+prior+count<=max_pieces,
                             'Hidden category output/witness budget exceeded; no partial result accepted')
                if not compact:
                    target.sort(key=lambda w:(w['source_object_index'],w['source_triangle_index'],w['u0'],w['u1']))
                return count
            if category is not None:
                front_count=collect(front_ids,front_lo,front_hi,front_witnesses,'strict_front_occluder',0)
                _require(bool(front_count),'Hidden category span lacks a front witness')
                if category=='object' and not L:
                    same_count=collect(same_ids,same_lo,same_hi,same_witnesses,'same_object_either_depth_coverage',front_count)
                    _require(bool(same_count),'Hidden object span lacks same-object coverage proof')
            used+=1+front_count+same_count
            _require(used<=max_pieces,'Hidden category output/witness budget exceeded; no partial result accepted')
            stats['front_witness_intervals']+=front_count;stats['same_object_witness_intervals']+=same_count
            if category is None:
                stats['visible_records']+=1
            else:
                stats['hidden_records']+=1;stats['hidden_'+category+'_records']+=1
            if compact:
                if category is not None:
                    records.append((edge,category,start,end))
                continue
            row={k:copy.deepcopy(edge[k]) for k in ('source','object_id','edge_id','original_edge_id','vertex_ids','kind',
                'local_surface_domain_both_sides','local_surface_domain_side_counts') if k in edge}
            ts=np.asarray([a,b]);visibility='visible' if category is None else 'hidden'
            row.update(u0=start,u1=end,world=world[0]+ts[:,None]*(world[1]-world[0]),
                xy=xy[0]+ts[:,None]*(xy[1]-xy[0]),depth=depth[0]+ts*(depth[1]-depth[0]),
                visibility=visibility,category=category,occluder_witnesses=front_witnesses,
                same_object_witnesses=same_witnesses,
                category_basis=None if category is None else 'local_projected_both_sides' if L else 'non_support_same_object_coverage' if category=='object' else 'absence_of_local_both_sides_and_same_object_coverage',
                visibility_method=stats['method'])
            records.append(row)
        stats['partition_seconds']+=time.perf_counter()-tick

    def finish():
        stats.update(records=stats['visible_records']+stats['hidden_records'],returned_piece_budget_used=used)
        return records,stats

    result = cp,margin,stats,append,finish
    return (*result, prepare_batch) if batch_output else result


def partition_hidden_categories(objects, edge_records, camera, *,
        surface_model='opaque_solid', identity_policy='object_id_only', merge=False,
        candidate_scope='current_m1_silhouette_open', index_objects=None, grid_px=4,
        max_grid_refs=20_000_000, max_pairs=10_000_000, max_pieces=100_000,witness_profile='all',checkpoint=None):
    """Return the complete hidden-category intervals and their retained witnesses."""
    cp,margin,stats,append,finish=_hidden_partition(objects,edge_records,camera,
        surface_model=surface_model,identity_policy=identity_policy,merge=merge,
        candidate_scope=candidate_scope,grid_px=grid_px,max_grid_refs=max_grid_refs,
        max_pairs=max_pairs,max_pieces=max_pieces,witness_profile=witness_profile,checkpoint=checkpoint)
    tick=time.perf_counter();index=_ProjectedIndex(objects if index_objects is None else index_objects,
        cp,margin,merge,grid_px,max_grid_refs,stats,checkpoint)
    stats['index_seconds']=time.perf_counter()-tick
    stats['identity_columns_bytes']=int(index.source_object_index.nbytes+index.source_triangle_index.nbytes)
    for ordinal,edge in enumerate(edge_records):
        if checkpoint is not None and ordinal%128==0:checkpoint()
        if edge['u1']==edge['u0']:
            stats['zero_measure_sources']+=1;continue
        xy=np.asarray(edge['xy'],dtype=np.float64)
        interval=_screen_interval(xy,cp['width'],cp['height'],margin)
        if interval is None or interval[1]<=interval[0]:
            stats['offscreen_rejected']+=1;continue
        tick=time.perf_counter();clipped_xy=xy[0]+np.asarray(interval)[:,None]*(xy[1]-xy[0])
        ids=index.query(clipped_xy);stats['pairs']+=len(ids)
        _require(stats['pairs']<=max_pairs,'Hidden category pair budget exceeded; no partial result accepted')
        pair=np.asarray(edge['vertex_ids'])+index.offsets[edge['object_id']]
        support=(np.any(index.support_vertices[ids]==pair[0],axis=1)
                 &np.any(index.support_vertices[ids]==pair[1],axis=1))
        stats['support_pairs_excluded']+=int(support.sum());ids=ids[~support]
        try:
            ids,lo,hi,g0,g1=_triangle_intervals(index,ids,xy,np.asarray(edge['depth'],dtype=np.float64),interval,stats,checkpoint)
            if witness_profile=='cover':
                flo,fhi,front=_front_intervals(index,ids,edge,interval,lo,hi,g0,g1,stats,checkpoint=checkpoint)
            else:
                flo,fhi,front=_clip_positive(-g0,-g1,lo,hi,strict=True)
        except UnresolvedVisibility as error:
            if not hasattr(error,'visibility_context'):
                error.visibility_context=dict(object_id=edge['object_id'],edge_id=edge['edge_id'],
                    stage='hidden_category_raw_coverage',interval=list(interval))
            raise
        append(index,edge,interval,ids,lo,hi,flo,fhi,front,tick)
    return finish()


def _owned_projection_is_certified(edges, checkpoint):
    from .source_records import _PackedSource
    recent = None
    for ordinal, edge in enumerate(edges):
        if checkpoint is not None and ordinal % 256 == 0:
            checkpoint()
            recent = None
        if type(edge) is not _PackedSource:
            return False
        block = edge.geometry_block()
        if block is None:
            return False
        if block is not recent:
            if not block.geometry_is_certified():
                return False
            recent = block
        if not 0. <= edge.u0 <= edge.u1 <= 1.:
            return False
    return True


def visible_and_hidden_categories(objects,edge_records,camera,*,merge,index_objects,
        grid_px=4,max_grid_refs=20_000_000,max_pairs=10_000_000,max_pieces=100_000,checkpoint=None,_compact=False,_owned_sources=False):
    """Use the same bounded projected candidates for both adapter consumers."""
    identity='explicit_domain' if merge else 'object_id_only'
    budgets=dict(grid_px=grid_px,max_grid_refs=max_grid_refs,max_pairs=max_pairs,max_pieces=max_pieces,checkpoint=checkpoint)
    visible_options=dict(line_categories=['outline','object'],merge_outline_groups=merge,
                         index_objects=index_objects,_compact=_compact,**budgets)
    hidden_options=dict(merge=merge,identity_policy=identity,witness_profile='cover',**budgets)
    # The independent APIs intentionally differ on zero-measure source rows.
    if any(edge['u0']==edge['u1'] for edge in edge_records):
        visible=visible_segments(objects,edge_records,camera,**visible_options)
        hidden=partition_hidden_categories(objects,edge_records,camera,index_objects=index_objects,**hidden_options)
        if _compact:
            rows,hstats=hidden
            hidden=([(row,row['category'],row['u0'],row['u1']) for row in rows if row['visibility']=='hidden'],hstats)
        return visible,hidden
    try:
        _,_,stats,append,finish,prepare_batch=_hidden_partition(
            objects,edge_records,camera,compact=_compact,batch_output=True,_owned_sources=_owned_sources,**hidden_options)
    except InputError:
        # Keep visible validation and its budget/failure precedence.
        visible_segments(objects,edge_records,camera,**visible_options)
        raise
    hidden_error=None

    def accept(index,edge,interval,ids,lo,hi,flo,fhi,front,blocked,visible_spans,*,prepared=None):
        nonlocal hidden_error
        if hidden_error is not None:
            return
        try:
            append(index,edge,interval,ids,lo,hi,flo,fhi,front,time.perf_counter(),
                   blocked=blocked,visible_spans=visible_spans,prepared=prepared)
        except (InputError,UnresolvedVisibility) as error:
            hidden_error=error

    def prepare_if_current(*args, **options):
        return prepare_batch(*args, **options) if hidden_error is None else None

    visible=visible_segments(objects,edge_records,camera,**visible_options,_coverage_sink=accept,
                             _coverage_batch=prepare_if_current if _compact else None)
    if hidden_error is not None:
        raise hidden_error
    common=('triangle_count','grid_references','grid_bytes','pairs','support_pairs_excluded',
        'world_degenerate_triangles','projected_zero_area_events','culled_triangles',
        'exact_predicate_fallbacks','offscreen_rejected','grid_px','query_cache_hits','query_cache_misses',
        'query_cache_peak_array_bytes','query_cache_peak_entries','identity_columns_bytes','index_seconds',
        'projected_tangent_nonblocking','exact_clip_empty_pairs','exact_clip_fallbacks',
        'recovered_collapsed_front_hits','covered_collapsed_front_hits')
    stats.update((key,visible[1][key]) for key in common if key in visible[1])
    stats['shared_coverage']=True
    return visible,finish()
