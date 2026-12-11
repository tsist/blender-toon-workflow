# SPDX-License-Identifier: GPL-3.0-or-later
"""Adapt one existing FrameView directly into mesh-local Object coverage CSR."""

from contextvars import ContextVar
import ctypes as ct
from os import environ
from time import perf_counter
from unittest.mock import patch

import numpy as np
from ...viewport.cancel_request.ticket import native_cancel_address

from ...object_job.frame_coverage.descriptor import _Block,_Scene,build_submission
from ...object_job.frame_coverage.frame_hooks import _View,_ROW_DTYPE,_span_view
from ...object_job.source_stream.stream_hooks import _Rows,_Row
from .columns import IntervalTable,mesh_edges,resolve_edges
from .cut_columns import install as install_cut


def _positions(first,last):
    lengths=last-first
    source=np.repeat(np.arange(len(lengths)),lengths)
    prefix=np.r_[0,np.cumsum(lengths)]
    items=np.repeat(first,lengths)+np.arange(prefix[-1])-np.repeat(prefix[:-1],lengths)
    return source,items


def _channel_columns(rows,view,keys,reverse,part,ordinal,adapter,*,perspective):
    if part==0:
        source,items=_positions(rows['visible_first'],rows['visible_last'])
        spans=_span_view(view.visible,view.visible_count,2,(view.visible_count,2))[items]
        group=_span_view(view.vcategory,view.visible_count,1,(view.visible_count,))[items]
    else:
        source,items=_positions(rows['hidden_first'],rows['hidden_last'])
        spans=_span_view(view.hidden,view.hidden_count,2,(view.hidden_count,2))[items]
        category=_span_view(view.hcategory,view.hidden_count,1,(view.hidden_count,))[items]
        group=np.where(category==1,3,2)
    residual_rows=[]
    residual_spans=[]
    residual_groups=[]
    for row,kind,lo,hi in ordinal[part][0]:
        residual_rows.append(ordinal[part][1][id(row)])
        lo,hi=float(lo),float(hi)
        # ORTHO exact replay already returns absolute source-u.
        span=adapter._perspective_source_span(lo,hi,*row.original_window()) if perspective else (lo,hi)
        residual_spans.append(span)
        residual_groups.append(part*2+int(kind=='object'))
    if residual_rows:
        spans=np.concatenate((spans,np.asarray(residual_spans,np.float64)))
        source=np.concatenate((source,np.asarray(residual_rows,np.int64)))
        group=np.concatenate((group,np.asarray(residual_groups,np.int64)))
        order=np.argsort(source,kind='stable')
        source,group,spans=source[order],group[order],spans[order]
    flipped=reverse[source]
    spans[flipped]=1.-spans[flipped,::-1]
    return keys[source],group,spans


def install(pencil,dll,stack,metrics,*,cancel_token=None,workers=4,byte_limit=48*1024**2,
            native_pack=False,orthographic=False,native_exact=False):
    if orthographic:
        from ...object_job.ortho_output.projection import accepts as accepts_ortho
    adapter=pencil('object_adapter')
    analytic=pencil('_object_core.analytic_visibility')
    native=pencil('_object_core.native_intervals')
    math_batches=pencil('_object_core.analytic_batches')
    grid=pencil('_object_core.native_grid')
    packed=pencil('_object_core.source_records')._PackedSource
    original_classify=adapter.classify
    original_prepare=adapter._prepare_classification
    original_categories=adapter.visible_and_hidden_categories
    original_discover=grid.discover
    packer=None
    if native_pack:
        from .native_pack import bind
        packer=bind(dll)
    OriginalIndex=analytic._ProjectedIndex
    residual_context=ContextVar('toon_interval_output_residual',default=None)
    restage=ContextVar('toon_interval_output_compat',default=None)
    call=dll.toon_object_frame_coverage
    call.restype=ct.c_void_p
    call.argtypes=[ct.POINTER(_Scene),ct.POINTER(_Block),ct.c_int64,ct.c_void_p,ct.POINTER(_View)]
    submit_exact=None
    if native_exact:
        from .native_exact import Stats,bind
        submit_exact=bind(dll,call.argtypes)
        Stats.reset_metrics(metrics)
    release=dll.toon_object_frame_release
    release.argtypes=[ct.c_void_p]
    release.restype=None
    abi=dll.toon_object_frame_abi
    abi.argtypes=[]
    abi.restype=ct.c_uint32
    if abi()!=1:
        raise RuntimeError('Unexpected frame coverage ABI')
    if not 1<=workers<=6 or not 1024**2<=byte_limit<=128*1024**2:
        raise ValueError('Unsupported frame coverage limits')
    ortho_job=None
    if orthographic and native_exact and environ.get('TOON_AUDIT_ORTHO_FRAME_JOB')=='1':
        from ...object_job.ortho_frame_job import OrthoFrameJob
        ortho_job=OrthoFrameJob(pencil,dll,metrics,workers=workers,coverage_bytes=byte_limit)
    metrics.update(interval_output_calls=0,interval_output_resolved=0,interval_output_residual=0,
                   interval_output_ranges=0,interval_output_native_seconds=0.,interval_output_residual_seconds=0.,
                   interval_output_residual_prepare_seconds=0.,interval_output_residual_pair_batches=0,
                   interval_output_residual_coverage_seconds=0.,interval_output_residual_partition_seconds=0.,
                   interval_output_pack_seconds=0.,interval_output_fallback=0,interval_output_orthographic_calls=0)

    class Indexed(OriginalIndex):
        def __new__(cls,objects,cp,margin,merge,grid_px,max_refs,stats,checkpoint=None):
            shared=residual_context.get()
            if shared is None:
                return super().__new__(cls)
            index,_,index_stats=shared
            stats.update(index_stats)
            return index

    def discover(library,index,records,cp,margin,max_pairs,stats,checkpoint):
        shared=residual_context.get()
        if shared is not None:
            yield from shared[1]
            return
        yield from original_discover(library,index,records,cp,margin,max_pairs,stats,checkpoint)

    def prepare(*args,**kwargs):
        cached=restage.get()
        return cached if cached is not None else original_prepare(*args,**kwargs)

    def submit(objects,index,records,cp,margin):
        submission=build_submission(objects,index,records,cp,margin,max_pairs=10_000_000,max_pieces=100_000,
            byte_limit=byte_limit,workers=workers)
        if submission is None:
            return None,None
        out=_View()
        started=perf_counter()
        stop=native_cancel_address(cancel_token)
        handle=(submission.call(call,stop,out) if submit_exact is None else
                submit_exact(submission,stop,out,metrics))
        metrics['interval_output_native_seconds']+=perf_counter()-started
        if not handle and out.status==-1:
            raise pencil('phase_jobs').PhaseCancelled('Object interval output cancelled')
        return handle,out

    def project(prepared,meshes,checkpoint):
        (objects,camera,domains,merge,index_objects,records,sreport,parents,opened,
         sclip,domain_keys,parameters,minimum)=prepared
        if type(records) is not _Rows or not records.blocks or not records.certified(checkpoint):
            return None
        perspective=parameters is not None
        if not perspective and not (orthographic and accepts_ortho(camera,records)):
            return None
        cp=analytic._camera_parameters(camera)
        margin=float(camera.get('margin_px',0.))
        index_stats=dict(world_degenerate_triangles=0,culled_triangles=0,triangle_count=0,grid_references=0,grid_bytes=0)
        frame=handle=None
        try:
            if ortho_job is not None and not perspective and index_objects is None:
                frame=ortho_job.submit(objects,camera,records,cp,margin,OriginalIndex,index_stats,checkpoint,
                                       merge=merge,cancel=native_cancel_address(cancel_token),sources_certified=True)
            if frame is None:
                started=perf_counter()
                index=OriginalIndex(index_objects if index_objects is not None else objects,cp,margin,merge,4,20_000_000,
                                    index_stats,checkpoint)
                index_seconds=perf_counter()-started
                handle,view=submit(objects,index,records,cp,margin)
                if not handle:
                    return None
            else:
                index,view=frame.index,frame.view.coverage
                index_seconds=frame.view.projection_seconds
                metrics['interval_output_native_seconds']+=frame.view.coverage_seconds
                frame.view.exact.accumulate(metrics)
            if checkpoint is not None:
                checkpoint()
            if frame is not None:
                rows,candidates=frame.rows(),frame.exact_candidates()
            else:
                if view.count:
                    raw=(ct.c_char*(view.count*_ROW_DTYPE.itemsize)).from_address(view.rows)
                    rows=np.frombuffer(raw,dtype=_ROW_DTYPE,count=view.count)
                else:
                    rows=np.empty(0,_ROW_DTYPE)
                candidates=np.ctypeslib.as_array(view.exact,shape=(view.exact_count,)) if view.exact_count else np.empty(0,np.int64)
            prepare_residual=perf_counter()
            exact=np.flatnonzero(rows['accepted']==0)
            carry=[]
            identity={}
            for i in exact:
                row=rows[i]
                block=records.blocks[row['block']]
                item=_Row(block,int(row['source'])).legacy(packed)
                carry.append((item,item.xy,(float(row['lo']),float(row['hi'])),candidates[row['exact_first']:row['exact_last']]))
                identity[id(item)]=int(i)
            metrics['interval_output_residual_prepare_seconds']+=perf_counter()-prepare_residual
            token=residual_context.set((index,carry,index_stats))
            tick=perf_counter()
            try:
                (visible,vreport),(invisible,hreport)=original_categories(objects,[row[0] for row in carry],camera,
                    merge=merge,index_objects=index_objects,checkpoint=checkpoint,_compact=True,_owned_sources=True)
            finally:
                residual_context.reset(token)
                metrics['interval_output_residual_seconds']+=perf_counter()-tick
            metrics['interval_output_residual_pair_batches']+=vreport['triangle_pair_batches']
            metrics['interval_output_residual_coverage_seconds']+=hreport.get('coverage_seconds',0.)
            metrics['interval_output_residual_partition_seconds']+=hreport.get('partition_seconds',0.)
            start=perf_counter()
            native_rows=rows['accepted']!=0
            counts=rows['counts'][native_rows].sum(axis=0)
            budget=int(counts.sum())+hreport['returned_piece_budget_used']
            analytic._require(budget<=100_000,'Hidden category output/witness budget exceeded; no partial result accepted')
            identity_mesh=mesh_edges(meshes)
            keys,flipped=resolve_edges(rows,records.blocks,identity_mesh,domains)
            ordering=((visible,identity),(invisible,identity))
            one=_channel_columns(rows,view,keys,flipped,0,ordering,adapter,perspective=perspective)
            two=_channel_columns(rows,view,keys,flipped,1,ordering,adapter,perspective=perspective)
            intervals=IntervalTable(len(meshes),*(np.concatenate((a,b)) for a,b in zip(one,two,strict=True)),
                                    adapter.union_intervals,packer=packer)
            totals=dict(edge_count=len(records),pairs=int(view.raw_pairs),support_pairs_excluded=int(view.raw_pairs-view.admitted_pairs),
                offscreen_rejected=int(view.offscreen),query_cache_hits=int(view.hits),query_cache_misses=int(view.misses),
                query_cache_peak_array_bytes=int(view.cache_peak_bytes),query_cache_peak_entries=int(view.cache_peak_entries),
                exact_predicate_fallbacks=vreport['exact_predicate_fallbacks']+int(rows['zeros'][native_rows].sum()),
                index_seconds=index_seconds)
            vreport.update(totals)
            hreport.update(totals)
            vreport['triangle_pair_batches']+=view.pages
            vreport['largest_pair_batch']=max(vreport['largest_pair_batch'],view.largest)
            vreport['segments']+=view.visible_count
            vreport['single_domain_unions']+=int(rows['single'][native_rows].sum())
            for key,count in zip(('visible_records','hidden_object_records','hidden_outline_records','front_witness_intervals',
                                  'same_object_witness_intervals'),counts,strict=True):
                hreport[key]+=int(count)
            hreport['hidden_records']+=int(counts[1]+counts[2])
            hreport['records']=hreport['visible_records']+hreport['hidden_records']
            hreport['returned_piece_budget_used']=budget
            metrics['interval_output_calls']+=1
            metrics['interval_output_resolved']+=int(native_rows.sum())
            metrics['interval_output_residual']+=len(exact)
            metrics['interval_output_ranges']+=len(one[2])+len(two[2])
            metrics['interval_output_pack_seconds']+=perf_counter()-start
            scope=('autonomous PERSP reciprocal-w opaque double-sided; merge=False' if perspective else
                   'autonomous ORTHO opaque double-sided object_id_only; merge=False')
            domain_rows=[]
            for i,obj in enumerate(objects):
                entry=dict(mesh_index=i,object_id=obj['id'],instance_key=meshes[i].get('instance_key'))
                if domain_keys[i] is not None:
                    entry['merge_domain']=domain_keys[i]
                domain_rows.append(entry)
            report=dict(scope=scope,native_equivalent=False,
                parent_counts=[int(mask.sum()) for mask in parents],domains=domain_rows,
                prepared_domain=('captured perspective screen NDC and reciprocal clip-w; '
                    'source edges and occluder triangles clipped against near/far' if perspective else
                    'captured world geometry; identity transform, original transform diagnostic not reconstructed'),
                candidate_scope='current_m1_silhouette_open; full parent masks before clipping',
                source=sreport,visible=vreport,hidden=hreport)
            if perspective:
                report['perspective']=dict(domain='screen-space affine x/y and reciprocal clip-w',near=float(parameters['near']),
                    far=float(parameters['far']),w_near=float(parameters['w_near']),w_far=float(parameters['w_far']),
                    w_scale=float(minimum),u_map='projective t=s*w0/(w0+(1-s)*(w1-w0))',source_clipping=sclip,
                    limitation='source edges and occluder triangles are clipped against near/far; unreferenced behind-eye vertices are ignored')
            else:
                metrics['interval_output_orthographic_calls']+=1
            return dict(parents=parents,opened=opened,intervals=intervals,report=report)
        finally:
            if handle:
                release(handle)
            # A cancelled worker's traceback may outlive this operation.
            frame = index = view = rows = row = candidates = carry = None

    def classify(meshes,view,mvp,width,height,perspective,merge_domains=None,merge_outline=False,margin_px=0.,
                 *,checkpoint=None,parent_owner=None,parents_ready=None):
        args=(meshes,view,mvp,width,height,perspective,merge_domains,merge_outline,margin_px)
        supported_projection=perspective is True or (orthographic and perspective is False)
        if (not supported_projection or merge_domains is not None or merge_outline is not False or parent_owner is not None
                or math_batches.get_pair_clipper() is not None or native.library_for_batches() is not dll):
            return original_classify(*args,checkpoint=checkpoint,parent_owner=parent_owner,parents_ready=parents_ready)
        prepared=original_prepare(*args,checkpoint=checkpoint,parent_owner=parent_owner)
        if parents_ready is not None:
            parents_ready(dict(parents=prepared[7],opened=prepared[8]))
        result=project(prepared,meshes,checkpoint)
        if result is not None:
            return result
        metrics['interval_output_fallback']+=1
        token=restage.set(prepared)
        try:
            return original_classify(*args,checkpoint=checkpoint,parent_owner=parent_owner)
        finally:
            restage.reset(token)

    for module,name,function in ((analytic,'_ProjectedIndex',Indexed),(grid,'discover',discover),
            (adapter,'_prepare_classification',prepare),(adapter,'classify',classify)):
        stack.enter_context(patch.object(module,name,function))
    install_cut(pencil,stack,metrics)
