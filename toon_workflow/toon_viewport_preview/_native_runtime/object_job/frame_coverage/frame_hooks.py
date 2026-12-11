# SPDX-License-Identifier: GPL-3.0-or-later
"""Submit the complete Object page sequence once, keeping exact backstops."""

from contextvars import ContextVar
import ctypes as ct
from time import perf_counter
from unittest.mock import patch

import numpy as np
from ...viewport.cancel_request.ticket import native_cancel_address

from ...object_job.bulk_job.coverage.coverage_hooks import _MappedRow
from ...object_job.source_stream.stream_hooks import _Rows,_Row
from .descriptor import _Block,_Scene,build_submission


class _View(ct.Structure):
    _fields_=[('rows',ct.c_void_p),('visible',ct.POINTER(ct.c_double)),('hidden',ct.POINTER(ct.c_double)),
              ('vcategory',ct.POINTER(ct.c_uint8)),('hcategory',ct.POINTER(ct.c_uint8)),('exact',ct.POINTER(ct.c_int64))]
    _fields_ += [(key,ct.c_int64) for key in ('count','visible_count','hidden_count','exact_count','pages','raw_pairs',
                 'admitted_pairs','offscreen','hits','misses','cache_peak_bytes','cache_peak_entries','largest',
                 'workers','output_bytes','status')]


_ROW_DTYPE=np.dtype([(key,np.int64) for key in ('block','source','visible_first','visible_last','hidden_first',
                    'hidden_last','exact_first','exact_last')]+[('lo',np.float64),('hi',np.float64),
                    ('single',np.int64),('zeros',np.int64),('counts',np.int64,(5,)),('accepted',np.int64)])


def _span_view(pointer,count,element,shape):
    size=count*element
    if not size:
        return np.empty(shape,np.float64 if element==2 else np.uint8)
    return np.ctypeslib.as_array(pointer,shape=(size,)).reshape(shape)


def install(pencil,dll,stack,metrics,*,cancel_token=None,worker_count=4,byte_limit=48*1024**2):
    if not 1<=worker_count<=6 or not 1024**2<=byte_limit<=128*1024**2:
        raise ValueError('Unsupported native frame coverage limits')
    adapter=pencil('object_adapter')
    analytic=pencil('_object_core.analytic_visibility')
    math_batches=pencil('_object_core.analytic_batches')
    hidden=pencil('_object_core.hidden_categories')
    native=pencil('_object_core.native_intervals')
    native_grid=pencil('_object_core.native_grid')
    cancel_error=pencil('phase_jobs').PhaseCancelled
    fallback_categories=adapter.visible_and_hidden_categories
    fallback_hidden_partition=hidden._hidden_partition
    fallback_batches=analytic._edge_interval_batches
    fallback_discover=native_grid.discover
    objects_context=ContextVar('toon_frame_coverage_scene',default=None)
    candidates_context=ContextVar('toon_frame_coverage_exact_candidates',default=None)
    abi=dll.toon_object_frame_abi
    abi.restype=ct.c_uint32
    abi.argtypes=[]
    if abi()!=1:
        raise RuntimeError('Unexpected Object frame coverage ABI')
    call=dll.toon_object_frame_coverage
    call.restype=ct.c_void_p
    call.argtypes=[ct.POINTER(_Scene),ct.POINTER(_Block),ct.c_int64,ct.c_void_p,ct.POINTER(_View)]
    release=dll.toon_object_frame_release
    release.restype=None
    release.argtypes=[ct.c_void_p]
    metrics.update(frame_coverage_submissions=0,frame_coverage_native_seconds=0.,frame_coverage_page_count=0,
                   frame_coverage_sources=0,frame_coverage_resolved=0,frame_coverage_exact_sources=0,
                   frame_coverage_exact_pairs=0,frame_coverage_exact_seconds=0.,frame_coverage_fallbacks=0,
                   frame_coverage_bytes=0,frame_coverage_workers=0)

    def categories(objects,records,camera,**kwargs):
        if type(records) is not _Rows or not kwargs.get('_compact'):
            return fallback_categories(objects,records,camera,**kwargs)
        state=dict(objects=objects,hidden=None)
        token=objects_context.set(state)
        try:
            return fallback_categories(objects,records,camera,**kwargs)
        finally:
            objects_context.reset(token)

    def hidden_partition(*args,**kwargs):
        result=fallback_hidden_partition(*args,**kwargs)
        active=objects_context.get()
        if active is not None:
            active['hidden']=result[2]
        return result

    def discover(library,index,records,cp,margin,max_pairs,stats,checkpoint):
        replay=candidates_context.get()
        if replay is not None:
            yield from replay
        else:
            yield from fallback_discover(library,index,records,cp,margin,max_pairs,stats,checkpoint)

    def batches(index,records,cp,margin,max_pairs,batch_edges,stats,checkpoint=None,*,max_pieces=100_000,
                semantic=False,coverage_batch=None):
        state=objects_context.get()
        arguments=(index,records,cp,margin,max_pairs,batch_edges,stats,checkpoint)
        options=dict(max_pieces=max_pieces,semantic=semantic,coverage_batch=coverage_batch)
        if (state is None or state['hidden'] is None or type(records) is not _Rows or not records.blocks
                or not semantic or coverage_batch is None or math_batches.get_pair_clipper() is not None
                or native.library_for_batches() is not dll or index._query_cache or index._query_cache_bytes
                or not records.certified(checkpoint)):
            yield from fallback_batches(*arguments,**options)
            return
        submission=build_submission(state['objects'],index,records,cp,margin,max_pairs=max_pairs,
            max_pieces=max_pieces,byte_limit=byte_limit,workers=worker_count)
        if submission is None:
            metrics['frame_coverage_fallbacks']+=1
            yield from fallback_batches(*arguments,**options)
            return
        out=_View()
        if checkpoint is not None:
            checkpoint()
        start=perf_counter()
        handle=submission.call(call,native_cancel_address(cancel_token),out)
        metrics['frame_coverage_native_seconds']+=perf_counter()-start
        if not handle:
            if out.status==-1:
                raise cancel_error('Object frame coverage cancelled')
            metrics['frame_coverage_fallbacks']+=1
            yield from fallback_batches(*arguments,**options)
            return
        try:
            if checkpoint is not None:
                checkpoint()
            metrics['frame_coverage_submissions']+=1
            metrics['frame_coverage_page_count']+=out.pages
            metrics['frame_coverage_sources']+=out.count
            metrics['frame_coverage_exact_pairs']+=out.exact_count
            metrics['frame_coverage_bytes']=max(metrics['frame_coverage_bytes'],out.output_bytes)
            metrics['frame_coverage_workers']=max(metrics['frame_coverage_workers'],out.workers)
            stats['pairs']+=out.raw_pairs
            stats['support_pairs_excluded']+=out.raw_pairs-out.admitted_pairs
            stats['offscreen_rejected']+=out.offscreen
            stats['triangle_pair_batches']+=out.pages
            stats['largest_pair_batch']=max(stats['largest_pair_batch'],out.largest)
            cache=index._stats
            cache['query_cache_hits']+=out.hits
            cache['query_cache_misses']+=out.misses
            cache['query_cache_peak_array_bytes']=max(cache['query_cache_peak_array_bytes'],out.cache_peak_bytes)
            cache['query_cache_peak_entries']=max(cache['query_cache_peak_entries'],out.cache_peak_entries)
            if not out.count:
                return
            buffer=(ct.c_char*(out.count*_ROW_DTYPE.itemsize)).from_address(out.rows)
            rows=np.frombuffer(buffer,dtype=_ROW_DTYPE,count=out.count)
            positive=rows['accepted']!=0
            count_exact=int(np.count_nonzero(~positive))
            metrics['frame_coverage_resolved']+=out.count-count_exact
            metrics['frame_coverage_exact_sources']+=count_exact
            stats['exact_predicate_fallbacks']+=int(rows['zeros'][positive].sum())
            exact=np.ctypeslib.as_array(out.exact,shape=(out.exact_count,)) if out.exact_count else np.empty(0,np.int64)
            visible=_span_view(out.visible,out.visible_count,2,(out.visible_count,2))
            hidden_spans=_span_view(out.hidden,out.hidden_count,2,(out.hidden_count,2))
            categories=_span_view(out.vcategory,out.visible_count,1,(out.visible_count,))
            hidden_categories=_span_view(out.hcategory,out.hidden_count,1,(out.hidden_count,))
            hidden_offsets=np.r_[0,rows['hidden_last']]
            proof=native.HiddenBatch(hidden_offsets,rows['counts'],np.zeros(out.count,np.uint8),hidden_spans,hidden_categories)

            def deferred(*args,**kwargs):
                return coverage_batch(*args,publish=False)

            def residual():
                for index in np.flatnonzero(~positive):
                    info=rows[index]
                    block=records.blocks[info['block']]
                    source=int(info['source'])
                    edge=_Row(block,source)
                    interval=(float(info['lo']),float(info['hi']))
                    yield edge,block.columns.xy[source],interval,exact[info['exact_first']:info['exact_last']]

            if count_exact:
                tick=perf_counter()
                token=candidates_context.set(residual())
                try:
                    repaired=iter(list(fallback_batches(*arguments,max_pieces=max_pieces,semantic=True,coverage_batch=deferred)))
                finally:
                    candidates_context.reset(token)
                    metrics['frame_coverage_exact_seconds']+=perf_counter()-tick
            else:
                repaired=iter(())
            empty_i=np.empty(0,np.int64)
            empty_f=np.empty(0,np.float64)
            empty_b=np.empty(0,np.bool_)
            empty=(empty_i,empty_f,empty_f,empty_f,empty_f,empty_f,empty_f,empty_b)
            labels=('outline','object')
            totals=proof.counts.sum(axis=1)
            hidden_stats=state['hidden']
            for i,info in enumerate(rows):
                if not positive[i]:
                    yield next(repaired)
                    continue
                used=sum(hidden_stats[name] for name in ('visible_records','hidden_records','front_witness_intervals',
                                                        'same_object_witness_intervals'))
                analytic._require(used+int(totals[i])<=max_pieces,
                    'Hidden category output/witness budget exceeded; no partial result accepted')
                row=_MappedRow(records.blocks[info['block']],int(info['source']))
                a,b=info['visible_first'],info['visible_last']
                spans=visible[a:b].tolist()
                regions=[(lo,hi,labels[k]) for (lo,hi),k in zip(spans,categories[a:b].tolist(),strict=True)]
                merged=((),list(map(tuple,spans)),native.CertifiedVisible(regions,int(info['single'])))
                yield row,(0.,1.),*empty,merged,(proof,i)
        finally:
            release(handle)

    for module,name,implementation in ((adapter,'visible_and_hidden_categories',categories),
            (hidden,'_hidden_partition',hidden_partition),(native_grid,'discover',discover),
            (analytic,'_edge_interval_batches',batches)):
        stack.enter_context(patch.object(module,name,implementation))
