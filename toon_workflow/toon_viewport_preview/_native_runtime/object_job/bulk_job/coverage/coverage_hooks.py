# SPDX-License-Identifier: GPL-3.0-or-later
"""Feed native resolved source-u columns into the existing coverage contract."""

from contextvars import ContextVar
import ctypes as ct
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ....object_job.frame_coverage.descriptor import prepare_index_columns, prepare_source_columns
from ....object_job.source_stream.stream_hooks import _Input as _GridInput, _Output as _GridOutput, _Rows, _Row


class _Input(ct.Structure):
    _fields_ = [('grid',_GridInput)]
    _fields_ += [(name,ct.c_void_p) for name in ('source_depth','source_window','source_w','local','projected_xy',
                'projected_depth','projected_vertices','triangle_domain','triangle_object','triangle_source',
                'object_triangles','object_has_polygon')]
    _fields_ += [(name,ct.c_int64) for name in ('triangles','objects','source_domain','limit')]
    _fields_ += [('near',ct.c_double),('far',ct.c_double)]


class _Output(ct.Structure):
    _fields_ = [('query',_GridOutput)]
    _fields_ += [(name,ct.c_void_p) for name in ('visible_offsets','hidden_offsets','visible_spans','hidden_spans',
                'visible_categories','hidden_categories','accepted','hidden_counts','exact_zeros','single_domains')]
    _fields_ += [('capacity',ct.c_int64)]


class _MappedRow(_Row):
    def original_window(self):
        # The native page already converted both visible and hidden endpoints
        # to the captured edge parameter. The original adapter still owns final
        # orientation, category merge, and writing the caller's dictionary.
        return 0.,1.,1.,1.


class _Buffers:
    def __init__(self):
        self.size=128
        self.cap=8192
        n=self.size
        self.ids=np.empty(n,np.int64)
        self.windows=np.empty((n,2),np.float64)
        self.offsets=np.empty(n+1,np.int64)
        self.stats=np.empty((n,4),np.int64)
        self.visible_offsets=np.empty(n+1,np.int64)
        self.hidden_offsets=np.empty(n+1,np.int64)
        self.visible_spans=np.empty((self.cap,2),np.float64)
        self.hidden_spans=np.empty((self.cap,2),np.float64)
        self.vcategories=np.empty(self.cap,np.uint8)
        self.hcategories=np.empty(self.cap,np.uint8)
        self.accepted=np.empty(n,np.uint8)
        self.hidden_counts=np.empty((n,5),np.int64)
        self.exact_zeros=np.empty(n,np.int64)
        self.single=np.empty(n,np.int64)

    def reply(self):
        def addresses(*arrays):
            return (array.ctypes.data for array in arrays)

        response=_GridOutput(*addresses(self.ids,self.windows,self.offsets,self.stats))
        return _Output(response,*addresses(self.visible_offsets,self.hidden_offsets,self.visible_spans,self.hidden_spans,
                                           self.vcategories,self.hcategories,self.accepted,self.hidden_counts,
                                           self.exact_zeros,self.single),self.cap)


def install(pencil,dll,stack,metrics):
    adapter=pencil('object_adapter')
    analytic=pencil('_object_core.analytic_visibility')
    math_batches=pencil('_object_core.analytic_batches')
    hidden=pencil('_object_core.hidden_categories')
    native=pencil('_object_core.native_intervals')
    grid_api=pencil('_object_core.native_grid')
    packed=pencil('_object_core.source_records')._PackedSource
    baseline_categories=adapter.visible_and_hidden_categories
    baseline_hidden=hidden._hidden_partition
    baseline_batch=analytic._edge_interval_batches
    baseline_discover=grid_api.discover
    active=ContextVar('toon_native_coverage_objects',default=None)
    replay=ContextVar('toon_native_coverage_replay',default=None)
    run=dll.toon_object_coverage_page
    run.restype=ct.c_int
    run.argtypes=[ct.c_void_p,ct.POINTER(_Input),ct.POINTER(_Output)]
    abi=dll.toon_object_coverage_abi
    abi.argtypes=[]
    abi.restype=ct.c_uint32
    if abi()!=1:
        raise RuntimeError('Unexpected Object coverage job ABI')
    metrics.update(coverage_native_pages=0,coverage_native_sources=0,coverage_native_candidate_pairs=0,
                   coverage_native_resolved=0,coverage_exact_sources=0,coverage_native_seconds=0.,
                   coverage_native_visible_ranges=0,coverage_native_hidden_ranges=0,
                   coverage_page_fallback=0,coverage_exact_seconds=0.)

    def categories(objects,edge_records,camera,**kwargs):
        if type(edge_records) is not _Rows or not kwargs.get('_compact'):
            return baseline_categories(objects,edge_records,camera,**kwargs)
        state=dict(objects=objects,hidden=None)
        token=active.set(state)
        try:
            return baseline_categories(objects,edge_records,camera,**kwargs)
        finally:
            active.reset(token)

    def hidden_partition(*args,**kwargs):
        result=baseline_hidden(*args,**kwargs)
        state=active.get()
        if state is not None:
            state['hidden']=result[2]
        return result

    def discover(library,index,records,cp,margin,max_pairs,stats,checkpoint):
        prefetched=replay.get()
        if prefetched is not None:
            yield from prefetched
        else:
            yield from baseline_discover(library,index,records,cp,margin,max_pairs,stats,checkpoint)

    def batches(index,records,cp,margin,max_pairs,batch_edges,stats,checkpoint=None,*,max_pieces=100_000,
                semantic=False,coverage_batch=None):
        state=active.get()
        legacy_args=(index,records,cp,margin,max_pairs,batch_edges,stats,checkpoint)
        legacy_options=dict(max_pieces=max_pieces,semantic=semantic,coverage_batch=coverage_batch)
        if (state is None or state['hidden'] is None or type(records) is not _Rows or not semantic
                or coverage_batch is None or math_batches.get_pair_clipper() is not None
                or native.library_for_batches() is not dll or not records.certified(checkpoint)):
            yield from baseline_batch(*legacy_args,**legacy_options)
            return
        objects=state['objects']
        index_columns=prepare_index_columns(objects,index)
        source_columns=tuple(prepare_source_columns(block) for block in records.blocks)
        if index_columns is None or any(columns is None for columns in source_columns):
            metrics['coverage_page_fallback'] += 1
            yield from baseline_batch(index,list(records.legacy(packed)),cp,margin,max_pairs, batch_edges,
                                      stats,checkpoint,**legacy_options)
            return
        # The grid helper retains its own four original, validated CSR columns.
        # Keep the full tuple and the promoted geometry columns alive here.
        native_scene=tuple(array.ctypes.data for array in index_columns[4:])
        labels=('outline','object')
        empty_i=np.empty(0,np.int64)
        empty_f=np.empty(0,np.float64)
        empty_b=np.empty(0,np.bool_)
        empty=(empty_i,empty_f,empty_f,empty_f,empty_f,empty_f,empty_f,empty_b)
        buffers=_Buffers()
        hstats=state['hidden']

        def deferred(*args,**kwargs):
            # The shared sink commits each fallback row in source order,
            # interleaved with correctly ordered rows returned by the native job.
            return coverage_batch(*args,publish=False)

        def existing(rows):
            if not rows:
                return []
            started=perf_counter()
            token=replay.set(rows)
            try:
                return list(baseline_batch(index,records,cp,margin,max_pairs,batch_edges,stats,checkpoint,
                                           max_pieces=max_pieces,semantic=True,coverage_batch=deferred))
            finally:
                replay.reset(token)
                metrics['coverage_exact_seconds'] += perf_counter()-started

        # Keep only ordered output columns and the unresolved candidate IDs.
        # Global residual batching preserves the existing larger exact batches.
        pages=[]
        exact_rows=[]
        suffix=None
        grid=grid_api._Grid(index,dll)
        if grid.context is None:
            yield from baseline_batch(*legacy_args,**legacy_options)
            return
        try:
            for block_i,(block,columns) in enumerate(zip(records.blocks,source_columns,strict=True)):
                start=0
                xy=columns[0]
                while start<len(xy):
                    if checkpoint is not None:
                        checkpoint()
                    stop=min(start+buffers.size,len(xy))
                    sl=slice(start,stop)
                    # Keep each slice alive until the synchronous ABI returns.
                    coords,support,z,u,w,local=(array[sl] for array in columns)
                    page=_GridInput(coords.ctypes.data,support.ctypes.data,len(coords),index.offsets[block.object_id],
                                    max_pairs-stats['pairs'],cp['width'],cp['height'],margin)
                    request=_Input(page,*(arg.ctypes.data for arg in (z,u,w,local)),*native_scene,len(index.domain),
                                   len(objects),index.domains[block.object_id],max_pieces,cp['near'],cp['far'])
                    response=buffers.reply()
                    before=perf_counter()
                    ok=run(grid.context,ct.byref(request),ct.byref(response))
                    metrics['coverage_native_seconds'] += perf_counter()-before
                    if checkpoint is not None:
                        checkpoint()
                    if not ok:
                        metrics['coverage_page_fallback'] += 1
                        suffix=(block_i,start)
                        break
                    reply=response.query
                    count=reply.admitted
                    stats['offscreen_rejected'] += reply.consumed-count
                    metrics['coverage_native_pages'] += 1
                    metrics['coverage_native_sources'] += count
                    total=int(buffers.offsets[count])
                    metrics['coverage_native_candidate_pairs'] += total
                    cache=index._stats
                    raw=0
                    if count:
                        counters=buffers.stats[:count]
                        raw=int(counters[:,0].sum())
                        stats['pairs'] += raw
                        analytic._require(stats['pairs']<=max_pairs,grid_api._BUDGET_ERROR)
                        stats['support_pairs_excluded'] += raw-total
                        hits=int(counters[:,1].sum())
                        cache['query_cache_hits'] += hits
                        cache['query_cache_misses'] += count-hits
                        cache['query_cache_peak_array_bytes']=max(cache['query_cache_peak_array_bytes'],int(counters[:,2].max()))
                        cache['query_cache_peak_entries']=max(cache['query_cache_peak_entries'],int(counters[:,3].max()))
                    # The borrowed candidate memory remains valid until the next
                    # grid query. Only unresolved rows are copied for the old solver.
                    borrowed=np.ctypeslib.as_array(reply.items,shape=(total,)) if total else empty_i

                    def fallback_row(i):
                        j=start+int(buffers.ids[i])
                        a,b=buffers.offsets[i:i+2]
                        return _Row(block,j),xy[j],tuple(map(float,buffers.windows[i])),borrowed[a:b].copy()

                    unresolved=np.flatnonzero(buffers.accepted[:count]==0).tolist()
                    metrics['coverage_exact_sources'] += len(unresolved)
                    exact_rows.extend(fallback_row(i) for i in unresolved)
                    if count:
                        stats['triangle_pair_batches'] += 1
                        stats['largest_pair_batch']=max(stats['largest_pair_batch'],total)
                    if count and len(unresolved)<count:
                        ve=int(buffers.visible_offsets[count])
                        he=int(buffers.hidden_offsets[count])
                        proof=native.HiddenBatch(buffers.hidden_offsets[:count+1].copy(),buffers.hidden_counts[:count].copy(),
                            np.zeros(count,np.uint8),buffers.hidden_spans[:he].copy(),buffers.hcategories[:he].copy())
                        pages.append((block,start+buffers.ids[:count].copy(),buffers.accepted[:count].copy(),
                            buffers.visible_offsets[:count+1].copy(),buffers.visible_spans[:ve].copy(),buffers.vcategories[:ve].copy(),
                            buffers.single[:count].copy(),buffers.exact_zeros[:count].copy(),proof))
                    elif count:
                        pages.append(count)
                    start += reply.consumed
                    if reply.status in (0,1) and reply.consumed:
                        continue
                    metrics['coverage_page_fallback'] += 1
                    suffix=(block_i,start)
                    break
                if suffix is not None:
                    break
            repaired=iter(existing(exact_rows))
            for page in pages:
                if isinstance(page,int):
                    for _ in range(page):
                        yield next(repaired)
                    continue
                block,keys,accepted,offsets,visible,categories,single,zeros,proof=page
                costs=proof.counts.sum(axis=1)
                for i,chosen in enumerate(accepted):
                    if not chosen:
                        yield next(repaired)
                        continue
                    used=(hstats['visible_records']+hstats['hidden_records']+
                          hstats['front_witness_intervals']+hstats['same_object_witness_intervals'])
                    analytic._require(used+int(costs[i])<=max_pieces,
                        'Hidden category output/witness budget exceeded; no partial result accepted')
                    row=_MappedRow(block,int(keys[i]))
                    a,b=offsets[i:i+2]
                    spans=visible[a:b].tolist()
                    regions=[(lo,hi,labels[k]) for (lo,hi),k in zip(spans,categories[a:b].tolist(),strict=True)]
                    metrics['coverage_native_resolved'] += 1
                    metrics['coverage_native_visible_ranges'] += len(spans)
                    metrics['coverage_native_hidden_ranges'] += int(proof.offsets[i+1]-proof.offsets[i])
                    stats['exact_predicate_fallbacks'] += int(zeros[i])
                    merged=((),list(map(tuple,spans)),native.CertifiedVisible(regions,int(single[i])))
                    yield row,(0.,1.),*empty,merged,(proof,i)
            if suffix is not None:
                grid.restore()
                yield from baseline_batch(index,list(records.legacy(packed,*suffix)),cp,margin,max_pairs,
                                          batch_edges,stats,checkpoint,**legacy_options)
        finally:
            dll.grid_close(grid.context)

    for module,name,implementation in ((adapter,'visible_and_hidden_categories',categories),
            (hidden,'_hidden_partition',hidden_partition),(grid_api,'discover',discover),
            (analytic,'_edge_interval_batches',batches)):
        stack.enter_context(patch.object(module,name,implementation))
