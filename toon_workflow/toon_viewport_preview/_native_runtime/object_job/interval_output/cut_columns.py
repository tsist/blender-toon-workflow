# SPDX-License-Identifier: GPL-3.0-or-later
"""Pass selected CSR columns directly to the established ordered native cutter."""

from unittest.mock import patch

import numpy as np

from .columns import IntervalTable


def install(pencil,stack,metrics):
    module=pencil('native_routed')
    original=module.Native.cut
    metrics.update(interval_output_cut_calls=0,interval_output_cut_spans=0)

    def cut(self,fragments,mesh,mesh_index,channel,partition,line_functions,checkpoint):
        table=partition['intervals']

        def fallback():
            return original(self,fragments,mesh,mesh_index,channel,partition,line_functions,checkpoint)

        if type(table) is not IntervalTable or line_functions or channel not in ('VISIBLE','HIDDEN'):
            return fallback()
        source,masks,world=(fragments[name] for name in ('source_indices','category_bits','world'))
        if (not all(type(array) is np.ndarray and array.flags.c_contiguous for array in (source,masks,world))
                or source.ndim!=1 or masks.shape!=source.shape or world.shape!=(len(source),2,3)
                or len(source)>2_000_000 or source.dtype!=np.int64 or masks.dtype!=np.uint16 or world.dtype!=np.float64
                or any(mode not in ('warn','ignore') for mode in np.geterr().values())
                or not self.object_fragments._batch_dot_compatible()):
            return fallback()
        count=len(source)
        active=np.flatnonzero(masks&3)
        edge=source[active]
        if np.any((edge<0)|(edge>=len(mesh.edges))):
            return fallback()
        unique,mapping=np.unique(edge,return_inverse=True)
        grouped=[]
        limit=int(np.count_nonzero(masks&0xfffc))
        span_count=0
        for name,bit in (('outline',1),('object',2)):
            required=np.zeros(len(unique),bool)
            selected=mapping[(masks[active]&bit)!=0]
            required[selected]=True
            starts,spans=table.columns(mesh_index,channel,name).select(unique,required)
            grouped.extend((starts,spans))
            span_count+=len(spans)
            limit+=int(np.diff(starts)[selected].sum())
        if limit>self.object_fragments._SPAN_BATCH_LIMIT:
            return fallback()
        owner=np.full(count,-1,np.int64)
        positions=np.empty((count,2),np.float64)
        if len(active):
            parents=mesh.vertices[mesh.edges[edge]].astype(np.float64)
            with np.errstate(all='ignore'):
                lengths,u=self.object_fragments._parent_parameters(parents[:,1]-parents[:,0],world[active]-parents[:,0,None])
            if not (np.isfinite(u).all() and np.isfinite(lengths).all()):
                return fallback()
            positions[active]=u
            owner[active[lengths!=0.]]=mapping[lengths!=0.]
        ordinals=np.empty(limit,np.int64)
        intervals=np.empty((limit,2),np.float64)
        bits=np.empty(limit,np.uint16)
        written=0
        chunk=self.object_fragments._FRAGMENT_BATCH
        for start in range(0,count,chunk):
            if checkpoint is not None:
                checkpoint()
            stop=min(start+chunk,count)
            added=self.dll.cut_ordered(stop-start,
                *module.addresses(masks[start:stop],owner[start:stop],positions[start:stop],*grouped),limit-written,
                module.Cut(*module.addresses(ordinals[written:],intervals[written:],bits[written:])))
            if added<0:
                return fallback()
            ordinals[written:written+added]+=start
            written+=added
        self.stats['cut_calls']+=1
        self.stats['cut_rows']+=written
        metrics['interval_output_cut_calls']+=1
        metrics['interval_output_cut_spans']+=span_count
        clipped_bits=bits[:written]
        return ordinals[:written],intervals[:written],clipped_bits,(clipped_bits&np.uint16(0xfffc))==0

    stack.enter_context(patch.object(module.Native,'cut',cut))
