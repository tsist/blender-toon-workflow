# SPDX-License-Identifier: GPL-3.0-or-later
"""Cut already styled full-parent primitives; retain source Alpha and dash phase."""
from functools import lru_cache

import numpy as np

ARRAYS=('projected','world','supports','widths','alphas','alpha_source_ids',
        'source_indices','source_mesh_indices','source_kinds','category_bits')

_FRAGMENT_BATCH = 4096
_SPAN_BATCH_LIMIT = 262144


def _spans(channels, channel, name, line_functions):
    if not line_functions:
        return channels.get(channel,{}).get(name,())
    spans=sorted(span for ch in ('VISIBLE','HIDDEN') for span in channels.get(ch,{}).get(name,()))
    merged=[]
    for lo,hi in spans:
        if merged and lo<=merged[-1][1]:
            merged[-1]=(merged[-1][0],max(merged[-1][1],hi))
        else:
            merged.append((lo,hi))
    return merged


def _scalar_selection(fragments,mesh,mesh_index,channel,partition,line_functions,checkpoint):
    indices=[];parameters=[];bits=[];classified=[]
    for ordinal,(edge,mask) in enumerate(zip(fragments['source_indices'],fragments['category_bits'])):
        if checkpoint is not None and ordinal % 256 == 0:checkpoint()
        regular=int(mask)&~3
        if regular:
            indices.append(ordinal);parameters.append((0.,1.));bits.append(regular);classified.append(False)
        categories=int(mask)&3
        if not categories:continue
        edge=int(edge);parent=mesh.vertices[mesh.edges[edge]].astype(np.float64)
        delta=parent[1]-parent[0];length2=float(delta@delta)
        if length2==0:continue
        u=(fragments['world'][ordinal]-parent[0])@delta/length2
        change=float(u[1]-u[0])
        if change<=0:continue
        channels=partition['intervals'].get((mesh_index,edge),{})
        for name,bit in (('outline',1),('object',2)):
            if not categories&bit:continue
            for lo,hi in _spans(channels,channel,name,line_functions):
                a=max(float(u[0]),float(lo));b=min(float(u[1]),float(hi))
                if b<=a:continue
                indices.append(ordinal);parameters.append(((a-u[0])/change,(b-u[0])/change))
                bits.append(bit);classified.append(True)
    return (np.asarray(indices,np.int64),np.asarray(parameters,np.float64).reshape(-1,2),
            np.asarray(bits,np.uint16),np.asarray(classified,np.bool_))


def _parent_parameters(delta, relative):
    # The 3-component matmul uses the same reduction layout as the former
    # 1D dot / 2x3 matrix-vector paths on the supported NumPy runtime.
    length2=(delta[:,None,:]@delta[:,:,None])[:,0,0]
    numerator=(relative@delta[:,:,None])[:,:,0]
    return length2,np.divide(numerator,length2[:,None],out=np.zeros_like(numerator),
                             where=(length2!=0)[:,None])


@lru_cache(maxsize=1)
def _batch_dot_compatible():
    rng=np.random.default_rng(1608)
    delta=rng.uniform(-1.,1.,(128,3))
    relative=rng.uniform(-1.,1.,(128,2,3))
    delta[:3]=[[1.,1.,1.],[-0.,1.,0.],[1e-150,0.,0.]]
    relative[:3]=[[[1e16,1.,-1e16],[1e16,-1e16,1.]],
                  [[0.,-0.,0.],[-0.,0.,-0.]],[[1e-150,0.,0.],[1.1e-150,0.,0.]]]
    expected_length=np.asarray([d@d for d in delta])
    expected=np.asarray([p@d/length for p,d,length in zip(relative,delta,expected_length)])
    length,parameters=_parent_parameters(delta,relative)
    return expected_length.tobytes()==length.tobytes() and expected.tobytes()==parameters.tobytes()


def _category_spans(active, owners, u, change, spans, bit):
    counts=np.fromiter(map(len,spans),np.int64,count=len(spans))
    used=counts[owners]
    total=int(used.sum())
    if total>_SPAN_BATCH_LIMIT:
        return None
    if not total:
        return (np.empty(0,np.int64),np.empty((0,2),np.float64),np.empty(0,np.uint16))
    ends=np.cumsum(counts)
    starts=ends-counts
    span_index=np.repeat(starts[owners],used)+np.arange(total)-np.repeat(np.cumsum(used)-used,used)
    bounds=np.concatenate([np.asarray(items,np.float64).reshape(-1,2) for items in spans if len(items)])[span_index]
    rows=np.repeat(active,used)
    u0,u1=u[rows].T
    # On an equal endpoint, max/min used the full-parent value first.
    a=np.where(bounds[:,0]>u0,bounds[:,0],u0)
    b=np.where(bounds[:,1]<u1,bounds[:,1],u1)
    keep=~(b<=a)
    rows=rows[keep]
    t=(np.column_stack((a[keep],b[keep]))-u0[keep,None])/change[rows,None]
    return rows,t,np.full(len(rows),bit,np.uint16)


def _batch_selection(fragments,mesh,mesh_index,channel,partition,line_functions,checkpoint):
    source,masks=fragments['source_indices'],fragments['category_bits']
    world=fragments['world']
    if (not all(type(value) is np.ndarray for value in (source,masks,world))
            or any(mode not in ('warn','ignore') for mode in np.geterr().values())
            or source.dtype.kind not in 'iu' or masks.dtype!=np.uint16 or source.ndim!=1 or masks.shape!=source.shape
            or world.dtype.kind!='f' or world.shape!=(len(source),2,3) or world.dtype.itemsize>8
            or not world.flags.c_contiguous or not _batch_dot_compatible()):
        return None
    batches=[];span_cache={}
    for first in range(0,len(source),_FRAGMENT_BATCH):
        if checkpoint is not None:checkpoint()
        stop=min(first+_FRAGMENT_BATCH,len(source))
        masks_batch=masks[first:stop]
        ordinary=masks_batch & np.uint16(0xfffc)
        ordinary_ids=np.flatnonzero(ordinary)
        pieces=[(ordinary_ids,np.tile((0.,1.),(len(ordinary_ids),1)),ordinary[ordinary_ids])]
        active=np.flatnonzero(masks_batch & 3)
        if len(active):
            edge_ids=source[first+active]
            if np.any(edge_ids>=len(mesh.edges)) or (edge_ids.dtype.kind=='i' and np.any(edge_ids < -len(mesh.edges))):
                return None
            parents=mesh.vertices[mesh.edges[edge_ids]].astype(np.float64)
            with np.errstate(all='ignore'):
                delta=parents[:,1]-parents[:,0]
                length2,u=_parent_parameters(delta,world[first+active]-parents[:,0,None])
                change=u[:,1]-u[:,0]
            if not (np.isfinite(length2).all() and np.isfinite(u).all() and np.isfinite(change).all()):
                return None
            alive=(length2!=0)&(change>0)
            for name,bit in (('outline',1),('object',2)):
                selected=np.flatnonzero(alive & ((masks_batch[active]&bit)!=0))
                if not len(selected):continue
                unique,owners=np.unique(edge_ids[selected],return_inverse=True)
                spans=[]
                for edge in unique:
                    key=(int(edge),bit)
                    if key not in span_cache:
                        channels=partition['intervals'].get((mesh_index,int(edge)),{})
                        span_cache[key]=_spans(channels,channel,name,line_functions)
                        if type(span_cache[key]) not in (list,tuple):return None
                    spans.append(span_cache[key])
                rows=_category_spans(selected,owners,u,change,spans,bit)
                if rows is None:return None
                indices,t,bits=rows
                pieces.append((active[indices],t,bits))
        # Stable row order is ordinary, outline, object, then span order.
        ids,t,bits=(np.concatenate(values) for values in zip(*pieces))
        order=np.argsort(ids,kind='stable')
        batches.append((ids[order]+first,t[order],bits[order]))
    if not batches:
        return np.empty(0,np.int64),np.empty((0,2),np.float64),np.empty(0,np.uint16),np.empty(0,bool)
    ids,t,bits=(np.concatenate(values) for values in zip(*batches))
    return ids,t,bits,(bits&np.uint16(0xfffc))==0


def cut(fragments,mesh,mesh_index,channel,partition,mvp,width,height,*,line_functions=False,checkpoint=None,_select=None):
    select=_batch_selection if _select is None else _select
    selection=select(fragments,mesh,mesh_index,channel,partition,line_functions,checkpoint)
    if selection is None:
        selection=_scalar_selection(fragments,mesh,mesh_index,channel,partition,line_functions,checkpoint)
    ids,t,bits,classified=selection
    result=fragments.copy()
    for name in ARRAYS:
        if name in fragments:result[name]=fragments[name][ids].copy()
    result['preclassified']=classified
    result['category_bits']=bits
    if not len(ids):return result
    # Ordinary predicates retain their exact old primitive arrays. Only the
    # interval rows get new endpoints, all evaluated on their full styled parent.
    selected=np.flatnonzero(result['preclassified'])
    local=t[selected];old=fragments['world'][ids[selected]]
    world=old[:,0,None,:]+local[:,:,None]*(old[:,1]-old[:,0])[:,None,:]
    result['world'][selected]=world
    clip=np.concatenate((world,np.ones((*world.shape[:2],1))),axis=2)@np.asarray(mvp,np.float64).T
    if not np.isfinite(clip).all() or np.any(clip[:,:,3]<=0):raise ValueError('Object fragment requires finite positive-w geometry')
    xyz=clip[:,:,:3]/clip[:,:,3,None];xyz[:,:,:2]=(xyz[:,:,:2]+1)*np.array([width,height])*.5
    result['projected'][selected]=xyz.astype(np.float32)
    for name in ('widths','alphas'):
        values=fragments[name][ids[selected]]
        result[name][selected]=values[:,0,None]+local*(values[:,1]-values[:,0])[:,None]
    if line_functions:result['preclassified'][:]=False
    return result
