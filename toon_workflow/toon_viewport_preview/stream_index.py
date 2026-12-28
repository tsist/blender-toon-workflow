# SPDX-License-Identifier: GPL-3.0-or-later
"""Detached-frame source indices. No scene, GPU or borrowed cross-frame state."""
import ctypes as c
import warnings
from contextvars import ContextVar
from collections import Counter
from pathlib import Path
import numpy as np
P,I=c.c_void_p,c.c_int
class Page(c.Structure):
    _fields_=[(k,P) for k in ('xy','maps','weights','phases','scales','specific','codes','ids')]+[('n',I),('rows',I)]
class Lane(c.Structure):
    _fields_=[('src',P),('dst',P),('stride',I)]
active=ContextVar('live_source_index',default=False)
counts=Counter()
try:
    lib=c.CDLL(str(Path(__file__).resolve().with_suffix('.dll')))
    if lib.abi_index()!=2 or c.sizeof(Page)!=72:raise OSError('ABI mismatch')
    for fn in (lib.describe_sources,lib.resolve_sources):
        fn.argtypes=[P,I,I,I,I,P,P,P,P,P,P]
        fn.restype=I
    lib.verify_index.argtypes=[P,I,I]
    lib.remap_lanes.argtypes=[P,I,I,P,I]
except (OSError,AttributeError) as exc:
    warnings.warn('Source index library unavailable. Using reference path. '+str(exc))
    lib=None

def valid(a,shape,dtype):
    return (type(a) is np.ndarray and a.shape==shape and a.dtype==dtype and a.flags.c_contiguous
            and a.flags.aligned and not a.dtype.metadata)
def ptr(a):return a.ctypes.data if a is not None else None

def mapped(parents,cap,source):
    """Borrow a proven identity mapping, otherwise copy only final attribute lanes."""
    n=len(parents)
    if (not lib or not active.get() or not 256<=n<=1048576 or not 0<cap<=1048576
        or not 0<len(source)<=32 or not valid(parents,(n,),np.int64)):return
    if not all(type(x) is np.ndarray and x.ndim and len(x)==cap and x.dtype.kind in 'biuf'
               and x.flags.c_contiguous and x.flags.aligned and x.nbytes//cap in (1,2,4,8,16,24,48)
               for x in source.values()):return
    identity=lib.verify_index(ptr(parents),n,cap)
    if identity<0:return
    if identity:
        counts['identity_rows']+=n
        return source
    out={k:np.empty((n,*v.shape[1:]),v.dtype) for k,v in source.items()}
    lanes=(Lane*len(source))(*(Lane(ptr(v),ptr(out[k]),v.nbytes//cap) for k,v in source.items()))
    if lib.remap_lanes(ptr(parents),n,cap,lanes,len(source)):return
    counts['gather_rows']+=n
    return out

def continuous(rows,key):
    """Preserve dtypes, promotion and missing-column semantics of the general case."""
    arrays=[r[key] for r in rows]
    if lib and active.get() and arrays:
        main=None
        for a in arrays:
            if (type(a) is not np.ndarray or not a.ndim or not a.flags.c_contiguous or
                a.dtype!=arrays[0].dtype or a.shape[1:]!=arrays[0].shape[1:] or not a.dtype.isnative):break
            if len(a):
                if main is not None:break
                main=a
        else:
            if main is not None:
                counts['retained_bytes']+=main.nbytes
                return main
    return np.concatenate(arrays)

def pack(layers,alpha,checkpoint):
    if not lib or not 0<len(layers)<=1024:return
    pages=(Page*len(layers))()
    sources=[]
    hold=[]
    registry=None
    nr=total=0
    for j,row in enumerate(layers):
        refs,ids=row.get('alpha_references'),row.get('alpha_source_ids')
        n=len(row['projected'])
        if (not valid(ids,(n,),np.int64) or type(refs) is not alpha.columns.References):return
        if not j:registry=refs.curves
        if refs.curves is not registry:return
        count=len(refs)
        nr+=count
        total+=n
        if nr>262144 or total>1048576:return
        if not valid(refs.codes,(count,),np.int32):return
        cols=[]
        for col,shape in ((refs.xy,(count,2,2)),(refs.maps,(count,2)),(refs.weights,(count,2)),
                          (refs.phases,(count,2)),(refs.scales,(count,))):
            if not valid(col,shape,np.float64):
                if (type(col) is not np.ndarray or col.shape!=shape or col.dtype not in (np.float32,np.float64)
                    or not col.flags.aligned):return
                col=np.ascontiguousarray(col,np.float64)
                hold.append(col)
            cols.append(ptr(col))
        sources.append((refs,ids))
        pages[j]=Page(*cols,None,ptr(refs.codes),ptr(ids),count,n)
    if nr<512 or total<1 or registry is None or not 0<len(registry.rows)<=8192:return
    checkpoint()
    curves=registry.rows
    constants=np.array([r.constant for r in curves],np.float64)
    for j,(refs,_) in enumerate(sources):
        phases=refs.phases
        same=phases[:,0]==phases[:,1]
        if not same.any():continue
        codes=refs.codes
        if codes.min()<0 or codes.max()>=len(curves):return
        specific=constants[codes]
        for key in np.unique(codes[same]):
            chosen=same&(codes==key)
            curve=curves[key]
            specific[chosen]=np.interp(phases[chosen,0],curve.positions,curve.values)
        hold.append(specific)
        pages[j].specific=ptr(specific)
    args=(pages,len(layers),nr,total,len(curves))
    records=np.empty((nr,4,4),np.float32)
    used=np.zeros(nr,np.int32)
    rare=np.empty(nr,np.int32)
    order=np.empty(len(curves),np.int32)
    stat=np.zeros(6,np.int32)
    if lib.describe_sources(*args,ptr(constants),ptr(records),ptr(used),ptr(order),ptr(rare),ptr(stat)):return
    checkpoint()
    points,unusual,ndistinct,negative=map(int,stat[:4])
    if unusual>4096:return
    if unusual:
        cursor=begin=0
        for code in rare[:unusual]:
            while code>=begin+pages[cursor].n:
                begin+=pages[cursor].n
                cursor+=1
            refs=sources[cursor][0]
            records[code,1,2]=alpha.alpha_function.maximum(refs[int(code)-begin]['function'])
    tables={}
    ranges=np.zeros((len(curves),2),np.float32)
    knots=[]
    offset=0
    for code in order[:ndistinct]:
        curve=curves[code]
        token=curve.packed_key
        if token not in tables:
            length=len(curve.packed)
            if offset+length>=min(alpha.LIMIT,1048576):return
            tables[token]=(offset,length)
            block=np.zeros((length,4),np.float32)
            block[:,1]=curve.packed
            knots.append(block)
            offset+=length
        ranges[code]=tables[token]
    checkpoint()
    compact=np.empty_like(records)
    ids=np.empty(total,np.float32)
    if lib.resolve_sources(*args,ptr(ranges),ptr(records),ptr(used),ptr(compact),ptr(ids),ptr(stat)):return
    checkpoint()
    included,retained=map(int,stat[4:])
    by_layer=[]
    start=0
    for p in pages:
        by_layer.append(ids[start:start+p.rows])
        start+=p.rows
    counts['source_tables']+=1
    counts['references']+=nr
    report=dict(references=nr,knots=offset,referenced_primitives=total-negative,legacy_primitives=negative,
        model='full_source_alpha_function_and_knots.v2',packed_references=retained,unused_references=nr-included,
        duplicate_references=included-retained,function_references=nr,knots_references=0,shared_curve_tables=len(tables),
        point_function_references=points,cross_eye_policy='explicit_legacy_fragment_fallback')
    return (compact[:retained].reshape(-1,4),np.concatenate(knots) if knots else np.empty((0,4),np.float32),by_layer,report)
