# SPDX-License-Identifier: GPL-3.0-or-later
"""Compiled incidence for a fixed topology and exact, per-request chord exchange."""
import ctypes as ct
from collections import Counter
from contextvars import ContextVar
from pathlib import Path
from threading import Lock
import warnings
import numpy as np

P,L=ct.c_void_p,ct.c_int64
counts=Counter()
current=ContextVar('toon_chords',default=None)
object_scope=ContextVar('toon_incidence',default=False)
class Chords(ct.Structure):
    _fields_=([(k,P) for k in ('ids','edges','verts','mvp')]
              +[(k,L) for k in ('n','ne','nv','iw','ew','vw','width','height')]
              +[(k,P) for k in ('pairs','world','clip','pixel','w','near_z','legacy')])
def _matrix_order():
    rng=np.random.default_rng(151)
    points=rng.uniform(-2.,2.,(521,2,4))
    points[:2,:,:3]=np.array([-0.,0.,-0.])
    points[:,:,3]=1.
    m=rng.uniform(-1.,1.,(4,4))
    a=points[:,:,:,None]*m.T
    want=(((a[:,:,0]+a[:,:,1])+a[:,:,2])+a[:,:,3]).tobytes()
    return all((points@mat.T).tobytes()==want for mat in (m,m.copy(order='F')))
try:
    lib=ct.CDLL(str(Path(__file__).resolve().with_suffix('.dll')))
    if lib.tape_version()!=ct.sizeof(Chords) or lib.toon_object_source_columns_abi()!=1:
        raise OSError('Unsupported chord or mesh ABI')
    lib.tape_normals.argtypes=[P,L,P,L,P,P,P]
    lib.tape_endpoints.argtypes=[ct.POINTER(Chords),ct.c_int]
    lib.tape_chains.argtypes=[P,ct.c_int]
    lib.tape_replay.restype=lib.tape_size.restype=L
    lib.tape_clear.restype=None
    arithmetic=_matrix_order()
except (OSError,AttributeError) as exc:
    warnings.warn('Using reference outline path: '+str(exc))
    lib=None
    arithmetic=False

def begin(enabled):
    return current.set([{},0] if enabled and lib and arithmetic else None)

def dense(a,tail,dtypes):
    return (type(a) is np.ndarray and a.ndim==1+len(tail) and a.shape[1:]==tail and
            a.dtype in dtypes and a.flags.c_contiguous and a.flags.aligned and not a.dtype.metadata)
ints=(np.dtype('i4'),np.dtype('i8'))
floats=(np.dtype('f4'),np.dtype('f8'))
def valid(ids,edges,vertices):
    return dense(ids,(),ints) and dense(edges,(2,),ints) and dense(vertices,(3,),floats)

def invoke(ids,e,v,m,width,height,out,verify):
    job=Chords(ids.ctypes.data,e.ctypes.data,v.ctypes.data,m.ctypes.data,len(ids),len(e),len(v),
               ids.itemsize,e.itemsize,v.itemsize,width,height,*(a.ctypes.data for a in out))
    return lib.tape_endpoints(ct.byref(job),verify)==1

def project(mesh,ids,frame,profile):
    state=current.get()
    if state is None or profile not in ('strict','viewport_chain') or not 0<len(ids)<=262144:
        return
    edges,v=mesh['edges'],mesh['vertices']
    if not valid(ids,edges,v):return
    width,height=frame['width'],frame['height']
    if (type(width) is not int or type(height) is not int or not 0<width<=1000000 or not 0<height<=1000000
            or np.geterr()!=dict(divide='warn',over='warn',under='ignore',invalid='warn')):return
    m=np.require(frame['mvp'],np.float64,requirements=['C','A'])
    if m.shape!=(4,4):return
    n=len(ids)
    keep=n*(128+ids.itemsize)+128
    if state[1]+keep>24*1024**2:return
    try:
        out=(np.empty((n,2),np.int64),np.empty((n,2,3)),np.empty((n,2,4)),
             np.empty((n,2,2)),np.empty((n,2)),np.empty((n,2)),np.empty((n,2,2)))
        if not invoke(ids,edges,v,m,width,height,out,0):return
        for a in out:a.flags.writeable=False
        key=(mesh['mesh_index'],ids.dtype.str,ids.tobytes(),m.tobytes())
        state[0][key]=out[:3]
        state[1]+=keep
    except MemoryError:return
    counts['emit']+=n
    counts['chord_bytes_peak']=max(counts['chord_bytes_peak'],state[1])
    return out[:2]+out[3:]

def borrow(row,index,ids,projection):
    state=current.get()
    if state is None or not state[0] or not valid(ids,row.edges,row.vertices):return
    m=np.asarray(projection,np.float64)
    if m.shape!=(4,4):return
    out=state[0].get((index,ids.dtype.str,ids.tobytes(),m.tobytes()))
    if out is None or not invoke(ids,row.edges,row.vertices,m,1,1,out,1):return
    counts['borrow']+=len(ids)
    return out

def chains(pairs,checkpoint,ordinary):
    if current.get() is not None and dense(pairs,(2,),(np.dtype('i8'),)) and 0<len(pairs)<=262144:
        if checkpoint is not None:checkpoint()
        result=lib.tape_chains(pairs.ctypes.data,len(pairs))
        if result>=0:
            counts['chains']+=len(pairs)
            return result
    return ordinary(pairs,checkpoint)

_lock=Lock()
_templates={}
_resident=0
def clear():
    global _resident
    with _lock:
        _templates.clear()
        _resident=0
    if lib:lib.tape_clear()

def connectivity(index,n,triangles,base):
    global _resident
    if (not object_scope.get() or not dense(triangles,(3,),ints) or
        not 0<len(triangles)<=1048576 or not 0<=index<64):
        return base(n,triangles)
    try:
        signature=(n,triangles.dtype.str,triangles.tobytes())
    except MemoryError:return base(n,triangles)
    with _lock:
        old=_templates.get(index)
        if old and old[0]==signature:
            counts['topology']+=1
            return old[1].copy()
    result=base(n,triangles)
    if set(result)!={'keys','inverse','counts','direction_sign'}:return result
    size=triangles.nbytes+sum(a.nbytes for a in result.values())
    with _lock:
        total=_resident+size-_templates.get(index,(None,None,0))[2]
        if total<=32*1024**2:
            for a in result.values():a.flags.writeable=False
            _templates[index]=(signature,result.copy(),size)
            _resident=total
            counts['connectivity_bytes_peak']=max(counts['connectivity_bytes_peak'],total)
    return result

def normals(normals,polygons,toward):
    if (not object_scope.get() or not dense(normals,(3,),(np.dtype('f8'),)) or
        not dense(polygons,(3,),(np.dtype('f8'),)) or not np.array_equal(toward,[0.,0.,1.])):return
    a=np.empty(len(normals))
    b=np.empty(len(polygons))
    c=np.empty(len(polygons),np.bool_)
    if lib.tape_normals(normals.ctypes.data,len(a),polygons.ctypes.data,len(b),
                        a.ctypes.data,b.ctypes.data,c.ctypes.data):
        counts['normals']+=len(a)
        return a,b,c

def record():
    counts['source']+=1
    counts['replay']=lib.tape_replay()
    counts['program_bytes_peak']=max(counts['program_bytes_peak'],lib.tape_size())
