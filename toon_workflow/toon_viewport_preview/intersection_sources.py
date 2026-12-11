# SPDX-License-Identifier: GPL-3.0-or-later
"""World-space intersection segments for the finite-f64 viewport preview.

Reuses the project's closed-AABB pair contract. Construction is float64 with
rational fallback. No coordinate rounding, screen bridge or length cutoff.
Point/coplanar contacts and complete coincident triangle edges are not strokes.
"""
from contextlib import closing
import time
import numpy as np

_EXACT=None
def _exact_module():
    global _EXACT
    if _EXACT is None:
        from .dependencies import load
        _EXACT=load('geometry_exact')
    return _EXACT

def _exact_triangle(triangle):
    from fractions import Fraction
    return tuple(tuple(Fraction.from_float(float(x)) for x in p) for p in triangle)


def _exact_mask(point,triangle):
    for i,p in enumerate(triangle):
        if point==p:return 1<<i
    for i,j in ((0,1),(1,2),(2,0)):
        a=[point[k]-triangle[i][k] for k in range(3)]
        b=[triangle[j][k]-triangle[i][k] for k in range(3)]
        if all(a[k]*b[l]-a[l]*b[k]==0 for k,l in ((0,1),(1,2),(2,0))):
            return (1<<i)|(1<<j)
    return 7

def triangle_segments(A,B,diagnostics=None,*,timings=None):
    """Return input row ordinals, finite segments, endpoint simplex masks.

    Masks have shape [segment, endpoint, support], bits name support vertices.
    They preserve topology for conservative degree-two chains, without welding.
    """
    A=np.asarray(A,np.float64);B=np.asarray(B,np.float64)
    if A.shape!=B.shape or A.ndim!=3 or A.shape[1:]!=(3,3):
        raise ValueError('Matching [N,3,3] triangles required')
    if not np.isfinite(A).all() or not np.isfinite(B).all():
        raise ValueError('Finite intersection triangles required')
    nA=np.cross(A[:,1]-A[:,0],A[:,2]-A[:,0])
    nB=np.cross(B[:,1]-B[:,0],B[:,2]-B[:,0])
    direction=np.cross(nA,nB)
    transverse=np.flatnonzero(np.any(direction!=0,axis=1))
    if not len(transverse):return transverse,np.empty((0,2,3)),np.empty((0,2,2),np.uint8)
    if len(transverse)!=len(A):
        A,B,nA,nB,direction=(value[transverse] for value in (A,B,nA,nB,direction))
    da=np.einsum('ni,nji->nj',nB,A-B[:,0,None,:])
    db=np.einsum('ni,nji->nj',nA,B-A[:,0,None,:])
    shared=A[:,:,None,0]==B[:,None,:,0]
    shared&=A[:,:,None,1]==B[:,None,:,1]
    shared&=A[:,:,None,2]==B[:,None,:,2]
    shared_a,shared_b=shared.any(axis=2),shared.any(axis=1)
    # Identity gives exact zero for a shared input corner, independent of arithmetic.
    da=np.where(shared_a,0.,da)
    db=np.where(shared_b,0.,db)
    shared_edge=(shared_a.sum(axis=1)>=2)&(shared_b.sum(axis=1)>=2)
    live=(~shared_edge&
          ~((da>0).all(axis=1)|(da<0).all(axis=1)|(db>0).all(axis=1)|(db<0).all(axis=1)))
    rows=np.flatnonzero(live)
    if not len(rows):return transverse[rows],np.empty((0,2,3)),np.empty((0,2,2),np.uint8)
    a,b=A[rows],B[rows];da,db=da[rows],db[rows]
    axis=np.abs(direction[rows]).argmax(axis=1)
    def cut(t,d):
        edge0=np.array([0,1,2]);edge1=np.array([1,2,0])
        x,y=d[:,edge0],d[:,edge1]
        cross=((x<0)&(y>0))|((x>0)&(y<0))
        u=np.divide(x,x-y,out=np.zeros_like(x),where=cross)
        points=np.concatenate((t,t[:,edge0]+u[:,:,None]*(t[:,edge1]-t[:,edge0])),axis=1)
        valid=np.concatenate((d==0,cross),axis=1)
        masks=np.broadcast_to(np.array([1,2,4,3,6,5],np.uint8),(len(t),6))
        value=np.take_along_axis(points,axis[:,None,None],axis=2)[:,:,0]
        low_i=np.where(valid,value,np.inf).argmin(axis=1)
        high_i=np.where(valid,value,-np.inf).argmax(axis=1)
        idx=np.arange(len(t))
        return (valid.any(axis=1),points[idx,low_i],points[idx,high_i],
                value[idx,low_i],value[idx,high_i],masks[idx,low_i],masks[idx,high_i])
    ca,cb=cut(a,da),cut(b,db)
    lo=np.maximum(ca[3],cb[3]);hi=np.minimum(ca[4],cb[4])
    keep=ca[0]&cb[0]&(hi>lo)&(ca[4]>ca[3])
    u=np.divide(np.stack((lo,hi),axis=1)-ca[3][:,None],(ca[4]-ca[3])[:,None],
                out=np.zeros((len(rows),2)),where=(ca[4]>ca[3])[:,None])
    points=ca[1][:,None,:]+u[:,:,None]*(ca[2]-ca[1])[:,None,:]
    endpoints=np.stack((lo,hi),axis=1)
    masks=np.full((len(rows),2,2),7,np.uint8)
    for side,c in enumerate((ca,cb)):
        masks[:,:,side]=np.where(endpoints==c[3][:,None],c[5][:,None],
                           np.where(endpoints==c[4][:,None],c[6][:,None],(c[5]|c[6])[:,None]))
    # Near-coincident interval boundaries only select an exact fallback; they never
    # snap endpoints, assign topology by distance, or delete a positive short line.
    magnitude=np.maximum(1.,np.max(np.abs(np.stack((ca[3],ca[4],cb[3],cb[4]),axis=1)),axis=1))
    guard=64*np.spacing(magnitude)
    near=np.zeros(len(rows),bool)
    corner_a=tuple((mask&(mask-1))==0 for mask in ca[5:7])
    corner_b=tuple((mask&(mask-1))==0 for mask in cb[5:7])
    for ai in (0,1):
        for bi in (0,1):
            x,y=ca[3+ai],cb[3+bi]
            within=abs(x-y)<=guard
            # A common original corner already has exact input identity and masks.
            possible=np.flatnonzero(within&corner_a[ai]&corner_b[bi])
            within[possible]=np.any(ca[1+ai][possible]!=cb[1+bi][possible],axis=1)
            near|=within
    shared_point=shared_a[rows].any(axis=1)&((ca[3]==ca[4])|(cb[3]==cb[4]))
    ambiguous=ca[0]&cb[0]&near&~shared_point
    exact_start=time.perf_counter() if timings is not None else None
    for j in np.flatnonzero(ambiguous):
        exact_a,exact_b=_exact_triangle(a[j]),_exact_triangle(b[j])
        ex=_exact_module().triangle_intersection_exact(exact_a,exact_b)
        keep[j]=ex['kind']=='segment'
        if keep[j]:
            q=sorted(ex['vertices'],key=lambda p:p[int(axis[j])])
            points[j]=np.array([[float(x) for x in p] for p in q])
            if not np.any(points[j,0]!=points[j,1]):
                raise ArithmeticError('Positive exact intersection collapsed in viewport float64')
            for end,p in enumerate(q):
                masks[j,end]=[_exact_mask(p,exact_a),_exact_mask(p,exact_b)]
    if timings is not None:timings['exact_seconds']+=time.perf_counter()-exact_start
    keep&=np.any(points[:,0]!=points[:,1],axis=1)
    if diagnostics is not None:diagnostics['exact_boundary_fallbacks']=int(np.count_nonzero(ambiguous))
    if not np.isfinite(points[keep]).all():raise ValueError('Nonfinite intersection construction')
    return transverse[rows[keep]],points[keep],masks[keep]

def _segment_pages(tris, stream, pair_stats, timing):
    world, pairs, masks = [], [], []
    fallbacks = segment_count = narrow_count = 0
    with closing(stream):
        while True:
            started = time.perf_counter()
            try:
                page = next(stream)
            except StopIteration:
                break
            finally:
                timing['broad_seconds'] += time.perf_counter() - started
            if page is None:
                yield dict(phase='waiting_gpu', candidates=pair_stats['candidate_pairs'], segments=segment_count)
                continue
            if len(page):
                page_started = time.perf_counter()
                p = page.astype(np.int64)
                narrow_count += len(p)
                diagnostic = {}
                rows, points, features = triangle_segments(tris[p[:, 0]], tris[p[:, 1]], diagnostic, timings=timing)
                fallbacks += diagnostic.get('exact_boundary_fallbacks', 0)
                if len(rows):
                    world.append(points)
                    pairs.append(p[rows])
                    masks.append(features)
                    segment_count += len(rows)
                timing['narrow_seconds'] += time.perf_counter() - page_started
            broad_count = narrow_count if pair_stats['backend'] == 'numpy' else pair_stats['candidate_pairs']
            yield dict(phase='intersections', candidates=broad_count, segments=segment_count)
    if not pair_stats['completed']:
        raise RuntimeError('Incomplete intersection candidate stream')
    return world, pairs, masks, fallbacks, narrow_count


def capture_steps(meshes, *, backend='auto', worker_python=None, cooperative=False):
    if backend not in ('auto', 'cpu', 'native'):
        raise ValueError('Unsupported intersection backend')
    started=time.perf_counter()
    from .intersection_geometry import pack_steps, endpoint_indices
    tris, ref, vids, tags, bounds, input_seconds = yield from pack_steps(
        meshes, cooperative=cooperative or worker_python is not None)
    from .intersection_pairs import candidate_pages
    timing=dict(input_seconds=input_seconds,broad_seconds=0.,narrow_seconds=0.,exact_seconds=0.)
    yield dict(phase='prepared',candidates=0,segments=0)
    pair_stats = {'backend': 'numpy'}
    stream = candidate_pages(bounds, pair_stats, page_size=8192)
    world, pairs, masks, fallbacks, narrow_count = yield from _segment_pages(tris, stream, pair_stats, timing)
    topology_started=time.perf_counter()
    pair=np.concatenate(pairs) if pairs else np.empty((0,2),np.int64)
    masks=np.concatenate(masks) if masks else np.empty((0,2,2),np.uint8)
    world=np.concatenate(world) if world else np.empty((0,2,3))
    order=np.lexsort((pair[:,1],pair[:,0]))
    pair,world,masks=pair[order],world[order],masks[order]
    edges, endpoint_count = endpoint_indices(vids, pair, masks)
    timing['topology_seconds']=time.perf_counter()-topology_started
    return dict(world=world,pair=pair,simplex_masks=masks,supports=tags[pair].astype(np.float32),
        references=ref[pair],edges=edges,triangles=tris,triangle_references=ref,
        stats=dict(seconds=sum(timing[key] for key in ('input_seconds','broad_seconds','narrow_seconds','topology_seconds')),
            wall_seconds=time.perf_counter()-started,triangles=len(tris),
            aabb_candidates=pair_stats['candidate_pairs'],narrow_input_pairs=narrow_count,exact_boundary_fallbacks=fallbacks,
            pair_stats=pair_stats,segments=len(world),topology_endpoints=endpoint_count,timing=timing,
            candidate_complete=True,numeric='finite-f64 transverse segment preview',
            point_policy='suppress',coplanar_policy='suppress',full_edge_contact_policy='suppress',
            exact_backend_equivalent=False))

def capture(meshes, *, backend='auto'):
    """Synchronous compatibility consumer of the identical source enumerator."""
    stream=capture_steps(meshes, backend=backend)
    while True:
        try:next(stream)
        except StopIteration as done:return done.value
