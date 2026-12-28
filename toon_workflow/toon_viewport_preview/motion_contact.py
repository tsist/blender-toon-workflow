# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded current-pose contact queries for the moving viewport.

Only detached geometry is passed to compute. Morton order is just a
permutation, never a substitute for actual triangle bounds or positions.
The precise stationary pass and authored rendering remain independent.
"""
from __future__ import annotations

import os
import numpy as np
import gpu

from . import holdout


def recipes(context,settings,plan,replay=None):
    from .addon import _map_amounts,_dash_patterns
    from .intersection_strokes import motion_plan
    from .ix_sources import channel_rows
    from .style import size_scale
    if (not plan or settings.style_mode!='PRESET' or not settings.intersection_enabled
            or settings.opacity<=0. or settings.visibility=='HIDDEN'):
        return None
    spec=motion_plan(plan)
    if not spec or not 0<len(spec['groups'])<=32:return None
    amounts=replay.overlay['amounts'] if replay is not None else _map_amounts(context.scene,plan)
    patterns=replay.overlay['dashes'] if replay is not None else _dash_patterns(context.scene,plan)
    controls={g.name:g for g in settings.groups}
    result=[]
    ref=plan['raw']['inputs']
    for g in spec['groups']:
        _,enabled,actual,b=next(r for r in channel_rows(g) if r[0]=='VISIBLE')
        ctrl=controls.get(g['id'])
        pattern=patterns.get(actual) if patterns else None
        # Keep the slot reserved, like motion_table. An unrelated
        # dashed brush cannot suppress another group's solid crossing.
        dashed=pattern and pattern['mode']=='DASHED' and pattern['gap_length_px']>0
        enabled=enabled and b and (ctrl is None or ctrl.enabled) and not dashed
        if not enabled:
            # An inactive higher-priority owner still blocks later brushes.
            allow_self=(g['self_channels']['VISIBLE'] if spec.get('channel_ownership') else spec['self_intersection'])
            result.append((g,None,0.,0.,0.,allow_self))
            continue
        bound=g['control']
        def scale(w,h):
            return size_scale(bound['size_mode'],w,h,plan['units'],bound['initial_scale_ex'])
        width=b['width_px']*scale(context.region.width,context.region.height)/scale(ref['width'],ref['height'])
        alpha=settings.opacity*b['blend_amount']
        if ctrl is not None:
            width*=ctrl.width_scale
            alpha*=ctrl.opacity
        from .map_amount_controls import factor
        allow_self=(g['self_channels']['VISIBLE'] if spec.get('channel_ownership') else spec['self_intersection'])
        result.append((g,b,width,alpha,factor(amounts,actual),allow_self))
    if not any(width>0. and alpha>0. for _,_,width,alpha,_,_ in result):return None
    return result,spec



UNAVAILABLE=object()
# Keep the tree below 32 MiB, including padding. A single problem triangle
# cannot hold the GPU indefinitely. Overflow rejects the entire result.
_LIMIT=524288
_MAX_PAIRS=65536
_MAX_TESTS=524288
_GROUP=64


def _dilate():
    q=np.arange(1024,dtype=np.uint32)
    result=np.zeros_like(q)
    for i in range(10):
        result|=((q>>i)&1)<<(3*i)
    return result


_BITS=_dilate()


def _order(world,indices,*,local=False):
    # The order affects speed only. Even complete re-tessellation is safe
    # with the old permutation if the count is unchanged.
    n=len(indices)
    # One unreferenced NaN can poison the Morton scale of every triangle.
    # Exclude this item from local ray checks before float-to-int conversion.
    # World contacts are already bounded to +/- 1e7 by _world.
    if not (world.min()>=-1.e30 and world.max()<=1.e30):return None
    # This uses the first corner as the spatial key. Shared corners stay
    # close without materializing three full arrays of triangle centres.
    keys=np.zeros(len(world),np.uint32)
    axes=world[:,:3].T
    # Local camera rays traverse fewer overlapping boxes when voxels are
    # near cubic. Give the longest axis the high bit of each Morton triple.
    # Keep some resolution on thin stacks and preserve the independent
    # world-contact ordering used for deterministic intersection ownership.
    if local:
        spans=[float(col.max()-col.min()) for col in axes]
        rank=sorted(range(3),key=spans.__getitem__)
        largest=max(spans)
    else:
        rank=range(3)
    for i,k in enumerate(rank):
        coord=axes[k]
        q=coord-coord.min()
        extent=min(largest,16.*spans[k]) if local else float(q.max())
        q*=1023./max(extent,1.e-16)
        keys|=_BITS[np.minimum(q.astype(np.int32),1023)]<<i
    keys=keys[indices[:,0]]
    padded=np.zeros((n+3)&~3,np.int32)
    padded[:n]=np.argsort(keys)
    return padded


_IMAGE_TREE=os.environ.get('TOON_VIEWPORT_IMAGE_TREE','1')!='0'
_TREE_READ="""
vec4 getBound(int i){return imageLoad(treeMap,ivec2(i&1023,i>>10));}
"""
_TREE_WRITE="""
void setBound(int i,vec4 v){imageStore(treeMap,ivec2(i&1023,i>>10),v);}
"""


def _shader(source,blocks,*,image=False):
    info=gpu.types.GPUShaderCreateInfo()
    info.local_group_size(_GROUP)
    info.push_constant('IVEC4','dims')
    names=[]
    for kind,name,access in blocks:
        if name=='boundsTable' and _IMAGE_TREE:
            # All live texels are populated by this draw. An image avoids
            # a host allocation/upload of up to 32 MiB of unused zeroes.
            info.image(0,'RGBA32F','FLOAT_2D','treeMap',qualifiers=set(access.split()))
            source=_TREE_READ+(_TREE_WRITE if 'WRITE' in access else '')+source
            names.append('treeMap')
        else:
            if name=='boundsTable':
                source=('vec4 getBound(int i){return boundsTable[i];}\n'
                        +('void setBound(int i,vec4 v){boundsTable[i]=v;}\n' if 'WRITE' in access else '')+source)
            info.storage_buf(len(names),kind,name+'[]',qualifiers=set(access.split()))
            names.append(name)
    if image:
        info.image(0,'RGBA32F','FLOAT_2D','resultInk',qualifiers={'WRITE'})
    info.compute_source(source)
    return gpu.shader.create_from_info(info),tuple(names)


def _dispatch(kernel,dims,buffers,texture=None,*,groups=None):
    shader,names=kernel
    shader.bind()
    shader.uniform_int('dims',dims)
    for key in names:
        if key=='treeMap':shader.image(key,buffers['boundsTable'])
        else:shader.storage_block(key,buffers[key])
    if texture is not None:
        shader.image('resultInk',texture)
    gpu.compute.dispatch(shader,groups if groups is not None else (dims[0]+_GROUP-1)//_GROUP,1,1)


_INPUT=(('vec4','posTable','READ'),('ivec4','triTable','READ'))
_TREE=(('vec4','boundsTable','READ WRITE'),)
_LEAF="""
void main(){
    int i=int(gl_GlobalInvocationID.x);
    if(i>=dims.x)return;
    int idx=permutation[i];
    ivec3 t=triTable[idx].xyz;
    vec3 a=posTable[t.x].xyz,b=posTable[t.y].xyz,c=posTable[t.z].xyz;
    int at=2*(dims.y+i);
    setBound(at,vec4(min(a,min(b,c)),float(idx)));
    setBound(at+1,vec4(max(a,max(b,c)),0.));
}
"""
_REDUCE="""
void main(){
    int i=int(gl_GlobalInvocationID.x);
    if(i>=dims.x)return;
    int at=2*(dims.y+i);
    int l=2*at;
    int r=(2*i+1<dims.z)?l+2:l;
    setBound(at,min(getBound(l),getBound(r)));
    setBound(at+1,max(getBound(l+1),getBound(r+1)));
}
"""
_QUERY="""
bool samePoint(vec3 a,vec3 b){return all(equal(a,b));}
vec3 sideBounds(vec3 a,vec3 b,vec3 c,vec3 d,vec3 e,vec3 f){
    vec3 u=abs(b-a),v=abs(c-a);
    vec3 s=(u.yzx*v.zxy+u.zxy*v.yzx)*1.5e-6;
    return vec3(dot(s,abs(d-a)),dot(s,abs(e-a)),dot(s,abs(f-a)));
}
bool straddles(vec3 v,vec3 eps){
    return !(all(greaterThan(v,eps)) || all(lessThan(v,-eps)));
}
bool oneSide(vec3 v,vec3 eps,bvec3 share){
    return all(bvec3(share.x||v.x>eps.x,share.y||v.y>eps.y,share.z||v.z>eps.z))
        || all(bvec3(share.x||v.x< -eps.x,share.y||v.y< -eps.y,share.z||v.z< -eps.z));
}
bool contactPair(vec3 a,vec3 b,vec3 c,vec3 n,ivec3 tri){
    vec3 e=posTable[tri.x].xyz,f=posTable[tri.y].xyz,g=posTable[tri.z].xyz;
    bvec3 s0=bvec3(samePoint(a,e),samePoint(a,f),samePoint(a,g));
    bvec3 s1=bvec3(samePoint(b,e),samePoint(b,f),samePoint(b,g));
    bvec3 s2=bvec3(samePoint(c,e),samePoint(c,f),samePoint(c,g));
    bvec3 e0=bvec3(any(s0),any(s1),any(s2));
    if(int(e0.x)+int(e0.y)+int(e0.z)>=2)return false;
    bvec3 e1=bvec3(s0.x||s1.x||s2.x,s0.y||s1.y||s2.y,s0.z||s1.z||s2.z);
    vec3 v=mix(vec3(dot(n,e-a),dot(n,f-a),dot(n,g-a)),vec3(0.),e1);
    vec3 ve=sideBounds(a,b,c,e,f,g);
    if(!straddles(v,ve))return false;
    vec3 m=cross(f-e,g-e);
    vec3 u=mix(vec3(dot(m,a-e),dot(m,b-e),dot(m,c-e)),vec3(0.),e0);
    vec3 ue=sideBounds(e,f,g,a,b,c);
    if(!straddles(u,ue))return false;
    if(any(e0)){
        // A cut stopping at the only common point has zero length.
        // A cut continuing to either other edge can have real ink.
        if(oneSide(u,ue,e0) || oneSide(v,ve,e1))return false;
        // Opposing triangles of a centrally subdivided planar patch can
        // share exactly one corner. Test inversion about that corner in
        // local coordinates before a nearly zero determinant is rounded.
        vec3 pivot=e0.x?a:(e0.y?b:c);
        vec3 p0=(e0.x?b:a)-pivot,p1=(e0.z?b:c)-pivot;
        vec3 q0=pivot-(e1.x?f:e),q1=pivot-(e1.z?f:g);
        if((samePoint(p0,q0)&&samePoint(p1,q1)) || (samePoint(p0,q1)&&samePoint(p1,q0)))return false;
    }
    return true;
}
void main(){
    int i=int(gl_GlobalInvocationID.x);
    if(dims.w<=0 && i>=dims.x)return;
    // The first traversal is short and coherent. A broad triangle may
    // touch many disjoint leaves. Resume only the unresolved suffix of
    // such rows on a second dispatch. Every lane owns a disjoint aligned
    // part of the tree, with at most 2*span visits including its parents.
    int j=i+1, endRow=dims.x, maxLevel=24, limit=2048;
    int queueBase=4+2*dims.z;
    if(dims.w>0){
        uint job=gl_WorkGroupID.x;
        if(job>=pairsOut[2])return;
        int k=queueBase+2*int(job);
        i=int(pairsOut[k]);
        int left=int(gl_LocalInvocationID.x)*dims.w;
        j=max(left,int(pairsOut[k+1]));
        endRow=min(left+dims.w,endRow);
        if(j>=endRow)return;
        maxLevel=findLSB(dims.w);
        limit=dims.w*2;
    }
    int here=2*(dims.y+i);
    vec4 lo=getBound(here);
    vec3 hi=getBound(here+1).xyz;
    int aId=int(lo.w);
    ivec4 t=triTable[aId];
    if(t.w<0)return;
    vec3 a=posTable[t.x].xyz,b=posTable[t.y].xyz,c=posTable[t.z].xyz;
    vec3 n=cross(b-a,c-a);
    int level=0;
    for(int stepId=0;stepId<limit;++stepId){
        if(j>=endRow)return;
        // The longest aligned suffix starting at j is the next sibling
        // subtree. Descend only when both closed bounds overlap.
        if(stepId==0 || level<0)level=min(maxLevel,findLSB(j));
        int other=2*((dims.y+j)>>level);
        vec4 minB=getBound(other);
        vec3 maxB=getBound(other+1).xyz;
        if(all(lessThanEqual(lo.xyz,maxB)) && all(lessThanEqual(minB.xyz,hi))){
            if(level>0){--level;continue;}
            int bId=int(minB.w);
            ivec4 v=triTable[bId];
            if(v.w>=0 && contactPair(a,b,c,n,v.xyz)){
                uint k=atomicAdd(pairsOut[0],1u);
                if(k<uint(dims.z)){
                    pairsOut[4u+2u*k]=uint(max(aId,bId));
                    pairsOut[5u+2u*k]=uint(min(aId,bId));
                }else{return;}
            }
        }
        j+=1<<level;
        level=-1;
    }
    if(j<endRow){
        uint job=atomicAdd(pairsOut[2],1u);
        if(dims.w>=0 || job>=uint(-dims.w)){atomicAdd(pairsOut[1],1u);return;}
        int k=queueBase+2*int(job);
        pairsOut[k]=uint(i);
        pairsOut[k+1]=uint(j);
    }
}
"""

def _meshes(context,graph,members,batches,replay=None):
    """Only matrices and detached arrays from this evaluation are sampled."""
    if not 0<len(members)<=128:return
    rows=[]
    nv=nt=0
    for ordinal,(ptr,_,name) in enumerate(members,1):
        obj=context.view_layer.objects.get(name)
        if obj is None or obj.as_pointer()!=ptr:return
        batch=batches.get(ptr)
        if replay is not None:
            from types import SimpleNamespace
            packet=replay.surface_rows.get(ptr)
            if packet is None:return
            mesh=packet.data
            if mesh is None:return
            mesh.calc_loop_triangles()
            ev=SimpleNamespace(data=mesh,matrix_world=packet.world,packet=packet)
        else:
            ev=obj.evaluated_get(graph)
            mesh=ev.data
        if not batch:
            if len(mesh.loop_triangles):return
            continue
        positions,tri=(packet.positions,packet.triangles) if replay is not None else batch[0]
        if not len(positions) or not len(tri):continue
        if len(positions)!=len(mesh.vertices) or len(tri)!=len(mesh.loop_triangles):return
        nv+=len(positions)
        nt+=len(tri)
        if nv>_LIMIT or nt>_LIMIT:return
        rows.append((ordinal,obj,ev,positions,tri))
    if nt<2:return
    return rows,nv,nt


def _world(rows,nv,nt,reuse=False):
    world=np.empty((nv,4),np.float32)
    triangles=None if reuse else np.empty((nt,4),np.int32)
    v=t=0
    identity=np.eye(3)
    for oid,obj,ev,pos,indices in rows:
        transform=np.asarray(ev.matrix_world,np.float64)
        pv=world[v:v+len(pos)]
        basis=transform[:3,:3]
        if np.array_equal(basis,identity):
            # Adding two binary32 inputs has the same single-precision
            # result as widening them first. Keep the wider path for
            # matrices supplied in higher precision and for rotations.
            shift=transform[:3,3].astype(np.float32)
            exact=pos.dtype==np.float32 and np.array_equal(shift,transform[:3,3])
            if not exact:shift=transform[:3,3]
            for axis in range(3):
                np.add(pos[:,axis],shift[axis],out=pv[:,axis],dtype=shift.dtype)
        else:
            np.add(pos@basis.T,transform[:3,3],out=pv[:,:3])
        pv[:,3]=oid
        if not reuse:
            if indices.min()<0 or indices.max()>=len(pos):return
            if len(indices)>=8192 and indices.dtype==np.int32:
                part=triangles[t:t+len(indices)]
                for column in range(3):
                    np.add(indices[:,column],v,out=part[:,column])
            else:
                np.add(indices,v,out=triangles[t:t+len(indices),:3])
        v+=len(pos)
        t+=len(indices)
    if not (world.min()>=-1.e7 and world.max()<=1.e7):return
    return world,triangles



class Contacts:
    def __init__(self):
        self.mode=os.environ.get('TOON_VIEWPORT_CONTACT_MODE','auto')
        self.error=None
        self.kernels=None
        self.release()

    def release(self):
        self.layout=self.pins=None
        self.buffers={}
        self.texture=None
        self.version=None
        self.paint=None
        self.last_count=0
        self.stamps=None

    def disable(self,exc):
        import warnings
        self.__init__()
        self.error=str(exc)
        warnings.warn('Live contact layer unavailable: '+self.error,RuntimeWarning)

    def _query(self,world,triangles,paint,version,parallel,order=None,before_join=None):
        if self.kernels is None:
            self.reset=_shader("""
                void main(){
                    uint i=gl_GlobalInvocationID.x;
                    if(i<4u){
                        pairsOut[i]=uint(dims.z);
                        keptPairs[i]=uint(dims.z);
                    }
                    if(i<uint(dims.y))paintOrder[i]=0u;
                }
            """,(('uint','pairsOut','WRITE'),('uint','keptPairs','WRITE'),('uint','paintOrder','WRITE')))
            self.retry=_shader("""
                void main(){
                    if(gl_GlobalInvocationID.x!=0u)return;
                    bool overflow=keptPairs[3]>uint(dims.w) && keptPairs[1]==0u;
                    pairsOut[3]=uint(overflow);
                    if(overflow){
                        keptPairs[3]=0u;
                        for(int i=0;i<dims.y;++i)paintOrder[i]=0u;
                    }
                }
            """,(('uint','pairsOut','READ WRITE'),('uint','keptPairs','READ WRITE'),
                 ('uint','paintOrder','WRITE')))
            self.publish=_shader("""
                void main(){
                    if(gl_GlobalInvocationID.x!=0u)return;
                    bool ok=keptPairs[3]<=uint(dims.w) && keptPairs[1]==0u;
                    float count=ok?float(keptPairs[3]):0.;
                    uint prefix=0u;
                    for(int i=0;i<dims.y;++i){
                        uint lengthHere=paintOrder[i];
                        paintOrder[i]=prefix;
                        prefix+=lengthHere;
                    }
                    imageStore(resultInk,ivec2(0,576),
                        vec4(count,float(keptPairs[0]),float(keptPairs[1]),float(keptPairs[2])));
                }
            """,(('uint','keptPairs','READ'),('uint','paintOrder','READ WRITE')),image=True)
            self.sequence=_shader("""
                void main(){
                    uint i=gl_GlobalInvocationID.x;
                    if(i>=keptPairs[3] || keptPairs[3]>uint(dims.w) || keptPairs[1]!=0u)return;
                    uint rec=paintOrder[16384u+i];
                    uint target=paintOrder[rec>>16]+(rec&65535u);
                    imageStore(resultInk,ivec2(int(target)%1024,577+int(target)/1024),vec4(float(i)));
                }
            """,(('uint','keptPairs','READ'),('uint','paintOrder','READ')),image=True)
            self.kernels=(
                _shader(_LEAF,_INPUT+(('int','permutation','READ'),)+_TREE),
                _shader(_REDUCE,_TREE),
                _shader(_QUERY,_INPUT+(('vec4','boundsTable','READ'),('uint','pairsOut','READ WRITE'))))
            self.narrow=_shader(_CUT,_INPUT+(('uint','pairsOut','READ'),('uint','keptPairs','READ WRITE'),
                                      ('vec4','styleTable','READ'),('vec2','pointTable','READ'),
                                      ('uint','paintOrder','READ WRITE')),image=True)
        n=self.layout[1] if triangles is None else len(triangles)
        size=1<<(n-1).bit_length()
        leaf,reduce,query=self.kernels
        buf=gpu.types.GPUStorageBuf
        layout=len(world),n
        if layout!=self.layout:
            self.layout=None
            self.buffers.clear()
            self.version=None
            pos_table,tri_table=buf(world),buf(triangles)
            if order is not None and before_join is not None and not order.done():
                before_join(order)
            self.buffers.update(posTable=pos_table,triTable=tri_table,
                         permutation=buf(order.result() if order is not None else _order(world,triangles)),
                         boundsTable=(gpu.types.GPUTexture((1024,(4*size+1023)//1024),format='RGBA32F')
                                       if _IMAGE_TREE else buf(np.zeros((4*size,4),np.float32))))
            self.layout=layout
        else:
            self.buffers['posTable'].update(world)
            if triangles is not None:
                self.buffers['triTable'].update(triangles)
        if self.version!=version:
            self.buffers['styleTable']=buf(paint[1])
            self.buffers['pointTable']=buf(paint[2])
            self.paint=paint
            self.version=version
        # Keep the raster in author order without reading back or rounding
        # alpha into depth bins. Equal paints commute. Distinct paints use
        # the Line/group order, then material order within each group.
        bins=int(paint[1][1,3]) or 32
        if not 1<=bins<=16384:return UNAVAILABLE
        if self.texture is None:
            self.texture=gpu.types.GPUTexture((1024,641),format='RGBA32F')
        if 'pairsOut' not in self.buffers:
            self.buffers['pairsOut']=buf(np.zeros(2*(_MAX_TESTS+4096)+4,np.uint32))
            self.buffers['keptPairs']=buf(np.zeros(2*_MAX_PAIRS+4 if self.mode=='test' else 4,np.uint32))
            self.buffers['paintOrder']=buf(np.zeros(16384+_MAX_PAIRS,np.uint32))
        else:
            _dispatch(self.reset,(max(4,bins),bins,0,0),self.buffers)
        _dispatch(leaf,(n,size,0,0),self.buffers)
        s,l=size,n
        while l>1:
            s//=2
            _dispatch(reduce,((l+1)//2,s,l,0),self.buffers)
            l=(l+1)//2
        # Cap pathological input work and storage. A continuation needs
        # only its row and next leaf, no host readback or partial table.
        jobs=min(4096,(128*1024**2)//size)
        _dispatch(query,(n,size,_MAX_TESTS,-jobs),self.buffers)
        if n>1024:
            _dispatch(query,(n,size,_MAX_TESTS,size//_GROUP),self.buffers,groups=jobs)
        _dispatch(self.narrow,(_MAX_TESTS,int(self.mode=='test'),_MAX_TESTS,_MAX_PAIRS),
                  self.buffers,self.texture)
        if paint[1][1,2]>1:
            # No readback. A single extra Line must not blank every physical
            # segment. On overflow keep the first paint for each source in
            # the same order as motion_table. The second pass normally exits
            # before touching the geometry. Genuine input caps still apply.
            _dispatch(self.retry,(1,bins,0,_MAX_PAIRS),self.buffers)
            _dispatch(self.narrow,(_MAX_TESTS,-1,_MAX_TESTS,_MAX_PAIRS),
                      self.buffers,self.texture)
        _dispatch(self.publish,(1,bins,0,_MAX_PAIRS),self.buffers,self.texture)
        _dispatch(self.sequence,(_MAX_PAIRS,0,0,_MAX_PAIRS),self.buffers,self.texture)
        if parallel:
            # The draw reads its own count. A partial output is never used.
            self.last_count=None
            return self.texture,_MAX_PAIRS,paint[3]
        stats=np.frombuffer(self.buffers['keptPairs'].read(),np.uint32)
        total=int(stats[0])
        if (self.mode=="test" and total>_MAX_PAIRS) or stats[1] or stats[3]>_MAX_PAIRS:
            return UNAVAILABLE
        if self.mode=='test':
            pairs=np.sort(stats[4:4+total*2].view(np.uint64)).view(np.int32).reshape(-1,2)[:,::-1]
            if total and (pairs.min()<0 or pairs.max()>=n):raise ValueError('Contact query range')
            self.stamps=pairs,None,pairs
        self.last_count=int(stats[3])
        if self.last_count:
            return self.texture,self.last_count,paint[3]

    def build(self,context,graph,members,settings,plan,batches,version,only=False,replay=None,pool=None,before_join=None):
        if self.error is not None or self.mode in ('0','off'):return UNAVAILABLE
        if not (hasattr(gpu.types,'GPUStorageBuf') and gpu.capabilities.compute_shader_support_get()
                and gpu.capabilities.shader_image_load_store_support_get()):return UNAVAILABLE
        source=_meshes(context,graph,members,batches,replay)
        if source is None:
            if self.buffers:self.release()
            return UNAVAILABLE
        rows,nv,nt=source
        version=(version,replay is not None,tuple((oid,len(pos)) for oid,_,_,pos,_ in rows))
        if self.layout!=(nv,nt):
            # GPU staging on a shared-memory device may also need host RAM.
            from ._playback_memory import physical_memory
            _,available=physical_memory()
            if available is not None and available<768*1024**2:
                self.release()
                return UNAVAILABLE
        paint=self.paint if self.version==version else _paint(context,graph,rows,settings,plan,replay)
        if paint is None:
            if self.buffers:self.release()
            return UNAVAILABLE
        pins=[]
        proved=True
        for (_,obj,_,pos,indices),owner in zip(rows,paint[0],strict=True):
            batch=batches[obj.as_pointer()]
            stamp=None
            if not isinstance(owner,int):
                stamp=batch[3] if len(batch)>3 else None
                if stamp is None:proved=False
            pins.append((indices,stamp))
        # Identity pins are owned by the motion pass. Both columns must
        # have been confirmed identical on this very evaluation.
        reuse=(proved and version==self.version and self.layout==(nv,nt) and self.pins is not None
               and len(pins)==len(self.pins)
               and all(i is old and s is old_stamp for (i,s),(old,old_stamp) in zip(pins,self.pins)))
        data=_world(rows,nv,nt,reuse)
        if data is None or (not reuse and not _assign(rows,paint[0],data[1])):
            self.release()
            return UNAVAILABLE
        world,triangles=data
        parallel=self.mode=='async' or (self.mode=='auto' and not only)
        order=None
        if (self.kernels is None and pool is not None and triangles is not None
                and self.layout!=(nv,nt) and type(world) is np.ndarray and type(triangles) is np.ndarray
                and world.flags.owndata and triangles.flags.owndata):
            try:order=pool.submit(_order,world,triangles)
            except (RuntimeError,MemoryError):pass
        result=self._query(world,triangles,paint,version,parallel,order,before_join)
        self.pins=pins if proved else None
        return result


_CUT="""
bool vertexHit(vec3 a,vec3 b,vec3 c,vec3 d){
    return all(equal(a,b)) || all(equal(a,c)) || all(equal(a,d));
}
// Resolve nearly coplanar cuts without snapping thin, positive intervals.
// The float products retain their residuals via fused multiply-add. Keep
// this path local to the few determinants with near-total cancellation.
float det3(vec3 e,vec3 f,vec3 v,vec3 n){
    float k=dot(n,v);
    precise vec3 p=e.yzx*f.zxy,q=e.zxy*f.yzx;
    if(abs(k)>1.5e-6*dot(abs(p)+abs(q),abs(v)))return k;
    precise vec3 h=p-q;
    precise vec3 t=h-p;
    precise vec3 l=(p-(h-t))-(q+t);
    l+=fma(e.yzx,f.zxy,-p)-fma(e.zxy,f.yzx,-q);
    precise vec3 x=h*v;
    precise vec3 y=fma(h,v,-x)+l*v;
    precise float a=x.x+x.y;
    precise float b=a-x.x;
    precise float c=(x.x-(a-b))+(x.y-b);
    precise float d=a+x.z;
    precise float z=d-a;
    precise float tail=(a-(d-z))+(x.z-z);
    precise float residual=d+((c+tail)+(y.x+y.y+y.z));
    return residual;
}
vec3 signedSides(vec3 a,vec3 b,vec3 c,vec3 n,vec3 e,vec3 f,vec3 g){
    return vec3(vertexHit(e,a,b,c)?0.:det3(b-a,c-a,e-a,n),
                vertexHit(f,a,b,c)?0.:det3(b-a,c-a,f-a,n),
                vertexHit(g,a,b,c)?0.:det3(b-a,c-a,g-a,n));
}
void clipEdge(vec3 a,vec3 b,float x,float y,int axis,inout vec3 lo,inout vec3 hi){
    vec3 p;
    if(x==0.)p=a;
    else if((x<0. && y>0.) || (x>0. && y<0.))p=a+(x/(x-y))*(b-a);
    else return;
    if(p[axis]<lo[axis])lo=p;
    if(p[axis]>hi[axis])hi=p;
}
void ends(vec3 a,vec3 b,vec3 c,vec3 d,int axis,out vec3 lo,out vec3 hi){
    lo=vec3(3.4e38);
    hi=-lo;
    clipEdge(a,b,d.x,d.y,axis,lo,hi);
    clipEdge(b,c,d.y,d.z,axis,lo,hi);
    clipEdge(c,a,d.z,d.x,axis,lo,hi);
}
// A positive interval can be shorter than one representable world unit.
// For two nearly coincident crossings test orientation directly on the
// support edges, not on the rounded endpoints (Guigue & Devillers, 2003).
int seam(vec3 a,vec3 b,vec3 c,vec3 d,vec3 e,vec3 f,vec3 g,vec3 anchor,inout vec3 p,inout vec3 q){
    int found=0;
    for(int i=0;i<3;++i){
        if((d.x<0.)!=(d.y<0.)){
            vec3 h=b-a,u=e-a,v=f-a,w=g-a;
            vec3 k=vec3(det3(h,u,v,cross(h,u)),det3(h,v,w,cross(h,v)),det3(h,w,u,cross(h,w)));
            if(all(greaterThan(k,vec3(0.))) || all(lessThan(k,vec3(0.)))){
                p=q;
                q=(a-anchor)+h*(d.x/(d.x-d.y));
                ++found;
            }else if(any(equal(k,vec3(0.))))return -10;
        }
        vec3 prev=a;
        a=b;b=c;c=prev;d=d.yzx;
    }
    return found;
}
void put(int i,vec4 value){
    imageStore(resultInk,ivec2(i%1024,i/1024),value);
}
bool paints(vec4 b){
    return max(b.x,b.y)>0. && max(b.z,b.w)>0.;
}
bool emitInk(vec4 first,vec4 last,vec4 left,vec4 right,vec3 rgb,vec3 alt,
             uint rank,vec3 n,vec3 m,vec3 ca,vec3 cb){
    int outId=int(atomicAdd(keptPairs[3],1u));
    if(outId>=dims.w)return false;
    int base=outId*4;
    bool change=any(notEqual(rgb,alt));
    bool split=change || any(notEqual(left,right));
    put(base,first);
    put(base+1,last);
    put(base+2,left);
    uint slotInRank=atomicAdd(paintOrder[rank],1u);
    paintOrder[16384+outId]=(rank<<16)|slotInRank;
    put(base+3,vec4(rgb,split?float(outId+1):0.));
    if(split){
        int extra=dims.w*4+outId*5;
        vec3 tint=change?alt:vec3(0.);
        put(extra,vec4(normalize(n),tint.r));
        put(extra+1,vec4(normalize(m),tint.g));
        put(extra+2,vec4(ca,tint.b));
        put(extra+3,vec4(cb,float(change)));
        put(extra+4,right);
    }
    return true;
}
vec3 weights(vec3 v,vec3 ab,vec3 ac,vec3 normal){
    vec3 w;
    float den=dot(normal,normal);
    w.y=dot(cross(v,ac),normal)/den;
    w.z=dot(cross(ab,v),normal)/den;
    w.x=1.-w.y-w.z;
    w=clamp(w,vec3(0.),vec3(1.));
    return w/(w.x+w.y+w.z);
}
vec4 mapBrush(ivec3 tri,int j,vec4 style,vec3 a,vec3 b,vec3 c,vec3 n,vec3 u,vec3 v){
    vec4 brush=style.zzww;
    if(style.y>=0.){
        ivec3 corner=tri+int(style.y)-int(styleTable[2*j+1].w);
        mat3x2 col=mat3x2(pointTable[corner.x],pointTable[corner.y],pointTable[corner.z]);
        vec2 p=col*weights(u-a,b-a,c-a,n);
        vec2 q=col*weights(v-a,b-a,c-a,n);
        brush*=vec4(p.x,q.x,p.y,q.y);
    }
    return brush;
}
void main(){
    uint idx=gl_GlobalInvocationID.x;
    bool singlePaint=dims.y<0;
    if(singlePaint && pairsOut[3]==0u)return;
    if(!singlePaint && idx==0u){
        keptPairs[1]=pairsOut[1]|uint(pairsOut[0]>uint(dims.z));
        keptPairs[2]=pairsOut[0];
    }
    if(idx>=pairsOut[0] || idx>=uint(dims.z))return;
    int ia=int(pairsOut[5u+idx*2u]),ib=int(pairsOut[4u+idx*2u]);
    ivec4 ta=triTable[ia],tb=triTable[ib];
    vec3 a=posTable[ta.x].xyz,b=posTable[ta.y].xyz,c=posTable[ta.z].xyz;
    vec3 e=posTable[tb.x].xyz,f=posTable[tb.y].xyz,g=posTable[tb.z].xyz;
    vec3 n=cross(b-a,c-a),m=cross(f-e,g-e);
    vec3 dir=abs(cross(n,m));
    int axis=dir.x>=max(dir.y,dir.z)?0:(dir.y>=dir.z?1:2);
    if(dir[axis]==0.)return;
    vec3 ua,va,ub,vb;
    vec3 r=a;
    vec3 da=signedSides(e,f,g,m,a,b,c);
    vec3 db=signedSides(a,b,c,n,e,f,g);
    if(all(equal(da,vec3(0.))) || all(equal(db,vec3(0.))))return;
    if(max(dir.x,max(dir.y,dir.z))<=2.e-6*length(n)*length(m)){
        // Only consider a coplanar classification when both compensated
        // plane tests are at the scale of their round-off residuals.
        vec3 span=max(abs(b-a),abs(c-a));
        vec3 span2=max(abs(f-e),abs(g-e));
        float scale=max(max(span.x,span.y),max(span.z,max(max(span2.x,span2.y),span2.z)));
        if(all(lessThanEqual(abs(da),vec3(1.e-13*length(m)*scale))) &&
           all(lessThanEqual(abs(db),vec3(1.e-13*length(n)*scale))))return;
    }
    ends(a-r,b-r,c-r,da,axis,ua,va);
    ends(e-r,f-r,g-r,db,axis,ub,vb);
    float lo=max(ua[axis],ub[axis]),hi=min(va[axis],vb[axis]);
    vec3 u,v;
    bool direct=false;
    if(abs(hi-lo)<=3.e-5*max(va[axis]-ua[axis],vb[axis]-ub[axis]) &&
       all(notEqual(da,vec3(0.))) && all(notEqual(db,vec3(0.)))){
        u=vec3(0.);v=u;
        int na=seam(a,b,c,da,e,f,g,r,u,v);
        int nb=seam(e,f,g,db,a,b,c,r,u,v);
        if(na+nb==0)return;
        if(na+nb==2){
            direct=true;
            if(v[axis]<u[axis]){vec3 x0=u;u=v;v=x0;}
        }
    }
    if(!direct){
        if(!(hi>lo))return;
        u=ua+(va-ua)*((lo-ua[axis])/(va[axis]-ua[axis]));
        v=ua+(va-ua)*((hi-ua[axis])/(va[axis]-ua[axis]));
    }
    if(!singlePaint){
        uint k=atomicAdd(keptPairs[0],1u);
        if(dims.y>0 && k<uint(dims.w)){
            keptPairs[4u+2u*k]=uint(ib);
            keptPairs[5u+2u*k]=uint(ia);
        }
    }
    float oa=posTable[ta.x].w,ob=posTable[tb.x].w;
    int lx=oa==ob ? ta.w>>16 : ta.w&65535;
    int ly=oa==ob ? tb.w>>16 : tb.w&65535;
    ivec3 routing=ivec3(styleTable[1].xyz);
    vec4 first=vec4(r+u,oa),last=vec4(r+v,ob);
    vec3 ca=(a+b+c)/3.,cb=(e+f+g)/3.;
    vec4 sideA=vec4(0.),sideB=vec4(0.);
    vec3 colorA=vec3(0.),colorB=vec3(0.);
    uint orderA=0u,orderB=0u;
    // The contact itself was computed exactly once. Emit every eligible
    // Line independently; group priority only selects within that Line.
    for(int slot=0;slot<max(routing.z,1);++slot){
        int x=lx,y=ly;
        if(routing.z>0){
            int off=routing.y+(slot>>2);
            int stride=(routing.z+3)>>2;
            x=int(styleTable[off+stride*lx][slot&3]);
            y=int(styleTable[off+stride*ly][slot&3]);
        }
        vec4 l=styleTable[x*2],h=styleTable[y*2];
        if(l.x>=64. && h.x>=64.)continue;
        int chosen=(h.x<l.x)?y:x;
        vec4 left=vec4(0.),right=vec4(0.);
        if(l.x<=h.x)left=mapBrush(ta.xyz,x,l,a-r,b-r,c-r,n,u,v);
        if(h.x<=l.x)right=mapBrush(tb.xyz,y,h,e-r,f-r,g-r,m,u,v);
        // With a single matching owner the brush applies from either side.
        if(h.x<l.x)left=right;
        if(l.x<h.x)right=left;
        if(!paints(left) && !paints(right))continue;
        int palette=routing.x;
        vec3 rgb=styleTable[chosen*2+1].xyz;
        uint rank=uint(min(l.x,h.x))-1u;
        if(palette>0){
            vec4 tinted=styleTable[2*palette+palette*x+y];
            rgb=tinted.xyz;
            rank=uint(tinted.w);
        }
        if(!singlePaint){
            if(!emitInk(first,last,left,right,rgb,rgb,rank,n,m,ca,cb))return;
        }else{
            // The facing test is view-dependent. Preserve the first valid
            // paint on EACH side, even when they come from different Lines.
            if(!paints(sideA) && paints(left)){sideA=left;colorA=rgb;orderA=rank;}
            if(!paints(sideB) && paints(right)){sideB=right;colorB=rgb;orderB=rank;}
            if(paints(sideA) && paints(sideB))break;
        }
    }
    if(singlePaint && (paints(sideA) || paints(sideB))){
        if(!paints(sideA)){colorA=colorB;orderA=orderB;}
        if(!paints(sideB))colorB=colorA;
        emitInk(first,last,sideA,sideB,colorA,colorB,orderA,n,m,ca,cb);
    }
}
"""


def _color_table(styles,codes,palette,groups):
    """Both supports can tint a line, regardless of which brush wins."""
    if not palette or not any(codes):
        styles[1,3]=len(groups)
        return styles
    n=len(codes)
    if n>128 or n*2!=len(styles):return None
    priorities=styles[::2,0]
    row,col=np.indices((n,n),np.int32).reshape(2,-1)
    choice=np.where(priorities[col]<priorities[row],col,row)
    pixels=styles[2*choice+1].copy()
    codes=np.asarray(codes,np.int32)
    for rank,group in enumerate(groups,1):
        ids=np.flatnonzero(priorities[choice]==rank)
        if not len(ids):continue
        rgb=pixels[ids,:3]
        palette.apply(rgb,codes[row[ids]],codes[col[ids]],group[0]['id'])
        pixels[ids,:3]=rgb
    styles[1,0]=n
    compact=np.unique(codes,return_inverse=True)[1].ravel()
    keys=(priorities[choice].astype(np.int64)*128+compact[row])*128+compact[col]
    unique,ranks=np.unique(keys,return_inverse=True)
    pixels[:,3]=ranks.ravel()
    styles[1,3]=len(unique)
    return np.vstack((styles,pixels))


def _paint(context,graph,rows,settings,plan,replay=None):
    """Per-polygon assignment. A seam must not inherit a neighbour's slot."""
    from .motion_preview import _paint_value
    from .selector_capture import Context
    from .selector_bindings import face_membership
    from .map_amount_controls import mix
    from .geometry import _scalar_array,_use_native_attributes,_live_columns
    setup=recipes(context,settings,plan,replay)
    if setup is None:return None
    groups,spec=setup
    layers=1+max(g[0].get('_motion_layer',0) for g in groups)
    routes={}
    from .motion_marks import InkPalette
    palette=InkPalette(plan,context.scene,4)
    tints=[0]
    by_material={}
    selector=Context()
    controls=[(64.,-1.,0.,0.),(0.,0.,0.,0.)]
    vertex_values=[]
    mapped=0
    faces=[]
    base=0
    for oid,obj,ev,pos,indices in rows:
        mesh=ev.data
        if not len(mesh.polygons):return None
        if replay is not None:
            obj=ev.packet.source
        if holdout.viewport_enabled(context) and (ev.packet.holdout if replay is not None else holdout.masked(obj,context.view_layer)):
            faces.append(-1)
            base+=len(pos)
            continue
        slots=ev.packet.materials if replay is not None else tuple(s.material for s in ev.material_slots)
        if len(slots)>512:return None
        names=np.asarray([s.name if s else '' for s in slots]+[''],dtype=str)
        meta=selector.metadata(obj,slots,np.arange(len(names),dtype=np.int32))
        # Priority is resolved twice. A higher self-disabled brush should
        # not claim a pair on the very same mesh.
        assignment=np.zeros((len(names),2,layers),np.int32)
        maps={}
        for priority,(group,brush,width,alpha,amount,self_ok) in enumerate(groups,1):
            whole,match=face_membership(obj.name,names,group,meta)
            if whole:match=np.ones(len(names),bool)
            layer=group.get('_motion_layer',0)
            common=match&(assignment[:,0,layer]==0)
            same=match&(assignment[:,1,layer]==0)&bool(self_ok)
            if not (common.any() or same.any()):continue
            index=len(controls)//2
            if index>=32768:return None
            assignment[common,0,layer]=index
            assignment[same,1,layer]=index
            offset=-1
            rgb=(0.,0.,0.)
            if brush and width>0. and alpha>0.:
                rgb=brush['color'][:3]
                for mapping in (brush['width_map'] if amount else None,brush['alpha_map']):
                    if not mapping:continue
                    pick=mapping['selection']
                    if set(pick)!={'name'}:return None
                    attr=mesh.color_attributes.get(pick['name'])
                    if attr is None and mapping['missing']=='error':return None
                    if attr is not None and (mapping['channel']=='max_rgb' or attr.domain!='POINT' or len(attr.data)!=len(pos)):
                        return None
                w=mix(_paint_value(mesh,brush['width_map'],maps),amount) if amount else 1.
                a=_paint_value(mesh,brush['alpha_map'],maps)
                if isinstance(w,np.ndarray) or isinstance(a,np.ndarray):
                    if mapped+len(pos)>1048576:return None
                    # Values are continuous at the support, independent of
                    # the object's other material slots and their settings.
                    field=np.empty((len(pos),2),np.float32)
                    field[:,0]=w
                    field[:,1]=a
                    vertex_values.append(field)
                    offset=mapped
                    mapped+=len(pos)
                else:
                    width*=w
                    alpha*=a
            controls.extend(((priority,offset,width,alpha),(*rgb,base)))
            tints.append(0)
        if palette:
            # A style may be shared across many material slots. Fork only
            # its tiny descriptor, not the vertex map or the mesh.
            for slot,code in enumerate(palette.slots(meta['materials'])):
                if not code:continue
                for column,index_id in enumerate(assignment[slot].flat):
                    index=int(index_id)
                    key=index,int(code)
                    if key not in by_material:
                        if len(tints)>=128:return None
                        by_material[key]=len(tints)
                        tints.append(int(code))
                        controls.extend(controls[2*index:2*index+2])
                    assignment[slot].flat[column]=by_material[key]
        if layers==1:
            indices=assignment[:,:,0]
        else:
            # Intern complete per-Line choices for each support rather than
            # duplicating the geometry or materializing every surface pair.
            indices=np.empty(assignment.shape[:2],np.int32)
            for k,route in enumerate(assignment.reshape(-1,layers)):
                indices.flat[k]=routes.setdefault(tuple(route),len(routes))
            if len(routes)>32768:return None
        ids=indices[:,0]|(indices[:,1]<<16)
        if spec.get('disabled_materials'):
            ids[np.isin(meta['materials'],spec['disabled_materials'])]=-1
        if np.all(ids==ids[0]):
            faces.append(int(ids[0]))
        else:
            if len(mesh.polygons)>_LIMIT:return None
            token=_live_columns.set(True)
            try:
                slots_col=_scalar_array(mesh,mesh.polygons,'material_index',np.int32,_use_native_attributes(graph))
            finally:
                _live_columns.reset(token)
            fids=ids[np.where((slots_col>=0)&(slots_col<len(slots)),slots_col,len(slots))]
            faces.append(int(fids[0]) if (fids==fids[0]).all() else fids)
        base+=len(pos)
    fields=np.zeros(((mapped+1)&~1 if mapped else 2,2),np.float32)
    if mapped:fields[:mapped]=np.concatenate(vertex_values)
    styles=_color_table(np.asarray(controls,np.float32),tints,palette,groups)
    if styles is None:return None
    if routes:
        columns=np.zeros((len(routes),(layers+3)&~3),np.float32)
        columns[:,:layers]=list(routes)
        styles[1,1:3]=len(styles),layers
        styles=np.vstack((styles,columns.reshape(-1,4)))
    if not np.isfinite(styles).all() or not np.isfinite(fields).all():return None
    return faces,styles,fields,spec['policy']=='priority_least_absolute_facing.v1'


def _assign(rows,owners,triangles):
    from .geometry import _packed_copy
    from .motion_marks import _rna
    start=0
    for (_,_,ev,pos,indices),owner in zip(rows,owners,strict=True):
        out=triangles[start:start+len(indices),3]
        start+=len(indices)
        if isinstance(owner,int):
            out[:]=owner
            continue
        mesh=ev.data
        mapping=getattr(mesh,'loop_triangle_polygons',None)
        faces=_packed_copy(mapping,'value',1,np.int32) if mapping is not None else None
        if faces is None:faces=_rna(mesh.loop_triangles,'polygon_index',1,np.int32)
        if len(faces)!=len(out) or faces.min()<0 or faces.max()>=len(owner):return False
        np.take(owner,faces,out=out,mode='clip')
    return start==len(triangles)
