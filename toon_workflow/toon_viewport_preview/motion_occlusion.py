# SPDX-License-Identifier: GPL-3.0-or-later
"""Bounded local-space visibility for nearly coincident silhouettes.

Normal depth testing handles distant and foreign occluders. At subpixel gaps
the nearest texel can belong to either fold of one object. Confirm a shallow
occlusion on the actual camera ray using the current pose and tessellation.
"""
import numpy as np


def fan_rows(triangles, vertex_count, packed, pairs):
    """Compare real face windings on an edge with more than two supports.

    Each pair of projections must have one front and one back face. In
    addition to the 21-bit vertex index encode a junction tag in bit 21,
    and flip the second half-plane in bit 22 for equal edge directions.
    Never promote a single open edge, a duplicated face or masked material.
    """
    starts=pairs[:-1] & pairs[1:]
    if not starts.any():return None
    starts[1:] &= ~pairs[:-2]
    runs=np.flatnonzero(starts)
    if len(runs)>4096:return None
    keys=packed[runs]>>21
    mask=(1<<21)-1
    marked=np.zeros(vertex_count,bool)
    marked[keys>>21]=True
    marked[keys&mask]=True
    a,b,c=(marked[triangles[:,i]] for i in range(3))
    tri=triangles[(a&b)|((a|b)&c)]
    if len(tri)>65536:return None
    oriented={}
    for i in range(3):
        a,b=tri[:,i],tri[:,(i+1)%3]
        values=(np.minimum(a,b).astype(np.int64)<<21)|np.maximum(a,b)
        # The edge table and its selected runs are both in ascending
        # order. Clip the lower bound only for gathering. The last key
        # cannot compare equal to a value beyond the upper end.
        if keys.size and keys.dtype==values.dtype==np.int64 and (keys[1:]>=keys[:-1]).all():
            where=np.searchsorted(keys,values)
            select=np.flatnonzero(np.take(keys,where,mode='clip')==values)
        else:
            select=np.flatnonzero(np.isin(values,keys,kind='sort'))
        for j in select:
            oriented.setdefault(int(values[j]),[]).append((int(tri[j,(i+2)%3]),bool(a[j]<b[j])))
    rows=[]
    for key,fan in oriented.items():
        if not 3<=len(fan)<=8 or len(set(i for i,_ in fan))!=len(fan):continue
        fan.sort()
        u,v=key>>21,key&mask
        # An adjacent chain of comparisons suffices for a mixed facing set.
        for (x,forward),(y,other) in zip(fan,fan[1:]):
            flags=(1<<21)|((1<<22) if forward==other else 0)
            rows.append((u,v,x|flags,y))
    if not rows or len(rows)>8192:return None
    return np.asarray(rows,np.float32)


_HEAD = """
vec4 boundsAt(int i){return imageLoad(localTree,ivec2(i&1023,i>>10));}
void storeBound(int i,vec4 v){imageStore(localTree,ivec2(i&1023,i>>10),v);}
"""
_LEAVES = """
vec3 sampleRow(sampler2D tex,int row){
    return texelFetch(tex,ivec2(row&2047,row>>11),0).xyz;
}
void main(){
    int i=int(gl_GlobalInvocationID.x);
    if(i>=params.x)return;
    // Odd tree depths first fetch a four-slot group starting at zero.
    // Its unused virtual slot must be defined even though its bit is masked.
    if(i==0){storeBound(0,vec4(0.));storeBound(1,vec4(0.));}
    vec3 lo=vec3(3.e37),hi=-lo;
    int first=i*4, last=min(first+4,params.y);
    for(int j=first;j<last;++j){
        ivec3 ids=ivec3(sampleRow(faces,j));
        vec3 p=sampleRow(points,ids.x),q=sampleRow(points,ids.y),r=sampleRow(points,ids.z);
        lo=min(lo,min(p,min(q,r)));
        hi=max(hi,max(p,max(q,r)));
    }
    int dst=2*(params.x+i);
    storeBound(dst,vec4(lo,float(first)));
    storeBound(dst+1,vec4(hi,float(last)));
}
"""
_PARENTS = """
void main(){
    int i=int(gl_GlobalInvocationID.x);
    if(i>=params.x)return;
    int dst=2*(params.x+i), child=2*dst;
    storeBound(dst,min(boundsAt(child),boundsAt(child+2)));
    storeBound(dst+1,max(boundsAt(child+1),boundsAt(child+3)));
}
"""


def _program(leaf):
    import gpu
    info=gpu.types.GPUShaderCreateInfo()
    info.local_group_size(128)
    info.push_constant('IVEC2','params')
    if leaf:
        info.sampler(0,'FLOAT_2D','faces')
        info.sampler(1,'FLOAT_2D','points')
    info.image(0,'RGBA32F','FLOAT_2D','localTree',qualifiers={'READ','WRITE'})
    info.compute_source(_HEAD+(_LEAVES if leaf else _PARENTS))
    return gpu.shader.create_from_info(info)


class LocalTrees:
    """One refittable tree per live object. Do not accumulate poses."""
    def __init__(self):
        self.rows={}
        self.kernels=None
        self.version=None
        self.bytes=0
        self.pack_kernel=self.atlas=self.atlas_key=None
        self.atlas_error=None

    def pack(self,assets,worlds):
        """Index the already ordered local data by surface ordinal.

        Marks and triangle cuts are submitted as one world-space batch.
        This adds no per-view uploads or per-owner draws. Keep one image
        per view, including the inverse transforms at the current pose.
        """
        if not worlds or not self.rows or self.atlas_error is not None:
            self.atlas=self.atlas_key=None
            return
        # Visibility order and transforms can change without retessellation.
        key=(self.version,tuple((ptr,num,tuple(map(tuple,matrix)))
             for ptr,(num,matrix) in worlds.items() if ptr in self.rows))
        if self.atlas_key==key:return
        import gpu
        try:
            count=1024
            batches=[]
            for ptr,record in self.rows.items():
                if ptr not in worlds:continue
                ordinal,world=worlds[ptr]
                if not 0<ordinal<=128:continue
                try:inv=world.inverted()
                except ValueError:continue
                if not np.isfinite(np.asarray(inv)).all():continue
                # Carry the original object origin, not a rounded inverse
                # translation. Subtract positions before applying scale.
                inv.translation=world.translation
                tri,_,_,faces,tree=record
                pos,points=assets[ptr][3:5]
                params=count,tree.height*1024,len(tri),len(pos)
                count=sum(params)
                batches.append((ordinal,inv,params,tree,faces,points))
            if not batches or count>2*1024**2:
                self.atlas=self.atlas_key=None
                return
            if self.pack_kernel is None:
                self.pack_kernel=_atlas_kernel()
            height=(count+1023)//1024
            if self.atlas is None or self.atlas.height!=height:
                self.atlas=None
                self.atlas=gpu.types.GPUTexture((1024,height),format='RGBA32F')
            shader=self.pack_kernel
            shader.bind()
            shader.image('packedTree',self.atlas)
            for index,(ordinal,inv,params,tree,faces,points) in enumerate(batches):
                shader.uniform_sampler('treeImage',tree)
                shader.uniform_sampler('faces',faces)
                shader.uniform_sampler('points',points)
                shader.uniform_int('layoutInfo',params)
                shader.uniform_float('inverseWorld',inv)
                if not index:
                    shader.uniform_int('objectNumber',(0,))
                    gpu.compute.dispatch(shader,8,1,1)
                shader.uniform_int('objectNumber',(ordinal,))
                gpu.compute.dispatch(shader,(sum(params[1:])+127)//128,1,1)
            self.atlas_key=key
        except (AttributeError,RuntimeError,MemoryError,TypeError,ValueError,OverflowError) as exc:
            self.atlas=self.atlas_key=None
            self.atlas_error=str(exc)
            import warnings
            warnings.warn('Combined visibility fallback: '+str(exc),RuntimeWarning)

    def prepare(self, assets, version, orders=None):
        if version==self.version:return
        import gpu
        from .motion_contact import _order
        from .motion_preview import _image
        if not (gpu.capabilities.compute_shader_support_get() and
                gpu.capabilities.shader_image_load_store_support_get()):
            self.rows={}
            return
        active={}
        used=0
        for ptr,(tri,_,count,pos,coords,field,_,_) in assets.items():
            n=len(tri)
            if not count or field is None or not n:continue
            # Four faces per leaf, two RGBA32F texels per node.
            leaves=max(256,1<<(((n+3)//4)-1).bit_length())
            amount=64*leaves+16*((n+2047)&~2047)+4*((n+3)&~3)
            if used+amount>32*1024**2 or len(active)>=32:continue
            used+=amount
            old=self.rows.get(ptr)
            if old is not None and old[0] is tri and old[1] is pos:
                active[ptr]=old
                continue
            if self.kernels is None:self.kernels=_program(True),_program(False)
            leaf,reduce=self.kernels
            # A permutation orders leaves only. The actual indices and bounds
            # are updated even if the number of triangles stays unchanged.
            same=old is not None and len(old[0])==n
            stable=same and (old[0] is tri or np.array_equal(old[0],tri))
            # A new diagonal on a few quads is common during animation. A
            # newly permuted mesh needs a fresh spatial order even when its
            # face count did not change. A broad tree can exhaust traversal.
            ordered=stable or (same and np.count_nonzero(old[0][:,0]!=tri[:,0])<=n//32)
            # A cached permutation does not validate the new positions.
            # Discard only this object's acceleration data for the bad pose.
            if ordered and not (pos.min()>=-1.e30 and pos.max()<=1.e30):
                used-=amount
                continue
            job=orders.get(ptr) if orders and not ordered else None
            if job and job[0] is pos and job[1] is tri and not job[2].cancelled():
                order=job[2].result()
            else:
                order=old[2] if ordered else _order(pos,tri,local=True)
            if order is None:
                used-=amount
                continue
            if stable:
                table=old[3]
            elif (n>=8192 and tri.flags.c_contiguous and order.dtype==np.int32
                  and order[:n].min()>=0 and order[:n].max()<n):
                table=_image(np.take(tri,order[:n],axis=0,mode='clip'))
            else:
                table=_image(tri[order[:n]])
            tree=old[4] if same else gpu.types.GPUTexture((1024,leaves//256),format='RGBA32F')
            leaf.bind()
            leaf.uniform_sampler('faces',table)
            leaf.uniform_sampler('points',coords)
            leaf.uniform_int('params',(leaves,n))
            leaf.image('localTree',tree)
            gpu.compute.dispatch(leaf,(leaves+127)//128,1,1)
            reduce.bind()
            reduce.image('localTree',tree)
            size=leaves
            while size>1:
                size//=2
                reduce.uniform_int('params',(size,n))
                gpu.compute.dispatch(reduce,(size+127)//128,1,1)
            active[ptr]=tri,pos,order,table,tree
        self.rows,self.version,self.bytes=active,version,used


def _atlas_kernel():
    import gpu
    info=gpu.types.GPUShaderCreateInfo()
    info.local_group_size(128)
    info.push_constant('IVEC4','layoutInfo')
    info.push_constant('MAT4','inverseWorld')
    info.push_constant('INT','objectNumber')
    info.sampler(0,'FLOAT_2D','treeImage')
    info.sampler(1,'FLOAT_2D','faces')
    info.sampler(2,'FLOAT_2D','points')
    info.image(0,'RGBA32F','FLOAT_2D','packedTree',qualifiers={'WRITE'})
    info.compute_source("""
        vec4 fetchEntry(sampler2D imageIn,int i){
            return texelFetch(imageIn,ivec2(i&2047,i>>11),0);
        }
        void main(){
            int i=int(gl_GlobalInvocationID.x);
            if(objectNumber==0){
                imageStore(packedTree,ivec2(i,0),vec4(0.));
                return;
            }
            int b=layoutInfo.x,t=layoutInfo.y,n=layoutInfo.z;
            if(i==0){
                int p=objectNumber*4;
                imageStore(packedTree,ivec2(p,0),vec4(b,t/4,b+t,b+t+n));
                mat4 tr=transpose(inverseWorld);
                for(int k=0;k<3;++k)imageStore(packedTree,ivec2(p+k+1,0),tr[k]);
            }
            if(i>=t+n+layoutInfo.w)return;
            vec4 v;
            if(i<t)v=texelFetch(treeImage,ivec2(i&1023,i>>10),0);
            else if(i<t+n)v=fetchEntry(faces,i-t);
            else v=fetchEntry(points,i-t-n);
            imageStore(packedTree,ivec2((b+i)&1023,(b+i)>>10),v);
        }
    """)
    return gpu.shader.create_from_info(info)


DEPTH_BREAK = """
// A long local ray is only useful near a depth discontinuity. Do not
// infer a clear path from an adjacent foreground object's different ID.
bool depthBreak(ivec2 p,ivec2 dims,vec4 hit,float foot){
    for(int k=0;k<4;++k){
        ivec2 delta=k==0?ivec2(1,0):k==1?ivec2(-1,0):k==2?ivec2(0,1):ivec2(0,-1);
        ivec2 q=clamp(p+delta,ivec2(0),dims-1);
        vec4 tap=texelFetch(surfaces,q,0);
        if((abs(tap.x)==abs(hit.x) || (tap.x==0. && tap.y==0.)) &&
           abs(tap.y-hit.y)>4.*foot)return true;
    }
    return false;
}
"""


_RAY_BOX = """
#ifndef TOON_LOCAL_RAY_BOX
#define TOON_LOCAL_RAY_BOX
// Intersect the three depth intervals rather than just overlapping two
// bounding boxes. At a grazing angle the latter can visit an entire lock
// of hair, exhausting a bounded walk before it reaches the actual ray.
vec3 invDirection(vec3 d){
    vec3 r=1./max(abs(d),vec3(1.e-24));
    return mix(r,-r,lessThan(d,vec3(0.)));
}
bool crossesBox(vec3 p,vec3 inv,vec3 pad,float reach,vec3 lo,vec3 hi){
    vec3 a=((lo-p)-pad)*inv,b=((hi-p)+pad)*inv;
    vec3 low=min(a,b),high=max(a,b);
    return max(max(low.x,low.y),max(low.z,0.))<=
           min(min(high.x,high.y),min(high.z,reach));
}
#endif
"""


WORLD_FRAGMENT = _RAY_BOX+"""
vec4 packedAt(int key){
    return texelFetch(nearTree,ivec2(key&1023,key>>10),0);
}
// A disjoint surface can never be overruled by these local tests. Return
// unknown for absent poses, degenerate views or exhausted traversal.
int verifySurface(int id,vec3 start,vec3 anchor,vec3 dir,float eps,float reach){
    if(id<1 || id>128)return -1;
    int header=id*4;
    ivec4 offsets=ivec4(packedAt(header));
    if(offsets.y==0)return -1;
    vec4 wx=packedAt(header+1),wy=packedAt(header+2),wz=packedAt(header+3);
    vec3 v=start+(anchor-vec3(wx.w,wy.w,wz.w));
    vec3 p=vec3(dot(wx.xyz,v),dot(wy.xyz,v),dot(wz.xyz,v));
    vec3 d=vec3(dot(wx.xyz,dir),dot(wy.xyz,dir),dot(wz.xyz,dir));
    vec3 inv=invDirection(d);
    vec3 pad=abs(p)*3.e-7+abs(d)*eps+vec3(1.e-18);
    // Fetch both siblings before branching. At most one deferred right
    // subtree per level, encoded in a register. The 32 MiB per-view cap
    // keeps every tree below 20 levels. Sibling leaves are contiguous.
    int node=1;
    uint pending=0u;
    for(int pairNo=0;pairNo<128;++pairNo){
        int index=offsets.x+node*4;
        vec4 a0=packedAt(index),a1=packedAt(index+1);
        vec4 b0=packedAt(index+2),b1=packedAt(index+3);
        bool left=a0.w<a1.w && crossesBox(p,inv,pad,reach,a0.xyz,a1.xyz);
        bool right=b0.w<b1.w && crossesBox(p,inv,pad,reach,b0.xyz,b1.xyz);
        if(left || right){
            if(node*2<offsets.y){
                pending=(pending<<1)|uint(left && right);
                node=node*2+int(!left);
                continue;
            }
            int last=int(right?b1.w:a1.w);
            for(int j=int(left?a0.w:b0.w);j<last;++j){
                ivec3 ids=ivec3(packedAt(offsets.z+j).xyz)+ivec3(offsets.w);
                vec3 a=packedAt(ids.x).xyz;
                vec3 ab=packedAt(ids.y).xyz-a,ac=packedAt(ids.z).xyz-a;
                vec3 h=cross(d,ac);
                float det=dot(ab,h);
                if(abs(det)<1.e-25)continue;
                vec3 s=p-a,q=cross(s,ab);
                vec3 bary=vec3(dot(s,h),dot(d,q),dot(ac,q))/det;
                if(min(bary.x,bary.y)>=0. && bary.x+bary.y<=1. &&
                   bary.z>eps && bary.z<=reach)return 1;
            }
        }
        if(pending==0u)return 0;
        int skip=findLSB(pending);
        node=(node>>skip)+1;
        pending=(pending>>skip)^1u;
    }
    return -1;
}
// A positive result is a real obstruction. Zero requires every requested
// support to be present and completely traversed. Unknown never revives ink.
int centerContact(ivec2 ids,vec3 start,vec3 anchor,mat4 camera,vec3 eye,
                  vec2 uv,float z,float foot,float gap){
    mat4 tr=transpose(camera);
    vec3 d=cross(tr[0].xyz-uv.x*tr[3].xyz,tr[1].xyz-uv.y*tr[3].xyz);
    float depthRate=-dot(d,eye);
    if(abs(depthRate)<1.e-25)return -1;
    d/=depthRate;
    float eps=max(max(8.e-7,abs(z)*1.2e-6),foot*.00625);
    float reach=max(max(4.*foot,12.*eps),gap+foot);
    // Do not count geometry clipped off by the near plane.
    vec4 plane=tr[3]+tr[2];
    float slope=dot(plane.xyz,d);
    if(slope<0.)reach=min(reach,-dot(plane,vec4(start,1.))/slope);
    if(reach<=eps)return -1;
    int a=verifySurface(ids.x,start,anchor,d,eps,reach);
    if(a==1 || ids.y==ids.x)return a;
    int b=verifySurface(ids.y,start,anchor,d,eps,reach);
    return b==1?1:min(a,b);
}
"""


FRAGMENT = _RAY_BOX+"""
vec3 sampleLocal(sampler2D tex,int i){
    // Both local tables use motion_preview._image, including a short
    // single row. Avoid an integer division on every triangle corner.
    return texelFetch(tex,ivec2(i&2047,i>>11),0).xyz;
}
bool segmentBlocked(vec3 origin,vec3 dir,float low,float high,ivec2 edge,ivec3 ids){
    // The two incident faces intersect their own line by construction. A
    // face sharing a single endpoint can be a genuine blocker elsewhere.
    if(any(equal(ids,ivec3(edge.x))) && any(equal(ids,ivec3(edge.y))))return false;
    vec3 a=sampleLocal(locations,ids.x);
    vec3 ab=sampleLocal(locations,ids.y)-a,ac=sampleLocal(locations,ids.z)-a;
    vec3 p=cross(dir,ac);
    float det=dot(ab,p);
    if(abs(det)<1.e-25)return false;
    vec3 s=origin-a, q=cross(s,ab);
    vec3 hit=vec3(dot(s,p),dot(dir,q),dot(ac,q))/det;
    if(min(hit.x,hit.y)<0. || hit.x+hit.y>1. || hit.z<=low || hit.z>high)return false;
    vec4 clip=mvp*vec4(origin+hit.z*dir,1.);
    return clip.w>=abs(clip.z);
}
int localBlock(vec2 center,float t,float z){
    // Derive the local ray from the two screen planes. Normalize by eye
    // depth, preserving orthographic views and non-uniform object scales.
    mat4 tr=transpose(mvp);
    vec2 uv=center*2./dimensions.xy-1.;
    vec3 dir=cross(tr[0].xyz-uv.x*tr[3].xyz,tr[1].xyz-uv.y*tr[3].xyz);
    float depthRate=-dot(dir,eyeDepth.xyz);
    if(abs(depthRate)<1.e-25)return -1;
    dir/=depthRate;
    vec3 start=mix(localA.xyz,localB.xyz,t);
    float eps=max(4.e-7,abs(z)*3.e-7);
    // A texel on a grazing surface can be many footprints behind the
    // actual blocker. Only an empty walk up to the camera clipping plane
    // may override depth. Pick the decreasing clip half-space for either
    // depth convention. The per-triangle clip test stays authoritative.
    vec4 plane=tr[3]+(dot(tr[2].xyz,dir)>0. ? -tr[2] : tr[2]);
    float slope=-dot(plane.xyz,dir);
    float hi=slope>1.e-25 ? dot(plane,vec4(start,1.))/slope+eps : 1.e28;
    if(hi<=eps)return -1;
    vec3 inv=invDirection(dir);
    vec3 pad=abs(start)*3.e-7+abs(dir)*eps+vec3(1.e-18);
    ivec2 edge=ivec2(localA.w,localB.w);
    int leaves=textureSize(nearTree,0).y*256;
    // A virtual root handles an odd number of levels. Its two valid
    // slots are exactly nodes 2 and 3, the children of the real root.
    int node=1-(findLSB(leaves)&1);
    // Each level defers up to three siblings in one four-bit mask.
    // The 32 MiB cap limits binary depth to 18. No mask is pushed for
    // the terminal four leaves, so eight nibbles suffice.
    uint pending=0u;
    for(int groupNo=0;groupNo<128;++groupNo){
        int pos=node*8;
        ivec2 coord=ivec2(pos&1023,pos>>10);
        vec4 a0=texelFetch(nearTree,coord,0);
        vec4 a1=texelFetch(nearTree,coord+ivec2(1,0),0);
        vec4 b0=texelFetch(nearTree,coord+ivec2(2,0),0);
        vec4 b1=texelFetch(nearTree,coord+ivec2(3,0),0);
        vec4 c0=texelFetch(nearTree,coord+ivec2(4,0),0);
        vec4 c1=texelFetch(nearTree,coord+ivec2(5,0),0);
        vec4 d0=texelFetch(nearTree,coord+ivec2(6,0),0);
        vec4 d1=texelFetch(nearTree,coord+ivec2(7,0),0);
        uint hits=uint(a0.w<a1.w && crossesBox(start,inv,pad,hi,a0.xyz,a1.xyz))|
                 (uint(b0.w<b1.w && crossesBox(start,inv,pad,hi,b0.xyz,b1.xyz))<<1)|
                 (uint(c0.w<c1.w && crossesBox(start,inv,pad,hi,c0.xyz,c1.xyz))<<2)|
                 (uint(d0.w<d1.w && crossesBox(start,inv,pad,hi,d0.xyz,d1.xyz))<<3);
        if(node==0)hits&=12u;
        if(hits!=0u){
            if(node*4<leaves){
                pending=(pending<<4)|(hits&(hits-1u));
                node=node*4+findLSB(hits);
                continue;
            }
            // Leaf intervals are consecutive. Test the small intervening
            // range too, removing a divergent branch from the inner loop.
            int first=int(a0.w)+findLSB(hits)*4;
            int last=min(int(a0.w)+(findMSB(hits)+1)*4,int(d1.w));
            for(int j=first;j<last;j++){
                ivec3 ids=ivec3(sampleLocal(nearFaces,j));
                if(segmentBlocked(start,dir,eps,hi,edge,ids))return 1;
            }
        }
        if(pending==0u)return 0;
        int skip=findLSB(pending)&~3;
        pending>>=skip;
        node=((node>>((skip>>1)+2))<<2)+findLSB(pending);
        pending&=pending-1u;
    }
    // Exhaustion is not a clear ray. Keep the existing depth decision.
    return -1;
}
"""
