# SPDX-License-Identifier: GPL-3.0-or-later
"""Balanced world-triangle BVH for direct line-center visibility queries.

Median splits bound traversal depth. This is a float32 preview query, not the
historical exact-rational visibility contract. No external code is copied.
"""
import numpy as np


def build_bvh(meshes, leaf_size=8):
    job=build_bvh_steps(meshes,leaf_size)
    while True:
        try:next(job)
        except StopIteration as done:return done.value

def build_bvh_steps(meshes, leaf_size=8, *, refit_cache=None):
    if refit_cache is not None and sum(len(mesh.triangles) for mesh in meshes) >= 4096:
        return (yield from refit_cache.build_steps(meshes, leaf_size, _build_median_steps))
    return (yield from _build_median_steps(meshes, leaf_size))


def _build_median_steps(meshes, leaf_size=8, publish_layout=None):
    """Build the same median tree, batching equal-size partitions by level.

    Child-node indices and primitive ranges follow depth-first layout so the
    existing GPU traversal and its priority rules get the original tables.
    """
    if leaf_size < 1:
        raise ValueError('Visibility BVH leaf size must be positive')
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def subtree_size(count):
        if count <= leaf_size:
            return 1
        half = count // 2
        return 1 + subtree_size(half) + subtree_size(count - half)

    count = sum(len(mesh.triangles) for mesh in meshes)
    if not count:
        return np.empty((0, 4), np.float32), np.empty((0, 4), np.float32)
    if (count - 1).bit_length() - (leaf_size.bit_length() - 1) >= 31:
        raise ValueError('Visibility BVH exceeds traversal stack')
    vertices = np.empty((count, 3, 3), np.float32)
    tags = np.empty(count, np.int32)
    first = 0
    for number, mesh in enumerate(meshes, 1):
        end = first + len(mesh.triangles)
        vertices[first:end] = mesh.vertices[mesh.triangles]
        tags[first:end] = np.arange(len(mesh.triangles), dtype=np.int32) + mesh.face_offset
        first = end
        yield dict(stage='visibility-input', meshes_done=number)
    low = vertices.min(axis=1)
    high = vertices.max(axis=1)
    centers = np.ascontiguousarray(((low + high) * .5).T)
    nodes = np.empty((subtree_size(count), 2, 4), np.float32)
    order = np.arange(count, dtype=np.int32)
    # Each group shares a span length. Splits operate on disjoint in-place
    # spans, independent of the order in which the groups are visited.
    pending = [(count, np.array([0], np.intp), np.array([0], np.intp))]
    parents = []
    visits = 0
    while pending:
        length, starts, node_ids = pending.pop()
        half = length // 2
        left = node_ids + 1
        if length > leaf_size:
            right = left + subtree_size(half)
            if length == 2 * half:
                pending.append((half, np.concatenate((starts, starts + half)),
                                np.concatenate((left, right))))
            else:
                pending.append((half, starts, left))
                pending.append((length - half, starts + half, right))
        stride = max(1, 65536 // length)
        offsets = np.arange(length, dtype=np.intp)
        for first_row in range(0, len(starts), stride):
            chunk = slice(first_row, first_row + stride)
            rows = node_ids[chunk]
            columns = starts[chunk, None] + offsets
            ids = order[columns]
            if length <= leaf_size:
                nodes[rows, 0, :3] = low[ids].min(axis=1)
                nodes[rows, 1, :3] = high[ids].max(axis=1)
                nodes[rows, 0, 3] = starts[chunk]
                nodes[rows, 1, 3] = -length
            else:
                spans = np.empty((len(rows), 3), np.float32)
                for axis in range(3):
                    spans[:, axis] = np.ptp(centers[axis][ids], axis=1)
                axes = spans.argmax(axis=1)
                coord = centers[axes[:, None], ids]
                ranked = np.argpartition(coord, half, axis=1)
                order[columns] = np.take_along_axis(ids, ranked, axis=1)
                nodes[rows, 0, 3] = left[chunk]
                nodes[rows, 1, 3] = right[chunk]
                parents.append((rows, left[chunk], right[chunk]))
            visits += len(rows)
            yield dict(stage='visibility-tree', nodes=visits)
    # Every child covers exactly the original partition, including triangles
    # outside the view. Refit its parent once from the two child bounds.
    del low, high, centers
    for rows, left_rows, right_rows in reversed(parents):
        nodes[rows, 0, :3] = np.minimum(nodes[left_rows, 0, :3], nodes[right_rows, 0, :3])
        nodes[rows, 1, :3] = np.maximum(nodes[left_rows, 1, :3], nodes[right_rows, 1, :3])
    packed = np.ones((count, 3, 4), np.float32)
    for start in range(0, count, 65536):
        block = slice(start, start + 65536)
        ids = order[block]
        packed[block, :, :3] = vertices[ids]
        packed[block, 0, 3] = tags[ids]
        yield dict(stage='visibility-pack', triangles=min(start + 65536, count))
    if publish_layout is not None:
        publish_layout(order, nodes)
    return nodes.reshape((-1, 4)), packed.reshape((-1, 4))


GLSL = '''
vec4 tableValue(sampler2D tableImage,int index){
    int width=textureSize(tableImage,0).x;
    return texelFetch(tableImage,ivec2(index%width,index/width),0);
}
bool boxHit(vec3 origin,vec3 direction,vec3 lo,vec3 hi,float limit){
    float enter=0.0;float leave=limit;
    for(int axis=0;axis<3;axis++){
        if(abs(direction[axis])<1e-20){
            if(origin[axis]<lo[axis] || origin[axis]>hi[axis])return false;
        }else{
            float a=(lo[axis]-origin[axis])/direction[axis];
            float b=(hi[axis]-origin[axis])/direction[axis];
            enter=max(enter,min(a,b));leave=min(leave,max(a,b));
            #ifdef TOON_VIEWPORT_JOINT
            // Outward slab tolerance only. Intersections still need an
            // exact edge test and t strictly inside the segment.
            if(enter-leave>4.768372e-7*max(abs(enter),abs(leave)))return false;
            #else
            if(enter>leave)return false;
            #endif
        }
    }
    return true;
}
#ifdef TOON_VIEWPORT_JOINT
// Ray-space edge functions (Woop, Benthin and Wald, 2013). Evaluate a
// shared vertex from its original coordinates on both faces. Rebuilding a
// vertex from an edge relative to a different base loses this property.
vec3 axialOrder(vec3 v, int axis) {
    return axis==0 ? v.yzx : (axis==1 ? v.zxy : v);
}
float edgeSide(vec2 a, vec2 b) {
    // Both windings must use the same products in opposite order. Do not
    // let the driver contract only one product into a multiply-add.
    precise float leftProduct=a.x*b.y;
    precise float rightProduct=a.y*b.x;
    precise float side=leftProduct-rightProduct;
    return side;
}
#endif
int lineState(vec2 center,vec3 point,vec2 support){
    if(nodeCount==0)return 1;
    vec2 ndc=center/size*2.0-1.0;
    vec4 nearH=inverseMvp*vec4(ndc,-1.0,1.0);
    vec3 nearPoint=nearH.xyz/nearH.w;
    vec3 direction=rayCamera.w>0.0?normalize(point-rayCamera.xyz):rayForward.xyz;
    vec3 lo=tableValue(bvhNodes,0).xyz;
    vec3 hi=tableValue(bvhNodes,1).xyz;
    // Anchor the ray at the source, then move only to the geometry front.
    // A distant orthographic clip plane must not magnify query error/bias.
    float travel=dot(point-(lo+hi)*0.5,direction)+dot(abs(direction),(hi-lo)*0.5);
    if(travel<0.0)return 1;
    float margin=1e-5*max(1.0,length(hi-lo));
    float distance=min(dot(point-nearPoint,direction),travel+margin);
    vec3 origin=point-direction*distance;
    // Small world-space rounding envelope, independent of triangle slope.
    float limit=distance-1e-6*max(1.0,length(point-origin));
#ifdef TOON_VIEWPORT_JOINT
    vec3 av=abs(direction);
    int dominant=av.x>av.y ? (av.x>av.z ? 0 : 2) : (av.y>av.z ? 1 : 2);
    vec3 dir= axialOrder(direction,dominant);
    vec2 skew=dir.xy/dir.z;
#endif
    bool blocked=false;
    int stack[32];int count=1;stack[0]=0;
    while(count>0){
        int node=stack[--count];
        vec4 lo=tableValue(bvhNodes,node*2);
        vec4 hi=tableValue(bvhNodes,node*2+1);
        if(!boxHit(origin,direction,lo.xyz,hi.xyz,limit))continue;
        if(hi.w>=0.0){
            stack[count++]=int(lo.w);stack[count++]=int(hi.w);
        }else{
            int start=int(lo.w);int end=start-int(hi.w);
            for(int triangle=start;triangle<end;triangle++){
                vec4 first=tableValue(triangleWorld,triangle*3);
                if(first.w==support.x || first.w==support.y)continue;
                vec3 a=first.xyz;
                vec3 e1=tableValue(triangleWorld,triangle*3+1).xyz-a;
                vec3 e2=tableValue(triangleWorld,triangle*3+2).xyz-a;
#ifdef TOON_VIEWPORT_JOINT
                vec3 x0=axialOrder(a-origin,dominant);
                vec3 x1=axialOrder(tableValue(triangleWorld,triangle*3+1).xyz-origin,dominant);
                vec3 x2=axialOrder(tableValue(triangleWorld,triangle*3+2).xyz-origin,dominant);
                precise vec2 v0=x0.xy-skew*x0.z;
                precise vec2 v1=x1.xy-skew*x1.z;
                precise vec2 v2=x2.xy-skew*x2.z;
                float e0w=edgeSide(v1,v2);
                float e1w=edgeSide(v2,v0);
                float e2w=edgeSide(v0,v1);
                if(min(min(e0w,e1w),e2w)<0.0 && max(max(e0w,e1w),e2w)>0.0)continue;
                float det=(e0w+e1w+e2w)*dir.z;
                if(abs(det)<1e-20)continue;
                float t=(e0w*x0.z+e1w*x1.z+e2w*x2.z)/det;
#else
                vec3 p=cross(direction,e2);float det=dot(e1,p);
                if(abs(det)<1e-20)continue;
                vec3 offset=origin-a;float u=dot(offset,p)/det;
                if(u<0.0 || u>1.0)continue;
                vec3 q=cross(offset,e1);float v=dot(direction,q)/det;
                if(v<0.0 || u+v>1.0)continue;
                float t=dot(e2,q)/det;
#endif
                if(t>=0.0 && t<limit){
                    // Without a policy table every accepted hit is an ordinary occluder.
                    if(alphaPolicy<0.0)return 0;
#ifdef TOON_VIEWPORT_JOINT
                    int policyId=int(alphaPolicy)+int(first.w);
                    vec4 packedPolicy=tableValue(lineFunctionPolicies,policyId>>5);
                    int flags=int(packedPolicy[(policyId>>3)&3])>>((policyId&7)*2);
                    vec2 policy=vec2(float(flags&1),float((flags>>1)&1));
#else
                    vec4 policy=tableValue(lineFunctionPolicies,int(alphaPolicy)+int(first.w));
#endif
                    if(policy.y>0.5)return 2;
                    if(policy.x<0.5)blocked=true;
                }
            }
        }
    }
    return blocked?0:1;
}
'''
