# SPDX-License-Identifier: GPL-3.0-or-later
"""Material-aware occlusion for the viewport's hidden stroke channel."""
import numpy as np


MASK_TEST = """
// This image is at the output resolution, not the (often supersampled)
// primary depth resolution. Nearby opaque skin can be almost tangent to
// the hidden line. Compare at the centre of the stroke, not the texel.
bool maskBlocks(vec2 center,float z,float pixelSize,bool persp,float bias){
    ivec2 dims=textureSize(blockers,0),p=clamp(ivec2(floor(center)),ivec2(0),dims-1);
    float depth=texelFetch(blockers,p,0).r;
    if(depth==0.)return false;
    bool raw=z>depth+bias;
    if(abs(z-depth)>8.*pixelSize || any(lessThan(p,ivec2(1))) ||
       any(greaterThanEqual(p,dims-1)))return raw;
    vec4 taps=vec4(texelFetch(blockers,p-ivec2(1,0),0).r,
                   texelFetch(blockers,p-ivec2(0,1),0).r,
                   texelFetch(blockers,p+ivec2(1,0),0).r,
                   texelFetch(blockers,p+ivec2(0,1),0).r);
    // Only fit a local plane when both sides agree. Never extrapolate
    // through the background, the edge of a mask, or a depth step.
    if(any(equal(taps,vec4(0.))) || any(greaterThan(abs(taps-depth),vec4(8.*pixelSize))))return raw;
    vec4 delta=taps-depth;
    if(persp)delta*=depth/taps;
    float eps=max(1.e-6,abs(z)*2.e-6);
    vec2 bend=abs(delta.xy+delta.zw);
    if(any(greaterThan(bend,vec2(max(4.*eps,.18*pixelSize)))))return raw;
    vec2 f=center-(vec2(p)+.5);
    float change=dot(f,.5*(delta.zw-delta.xy));
    float plane=persp ? depth/(1.-change/depth) : depth+change;
    return z>plane+max(eps,.25*dot(abs(f),bend));
}
"""


def _rules(ext, groups):
    """Only merge groups with the same blocker policy.

    A nearest object ID alone cannot tell whether another, masked surface
    lies between an allowed foreground (e.g. bangs) and the line. Preserve
    the authored ownership. Complex multi-policy cases wait for refinement.
    """
    from .selector_bindings import key
    if not ext:
        return frozenset()
    if any(row['enabled'] for row in ext.get('masks', ())):
        return None
    blocked = set()
    for row in ext.get('containers', ()):
        if row['draw_hidden_lines'] or row['draw_hidden_lines_of_targets']:
            return None
        if not row['mask_hidden_lines_of_targets']:
            continue
        materials = {key(ref) for ref in row['mask_materials']}
        objects = {key(ref) for ref in row['mask_objects']}
        for group in groups:
            selected = group.get('selection')
            if not selected or selected.get('collections'):
                return None
            if (not selected['materials'] and not selected['objects']
                    or not materials.issuperset(selected['materials'])
                    or not objects.issuperset(selected['objects'])):
                return None
        blocked.update(key(ref) for ref in row['materials'])
    return frozenset(blocked)


def hidden_plan(plan):
    """Adapt just the compiled input routes for the sparse GPU pass.

    Keep the actual hidden slots, priority, line hierarchy, and source IDs.
    Never rewrite the author plan, raw recipe, or a visible channel's brushes.
    """
    from . import line_functions, line_hierarchy
    groups = []
    for group in line_hierarchy.active_groups(plan):
        if not group['hidden_enabled'] or group.get('line_options', {}).get('elements_only'):
            continue
        edges = group.get('edge_sources')
        if not edges or not edges['enabled']:
            return None
        routes = [dict(r, channel='VISIBLE') for r in edges['routes']
                  if r['enabled'] and r['channel']=='HIDDEN']
        if routes:
            groups.append(dict(group, visible_enabled=True, hidden_enabled=False,
                               edge_sources=dict(edges, routes=routes)))
    if not groups:
        return None
    blockers = _rules(line_functions.records(plan['raw']), groups)
    if blockers is None:
        return None
    # This temporary route view owns no author controls. Keep the exact
    # plan alive so looking up an amount on the hidden pass cannot evict
    # the scene's validated preset and force two full binding rebuilds.
    return dict(plan, groups=groups, _motion_blockers=blockers, _motion_author=plan)


def _slot_read(fn):
    from functools import wraps
    @wraps(fn)
    def call(mesh,slots,graph,*a,**kw):
        from .motion_marks import _slot_frame
        if _slot_frame.get() is None:
            return fn(mesh,slots,graph,*a,**kw)
        from .geometry import _live_columns, _use_native_attributes
        if not _use_native_attributes(graph):
            return fn(mesh,slots,graph,*a,**kw)
        token=_live_columns.set(True)
        try:
            return fn(mesh,slots,graph,*a,**kw)
        finally:
            _live_columns.reset(token)
    return call


def _shader():
    import gpu
    info=gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0,'VEC3','position')
    info.push_constant('MAT4','transform')
    info.push_constant('VEC4','eyeDepth')
    varying=gpu.types.GPUStageInterfaceInfo('toon_mask_depth')
    varying.smooth('FLOAT','distanceToEye')
    info.vertex_out(varying)
    info.fragment_out(0,'FLOAT','nearest')
    info.vertex_source("""
        void main(){
            vec4 p=vec4(position,1.);
            gl_Position=transform*p;
            distanceToEye=dot(eyeDepth,p);
        }
    """)
    info.fragment_source("void main(){nearest=distanceToEye;}")
    return gpu.shader.create_from_info(info)


@_slot_read
def triangle_mask(mesh, slots, graph):
    """Return one bool per current tessellation triangle, in Blender face order."""
    from .geometry import _array, _scalar_array, _use_native_attributes
    bits=np.asarray(slots,dtype=bool)
    if not bits.any():
        return False
    if bits.all():
        return True
    indices=_scalar_array(mesh,mesh.polygons,'material_index',np.int32,_use_native_attributes(graph))
    selected=bits[np.where((indices>=0)&(indices<len(bits)-1),indices,len(bits)-1)]
    if not selected.any() or selected.all():
        return bool(selected.any())
    starts=_array(mesh.polygons,'loop_start',1,np.int32)
    if bits.ndim==1:
        from .motion_marks import _slot_rows
        shared=_slot_rows(indices,starts,len(mesh.loops),len(bits)-1)
        if shared is not None and shared.tri is not None:
            return np.take(bits,shared.tri,mode='clip')
    counts=np.diff(np.r_[starts,len(mesh.loops)])-2
    if not np.all(counts>0):
        raise ValueError('Cannot match blocker polygon spans')
    return np.repeat(selected,counts)


class Blockers:
    """Depth of the nearest blocking material, independent of the primary pass."""
    def __init__(self):
        self.prepared=self.program=self.color=self.depth=self.fb=self.size=None
        self.parts={}
        self.subsets={}
        self.version=None
        self.selection={}

    def prepare(self, context, graph, members, batches, replay, blocked, masked_mode, stamp):
        if stamp==self.prepared:
            return
        import gpu
        from .selector_bindings import key
        from .selector_capture import reference
        from . import holdout
        from .motion_preview import _position_batch
        if self.program is None:self.program=_shader()
        if self.version!=stamp[1]:
            self.selection={}
            self.subsets={}
            self.version=stamp[1]
        parts={}
        subsets={}
        budget=24*1024**2
        for ptr,_,name in members:
            item=batches.get(ptr)
            if item is None:continue
            row=replay.surface_rows.get(ptr) if replay is not None else None
            if ptr not in self.selection:
                obj=context.view_layer.objects.get(name)
                current=obj.evaluated_get(graph)
                slots=row.materials if row is not None else tuple(s.material for s in current.material_slots)
                mask=masked_mode and (row.holdout if row is not None else holdout.masked(obj,context.view_layer))
                if not mask:
                    flags=[m is not None and key(reference(m)) in blocked for m in slots]
                    mask=triangle_mask(current.data,[*flags,False],graph)
                self.selection[ptr]=mask
            mask=self.selection[ptr]
            if mask is False:continue
            if mask is True:
                parts[ptr]=item[1]
                continue
            if row is None:
                pos,tri=item[0]
            else:
                pos,tri=row.positions,row.triangles
            if len(mask)!=len(tri):
                raise ValueError('Cannot match blocker triangles')
            budget-=pos.nbytes+tri.nbytes
            if budget<0:raise ValueError('Blocker geometry exceeds live budget')
            # Vertex identity follows this exact pose. The subset index
            # remains valid only for the same topology and material version.
            previous=self.subsets.get(ptr)
            index=None
            if previous is not None and (previous[0] is tri or np.array_equal(previous[0],tri)):
                index=previous[1]
            buffer=item[4] if len(item)>4 else None
            if buffer is not None:
                if index is None:
                    if (len(tri)>=8192 and type(mask) is np.ndarray and mask.dtype==np.bool_
                            and mask.shape==(len(tri),) and tri.flags.c_contiguous):
                        subset=np.take(tri,np.flatnonzero(mask),axis=0,mode='clip')
                    else:
                        subset=tri[mask]
                    index=gpu.types.GPUIndexBuf(type='TRIS',seq=subset)
                parts[ptr]=gpu.types.GPUBatch(type='TRIS',buf=buffer,elem=index)
            else:
                parts[ptr],index,_=_position_batch(self.program,pos,tri[mask],True,index)
            subsets[ptr]=tri,index
        self.parts=parts
        self.subsets=subsets
        self.prepared=stamp

    def render(self, transforms, size):
        import gpu
        from .drawing import _gpu_state
        w,h=size
        if w*h>4096**2:
            raise ValueError('Blocker surface exceeds live budget')
        if self.size!=size:
            self.size=self.fb=self.color=self.depth=None
            self.color=gpu.types.GPUTexture(size,format='R32F')
            # The framebuffer borrows this attachment. Keep both textures
            # alive on subsequent binds or later meshes can win by draw order.
            self.depth=gpu.types.GPUTexture(size,format='DEPTH_COMPONENT32F')
            self.fb=gpu.types.GPUFrameBuffer(color_slots=(self.color,),depth_slot=self.depth)
            self.size=size
        with _gpu_state(w,h),self.fb.bind():
            gpu.state.viewport_set(0,0,w,h)
            gpu.state.depth_test_set('LESS_EQUAL')
            gpu.state.depth_mask_set(True)
            gpu.state.blend_set('NONE')
            self.fb.clear(color=(0,0,0,0),depth=1.)
            self.program.bind()
            for ptr,batch in self.parts.items():
                mvp,eye=transforms[ptr]
                self.program.uniform_float('transform',mvp)
                self.program.uniform_float('eyeDepth',eye)
                batch.draw(self.program)
        return self.color


def sparse_folds(triangles, count, gate):
    """Keep both supports of every candidate, even across a material seam.

    No triangle outside this subset can share an edge with an admitted
    triangle. In particular, a material boundary must not turn into a hole.
    """
    from .motion_preview import _rows
    if gate is not None:
        table=np.frombuffer(gate,np.int32).reshape(-1,len(triangles))
        admitted=np.any((table&3)!=0,axis=0)
        if not admitted.any():return None
        if admitted.sum()*8<len(triangles):
            points=np.zeros(count,bool)
            points[triangles[admitted]]=True
            a,b,c=(points[triangles[:,i]] for i in range(3))
            take=(a&b)|((a|b)&c)
            gate=table[:,take].tobytes()
            triangles=triangles[take]
    return _rows(triangles,count,True,gate)


class Underlay:
    """Sparse generated hidden strokes shared with a visible contour pass.

    Only camera-invariant crease routing can be baked. Refit all positions
    for the live pose, recalculate folds for any altered triangle diagonal,
    and apply both depth tests on every view. No second full-size ink atlas.
    """
    def __init__(self, plan):
        self.plan=plan
        self.version=self.stamp=None
        self.folds={}
        self.creases=[]
        self.rows=[]
        self.blockers=None
        self.transforms=None

    def _capture(self,context,graph,members,settings,replay,version,size):
        from .motion_preview import _outline_members, _image
        from .motion_marks import MotionMarks, _mark_options, _can_expand
        plan=self.plan
        approved,palette=_outline_members(context,graph,members,settings,plan,replay,visible=False)
        self.folds={}
        self.rows=[]
        self.creases=[]
        budget=12*1024**2
        for j,(ptr,_,_) in enumerate(members,1):
            if ptr not in palette or not approved or ptr not in approved:continue
            field=palette[ptr]
            gate=palette.gates.get(ptr)
            budget-=field.nbytes+(len(gate) if gate else 0)
            if budget<0:raise ValueError('Hidden stroke field exceeds live budget')
            self.folds[ptr]=[j,field,gate,None,None]
        groups,inactive,eligible,roles=_mark_options(settings,plan)
        if roles[0] or roles[1]:
            m=MotionMarks()
            m._capture_pose(context,graph,members,plan,roles,version,replay=replay,eligible_groups=eligible)
            if m.inputs and _can_expand(m.inputs,groups):
                rv=context.region_data
                runs=m._prepare_rows(context,settings,plan,groups,(0,0,*size),
                    np.asarray(rv.view_matrix,float),rv.is_perspective,replay,True,visible=False)
                for data,ids,state,(_,_,owner,widths,inks,*_) in runs:
                    if state is not None or data.source_vertices is None:continue
                    # An authored dot must never share an automatic noise test.
                    use=owner<0
                    if not use.any():continue
                    n=int(use.sum())
                    budget-=n*128
                    if budget<0:raise ValueError('Hidden crease field exceeds live budget')
                    ptr=members[data.object_id-1][0]
                    vertices=data.source_vertices[data.pairs[ids[use]]].reshape(-1)
                    names=np.arange(2*n,dtype=np.int32).reshape(n,2)
                    topology=_image(np.column_stack((names,names)).astype('f4'))
                    paint=np.empty((2*n,4),'f4')
                    paint[::2,:3]=paint[1::2,:3]=inks[use,:3]
                    paint[:,3]=inks[use,3:].reshape(-1)
                    self.creases.append((ptr,data.object_id,vertices,widths[use].reshape(-1),topology,_image(paint),n))
        self.version=version

    def prepare(self,context,graph,members,batches,settings,replay,stamp,size):
        from .motion_preview import _image
        if self.stamp==stamp:return bool(self.rows)
        if self.version!=stamp[1]:
            self._capture(context,graph,members,settings,replay,stamp[1],size)
        def source(ptr):
            if replay is None:return batches[ptr][0]
            row=replay.surface_rows[ptr]
            return row.positions,row.triangles
        rows=[]
        for ptr,item in self.folds.items():
            ordinal,field,gate,previous,shared=item
            if ptr not in batches:continue
            pos,tri=source(ptr)
            if len(pos)!=len(field):raise ValueError('Stale hidden surface')
            if previous is not tri and (previous is None or not np.array_equal(previous,tri)):
                edges=sparse_folds(tri,len(pos),gate)
                shared=None
                if edges is not None:
                    if len(edges)>32768:raise ValueError('Hidden edge count exceeds live budget')
                    valid=edges>=0
                    pts,index=np.unique(edges[valid].astype(np.int32),return_inverse=True)
                    edges[valid]=index
                    shared=pts,_image(edges),_image(field[pts,1:]),len(edges)
                item[3:]=tri,shared
            if shared is not None:
                pts,topology,ink,n=shared
                coords=_image(np.column_stack((pos[pts],field[pts,0])))
                rows.append((ptr,ordinal,topology,coords,ink,n,3.))
        for ptr,ordinal,pts,widths,topology,ink,n in self.creases:
            if ptr not in batches:continue
            pos,_=source(ptr)
            coords=_image(np.column_stack((pos[pts],widths)))
            rows.append((ptr,ordinal,topology,coords,ink,n,5.))
        self.stamp,self.rows=stamp,rows
        return bool(rows)

    def submit(self,program,perspective,gain):
        shader,batch=program
        shader.bind()
        shader.uniform_sampler('blockers',self.blockers)
        for ptr,ordinal,topology,positions,ink,n,mode in self.rows:
            if ptr not in self.transforms:continue
            mvp,eye=self.transforms[ptr]
            shader.uniform_float('mvp',mvp)
            shader.uniform_float('eyeDepth',eye)
            shader.uniform_sampler('topology',topology)
            shader.uniform_sampler('locations',positions)
            shader.uniform_sampler('paintMap',ink)
            shader.uniform_float('policy',(float(ordinal),float(perspective),gain,mode))
            batch.draw_instanced(shader,instance_count=n)
