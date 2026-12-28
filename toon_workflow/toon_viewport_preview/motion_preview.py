# SPDX-License-Identifier: GPL-3.0-or-later
"""Draw current visible contours while the authored stroke pass refines.

Only the interaction pass uses this depth/identity buffer. Saved line layers,
brushes and camera exports continue to use the authored stroke pipeline.
"""
import gpu
from collections import OrderedDict
import numpy as np
from gpu_extras.batch import batch_for_shader

from . import holdout
from .drawing import _gpu_state


def _surface_shader():
    info = gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0, 'VEC3', 'position')
    info.push_constant('MAT4', 'transform')
    info.push_constant('VEC4', 'eyeDepth')
    info.push_constant('FLOAT', 'objectId')
    info.push_constant('FLOAT', 'perspective')
    varying = gpu.types.GPUStageInterfaceInfo('toon_motion_surface')
    varying.smooth('FLOAT', 'distanceToEye')
    info.vertex_out(varying)
    info.fragment_out(0, 'VEC4', 'result')
    info.vertex_source("""
        void main() {
            vec4 point = vec4(position, 1.0);
            gl_Position = transform * point;
            distanceToEye = dot(eyeDepth, point);
        }
    """)
    info.fragment_source("""
        void main() {
            // Orthographic z and perspective reciprocal z are affine on
            // each projected triangle, including helper pixel invocations.
            float z = perspective > 0.5 ? 1.0 / distanceToEye : distanceToEye;
            vec2 gradient = vec2(dFdx(z) * dFdx(gl_FragCoord.x), dFdy(z) * dFdy(gl_FragCoord.y));
            result = vec4(objectId, distanceToEye, gradient);
        }
    """)
    return gpu.shader.create_from_info(info)


def _edge_shader():
    """Locate silhouettes and one-sided depth jumps in the live surface buffer."""
    info = gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0, 'VEC2', 'position')
    info.push_constant('VEC4', 'options')
    info.sampler(0, 'FLOAT_2D', 'surfaces')
    info.fragment_out(0, 'VEC4', 'result')
    info.vertex_source("void main() { gl_Position = vec4(position, 0.0, 1.0); }")
    info.fragment_source("""
        float depthJump(vec4 c, vec4 n, ivec2 d) {
            if (n.y <= c.y) return 0.0;
            float foot = max(options.w * (options.z > 0.5 ? max(c.y, 1.e-6) : 1.0), 1.e-8);
            float scale = options.z > 0.5 ? -c.y * n.y : 1.0;
            float delta = n.y - c.y;
            // Compare the two tangent planes at the same point, halfway
            // between samples. Smooth grazing surfaces are not silhouettes.
            float forward = dot(c.zw, vec2(d)) * scale;
            float backward = dot(n.zw, vec2(d)) * scale;
            float gap = delta - 0.5 * (forward + backward);
            float slope = max(abs(forward), abs(backward));
            float threshold = max(2.0*foot, 0.75*slope);
            float residual = (gap - threshold) / max(3.0*foot,0.5*slope);
            return smoothstep(0.0,1.0,residual);
        }
        vec2 edgeAt(vec4 c, ivec2 p, ivec2 d, ivec2 size) {
            vec4 n = texelFetch(surfaces, clamp(p+d, ivec2(0), size-1), 0);
            if (c.x != n.x) {
                // Keep true object boundaries distinct from inferred depth jumps.
                if (n.x == 0.0) return vec2(1.0, 1.0);
                if (n.y > c.y || (n.y == c.y && c.x < n.x)) return vec2(1.0, 0.65);
                return vec2(0.0);
            }
            float strength=depthJump(c,n,d);
            int radius=abs(d.x)+abs(d.y);
            // A broad test can span several connected facets. Verify a
            // real discontinuity between consecutive subpixels before
            // widening it. In particular, a steep V crease is not a seam.
            if (strength>0.0 && radius>1) {
                ivec2 stepDir=sign(d);
                vec4 prev=c;
                float localJump=0.0;
                for (int k=1;k<=radius;++k) {
                    vec4 nextHit = k==radius ? n :
                        texelFetch(surfaces,clamp(p+k*stepDir,ivec2(0),size-1),0);
                    if (nextHit.x!=c.x) { localJump=1.0; break; }
                    localJump=max(localJump,depthJump(prev,nextHit,stepDir));
                    if (localJump>=strength) break;
                    prev=nextHit;
                }
                strength=min(strength,localJump);
            }
            return vec2(strength,0.0);
        }
        vec2 coverAt(vec4 c, ivec2 p, int r, ivec2 size) {
            vec2 x = max(edgeAt(c, p, ivec2(r, 0), size), edgeAt(c, p, ivec2(-r, 0), size));
            vec2 y = max(edgeAt(c, p, ivec2(0, r), size), edgeAt(c, p, ivec2(0, -r), size));
            return max(x, y);
        }
        void main() {
            ivec2 size = textureSize(surfaces, 0);
            ivec2 p = ivec2(gl_FragCoord.xy);
            vec4 c = texelFetch(surfaces, p, 0);
            if (c.x <= 0.0) { result = vec4(0.0); return; }
            float r = clamp(options.x, 0.0, 24.0);
            int at = max(1, int(floor(r)));
            vec2 v = coverAt(c, p, at, size);
            if (r > float(at) && v.x < 1.0) {
                vec2 further = coverAt(c, p, at + 1, size);
                v = max(v, vec2(further.x * fract(r), further.y));
            }
            result = vec4(v.x * min(1.0, r), v.y, 0.0, 1.0);
        }
    """)
    return gpu.shader.create_from_info(info)


def _pigment_kernel():
    # Generated colours share a max-alpha depth test. At almost equal
    # opacity one short crossing can punch a different pigment into a
    # continuous stroke. Work in unassociated colour at common coverage.
    # Read the combined automatic layer. Author marks are composited
    # later. Coverage is never modified here.
    return """
        float deltaInk(vec3 a,vec3 b){
            vec3 d=abs(a-b);
            return max(d.x,max(d.y,d.z));
        }
        vec3 inkTone(vec4 c){
            return sqrt(max(vec3(0.),c.rgb/max(c.a,.070)));
        }
        vec4 nearInk(ivec2 q,ivec2 size){
            if(any(lessThan(q,ivec2(0))) || any(greaterThanEqual(q,size)))return vec4(0.);
            vec4 n=texelFetch(lines,q,0);
            n.a=n.a>1.?0.:abs(n.a);
            return n;
        }
        // A five-pixel line may have a gentle gradient. Compare adjacent
        // samples in sequence, with the same coverage test as the broad
        // component. A run can straddle the centre or end exactly there.
        bool strokeRun(ivec2 p,ivec2 d,ivec2 size,vec4 mid){
            int lengthSeen=1;
            for(int side=0;side<2;++side){
                vec4 prev=mid;
                for(int j=1;j<=4;++j){
                    vec4 v=nearInk(p+(side==0?j:-j)*d,size);
                    if(v.a<.073 || deltaInk(inkTone(prev),inkTone(v))*max(v.a,prev.a)>.060*min(v.a,prev.a))break;
                    // A composited seam can look like a colour ramp that
                    // leads into a broad patch. At a change in coverage
                    // check for conflicting pigments on opposite flanks.
                    // A flat ramp, a free tip, or a ridge stays intact.
                    if(abs(prev.a-v.a)>1./255.){
                        ivec2 q=p+(side==0?j:-j)*d;
                        ivec2 normal=ivec2(-d.y,d.x);
                        vec4 a=nearInk(q+normal,size),b=nearInk(q-normal,size);
                        if(min(a.a,b.a)>=.073 && deltaInk(inkTone(a),inkTone(b))>.060)break;
                    }
                    if(++lengthSeen==5)return true;
                    prev=v;
                }
            }
            return false;
        }
        // At a subpixel crossing a single cap can just touch another
        // pigment diagonally. Seven coherently coloured neighbours prove
        // the cap is embedded. A through-line needs two opposite witnesses,
        // including for one-pixel diagonals. Never alter the author layer.
        bool buriedCap(ivec2 p,ivec2 size,vec4 mid,out vec3 rgb){
            vec4 side=nearInk(p+ivec2(1,0),size);
            if(side.a<.25 || deltaInk(inkTone(mid),inkTone(side))<.14)return false;
            int corners=0;
            for(int k=0;k<9;++k){
                if(k==4 || k==5)continue;
                vec4 n=nearInk(p+ivec2(k%3-1,k/3-1),size);
                if(n.a>=.25 && deltaInk(inkTone(side),inkTone(n))<=.04)continue;
                if((k&1)!=0 || ++corners>1)return false;
                // A tip touching the corner of a filled patch can look
                // exactly like a diagonal. Check both flanks of the first
                // step before accepting the continuation as a thin line.
                if(n.a>=.073 && deltaInk(inkTone(n),inkTone(mid))<=.060){
                    ivec2 d=ivec2(k%3-1,k/3-1);
                    vec4 a=nearInk(p+d+ivec2(d.x,0),size);
                    vec4 b=nearInk(p+d+ivec2(0,d.y),size);
                    bool filled=min(a.a,b.a)>=.073 && deltaInk(inkTone(n),inkTone(a))<=.060 &&
                                deltaInk(inkTone(n),inkTone(b))<=.060;
                    if(!filled && strokeRun(p,d,size,mid))return false;
                }
            }
            rgb=side.rgb*(mid.a/side.a);
            return true;
        }

        // Edge-local colour connectivity is symmetric. A five-sample
        // gradient is either kept everywhere or rejected everywhere,
        // regardless of which end discovered the component first.
        int pigmentComponent(ivec2 p,ivec2 size,out ivec2 sites[4],out bool edge,float tolerance){
            sites[0]=p;
            int filled=1;
            edge=false;
            for(int j=0;j<filled && j<4;++j){
                vec4 root=nearInk(sites[j],size);
                vec3 tone=inkTone(root);
                for(int k=0;k<9;++k){
                    if(k==4)continue;
                    ivec2 q=sites[j]+ivec2(k%3-1,k/3-1);
                    vec4 n=nearInk(q,size);
                    if(n.a<.073)continue;
                    float gap=deltaInk(tone,inkTone(n));
                    // A thin fade cannot merge two otherwise different strokes.
                    float prev=root.a;
                    if(gap*max(prev,n.a)>tolerance*min(prev,n.a)){edge=edge || gap>.11;continue;}
                    bool known=false;
                    for(int i=0;i<filled;++i)known=known || all(equal(sites[i],q));
                    if(known)continue;
                    // A cap already reassigned to its surroundings cannot
                    // keep four other pixels alive. Such a cap only touches
                    // this component at a diagonal; a cardinal neighbour
                    // of the same pigment would have protected the cap.
                    vec3 ignored;
                    if((k&1)==0 && n.a>=.25 && buriedCap(q,size,n,ignored))continue;
                    if(filled>=4)return 5;
                    sites[filled++]=q;
                }
            }
            return filled;
        }
        bool crossedAt(ivec2 p,ivec2 size){
            // Two lines can explain a novel third pigment at their
            // intersection. Only accept mixtures inside their colour range.
            vec4 mid=nearInk(p,size);
            vec3 horizon=vec3(0.);
            bool seen=false;
            for(int k=0;k<4;++k){
                ivec2 d=ivec2(k%3-1,k/3-1);
                vec4 a=nearInk(p+d,size),b=nearInk(p-d,size);
                if(min(a.a,b.a)<.073 || deltaInk(inkTone(a),inkTone(b))>.060)continue;
                ivec2 rooted[4];bool edge;
                if(pigmentComponent(p+d,size,rooted,edge,.060)<5 || pigmentComponent(p-d,size,rooted,edge,.060)<5)
                    continue;
                vec3 tone=(a.rgb+b.rgb)/(a.a+b.a);
                if(seen){
                    vec3 span=tone-horizon;
                    vec3 t=mid.rgb/mid.a-horizon;
                    float along=dot(t,span)/max(.000001,dot(span,span));
                    if(along>.02 && along<.98 && deltaInk(t,along*span)<.02)return true;
                }else{
                    horizon=tone;
                    seen=true;
                }
            }
            return false;
        }
        vec3 recoverInk(ivec2 p,vec4 center){
            if(center.a<.073)return center.rgb;
            ivec2 size=textureSize(lines,0);
            vec3 nearby;
            if(center.a>=.25 && buriedCap(p,size,center,nearby))return nearby;
            ivec2 sites[4];bool edge;
            int count=pigmentComponent(p,size,sites,edge,.060);
            // Near a high-contrast junction, a few intermediate shades can
            // connect otherwise unrelated pigments into a single component.
            // Confirm support with a narrower colour band only there. Genuine
            // through-lines and authored strokes stay on the original paths.
            bool transition=count>=5 && edge && center.a>=.20;
            if(transition)count=pigmentComponent(p,size,sites,edge,.030);
            if(count>=5 || !edge)return center.rgb;
            if(transition){
                vec4 root=nearInk(p,size);
                for(int k=0;k<4;++k){
                    if(strokeRun(p,ivec2(k%3-1,k/3-1),size,root))return center.rgb;
                }
            }
            // Canonical traversal for the rare ambiguous patch: even a
            // one-ulp difference at a tie can give each end its own hue.
            for(int i=1;i<count;++i){
                ivec2 q=sites[i];
                int at=i;
                while(at>0){
                    ivec2 prev=sites[at-1];
                    if(prev.y<q.y || (prev.y==q.y && prev.x<q.x))break;
                    sites[at]=prev;
                    --at;
                }
                sites[at]=q;
            }
            // Derive the same answer throughout the component. Retain
            // an end touching another line only on one side, or a true
            // translucent crossing. Only rooted neighbours contribute.
            ivec2 lo=ivec2(8),hi=ivec2(-8);
            // One source colour is chosen for the entire patch. Blending
            // two distinct neighbours would create a new isolated colour.
            // Four sites times eight neighbours. Preserve repeated
            // evidence on different edges without 32 coordinate pairs.
            uint witnesses=0u;
            vec3 pigment=vec3(0.);
            float total=0.;
            for(int i=0;i<count;++i){
                if(crossedAt(sites[i],size))return center.rgb;
                for(int k=0;k<9;++k){
                    if(k==4)continue;
                    ivec2 d=ivec2(k%3-1,k/3-1);
                    ivec2 q=sites[i]+d;
                    bool inside=false;
                    for(int j=0;j<count;++j)inside=inside || all(equal(sites[j],q));
                    if(inside)continue;
                    vec4 n=nearInk(q,size);
                    if(n.a<.073)continue;
                    lo=min(lo,d);hi=max(hi,d);
                    vec3 erased;
                    if(n.a>=.25 && buriedCap(q,size,n,erased))continue;
                    ivec2 test[4];bool border;
                    // Use the same band to prove the neighbour's support.
                    // A mixed boundary must not validate its own replacement.
                    if(pigmentComponent(q,size,test,border,transition?.030:.060)<5)continue;
                    float w=n.a*(k%2==1?1.:.7071);
                    pigment+=inkTone(n)*w;
                    total+=w;
                    witnesses|=1u<<uint(8*i+k-(k>4?1:0));
                }
            }
            if(any(greaterThan(lo,ivec2(0))) || any(lessThan(hi,ivec2(0))) || witnesses==0u)return center.rgb;
            vec3 mean=pigment/total;
            float best=1.e30;
            vec3 pick=vec3(0.);
            ivec2 chosen=ivec2(0);
            while(witnesses!=0u){
                int bit=findLSB(witnesses);
                witnesses&=witnesses-1u;
                int k=bit&7;
                if(k>=4)++k;
                ivec2 q=sites[bit>>3]+ivec2(k%3-1,k/3-1);
                vec4 n=nearInk(q,size);
                vec3 d=inkTone(n)-mean;
                float score=dot(d,d);
                if(score<best || (score==best && (q.y<chosen.y || (q.y==chosen.y && q.x<chosen.x)))){
                    pick=n.rgb/n.a;
                    chosen=q;
                    best=score;
                }
            }
            // Keep the measured transition dominant so two neighbouring
            // corrections do not introduce a new speck between them.
            // Only adjust premultiplied colour. Coverage stays unchanged.
            return transition?mix(center.rgb,pick*center.a,.4):pick*center.a;
        }
    """


def _contour_shader():
    info = gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0, 'VEC2', 'position')
    info.push_constant('VEC4', 'rect')
    info.push_constant('VEC4', 'ink')
    info.push_constant('VEC4', 'options')
    info.sampler(0, 'FLOAT_2D', 'edges')
    info.sampler(1, 'FLOAT_2D', 'marks')
    info.sampler(2, 'FLOAT_2D', 'outline')
    info.sampler(3, 'FLOAT_2D', 'autoMarks')
    info.fragment_out(0, 'VEC4', 'result')
    info.vertex_source("void main() { gl_Position = vec4(position, 0.0, 1.0); }")
    info.fragment_source("""
        vec2 resolveAt(ivec2 p, ivec2 size, int rate) {
            p = clamp(p, ivec2(0), size - rate);
            vec2 a = texelFetch(edges, p, 0).rg;
            if (rate == 1) return a;
            vec2 b = texelFetch(edges, p+ivec2(1,0), 0).rg;
            vec2 c = texelFetch(edges, p+ivec2(0,1), 0).rg;
            vec2 d = texelFetch(edges, p+ivec2(1,1), 0).rg;
            return vec2(0.25*(a.x+b.x+c.x+d.x),max(max(a.y,b.y),max(c.y,d.y)));
        }
        void main() {
            if (ink.a<=0. && options.z<=0.5) { result=vec4(0.); return; }
            ivec2 size = textureSize(edges, 0);
            vec2 local = gl_FragCoord.xy - rect.xy;
            int rate = int(options.w);
            ivec2 point = ivec2(floor(local * vec2(size) / rect.zw));
            point -= point % rate;
            vec2 edge = options.y>1.5 ? vec2(0.0) : resolveAt(point, size, rate);
            float cover = edge.x;
            // Interior gradients have no object identity change. Require
            // adjacent coverage before treating them as possible strokes.
            float unit = min(1.0, max(options.x, 0.001));
            if (cover > 0.0 && edge.y < 0.5) {
                float support = 0.0;
                for (int j=-1; j<=1; j++) for (int i=-1; i<=1; i++) {
                    if (i != 0 || j != 0)
                        support += resolveAt(point+ivec2(i,j)*rate, size, rate).x;
                }
                cover *= smoothstep(0.45*unit,1.45*unit,support);
            }
            vec4 detail=vec4(0.0);
            if (options.y>0.5) {
                ivec2 q=ivec2(gl_FragCoord.xy);
                detail=texelFetch(outline,q,0);
                float model=detail.a;
                // The visibility pass is a fallback. Its inward edge must
                // not be added a second time to the centered footprint.
                if (cover>0.0) {
                    ivec2 hi=textureSize(outline,0)-1;
                    float nearInk=model;
                    for (int axis=0;axis<2;axis++){
                        ivec2 stepDir=axis==0 ? ivec2(1,0) : ivec2(0,1);
                        nearInk=max(nearInk,texelFetch(outline,max(q-stepDir,ivec2(0)),0).a);
                        nearInk=max(nearInk,texelFetch(outline,min(q+stepDir,hi),0).a);
                    }
                    cover*=1.0-smoothstep(0.10,0.52,nearInk/unit);
                }
            }
            float a = clamp(ink.a*cover, 0.0, 1.0);
            vec4 line = detail.a>=a ? detail : vec4(ink.rgb*a,a);
            bool certain = false;
            if (options.z > 0.5) {
                ivec2 dims = textureSize(marks,0);
                ivec2 q = clamp(ivec2(local*vec2(dims)/rect.zw),ivec2(0),dims-1);
                vec4 mark = texelFetch(marks, q, 0);
                certain = mark.a > 0.0;
                if(options.z>1.5)mark=texelFetch(autoMarks,q,0);
                if(!certain || options.z>1.5){
                    mark.a=abs(mark.a);
                    line=mark+(1.-mark.a)*line;
                }
            }
            // Keep only automatic support here. A positive value records
            // a pen to composite later, 2.0 means pen without auto ink.
            result=vec4(line.rgb,certain?(line.a>0.?line.a:2.):-line.a);
        }
    """)
    return gpu.shader.create_from_info(info)


def _presentation_shader():
    """Resolve uncertain direct-view samples against connected strong ink."""
    info = gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0, 'VEC2', 'position')
    info.push_constant('VEC4', 'rect')
    info.push_constant('VEC4', 'options')
    info.push_constant('VEC4', 'paper')
    info.sampler(0, 'FLOAT_2D', 'lines')
    info.sampler(1, 'FLOAT_2D', 'penImage')
    info.fragment_out(0, 'VEC4', 'result')
    info.vertex_source("void main() { gl_Position = vec4(position, 0.0, 1.0); }")
    from .drawing import _opening_kernel
    info.fragment_source(_opening_kernel(motion=True)+_pigment_kernel()+"""
        void main() {
            vec2 local = gl_FragCoord.xy - rect.xy;
            ivec2 size = textureSize(lines,0);
            ivec2 p = clamp(ivec2(floor(local*vec2(size)/rect.zw)),ivec2(0),size-1);
            vec4 value = texelFetch(lines, p, 0);
            if(value.a<0.0) {
                float a=supported(p,size,-value.a);
                value=vec4(value.rgb*(a/(-value.a)),a);
                value.rgb=recoverInk(p,value);
            } else if(value.a>0.0) {
                ivec2 dims=textureSize(penImage,0);
                ivec2 q=clamp(ivec2((vec2(p)+0.5)*vec2(dims)/vec2(size)),ivec2(0),dims-1);
                vec4 pen=texelFetch(penImage,q,0);
                if(value.a>1. || pen.a>=1.)value=pen;
                else {
                    float a=supported(p,size,value.a);
                    vec4 under=vec4(value.rgb*(a/value.a),a);
                    value=pen+(1.-pen.a)*vec4(recoverInk(p,under),a);
                }
            }
            vec4 bg = paper;
            if (options.y == 1.0) {
                float checker = mod(floor(local.x / 12.0) + floor(local.y / 12.0), 2.0);
                bg = vec4(vec3(mix(0.82, 0.94, checker)), 1.0);
            }
            result = value + vec4(bg.rgb * bg.a, bg.a) * (1.0 - value.a);
        }
    """)
    return gpu.shader.create_from_info(info)


def _position_batch(shader, vertices, triangles, shared, previous=None):
    """Own one VBO per pose; multiple GPUBatches may share an immutable IBO."""
    if shared:
        try:
            fmt = gpu.types.GPUVertFormat()
            fmt.attr_add(id='position', comp_type='F32', len=3, fetch_mode='FLOAT')
            vbo = gpu.types.GPUVertBuf(fmt, len(vertices))
            vbo.attr_fill('position', vertices)
            ibo = previous if previous is not None else gpu.types.GPUIndexBuf(type='TRIS', seq=triangles)
            return gpu.types.GPUBatch(type='TRIS', buf=vbo, elem=ibo), ibo, vbo
        except (AttributeError, RuntimeError, ValueError, TypeError):
            # Older GPU backends can still take the ordinary isolated batch.
            pass
    return batch_for_shader(shader, 'TRIS', {'position':vertices}, indices=triangles), None, None


def _mesh_batch(shader, mesh, previous, shared=True, *, ink_equal=False, track=False):
    from .geometry import _array, _live_columns, _packed_copy
    token = _live_columns.set(True)
    try:
        # Position data is never written by the motion pass. Keep the
        # owned float bytes as the CPU mirror instead of a second copy.
        old = previous if previous is not None and len(previous[0])==2 else None
        saved = old[0][0] if old is not None and ink_equal else None
        storage = saved.base if saved is not None else None
        if isinstance(storage,np.ndarray):
            storage = storage.base
        coords = _packed_copy(mesh.vertices,'co',3,np.float32,raw=True,previous=storage)
        same_positions = coords is not None and coords is storage
        positions = (saved if same_positions else
                     np.frombuffer(coords,np.float32).reshape(-1,3) if coords is not None else
                     _array(mesh.vertices, 'co', 3, np.float32))
        mesh.calc_loop_triangles()
        if not len(mesh.loop_triangles):
            return None
        # Use today's actual tessellation, even with equal vertex/face counts.
        # Per-corner vertex IDs are not inferred from polygon or object IDs.
        last=previous[3] if ink_equal and previous is not None and len(previous)>3 else None
        triangles = _packed_copy(mesh.loop_triangles,'loops',3,np.int32,raw=True,previous=last)
        # Exact corner columns and exactly the same current loop triples
        # imply exactly the same tessellation. Never infer this from counts.
        if (ink_equal and old is not None and len(old)>3 and triangles is not None
                and old[3]==triangles):
            if (same_positions or ((coords is None or not isinstance(storage,bytes)) and
                    np.array_equal(positions.view(np.uint32),old[0][0].view(np.uint32)))):
                return old
            indices=old[0][1]
            batch,index,buffer=_position_batch(shader,positions,indices,shared,old[2])
            return (positions,indices),batch,index,old[3],buffer
        stamp=triangles if track else None
        if triangles is not None:
            triangles=np.frombuffer(triangles,np.int32).reshape(-1,3)
        attr = mesh.attributes.get('.corner_vert')
        if (triangles is not None and attr is not None and attr.domain=='CORNER'
                and attr.data_type=='INT' and len(attr.data)==len(mesh.loops)
                and triangles.min()>=0 and triangles.max()<len(attr.data)):
            corners = _array(attr.data, 'value', 1, np.int32)
            indices = np.take(corners, triangles, mode='clip')
            if indices.min() < 0 or indices.max() >= len(positions):
                indices = _array(mesh.loop_triangles, 'vertices', 3, np.int32)
        else:
            indices = _array(mesh.loop_triangles, 'vertices', 3, np.int32)
    finally:
        _live_columns.reset(token)
    # One bounded CPU mirror per live mesh allows exact equality checks
    # instead of hashing changed arrays and paying for GPU rebuilds anyway.
    ibo = None
    if previous is not None and len(previous[0])==2:
        old_pos,old_tri = previous[0]
        if np.array_equal(indices,old_tri):
            if np.array_equal(positions.view(np.uint32),old_pos.view(np.uint32)):
                return *previous[:3],stamp,*previous[4:]
            indices = old_tri
            ibo = previous[2]
    batch,index,buffer=_position_batch(shader,positions,indices,shared,ibo)
    return (positions,indices),batch,index,stamp,buffer


def _paint_value(mesh, mapping, cache):
    """Dense POINT controls only. CORNER seams stay in the authored pass."""
    if not mapping:
        return 1.
    select = mapping['selection']
    if 'name' in select:
        attr = mesh.color_attributes.get(select['name'])
    else:
        index = select['index']
        attr = mesh.color_attributes[index] if 0 <= index < len(mesh.color_attributes) else None
    if attr is None:
        return 0. if mapping['missing'] == 'zero' else 1.
    if attr.domain != 'POINT' or len(attr.data) != len(mesh.vertices):
        return 1.
    key = (attr.name,mapping['encoding'],mapping['channel'])
    if key in cache:
        return cache[key]
    from .motion_marks import _rna
    channel = mapping['channel']
    prop = 'color_srgb' if (mapping['encoding']=='srgb_rgba' and
                             attr.data_type=='BYTE_COLOR' and channel!='alpha') else 'color'
    values = _rna(attr.data,prop,4,np.float32)
    if (mapping['encoding']=='srgb_rgba' and attr.data_type!='BYTE_COLOR'
            and channel!='alpha'):
        rgb = values[:,:3]
        values[:,:3] = np.where(rgb<=.0031308, 12.92*rgb, 1.055*np.maximum(rgb,0)**(1./2.4)-.055)
    if channel=='mean_rgb':
        result = (values[:,0]+values[:,1]+values[:,2])*(1./3.)
    elif channel=='max_rgb':
        result = values[:,:3].max(axis=1)
    else:
        result = values[:,('red','green','blue','alpha').index(channel)].copy()
    result = np.clip(result,0.,1.)
    if not np.isfinite(result).all():
        return 1.
    cache[key] = result
    return result


def _slot_corners(mesh, graph, count, capture=None):
    from .geometry import _scalar_array, _use_native_attributes, _live_columns, _array
    native = _use_native_attributes(graph)
    token = _live_columns.set(True)
    try:
        indices = _scalar_array(mesh, mesh.polygons, 'material_index', np.int32, native)
        verts = _scalar_array(mesh, mesh.loops, 'vertex_index', np.int32, native)
        starts = _array(mesh.polygons,'loop_start',1,np.int32)
    finally:
        _live_columns.reset(token)
    from .motion_marks import _slot_rows
    shared=_slot_rows(indices,starts,len(verts),count,create=True)
    if shared is not None:
        if capture is not None:capture.extend((starts,shared))
        return verts,shared.corner
    faces = np.repeat(np.where((indices>=0)&(indices<count),indices,count),
                      np.diff(np.r_[starts,len(verts)]))
    if capture is not None:capture.append(starts)
    return verts, faces


class _OutlinePalette(dict):
    """Ordinary vertex fields, plus edge permissions only for partial meshes."""
    def __init__(self):
        super().__init__()
        self.gates = {}
        self.fans = {}
        self.profiles = {}


def _fan_slot(indices,count):
    """A single actually used material, including the no-material sentinel."""
    if not len(indices):return None
    first=int(indices[0])
    if not np.all(indices==first):return None
    return first if 0<=first<count else count


def _mixed_slots(layers,used):
    if len(used)<2:return False
    # Layer permissions compose by union. If one layer admits every slot
    # for both edge kinds no boundary can be blocked by another layer.
    if any(np.all((table[used]&3)==3) for table in layers):return False
    return any(np.any((table[used]&3)!=(table[used[0]]&3)) for table in layers)


def _material_gate(mesh,graph,slots,layers,budget,starts=None,shared=None):
    """Per-triangle ownership. A diagonal inside a quad has two supports
    too; limiting the gate to Mesh.edges opens holes at rounded contours.
    Blender emits n-2 triangles per polygon, in polygon order. The
    tessellation itself remains part of the independent geometry key.
    """
    if not _mixed_slots(layers,np.arange(len(layers[0]))):return None
    # A material is constant on every polygon. On the live path use the
    # verified starts from the same capture, once per face instead of corner.
    if (shared is not None and shared.corner is slots and not slots.flags.writeable
            and np.array_equal(starts,shared.starts)
            and all(type(table) is np.ndarray and table.dtype==np.int32
                    and table.shape==(shared.count+1,) for table in layers)):
        if shared.used is None:
            shared.used=np.flatnonzero(np.bincount(shared.faces))
        if not _mixed_slots(layers,shared.used):return None
        size=len(slots)-2*len(starts)
        if size*len(layers)*4>budget:return b''
        matched=shared.triangles()
        gate=np.empty((len(layers),size),np.int32)
        for i,table in enumerate(layers):
            np.take(table,matched,out=gate[i],mode='clip')
        return gate.tobytes()
    face_slots=slots[starts] if starts is not None else None
    used=np.flatnonzero(np.bincount(slots if face_slots is None else face_slots))
    if not _mixed_slots(layers,used):return None
    if starts is None:
        from .geometry import _array
        starts=_array(mesh.polygons,'loop_start',1,np.int32)
        face_slots=slots[starts]
    counts=np.diff(np.r_[starts,len(slots)])-2
    if not len(counts) or np.any(counts<1):return b''
    if int(counts.sum())*len(layers)*4>budget:return b''
    matched=np.repeat(face_slots,counts)
    gate=np.empty((len(layers),len(matched)),np.int32)
    for i,table in enumerate(layers):
        gate[i]=table[matched]
    return gate.tobytes()


def _outline_members(context, graph, members, settings, plan, replay, *, visible=True):
    """Resolve an occluder mask and a bounded brush approximation per vertex.

    A shared vertex uses the first enabled visible group touching the vertex.
    Face-corner maps, layer stacking, arbitrary brush effects and the full
    continuous chain calculation still run in the settled pass.
    """
    if not plan or settings.style_mode != 'PRESET':
        return None, {}
    from .selector_capture import Context
    from .selector_bindings import face_membership
    from .motion_marks import _groups, InkPalette
    from .style import size_scale
    from . import map_amount_controls
    from .addon import _map_amounts
    controls = {g.name:g for g in settings.groups}
    amounts = replay.overlay['amounts'] if replay is not None else _map_amounts(context.scene,plan)
    aliases = {(r['group'],r['slot']):r['brush_id'] for r in plan['raw']['request'].get('boundary_aliases',())}
    width,height = context.region.width,context.region.height
    recipes = []
    profiles = None
    if visible and '_motion_author' not in plan and plan['raw']['request'].get('brush_effects'):
        from .motion_distance import Profiles, pack
        profiles = Profiles(plan)
    profile_ids = []
    colors={}
    fan_brush={}
    for layer,batch in enumerate(_groups(plan)):
        for group in batch:
            control = controls.get(group['id'])
            if not group['visible_enabled'] or group.get('line_options',{}).get('elements_only'):
                continue
            enabled=control is None or (control.enabled and control.opacity>0 and control.width_scale>0)
            rules = group.get('edge_sources')
            if rules and rules['enabled']:
                routes = [r for r in rules['routes'] if r['enabled'] and r['channel']=='VISIBLE'
                          and r['category'] in {'outline','object'}]
                if not routes:
                    continue
                slot = next((r['slot'] for r in routes if r['category']=='outline'),routes[0]['slot'])
                opened = any(r['include_open'] for r in routes)
                category=1 if any(r['category']=='outline' for r in routes) else 2
            else:
                enabled=enabled and group.get('silhouette_enabled') is not False
                slot='silhouette_brush' if 'silhouette_brush' in group['brushes'] else 'brush'
                opened=plan['settings'].get('include_open',True)
                category=1
            if group.get('selection') is None and ('object_ids' not in group or 'material_names' not in group):
                return None, {}
            brush = group['brushes'][slot]
            amount = map_amount_controls.factor(amounts, aliases.get((group['id'],slot)))
            base_width = (group['brush_meta'][slot]['native_size']*group['coverage_extent_factor']
                          *size_scale(group['size_mode'],width,height,plan['units'],group['initial_scale_ex'])
                          *(control.width_scale if control is not None else 1.))
            alpha = settings.opacity*brush['blend_amount']*(control.opacity if control is not None else 1.)
            if category not in colors:
                colors[category]=InkPalette(plan,context.scene,category)
            fan_slot_id = slot
            if rules and rules['enabled'] and enabled and base_width>0. and alpha>0.:
                other=next((r['slot'] for r in routes if r['category']=='object'),None)
                if other is not None:
                    obj_brush=group['brushes'][other]
                    weight=map_amount_controls.factor(amounts,aliases.get((group['id'],other)))
                    if (obj_brush['width_map']==brush['width_map'] and obj_brush['alpha_map']==brush['alpha_map']
                            and (not brush['width_map'] or weight==amount)):
                        if 2 not in colors:colors[2]=InkPalette(plan,context.scene,2)
                        ratio=group['brush_meta'][other]['native_size']/group['brush_meta'][slot]['native_size']
                        fan_slot_id = other
                        fan_brush[group['id']]=(ratio,obj_brush['blend_amount']/brush['blend_amount'],
                                                obj_brush['color'],colors[2])
            recipes.append((layer,group,enabled,brush,base_width,alpha,amount,opened,colors[category]))
            profile_ids.append(tuple(aliases.get((group['id'],k),group['brush_meta'][k].get('uid') or k)
                                     for k in (slot, fan_slot_id)))

    approved = set()
    palette = _OutlinePalette()
    selector = Context()
    remaining = 16 * 1024**2
    gate_budget = 10 * 1024**2
    profile_budget = 4 * 1024**2
    for pointer, _, name in members:
        owner = context.view_layer.objects.get(name)
        if owner is None:
            continue
        evaluated = owner.evaluated_get(graph)
        mesh = evaluated.data
        if mesh is None or not len(mesh.polygons):
            continue
        if replay is not None:
            row = replay.surface_rows.get(pointer)
            if row is None:
                continue
            obj,slots = row.source,row.materials
        else:
            obj,slots = owner,tuple(s.material for s in evaluated.material_slots)
        names = np.asarray([s.name if s else '' for s in slots]+[''],dtype=str)
        meta = selector.metadata(obj,slots,np.arange(len(names),dtype=np.int32))
        choices = []
        fan_slot=0 if len(slots)<=1 else None
        if fan_brush and len(slots)>1 and len(mesh.polygons)<=400000:
            from .geometry import _scalar_array, _use_native_attributes
            face_slots=_scalar_array(mesh,mesh.polygons,'material_index',np.int32,
                                     _use_native_attributes(graph))
            fan_slot=_fan_slot(face_slots,len(slots))
        # A disabled owner blocks lower priorities on the same layer.
        # Resolve per material slot before collapsing this pass to vertices.
        previous_layer=None
        layers=[]
        for rank,(layer,group,enabled,brush,px,alpha,amount,opened,ink) in enumerate(recipes):
            if previous_layer!=layer:
                free=np.ones(len(names),bool)
                previous_layer=layer
                if len(slots)>1:
                    layers.append(np.full(len(names),0x7ffffffc,np.int32))
            elif not free.any():
                continue
            matches,mask = face_membership(obj.name,names,group,meta)
            hit=free.copy() if matches else mask&free
            if not hit.any():continue
            free[hit]=False
            if layers:
                flags=(3 if opened else 1) if enabled and px>0. and alpha>0. else 0
                layers[-1][hit]=(rank<<2)|flags
            if enabled and px>0. and alpha>0.:
                rgb=np.asarray(brush['color'],np.float32)
                if ink and len(slots):
                    materials=ink.slots(meta['materials'])
                    resolved=np.tile(rgb,(len(names),1))
                    ink.apply(resolved,materials,materials,group['id'])
                    # An all-objects match generally has no invalid slot.
                    # Ignore the sentinel for detecting a uniform brush.
                    used=resolved[:len(slots)][hit[:len(slots)]]
                    if len(used):rgb=used[0] if np.all(used==used[0]) else resolved
                use_fan=fan_slot if fan_slot is not None and hit[fan_slot] else None
                if use_fan is not None:fan_slot=None
                if use_fan is not None and group['id'] in fan_brush:
                    scale,weight,tone,object_ink=fan_brush[group['id']]
                    value=np.tile(np.asarray(tone,np.float32),(len(names),1))
                    if object_ink:
                        labels=object_ink.slots(meta['materials'])
                        object_ink.apply(value,labels,labels,group['id'])
                    palette.fans[pointer]=(scale,(*value[use_fan],weight))
                choices.append((None if hit.all() else hit,brush,px,alpha,amount,opened,rgb,rank))
                if hit.all():break
        if not choices:
            continue
        count = len(mesh.vertices)
        if not count:
            continue
        # Large meshes still receive the depth pass without allocating an
        # unbounded field per vertex. Unused material slots do not qualify.
        if 20*count > remaining or len(mesh.loops)>4_000_000:
            from .geometry import _scalar_array, _use_native_attributes
            used = np.unique(_scalar_array(mesh, mesh.polygons, 'material_index', np.int32,
                                           _use_native_attributes(graph)))
            used = np.where((used>=0)&(used<len(slots)),used,len(slots))
            if layers and _mixed_slots(layers,used):continue
            if any(mask is None or mask[used].any() for mask,*rest in choices):
                approved.add(pointer)
            continue
        paint = np.zeros((count,5),np.float32)
        assigned = np.zeros(count,bool)
        starts=[]
        corners = None
        maps = {}
        # Material priority at shared vertices is identical for brush color,
        # width and reduction. A uniform brush needs no per-vertex index.
        reductions = []
        curve_ids = np.zeros(count,np.int32) if profiles and len(choices)>1 else None
        for mask,brush,px,alpha,amount,opened,rgb,rank in choices:
            if mask is None and not assigned.any():
                use = slice(None)
            else:
                if mask is None:
                    use = np.flatnonzero(~assigned)
                else:
                    if corners is None:
                        corners = _slot_corners(mesh,graph,len(slots),starts)
                    verts,faces = corners
                    hit = np.zeros(count,bool)
                    hit[verts[mask[faces]]] = True
                    use = np.flatnonzero(hit & ~assigned)
                if not len(use):
                    continue
            assigned[use] = True
            if profiles:
                if curve_ids is not None:curve_ids[use]=len(reductions)
                reductions.append(tuple(profiles.get(actual) for actual in profile_ids[rank]))
            gain = map_amount_controls.mix(_paint_value(mesh,brush['width_map'],maps),amount) if amount else 1.
            opacity = _paint_value(mesh,brush['alpha_map'],maps)
            paint[use,0] = px*(gain[use] if isinstance(gain,np.ndarray) else gain)
            if rgb.ndim==1:
                paint[use,1:4] = rgb
            else:
                # On a material seam prefer the earliest matched support.
                if corners is None:corners = _slot_corners(mesh,graph,len(slots),starts)
                verts,faces=corners
                ids=np.arange(len(verts),dtype=np.int32) if mask is None else np.flatnonzero(mask[faces])
                slot=np.full(count,len(slots),np.int32)
                slot[verts[ids[::-1]]]=faces[ids[::-1]]
                paint[use,1:4]=rgb[slot[use]]
            paint[use,4] = (alpha if opened else -alpha)*(opacity[use] if isinstance(opacity,np.ndarray) else opacity)
            if mask is None or assigned.all():
                break
        if assigned.any():
            if layers and corners is not None:
                gate=_material_gate(mesh,graph,corners[1],layers,gate_budget,starts[0] if starts else None,starts[1] if len(starts)>1 else None)
                if gate is not None:
                    # No approved edges: preserve occlusion, never advertise
                    # an unrestricted full-object contour to the ID fallback.
                    if not gate or len(gate)>gate_budget:continue
                    palette.gates[pointer]=gate
                    gate_budget-=len(gate)
            approved.add(pointer)
            palette[pointer] = paint
            if reductions:
                extra = pack(reductions, curve_ids, count, profile_budget)
                if extra is not None:
                    palette.profiles[pointer] = extra
                    profile_budget -= extra.nbytes
            remaining -= paint.nbytes
    return frozenset(approved), palette


def _live_ink_columns(context, graph, members, settings, plan, size, previous=None):
    """Admit a pose-only refresh after an exact comparison of brush inputs.

    The omitted fields (position, UV, normals) never feed this point-color
    interaction approximation. View-dependent routing is checked separately.
    Current coordinates, current triangle diagonals and occlusion are ALWAYS
    evaluated, even after a successful comparison.
    """
    if (not plan or settings.style_mode!='PRESET' or context.mode!='OBJECT'
            or len(members)>128):
        return None
    from .selector_capture import Context
    from .motion_marks import _rna
    from .addon import _map_amounts
    from . import holdout
    policies=(plan['raw']['request'].get('toon_line_material_colors') or {}).get('policies',())
    if any(row['source']['kind']=='NODE_RGBA' for row in policies):
        return None
    for g in plan['groups']:
        rules=g.get('edge_sources')
        if rules and rules['enabled'] and any(row['enabled'] and row['category']=='normal_angle'
                                               for row in rules['routes']):
            return None
    # Do not copy unrelated color sets. Ordinal selection depends on
    # attribute order and keeps the conservative full-capture behavior.
    paints=set()
    for g in plan['groups']:
        for brush in g['brushes'].values():
            for mapping in (brush['width_map'],brush['alpha_map']):
                if not mapping:continue
                if set(mapping['selection'])!={'name'}:return None
                paints.add(mapping['selection']['name'])
    if settings.intersection_enabled:
        from .intersection_strokes import _plan
        from .ix_sources import channel_rows
        spec=_plan(plan)
        for group in spec['groups'] if spec else ():
            for channel,enabled,_,brush in channel_rows(group):
                if channel!='VISIBLE' or not enabled or not brush:continue
                for mapping in (brush['width_map'],brush['alpha_map']):
                    if not mapping:continue
                    if set(mapping['selection'])!={'name'}:return None
                    paints.add(mapping['selection']['name'])
    from .geometry import _packed_copy
    def stamp(collection,prop,width,dtype):
        old=previous[len(result)] if previous and len(result)<len(previous) else None
        if dtype is np.int32 or dtype is np.float32:
            raw=_packed_copy(collection,prop,width,dtype,raw=True,previous=old)
            if raw is not None:return raw
        return _rna(collection,prop,width,dtype).tobytes()
    selection=Context()
    check_mask=holdout.viewport_enabled(context)
    result=[size, members, check_mask,tuple(_map_amounts(context.scene,plan).items())]
    remaining=24*1024**2
    for ptr,_,name in members:
        obj=context.view_layer.objects.get(name)
        if obj is None:
            return None
        current=obj.evaluated_get(graph)
        mesh=current.data
        if mesh is None or mesh.is_editmode:
            return None
        nv,ne,nl,nf=len(mesh.vertices),len(edges:=mesh.edges),len(mesh.loops),len(polys:=mesh.polygons)
        slots=tuple(slot.material for slot in current.material_slots)
        if (len(slots)>512 or max(ne,nl,nf,nv)>2_000_000 or
                not abs(current.matrix_world.to_3x3().determinant())>1.e-12):
            return None
        remaining-=ne*8+nf*4+len(slots)*128+512
        if remaining<0:return None
        meta=selection.slot_metadata(obj,slots)
        result.append((ptr,nv,ne,nl,nf,check_mask and holdout.masked(obj,context.view_layer),
                       tuple(meta['objects']),tuple(meta['collections']),tuple(meta['materials']),
                       tuple(m.name if m is not None else '' for m in slots)))
        attributes = mesh.attributes
        for attr_name,domain,count,kind in (
            ('.corner_vert','CORNER',nl,'INT'),('.corner_edge','CORNER',nl,'INT'),
            ('material_index','FACE',nf,'INT'),('sharp_face','FACE',nf,'BOOLEAN'),
            ('sharp_edge','EDGE',ne,'BOOLEAN'),('freestyle_edge','EDGE',ne,'BOOLEAN')):
            attr=attributes.get(attr_name)
            if attr is None:
                if attr_name.startswith('.') and count:return None
                result.append(None)
                continue
            if attr.domain!=domain or attr.data_type!=kind or len(values:=attr.data)!=count:
                # Empty optional marking columns are treated as unset.
                if attr_name in ('freestyle_edge','sharp_edge') and len(attr.data)==0:
                    result.append(None)
                    continue
                return None
            dtype=np.int32 if kind=='INT' else np.bool_
            remaining-=count*np.dtype(dtype).itemsize
            if remaining<0:return None
            result.append(stamp(values,'value',1,dtype))
        result.append(stamp(edges,'vertices',2,np.int32))
        result.append(stamp(polys,'loop_start',1,np.int32))
        colors = mesh.color_attributes
        if len(colors)>32:return None
        for attr in colors:
            label = attr.name
            if label not in paints:continue
            kind, values = attr.data_type, attr.data
            fields=('color','color_srgb') if kind=='BYTE_COLOR' else ('color',)
            count = len(values)
            remaining-=len(fields)*count*16+128
            if remaining<0:return None
            result.append((label,attr.domain,kind,count))
            for field in fields:
                result.append(stamp(values,field,4,np.float32))
        result.append(None)
    return tuple(result)



def _slot_draw(draw):
    from functools import wraps
    @wraps(draw)
    def scoped(self,context,*args,**kwargs):
        from .motion_marks import _slot_frame
        active=(self.scene_key is None and kwargs.get('replay') is None
                and getattr(context,'mode',None)=='OBJECT')
        token=_slot_frame.set({None:16*1024**2} if active else None)
        try:
            return draw(self,context,*args,**kwargs)
        finally:
            _slot_frame.reset(token)
    return scoped


class MotionPreview:
    def __init__(self):
        self.surface = _surface_shader()
        self.contour = _contour_shader()
        self.presentation = _presentation_shader()
        self.line_fb = self.lines = self.line_key = None
        self.edge_shader = None
        self.edges = self.edge_fb = self.edge_key = None
        self.screen = batch_for_shader(self.contour, 'TRIS', {
            'position': [(-1, -1), (3, -1), (-1, 3)],
        })
        self.target_size = None
        self.framebuffer = self.surfaces = self.depth = None
        self.batches = {}
        self.replay_batches = OrderedDict()
        self.replay_indices = {}
        self.replay_bytes = 0
        self.scene_key = None
        self.mask_key = self.mask_plan = self.outlined = None
        self.hidden_source = self.hidden_plan = self.blockers = None
        self.hidden_mode = self.underlay = self.underlay_error = None
        self.palette = {}
        from os import environ
        self.use_geometry = environ.get('TOON_VIEWPORT_GEOMETRIC_INK') != '0'
        self.use_underlay = environ.get('TOON_VIEWPORT_HIDDEN_UNDERLAY')!='0'
        self.primary = False
        self.repose = environ.get('TOON_VIEWPORT_REPOSE')!='0'
        self.ink_columns=self.template=self.live_rows=None
        self.paint_version = 0
        self.paint_error = None
        self.surface_key = None
        self.frame_count = 0
        from .motion_marks import MotionMarks
        self.marks = MotionMarks()
        self.shared = environ.get('TOON_VIEWPORT_SHARED_TOPOLOGY')!='0'
        self.contours=Contours()
        # The 384 MiB budget also includes 136 MiB for coordinates and
        # 24 MiB for sparse marks. Share the remaining 224 MiB between
        # pose surfaces and intersection textures only on the indexed path.
        if self.shared and environ.get('TOON_VIEWPORT_REPLAY_CROSSING_IMAGES')!='0':
            self.contours.crossing_limit=88*1024**2
        # All five optional playback LRUs together are bounded to
        # 384 MiB: 200 for surfaces + crossings, 136 for coordinates,
        # 24 for contour topology and 24 for authored strokes.
        self.replay_limit=200*1024**2-self.contours.crossing_limit
        self.matrices={}

    def _present_marks(self, marks):
        self.presentation.uniform_sampler('penImage',marks if marks is not None else self.lines)

    def _targets(self, width, height):
        if self.target_size == (width, height):
            return
        self.framebuffer = self.depth = self.surfaces = None
        # Four deterministic subpixel positions, without history trails.
        # Bound the auxiliary targets in extra-large or multi-monitor regions.
        self.edge_fb = self.edges = self.edge_key = None
        self.rate = 2 if width*height <= 2560*1600 and max(width,height) <= 4096 else 1
        extent = width*self.rate, height*self.rate
        self.surfaces = gpu.types.GPUTexture(extent, format='RGBA32F')
        self.depth = gpu.types.GPUTexture(extent, format='DEPTH_COMPONENT32F')
        self.line_fb = self.lines = self.line_key = None
        self.lines = gpu.types.GPUTexture((width,height), format='RGBA16F')
        self.line_fb = gpu.types.GPUFrameBuffer(color_slots=(self.lines,))

        self.framebuffer = gpu.types.GPUFrameBuffer(depth_slot=self.depth, color_slots=self.surfaces)
        self.target_size = (width, height)
        self.surface_key = None

    def _replay_batch(self, row):
        key = (row.data.as_pointer(), id(row.positions), id(row.triangles))
        cached = self.replay_batches.get(key)
        if cached is not None and cached[2] is row.positions and cached[3] is row.triangles:
            self.replay_batches.move_to_end(key)
            return cached[0]
        if not len(row.triangles):
            return None
        pos, tri = row.positions, row.triangles
        slot = self.replay_indices.get(id(tri))
        prior = slot[1] if slot is not None and slot[0] is tri else None
        surface,index,buffer = _position_batch(self.surface, pos, tri, self.shared, prior)
        batch = key,surface,index,None,buffer
        shared = batch[2] is not None
        cost = pos.nbytes + (0 if shared else tri.nbytes) + 512
        if cost + (tri.nbytes if shared else 0) > self.replay_limit:
            return batch
        # Charge a shared topology once. Evicting its last user can change
        # the cost of the incoming row, which may itself reuse that topology.
        def extra():
            return tri.nbytes if shared and id(tri) not in self.replay_indices else 0
        while self.replay_bytes + cost + extra() > self.replay_limit:
            (old, charge, _, old_tri) = self.replay_batches.popitem(last=False)[1]
            self.replay_bytes -= charge
            if old[2] is not None:
                entry = self.replay_indices[id(old_tri)]
                entry[2] -= 1
                if not entry[2]:
                    self.replay_bytes -= old_tri.nbytes
                    del self.replay_indices[id(old_tri)]
        self.replay_bytes += cost + extra()
        if shared:
            self.replay_indices.setdefault(id(tri),[tri,batch[2],0])[2] += 1
        # Both arrays stay strongly pinned until eviction.
        self.replay_batches[key] = (batch, cost, pos, tri)
        return batch

    @_slot_draw
    def draw(self, context, members, epoch, settings, mode, background=None, *, plan=None,
             draw_marks=True, replay=None, defer_mark_rebuild=False, prime_marks=False, crossing_geometry=None):
        region, view = context.region, context.region_data
        width, height = region.width, region.height
        cold = self.scene_key is None
        self._targets(width, height)
        hidden=False
        if (settings.style_mode=='PRESET' and plan is not None and settings.opacity>0. and
                (settings.visibility=='HIDDEN' or (self.use_underlay and settings.visibility=='BOTH'))):
            from .motion_mask import Blockers, Underlay, hidden_plan
            if plan is not self.hidden_source or settings.visibility!=self.hidden_mode:
                self.hidden_plan=hidden_plan(plan)
                self.hidden_source=plan
                self.hidden_mode=settings.visibility
                self.blockers=Blockers() if self.hidden_plan else None
                self.underlay=Underlay(self.hidden_plan) if self.hidden_plan and self.hidden_mode=='BOTH' else None
                self.contours.underlay=self.underlay_error=None
                self.marks.mask_image=self.contours.mask_image=None
                self.surface_key=None
            hidden=self.hidden_plan is not None and self.hidden_mode=='HIDDEN'
            if hidden:
                plan=self.hidden_plan
        elif self.hidden_source is not None:
            self.blockers=self.hidden_plan=self.hidden_source=None
            self.underlay=self.contours.underlay=self.hidden_mode=None
            self.marks.mask_image=self.contours.mask_image=None
            self.surface_key=None
        graph = context.evaluated_depsgraph_get()
        if replay is None and self.replay_batches:
            self.replay_batches.clear()
            self.replay_indices.clear()
            self.replay_bytes = 0
        source_key = (epoch, members, replay.number) if replay is not None else (epoch, members)
        masked_mode = holdout.viewport_enabled(context)
        from .addon import _style_signature
        if replay is not None:
            # A replay data block is shared only after verification of all
            # static attributes: face slots, topology and color included.
            # Positions, float vectors and UVs are not paint inputs here.
            styles = tuple((pointer,row.source.as_pointer(),row.data.as_pointer(),masked_mode and row.holdout,
                            tuple(m.as_pointer() if m is not None else 0 for m in row.materials))
                           for pointer,row in replay.surface_rows.items())
            mask_key = ('replay',styles,width,height,masked_mode,replay.overlay['signature'],
                        tuple(replay.overlay['amounts'].items()))
        else:
            mask_key = (source_key,width,height,masked_mode,context.mode,
                        _style_signature(settings,ignore_width_multiplier=True))
        refresh_marks=same_ink=False
        if mask_key != self.mask_key or plan is not self.mask_plan:
            columns = None
            if self.repose and replay is None:
                try:
                    columns = _live_ink_columns(context,graph,members,settings,plan,(width,height),previous=self.ink_columns)
                except (AttributeError, IndexError, ValueError, TypeError, KeyError, ReferenceError, MemoryError, RuntimeError):
                    columns = None
            same_ink = (columns is not None and self.mask_plan is plan and self.mask_key is not None
                        and mask_key[1:]==self.mask_key[1:] and columns==self.ink_columns)
            if not same_ink:
                refresh_marks=self.template is not None
                self.template = self.live_rows = None
                old_partial=getattr(self.palette,'gates',{}).keys()
                try:
                    selected,self.palette = _outline_members(context, graph, members, settings, plan, replay)
                    self.paint_error = None
                except (ValueError, KeyError, TypeError, AttributeError, IndexError, MemoryError, RuntimeError) as exc:
                    import warnings
                    self.paint_error = str(exc)
                    warnings.warn('Motion brush fallback: ' + str(exc),RuntimeWarning)
                    selected,self.palette,columns = (frozenset() if hidden else None),{},None
                self.paint_version += 1
                if selected != self.outlined or old_partial!=getattr(self.palette,'gates',{}).keys():
                    self.surface_key = None
                self.outlined=selected
            self.ink_columns=columns
            self.mask_key, self.mask_plan = mask_key, plan
            if self.blockers is not None and not same_ink:self.surface_key=None
        view_key = (source_key, tuple(v for row in view.perspective_matrix for v in row), masked_mode)
        update_surface = self.surface_key != view_key
        if update_surface:
            if self.scene_key != source_key:
                live = {}
                if replay is not None:
                    # Release previous-frame pins before allocating a fresh batch.
                    self.batches = {}
                for pointer, data_pointer, name in members:
                    if replay is not None:
                        row = replay.surface_rows.get(pointer)
                        if row is not None:
                            batch = self._replay_batch(row)
                            if batch is not None:
                                live[pointer] = batch
                        continue
                    obj = context.view_layer.objects.get(name)
                    if obj is None:
                        continue
                    evaluated = obj.evaluated_get(graph)
                    mesh = evaluated.data
                    if mesh is None:
                        continue
                    batch = _mesh_batch(self.surface, mesh, self.batches.get(pointer), self.shared,
                                        ink_equal=same_ink,track=self.ink_columns is not None)
                    if batch is not None:
                        live[pointer] = batch
                self.batches = live
                self.scene_key = source_key
                self.live_rows = None
                if replay is None and self.template is not None:
                    self.live_rows = self.marks.repose(context,graph,members,live,self.template)
            target = width*self.rate, height*self.rate
            transforms={} if self.blockers is not None else None
            with _gpu_state(*target), self.framebuffer.bind():
                gpu.state.viewport_set(0, 0, *target)
                gpu.state.depth_test_set('LESS_EQUAL')
                gpu.state.depth_mask_set(True)
                gpu.state.blend_set('NONE')
                self.framebuffer.clear(color=(0, 0, 0, 0), depth=1.0)
                self.matrices={}
                self.contours.worlds={}
                self.surface.bind()
                self.surface.uniform_float('perspective', float(view.is_perspective))
                for i, (pointer, _, name) in enumerate(members, start=1):
                    batch = self.batches.get(pointer)
                    if batch is None:
                        continue
                    if replay is None:
                        obj = context.view_layer.objects.get(name)
                        world = obj.evaluated_get(graph).matrix_world
                        masked = masked_mode and holdout.masked(obj, context.view_layer)
                    else:
                        row = replay.surface_rows[pointer]
                        world = row.world
                        masked = masked_mode and row.holdout
                    mvp,eye=view.perspective_matrix @ world, -(view.view_matrix @ world)[2]
                    if transforms is not None:transforms[pointer]=(mvp,eye)
                    outline = self.outlined is None or pointer in self.outlined
                    if not masked and outline:
                        self.matrices[pointer]=(mvp,eye)
                        if self.contours.world_checks:
                            self.contours.worlds[pointer]=(i,world.copy())
                    # A whole-object screen edge cannot honour a material gate.
                    # Negative IDs retain full depth and absolute ownership.
                    screen=outline and pointer not in getattr(self.palette,'gates',{})
                    ordinal=0.0 if masked else float(i if screen else -i)
                    self.surface.uniform_float('transform', mvp)
                    self.surface.uniform_float('eyeDepth', eye)
                    self.surface.uniform_float('objectId', ordinal)
                    batch[1].draw(self.surface)
        # Hide the one-time topology and spatial sorts behind the independent
        # mask and contact passes. Workers only see detached numeric arrays.
        pool=folds=orders=None
        if (replay is None and not self.contours.assets and self.matrices
                and self.contours.error is None):
            if self.contours.precise and not hidden:
                orders={}
            pool,folds=_prefetch_folds(self.batches,self.matrices,self.palette,orders)
        try:
            if update_surface and self.blockers is not None:
                stamp=(source_key,self.paint_version)
                self.contours.underlay=None
                try:
                    if hidden or self.underlay.prepare(context,graph,members,self.batches,settings,
                                                       replay,stamp,(width,height)):
                        self.blockers.prepare(context,graph,members,self.batches,replay,
                                              self.hidden_plan['_motion_blockers'],masked_mode,stamp)
                        mask=self.blockers.render(transforms,(width,height))
                        if hidden:
                            self.marks.mask_image=self.contours.mask_image=mask
                        else:
                            self.underlay.blockers=mask
                            self.underlay.transforms=transforms
                            self.contours.underlay=self.underlay
                    self.underlay_error=None
                except (ValueError,IndexError,KeyError,MemoryError,TypeError,AttributeError,
                        ReferenceError,OverflowError,RuntimeError) as exc:
                    if hidden:raise
                    if self.underlay_error!=str(exc):
                        import warnings
                        warnings.warn('Motion hidden-line fallback: '+str(exc),RuntimeWarning)
                    self.underlay_error=str(exc)
            if update_surface:
                self.surface_key = view_key
                self.frame_count += 1
            ready_marks=before_join=None
            if (cold and prime_marks and pool is not None and replay is None and not hidden
                    and self.ink_columns is not None and self.template is None and self.live_rows is None
                    and plan is not None and context.mode=='OBJECT' and settings.style_mode=='PRESET'
                    and settings.visibility!='HIDDEN' and self.marks.capture_key is None):
                def before_join(order):
                    nonlocal ready_marks
                    # Speculation cannot disable contacts. Re-run a failed
                    # capture at the ordinary marks call, outside its handler.
                    try:
                        color=settings.line_color
                        if (settings.opacity<=0. or settings.width_multiplier<=0.
                                or (len(color)==4 and color[3]<=0.)
                                or (settings.groups and not any(g.enabled for g in settings.groups))):
                            return
                        ready_marks=self.marks._start_visible(order,context,graph,members,
                                                              source_key,settings,plan,mask_key[-1])
                    except Exception:
                        ready_marks=None
            live = (graph,self.batches,self.paint_version,not self.matrices,pool,before_join)
            self.contours.bind_crossings(context,crossing_geometry,settings,plan,mask_key,members,replay,live)
            self.contours.bind(self.batches, members, (self.scene_key,self.paint_version), replay,
                               tuple(self.matrices),self.palette,folds)
            width_px = settings.line_width * (settings.width_multiplier if settings.style_mode == 'PRESET' else 1.0)
            footprint = 2.0 / (height * self.rate * max(1.e-8, abs(view.window_matrix[1][1])))
            basic = settings.style_mode == 'BASIC'
            visibility = settings.visibility if basic or hidden else 'VISIBLE'
            edge_key = (self.frame_count, width_px, footprint, view.is_perspective, self.contours.generation,visibility)
            if self.edge_key != edge_key:
                color = settings.line_color
                self.contours.draw(self.surfaces,self.matrices,(width,height),width_px,footprint,view.is_perspective,
                                   settings.width_multiplier if settings.style_mode=='PRESET' else 1.,
                                   (*color[:3],settings.opacity*(color[3] if len(color)>3 else 1.)),
                                   settings.style_mode=='PRESET' or settings.open_edges,view,visibility,orders=orders)
        finally:
            if pool is not None:pool.shutdown(wait=True,cancel_futures=True)
        if self.edge_key != edge_key:
            # Prefer true geometric boundaries for fully admitted painted
            # meshes. Retain the screen-space path for BASIC, unsupported
            # materials, missing buffers, device limits and oversized meshes.
            self.primary = (visibility=='HIDDEN' or
                            (self.use_geometry and (settings.style_mode=='PRESET' or visibility=='BOTH')
                            and self.contours.output is not None
                            and len(self.contours.rows)==len(self.matrices)
                            and (basic or all(row[-2] is not None for row in self.contours.rows))))
            if not self.primary:
                target = width*self.rate, height*self.rate
                if self.edge_shader is None:
                    self.edge_shader = _edge_shader()
                if self.edges is None:
                    self.edges = gpu.types.GPUTexture(target,format='RG8')
                    self.edge_fb = gpu.types.GPUFrameBuffer(color_slots=(self.edges,))
                with _gpu_state(*target), self.edge_fb.bind():
                    gpu.state.viewport_set(0, 0, *target)
                    gpu.state.depth_mask_set(False)
                    gpu.state.depth_test_set('NONE')
                    gpu.state.blend_set('NONE')
                    self.edge_shader.bind()
                    self.edge_shader.uniform_sampler('surfaces', self.surfaces)
                    self.edge_shader.uniform_float('options', (width_px*self.rate, 0., float(view.is_perspective), footprint))
                    self.screen.draw(self.edge_shader)
            self.edge_key = edge_key
        viewport = gpu.state.viewport_get()
        blend, depth = gpu.state.blend_get(), gpu.state.depth_test_get()
        try:
            gpu.state.blend_set('ALPHA_PREMULT')
            gpu.state.depth_test_set('NONE')
            color = settings.line_color
            alpha = settings.opacity * (color[3] if len(color) == 4 else 1.0)
            if (settings.visibility == 'HIDDEN' and (not (basic or hidden) or self.contours.output is None)
                    or (basic and not settings.silhouette)):
                alpha = 0.
            if settings.style_mode == 'PRESET' and settings.groups and not any(g.enabled for g in settings.groups):
                alpha = 0.
            marks = None
            # BASIC can show author marks without a silhouette. A hidden-only
            # or transparent pass must never inherit an earlier color buffer.
            show_marks = ((basic or hidden or settings.visibility!='HIDDEN') and settings.opacity>0. and
                          (basic or hidden or alpha>0.))
            self.marks.atlas=self.contours.local.atlas if self.contours.local is not None else None
            self.marks.atlas_key=self.contours.local.atlas_key if self.contours.local is not None else None
            if hidden:
                draw_marks=True
                defer_mark_rebuild=False
            # An edit view intentionally has no live pose template. Give
            # its first still the same marks as the preparing pass while
            # retaining the existing bounded admission on large scenes.
            cold_edit = (cold and prime_marks and context.mode=='EDIT_MESH' and plan is not None
                         and len(members)<=128 and len(plan['groups'])<=12
                         and sum(len(b[0][1]) for b in self.batches.values())<=400000)
            if cold_edit or ((prime_marks or refresh_marks) and self.ink_columns is not None and self.template is None):
                draw_marks=True
                defer_mark_rebuild=False
            # If no contour can provide first feedback, admit current marks
            # on this draw too (e.g. a BASIC mark-only drawing).
            if (show_marks and replay is None and
                    (not self.matrices or (settings.style_mode=='BASIC' and not settings.silhouette))):
                draw_marks=True
                defer_mark_rebuild=False
            if show_marks and self.live_rows is not None:
                marks = self.marks.draw_pose(context,viewport,(source_key,self.paint_version,masked_mode),
                                             settings,self.surfaces,self.live_rows)
            elif show_marks and (draw_marks or (replay is None and self.marks.prepared is not None)
                                 or getattr(replay,'mark_pose',None) is not None):
                marks = self.marks.draw(context, graph, members, source_key, settings, self.surfaces, viewport,
                                        plan=plan, replay=replay, reuse_only=not draw_marks, ready=ready_marks,
                                        style_key=mask_key[-1] if replay is None else None,
                                        defer_rebuild=defer_mark_rebuild and alpha > 0. and width_px > 0.)
                if self.ink_columns is not None and self.template is None:
                    self.template=self.marks.template_for(source_key,plan,viewport[2:],mask_key[-1],masked_mode)
            line_key = (edge_key, tuple(color[:3]), alpha, self.marks.rendered_key if marks is not None else None)
            if line_key != self.line_key:
                with _gpu_state(width,height), self.line_fb.bind():
                    gpu.state.viewport_set(0,0,width,height)
                    gpu.state.depth_mask_set(False)
                    gpu.state.depth_test_set('NONE')
                    gpu.state.blend_set('NONE')
                    self.contour.bind()
                    eye_line=self.contours.output if alpha>0 else None
                    unused=self.surfaces if self.primary else self.edges
                    self.contour.uniform_sampler('edges', unused)
                    self.contour.uniform_sampler('outline',eye_line if eye_line is not None else unused)
                    self.contour.uniform_sampler('marks', marks if marks is not None else unused)
                    extra=self.marks.automatic if marks is not None else None
                    self.contour.uniform_sampler('autoMarks',extra if extra is not None else unused)
                    self.contour.uniform_float('rect', (0,0,width,height))
                    self.contour.uniform_float('ink', (*color[:3], alpha))
                    self.contour.uniform_float('options', (width_px, (2. if self.primary else 1.) if eye_line is not None else 0., 2. if extra is not None else float(marks is not None), self.rate))
                    self.screen.draw(self.contour)
                self.line_key = line_key
            checker = mode == 'LINES' and not (background and background.get('enabled'))
            self.presentation.bind()
            self.presentation.uniform_sampler('lines', self.lines)
            self._present_marks(marks)
            self.presentation.uniform_float('rect', viewport)
            self.presentation.uniform_float('options', (max(.001,alpha*min(1.,width_px)), float(checker), 0., 0.))
            bg = (0, 0, 0, 0) if mode == 'OVERLAY' else (1, 1, 1, 1)
            if mode != 'OVERLAY' and background and background.get('enabled'):
                bg = background['rgba']
            self.presentation.uniform_float('paper', bg)
            self.screen.draw(self.presentation)
        finally:
            gpu.state.depth_test_set(depth)
            gpu.state.blend_set(blend)



def _prefetch_folds(batches,active,palette,orders=None):
    import os
    if os.environ.get('TOON_VIEWPORT_PARALLEL_FOLDS')=='0':return None,None
    jobs=[]
    budget=400_000
    for key in active:
        if key not in batches:continue
        vertices,triangles=batches[key][0]
        size=len(triangles)
        if (8192<=size<=budget and type(triangles) is np.ndarray
                and triangles.dtype==np.int32):
            jobs.append((key,triangles,len(vertices)))
            budget-=size
    if not jobs:return None,None
    pool=None
    try:
        from concurrent.futures import ThreadPoolExecutor
        pool=ThreadPoolExecutor(max_workers=min(3,len(jobs)),thread_name_prefix='toon-fold')
        jobs.sort(key=lambda item:len(item[1]),reverse=True)
        work={key:pool.submit(_rows,tris,n,True,getattr(palette,"gates",{}).get(key),
                              key in getattr(palette,'fans',{})) for key,tris,n in jobs}
        if orders is not None:
            from .motion_contact import _order
            for key,tris,n in jobs:
                pos=batches[key][0][0]
                if (palette.get(key) is not None and type(pos) is np.ndarray
                        and pos.dtype==np.float32 and 0<n<=3*len(tris)):
                    orders[key]=(pos,tris,pool.submit(_order,pos,tris,local=True))
        return pool,work
    except (OSError,RuntimeError,MemoryError):
        if pool is not None:pool.shutdown(wait=True,cancel_futures=True)
        if orders is not None:orders.clear()
        return None,None


def _flip_parts(rows):
    # Stock order: all manifold rows, then all open rows (last column -1).
    lo,hi=0,len(rows)
    while lo<hi:
        mid=(lo+hi)//2
        if rows[mid,3]<0:hi=mid
        else:lo=mid+1
    return rows[:lo],rows[lo:]


def _flip_rows(old,tri,previous,n,gate,fan):
    """Optional exact update from the *immediately previous* CPU row table.

    All altered supports have both endpoints in S. Re-evaluate all half-edges
    on S x S including their unchanged incident faces, in original face order.
    Restrict before merging, since other edges lack complete incidence.
    """
    if (previous is None or old is None or (fan and gate is None)
            or (gate is not None and type(gate) is not bytes)
            or type(tri) is not np.ndarray or type(old) is not np.ndarray
            or not 8192<=len(tri)<=400000 or not 0<n<=1<<21
            or tri.dtype!=np.int32 or old.dtype!=np.int32 or tri.shape!=(len(tri),3)
            or tri.shape!=old.shape or previous.flags.writeable
            or previous.dtype!=np.float32 or previous.shape!=(len(previous),4)):
        return None
    try:
        diff=(old[:,0]!=tri[:,0])|(old[:,1]!=tri[:,1])|(old[:,2]!=tri[:,2])
        if not 0<np.count_nonzero(diff)<=32:return None
        d=np.flatnonzero(diff)
        ids=np.unique(np.r_[old[d].ravel(),tri[d].ravel()])
        if ids[0]<0 or ids[-1]>=n or len(ids)>96:return None
        # Previous triangles were admitted by _rows, and only the changed
        # indices can leave range. Explicitly check again before indexing.
        if tri.min()<0 or tri.max()>=n:return None
        flag=np.zeros(n,np.uint8)
        flag[ids]=1
        touched=flag[tri[:,0]]+flag[tri[:,1]]+flag[tri[:,2]]>=2
        if np.count_nonzero(touched)>4096:return None
        subset=np.flatnonzero(touched)
        local=None
        if len(subset):
            gates=None
            if gate is not None:
                gates=np.frombuffer(gate,np.int32).reshape(-1,len(tri))[:,subset].tobytes()
            local=_rows(tri[subset],n,True,gates,False)
        if local is None:
            local=np.empty((0,4),np.float32)
        else:
            local=local[(flag[local[:,0].astype(np.int32)]&flag[local[:,1].astype(np.int32)])!=0]
        chunks=[]
        first=ids.astype(np.float32)
        for a,b in zip(_flip_parts(previous),_flip_parts(local)):
            offset=0
            start=np.searchsorted(a[:,0],first)
            end=np.searchsorted(a[:,0],first,'right')
            left=np.searchsorted(b[:,0],first)
            right=np.searchsorted(b[:,0],first,'right')
            if (end-start).sum()>8192:return None
            for p,q,u,w in zip(start,end,left,right):
                if p==q and u==w:continue
                chunks.append(a[offset:p])
                old_group=a[p:q]
                kept=old_group[flag[old_group[:,1].astype(np.int32)]==0]
                both=np.concatenate((kept,b[u:w]))
                chunks.append(both[np.argsort(both[:,1])])
                offset=q
            chunks.append(a[offset:])
        total=sum(map(len,chunks))
        if not 0<total<=3*len(tri) or total*16>12*1024**2:return None
        return np.concatenate(chunks)
    except (IndexError,ValueError,TypeError,MemoryError,OverflowError):
        return None


def _rows(triangles, vertex_count, include_open=False, gate=None, junctions=False):
    """All manifold folds of this exact tessellation, including diagonals.

    Sorting packed positive half-edges groups the endpoints. Keep an edge
    only when exactly two different opposite vertices support it. An
    eligible object brush may also compare signed junction supports.
    Work on the private mesh batch for the first motion or a replayed pose.
    """
    count = len(triangles)
    if (not count or count > 400_000 or not 0 < vertex_count <= 1 << 21 or
            triangles.ndim != 2 or triangles.shape[1] != 3 or
            triangles.min() < 0 or triangles.max() >= vertex_count):
        return None
    # A collapsed face contributes no half-edges. Otherwise (a,a,b)
    # would count twice against a valid adjacent open edge (a,b,c).
    usable = ((triangles[:,0]!=triangles[:,1]) & (triangles[:,1]!=triangles[:,2]) &
              (triangles[:,2]!=triangles[:,0]))
    if not usable.all():
        if not usable.any():return None
        if gate is not None:
            gate=np.frombuffer(gate,np.int32).reshape(-1,count)[:,usable].tobytes()
        triangles=triangles[usable]
        count=len(triangles)
    # Three 21-bit unsigned vertex IDs. Ascending endpoint IDs ensure the
    # result is independent of face orientation and triangle order.
    packed = np.empty((3, count), np.int64)
    if gate is not None:
        # 400,000 faces fit in 19 bits. Reserve two high bits for the
        # corner to retain lexicographic order without per-edge division.
        slots = np.frombuffer(gate,np.int32).reshape(-1,count)
        faces = np.arange(count,dtype=np.int64)
    for i in range(3):
        a, b = triangles[:,i], triangles[:,(i+1)%3]
        item = packed[i]
        np.minimum(a,b,out=item)
        item <<= 21
        item |= np.maximum(a,b)
        item <<= 21
        item |= triangles[:,(i+2)%3] if gate is None else (faces+(i<<19))
    packed = packed.ravel()
    packed.sort()
    # The middle entries of runs longer than two cannot be manifold.
    pair = ((packed[:-1] ^ packed[1:]) >> 21) == 0
    valid = pair.copy()
    valid[1:] &= ~pair[:-1]
    valid[:-1] &= ~pair[1:]
    if gate is None:valid &= packed[:-1] != packed[1:]
    ids = np.flatnonzero(valid)
    opened = ()
    if include_open:
        single = np.ones(len(packed), bool)
        single[1:] &= ~pair
        single[:-1] &= ~pair
        opened = np.flatnonzero(single)
    mask = (1 << 21) - 1
    if gate is not None:
        def support(k):
            half=packed[k]&mask
            face=half&((1<<19)-1)
            # Opposite corners of edges 0,1,2 are respectively -1,0,1.
            return face,triangles[face,(half>>19)-1]
        left,x=support(ids)
        right,y=support(ids+1)
        open_face,z=support(opened) if len(opened) else (None,None)
        closed_ok=np.zeros(len(ids),bool)
        open_ok=np.zeros(len(opened),bool)
        for table in slots:
            # Lowest rank claims the edge even if that brush is off.
            closed_ok |= (np.minimum(table[left],table[right])&1)!=0
            if len(opened):open_ok |= (table[open_face]&2)!=0
        closed_ok &= x!=y
        ids=ids[closed_ok]
        if len(opened):opened=opened[open_ok]
    total = len(ids)+len(opened)
    extra=None
    if junctions and gate is None:
        from .motion_occlusion import fan_rows
        extra=fan_rows(triangles,vertex_count,packed,pair)
    if not total:
        return extra
    rows = np.empty((total,4),np.float32)
    def fill(dest, indices):
        halves = packed[indices]
        dest[:,0] = halves >> 42
        dest[:,1] = (halves >> 21) & mask
        dest[:,2] = halves & mask
    fill(rows[:len(ids)],ids)
    if gate is not None:
        # Match the order of the uniform path, including coplanar ties.
        rows[:len(ids),2]=np.minimum(x,y)[closed_ok]
        rows[:len(ids),3]=np.maximum(x,y)[closed_ok]
    else:
        rows[:len(ids),3] = packed[ids+1] & mask
    if len(opened):
        fill(rows[len(ids):],opened)
        if gate is not None:rows[len(ids):,2]=z[open_ok]
        rows[len(ids):,3] = -1
    return np.concatenate((rows,extra)) if extra is not None else rows


def _image(rows):
    """Linear 2048-texel pitch shared by stroke, mask and visibility shaders.

    A short buffer only has row zero, so the same addressing is valid.
    The separate indirect intersection image has a 1024-texel pitch.
    """
    w=min(len(rows),2048)
    h=(len(rows)+w-1)//w
    buf=np.empty((w*h,4),np.float32)
    buf[:len(rows),:rows.shape[1]]=rows
    if rows.shape[1]==3:buf[:,3]=1.
    buf[len(rows):]=0.
    return _upload_rgba(buf,w,h)


def _upload_rgba(buf,w,h):
    tex=gpu.types.GPUTexture((w,h),format='RGBA32F',
        data=gpu.types.Buffer('FLOAT',(h,w,4),buf.reshape(h,w,4)))
    tex.filter_mode(False)
    return tex



def _live_coordinates(pos, field):
    """Current xyz and width, in the exact padded texture layout of _image.

    Keep separate column copies for a strided xyz->xyzw scatter: each is
    a long equal-dtype vector. Small 2D inner loops cost more here. Fill
    the last partial row, including its alpha, exactly as in _image.
    """
    n=len(pos)
    w=min(n,2048)
    h=(n+w-1)//w
    pixels=np.empty((h*w,4),np.float32)
    dst=pixels[:n]
    dst[:,0]=pos[:,0]
    dst[:,1]=pos[:,1]
    dst[:,2]=pos[:,2]
    dst[:,3]=field[:,0] if field is not None else 1.
    pixels[n:]=0.
    return _upload_rgba(pixels,w,h)


def _lens_buffer(values):
    block=np.asarray(values, np.float32)
    return gpu.types.GPUUniformBuf(gpu.types.Buffer('FLOAT',block.shape,block))


def _shader(*,shadows=False):
    from .motion_distance import CONTOUR
    info=gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0,'VEC2','corner')
    info.typedef_source('struct LensParameters { vec4 lens; };')
    info.uniform_buf(0,'LensParameters','motionCamera')
    info.push_constant('MAT4','mvp')
    info.push_constant('VEC4','eyeDepth')
    info.push_constant('VEC4','dimensions')
    info.push_constant('VEC4','policy')
    info.push_constant('VEC4','baseInk')
    info.sampler(0,'FLOAT_2D','topology')
    info.sampler(1,'FLOAT_2D','locations')
    info.sampler(2,'FLOAT_2D','surfaces')
    info.sampler(3,'FLOAT_2D','paintMap')
    info.sampler(4,'FLOAT_2D','blockers')
    if shadows:
        info.sampler(5,'FLOAT_2D','nearFaces')
        info.sampler(6,'FLOAT_2D','nearTree')
    vary=gpu.types.GPUStageInterfaceInfo('motion_silhouette')
    vary.flat('VEC4','a')
    vary.flat('VEC4','b')
    vary.flat('VEC2','outward')
    vary.flat('VEC2','radiusPair')
    vary.flat('VEC4','paint0')
    vary.flat('VEC4','paint1')
    vary.flat('VEC4','localA')
    vary.flat('VEC4','localB')
    info.vertex_out(vary)
    info.fragment_out(0,'VEC4','fragColor')
    info.depth_write('ANY')
    info.vertex_source("""
        vec4 fetchRow(sampler2D table, int i){
            ivec2 loc=(policy.w== -2. || policy.w== -4.)?
                ivec2(i&1023,i>>10):ivec2(i&2047,i>>11);
            return texelFetch(table,loc,0);
        }
    """ + CONTOUR + """
        bool slicePlane(float d0,float d1,inout vec2 limits) {
            if (min(d0,d1)>=0.0) return true;
            if (max(d0,d1)<0.0) return false;
            float t=d0/(d0-d1);
            if(d0<0.0) limits.x=max(limits.x,t);
            else limits.y=min(limits.y,t);
            return limits.x<limits.y;
        }
        void main(){
            gl_Position=vec4(2.0,2.0,2.0,1.0);
            a=vec4(0.0);b=vec4(0.0);outward=vec2(0.0);
            bool crossing=policy.w<0.0;
            vec4 u,v;
            vec2 widthPair;
            vec4 c2,c3;
            int fourth=0;
            int fan=0;
            ivec2 paintIds;
            if(crossing){
                int row=gl_InstanceID;
                if(policy.w== -2.0 || policy.w== -4.0){
                    if(float(row)>=texelFetch(topology,ivec2(0,576),0).x)return;
                    row=int(texelFetch(topology,ivec2(row%1024,577+row/1024),0).x);
                }
                int k=row*4;
                u=fetchRow(topology,k);
                v=fetchRow(topology,k+1);
                outward=vec2(u.w,v.w);
                vec4 recipe=fetchRow(topology,k+2);
                vec4 brush=fetchRow(topology,k+3);
                if(brush.w>0.0){
                    int extra=int(policy.x)*4+(int(brush.w)-1)*5;
                    vec3 d0=baseInk.xyz;
                    vec3 d1=d0;
                    if(policy.y>0.5){
                        d0=normalize(d0-fetchRow(topology,extra+2).xyz);
                        d1=normalize(d1-fetchRow(topology,extra+3).xyz);
                    }
                    vec4 faceA=fetchRow(topology,extra);
                    vec4 faceB=fetchRow(topology,extra+1);
                    float f=dot(faceA.xyz,d0);
                    float g=dot(faceB.xyz,d1);
                    bool second=baseInk.w>0.5 ? abs(g)<abs(f) : (f<=0.0 && g>0.0);
                    if(second){
                        recipe=fetchRow(topology,extra+4);
                        if(fetchRow(topology,extra+3).w>0.5)
                            brush.rgb=vec3(faceA.w,faceB.w,fetchRow(topology,extra+2).w);
                    }
                }
                widthPair=recipe.xy;
                paint0=vec4(brush.rgb,recipe.z);
                paint1=vec4(brush.rgb,recipe.w);
                if(max(widthPair.x,widthPair.y)<=0.0 || max(paint0.a,paint1.a)<=0.0)return;
            }else{
                ivec4 ids=ivec4(fetchRow(topology,gl_InstanceID));
                fan=ids.z>>21;
                ids.z&=2097151;
                u=fetchRow(locations,ids.x);v=fetchRow(locations,ids.y);
                widthPair=vec2(u.w,v.w);
                c2=mvp*vec4(fetchRow(locations,ids.z).xyz,1.0);
                c3=ids.w<0 ? c2 : mvp*vec4(fetchRow(locations,ids.w).xyz,1.0);
                fourth=ids.w;
                paintIds=ids.xy;
            }
            u.w=1.0;v.w=1.0;
            vec4 c0=mvp*u,c1=mvp*v;
            // Clip the actual stroke in homogeneous space. A supporting
            // vertex behind the camera does not invalidate its visible edge.
            vec2 limits=vec2(0.0,1.0);
            bool cut=c0.w<abs(c0.z) || c1.w<abs(c1.z);
            if(cut){
                if(!slicePlane(c0.w+c0.z,c1.w+c1.z,limits))return;
                if(!slicePlane(c0.w-c0.z,c1.w-c1.z,limits))return;
                vec4 x=mix(u,v,limits.x),y=mix(u,v,limits.y);
                u=x;v=y;
                x=mix(c0,c1,limits.x);y=mix(c0,c1,limits.y);
                // Ink widths/opacity vary along the projected edge. If
                // both original endpoints project, convert world fractions
                // before replacing their homogeneous coordinates.
                if(min(c0.w,c1.w)>0. && min(x.w,y.w)>0.)
                    limits=clamp(limits*c1.w/vec2(x.w,y.w),vec2(0.),vec2(1.));
                c0=x;c1=y;
            }
            if (min(c0.w,c1.w)<=0.0) return;
            vec2 p0=c0.xy/c0.w,p1=c1.xy/c1.w;
            // Keep centers within the largest supported footprint.
            if(any(greaterThan(max(min(p0,p1),-max(p0,p1)),vec2(1.0)+26.0/dimensions.xy)))return;
            vec2 d=(p1-p0)*dimensions.xy*0.5;
            vec2 n=vec2(-d.y,d.x);
            float span=length(d);
            if(span<0.001)return;
            if(!crossing && policy.w!=5.0){
                float f=dot(n,(c2.xy-p0*c2.w)*dimensions.xy);
                float g=dot(n,(c3.xy-p0*c3.w)*dimensions.xy);
                if(fan==3)g=-g;
                // In an axis view one adjacent triangle can project to
                // the edge itself. Only the other side spans visible area.
                // Reject opposite occupied half-planes and edge-on pairs.
                if (f==0.0) f=g;
                if (f==0.0 || (g!=0.0 && (f<0.0)!=(g<0.0))) return;
                outward=-sign(f)*n/span;
                if(fan!=0)outward=vec2(0.);
            }
            // Negative modes are crossings. For outlines, bit zero
            // selects painted vertices. 2/4 are BASIC hidden/both.
            // 3/5 are masked hidden folds and sparse fixed creases.
            if (crossing || policy.w==1.0 || policy.w==3.0 || policy.w==5.0 || policy.w==6.0) {
                if(!crossing){
                    paint0=fetchRow(paintMap,paintIds.x);
                    paint1=fetchRow(paintMap,paintIds.y);
                    // Keep all components explicitly defined on every
                    // invocation. A partial branch on the flat varyings
                    // can mix unrelated pigment at non-junction pixels.
                    float isFan=float(fan!=0);
                    paint0=mix(paint0,vec4(baseInk.rgb,paint0.a*baseInk.a),isFan);
                    paint1=mix(paint1,vec4(baseInk.rgb,paint1.a*baseInk.a),isFan);
                    widthPair*=mix(1.0,dimensions.z,isFan);
                    if(fourth<0 && max(paint0.a,paint1.a)<=0.0) return;
                }
                paint0.a=abs(paint0.a); paint1.a=abs(paint1.a);
                if(cut){
                    vec4 old=paint0;
                    paint0=mix(old,paint1,limits.x);paint1=mix(old,paint1,limits.y);
                    widthPair=mix(widthPair.xx,widthPair.yy,limits);
                }
                // +/- encodes the table base and preserves policy.y>0.5
                // for perspective. Plain ink, crossings and hidden passes
                // retain the unmodified 0/1 flag and the old paint layout.
                if(policy.y>1. || policy.y<0.){
                    int base=int(policy.y>1.?policy.y-1.:-policy.y);
                    vec2 f0=contourGain(base,paintIds.x,fan!=0,p0,dot(eyeDepth,u));
                    vec2 f1=contourGain(base,paintIds.y,fan!=0,p1,dot(eyeDepth,v));
                    widthPair*=vec2(f0.x,f1.x);
                    paint0.a*=f0.y; paint1.a*=f1.y;
                }
                radiusPair=clamp(0.5*policy.z*widthPair,vec2(0.0),vec2(12.0));
            } else {
                if (fourth<0 && policy.z<0.5) return;
                paint0=baseInk;paint1=baseInk;
                radiusPair=vec2(dimensions.z);
            }
            float extent=max(radiusPair.x,radiusPair.y);
            if(extent<=0.0)return;
            if(crossing){
                localA=u;
                localB=v;
            }else if(policy.w==6.0){
                localA=vec4(u.xyz,float(paintIds.x));
                localB=vec4(v.xyz,float(paintIds.y));
            }
            a=vec4((p0+1.0)*0.5*dimensions.xy,dot(eyeDepth,u),c0.w);
            b=vec4((p1+1.0)*0.5*dimensions.xy,dot(eyeDepth,v),c1.w);
            vec2 offset=(d*(2.0*corner.x-1.0)+n*corner.y)*(extent+0.5)/span;
            gl_Position=vec4(mix(p0,p1,corner.x)+2.0*offset/dimensions.xy,0.0,1.0);
        }
    """)
    from .motion_occlusion import FRAGMENT,WORLD_FRAGMENT,DEPTH_BREAK
    local=FRAGMENT+WORLD_FRAGMENT if shadows else """
        int localBlock(vec2 c,float t,float z){return -1;}
        int centerContact(ivec2 ids,vec3 start,vec3 anchor,mat4 camera,vec3 eye,
                          vec2 uv,float z,float foot,float gap){return -1;}
    """
    from .motion_mask import MASK_TEST
    info.fragment_source(local+MASK_TEST+DEPTH_BREAK+"""
        void main(){
            vec2 d=b.xy-a.xy;
            float t=clamp(dot(gl_FragCoord.xy-a.xy,d)/dot(d,d),0.0,1.0);
            vec2 center=mix(a.xy,b.xy,t);
            vec2 off=center-gl_FragCoord.xy;
            float dist=length(off);
            float radius=mix(radiusPair.x,radiusPair.y,t);
            vec4 paint=mix(paint0,paint1,t);
            float alpha=paint.a*(clamp(0.5+radius-dist,0.0,1.0)-clamp(0.5-radius-dist,0.0,1.0));
            if(alpha<=0.0)discard;
            ivec2 dims=textureSize(surfaces,0);
            vec2 uv=center*(vec2(dims)/dimensions.xy);
            ivec2 p=clamp(ivec2(floor(uv)),ivec2(0),dims-1);
            vec4 hit=texelFetch(surfaces,p,0);
            off=uv-(vec2(p)+0.5);
            float z=mix(a.z,b.z,(t/b.w)/((1.0-t)/a.w+t/b.w));
            float foot=dimensions.w*(policy.y>0.5?abs(z):1.0);
            float slop=max(6.e-6,max(abs(z)*6.e-6,0.28*foot));
            // A wide stroke may have its centre just outside the depth
            // image. Never accept a large clamped extrapolation unless
            // that very plane independently predicts the centre depth.
            bool beyond=any(lessThan(uv,vec2(0.))) || any(greaterThanEqual(uv,vec2(dims)));
            if(policy.w<0.0){
                // The nearest sample can land on either support. Transfer
                // the depth on that plane to the precise stroke centre.
                if(abs(hit.x)==outward.x || abs(hit.x)==outward.y){
                    float diff=dot(hit.zw,off);
                    float plane=policy.y>0.5 ? hit.y/(1.0+hit.y*diff) : hit.y+diff;
                    if((abs(plane-hit.y)>8.0*foot && !(beyond && abs(z-plane)<=slop))
                       || (policy.y>0.5 && plane<=0.0))plane=hit.y;
                    if(z>plane+slop){
                        float depthGap=abs(z-hit.y);
                        if(policy.w> -2.5 || beyond || depthGap>96.*foot)discard;
                        if(depthGap>12.*foot && !depthBreak(p,dims,hit,foot))discard;
                        float u=(t/b.w)/((1.-t)/a.w+t/b.w);
                        vec3 start=mix(localA.xyz,localB.xyz,u);
                        if(centerContact(ivec2(outward),start,vec3(0.),mvp,eyeDepth.xyz,
                                         center*2./dimensions.xy-1.,z,foot,max(z-hit.y,z-plane))!=0)discard;
                    }
                }else if((hit.x!=0.0 || hit.y!=0.0) && z>hit.y)discard;
                gl_FragDepth=0.5*(1.0-alpha);
                fragColor=vec4(paint.rgb*alpha,alpha);
                return;
            }
            // A contour center can round to the far/background side.
            // Only a surface in front of that center can hide the stroke.
            // Sample the open side when a silhouette rounds to its
            // steeper incident face. Using the inside depth here can make
            // the contour self-occlude on alternating screen pixels.
            bool masked=policy.w==3.0 || policy.w==5.0;
            bool sameOwner=hit.x==policy.x || (masked && abs(hit.x)==abs(policy.x));
            float gap=z-hit.y;
            bool localTest=policy.w==6.0 && sameOwner && gap> -4.0*foot && gap<24.0*foot;
            // Far apart ribbons can meet in screen space. Limit longer
            // traces to actual depth breaks, not the whole hidden mesh.
            if(policy.w==6. && sameOwner && gap>=24.*foot && gap<96.*foot && !beyond)
                localTest=depthBreak(p,dims,hit,foot);
            // When the pixel centre lies on the projected silhouette, a
            // few rounding bits in the projection can swap the two depth
            // samples. They can be metres apart even on a single mesh.
            // Keep the centre plane in the uncertainty band and, if we
            // have the object's tree, resolve the tie on the actual ray.
            // This bound is in depth texels, independent of scene units.
            float side=dot(-off,outward);
            float roundoff=float(max(dims.x,dims.y))*4.76837158203125e-7;
            bool tie=abs(side)<=roundoff && dot(outward,outward)>0.5;
            bool verifyTie=tie && policy.w==6. && sameOwner && !beyond && z>hit.y+slop;
            if(sameOwner && side< -roundoff && z>hit.y+slop){
                ivec2 axis=abs(outward.x)>abs(outward.y)?
                    ivec2(sign(outward.x),0):ivec2(0,sign(outward.y));
                p=clamp(p+axis,ivec2(0),dims-1);
                hit=texelFetch(surfaces,p,0);
                off=uv-(vec2(p)+0.5);
                sameOwner=hit.x==policy.x || (masked && abs(hit.x)==abs(policy.x));
            }
            bool occluded=false;
            if(sameOwner){
                float slope=dot(hit.zw,off);
                float plane=policy.y>0.5?hit.y/(1.0+hit.y*slope):hit.y+slope;
                if(abs(plane-hit.y)>6.0*foot && !(beyond && abs(z-plane)<=slop))plane=hit.y;
                occluded=z>max(plane,hit.y)+slop;
            }else occluded=(hit.x!=0.0 || hit.y!=0.0) && z>hit.y;
            // A grazing hair ribbon can advance by many pixel footprints
            // between adjacent depth samples. Trace past that sample, never
            // clear a different foreground owner or an unvisited interval.
            if(verifyTie || (localTest && (!occluded || (sameOwner && !beyond && abs(z-hit.y)<96.0*foot)))){
                int contact=localBlock(center,(t/b.w)/((1.0-t)/a.w+t/b.w),z);
                if(contact>=0)occluded=contact>0;
            }
            if(policy.w!=4.0 && occluded!=(policy.w==2.0 || masked))discard;
            if(masked){
                if(maskBlocks(center,z,foot*float(dims.y)/dimensions.y,policy.y>0.5,slop))discard;
            }
            // A hidden stroke can only fill gaps in visible coverage.
            gl_FragDepth=(masked?0.5:0.)+0.5*(1.0-alpha);
            fragColor=vec4(paint.rgb*alpha,alpha);
        }
    """)
    s=gpu.shader.create_from_info(info)
    quad=batch_for_shader(s,'TRIS',{'corner':[(0,-1),(1,-1),(1,1),(0,1)]},
                          indices=((0,1,2),(0,2,3)))
    return s,quad


def _retain_live_contacts(owner, plan, mask_key, members):
    """Keep a successful live world-space table for this exact pose and style.

    The refined job publishes a second intersection representation after
    the first draw. Replacing the live table mid-orbit changes borderline
    visibility and re-uploads the same pose. Camera matrices, widths and
    support orientation still bind on every draw. Never revive an old
    table after a fallback, replay, membership or author-input change.
    """
    return (owner.crossing_plan is plan and owner.crossing_data is not None
            and owner.contacts.error is None and owner.contacts.texture is not None
            and owner.crossing_data[0] is owner.contacts.texture
            and owner.crossing_key==(mask_key,id(plan),members,True,None))


class Contours:
    mask_image=None
    underlay=None
    def __init__(self):
        self.assets={}
        self.flip_rows={}
        self.flip_hits=self.flip_trials=0
        self.fan_styles={}
        self.profile_offsets={}
        self.lens_key=self.lens=None
        self.program=None
        from os import environ
        self.crossings_enabled=environ.get('TOON_VIEWPORT_CROSSINGS')!='0'
        self.precise=environ.get('TOON_VIEWPORT_LOCAL_OCCLUSION')!='0'
        self.world_checks=environ.get('TOON_VIEWPORT_WORLD_OCCLUSION')!='0'
        self.worlds={}
        self.local=None
        self.local_error=None
        self.crossing_owner=self.crossing_plan=self.crossing_key=self.crossing_data=None
        from .motion_contact import Contacts
        self.contacts=Contacts()
        self.crossing_images=OrderedDict()
        self.crossing_cost=self.crossing_limit=0
        self.prepared = None
        self.generation = 0
        self.replay = OrderedDict()
        self.replay_cost = 0
        self.positions = OrderedDict()
        self.position_cost = 0
        self.size=self.color=self.depth=self.framebuffer=self.output=None
        self.rows=[]
        self.error = None

    def _disable(self, exc):
        # This enhancement is optional. The depth + ID pass remains usable
        # if the device cannot allocate or compile the extra buffers.
        import warnings
        self.error = str(exc)
        self.local=None
        self.worlds.clear()
        self.crossing_owner=self.crossing_plan=self.crossing_key=self.crossing_data=None
        self.crossing_images.clear()
        self.crossing_cost=0
        self.contacts.release()
        self.assets.clear()
        self.flip_rows.clear()
        self.profile_offsets.clear()
        self.lens_key=self.lens=None
        self.positions.clear()
        self.position_cost = 0
        self.replay.clear()
        self.replay_cost = 0
        self.rows.clear()
        self.generation += 1
        self.output = self.framebuffer = self.depth = self.color = self.program = None
        warnings.warn('Motion contour supplement disabled: ' + self.error, RuntimeWarning)

    def bind_crossings(self, context, geometry, settings, plan, mask_key, members, replay, live=None):
        if self.error is not None:
            return
        if replay is None and self.crossing_images:
            self.crossing_images.clear()
            self.crossing_cost=0
        data=getattr(geometry,'intersection_sources',None)
        src=(getattr(replay,'crossing_pose',None) if replay is not None
             else data.get('world') if data is not None else None)
        direct = src is None and live is not None
        valid=(self.crossings_enabled and (src is not None or direct) and plan is not None
               and settings.style_mode=='PRESET' and settings.intersection_enabled
               and settings.visibility!='HIDDEN' and settings.opacity>0.)
        if (valid and src is not None and replay is None and live is not None
                and _retain_live_contacts(self,plan,mask_key,members)):
            return
        if ((replay is not None and not direct) or not valid) and self.contacts.buffers:
            self.contacts.release()
        # A replay may have discarded an optional CPU intersection table.
        # Its static paint token does not distinguish different poses.
        if direct and replay is not None and self.crossing_images:
            self.crossing_images.clear()
            self.crossing_cost=0
        token=(mask_key,id(plan),members,direct,replay.number if direct and replay is not None else None) if valid else None
        if (token==self.crossing_key and
                (not valid or self.crossing_owner is src and self.crossing_plan is plan)):
            return
        self.crossing_owner=src if valid else None
        self.crossing_plan=plan if valid else None
        self.crossing_key=token
        self.crossing_data=None
        self.generation+=1
        if not valid:return
        try:
            from .intersection_strokes import motion_table
            from .addon import _map_amounts,_dash_patterns
            size=context.region.width,context.region.height
            if replay is not None and not direct:
                masked=holdout.viewport_enabled(context)
                image_key=(id(src),size)
                cached=self.crossing_images.get(image_key)
                if cached is not None and cached[0] is src and src.matches(replay,members,masked):
                    self.crossing_images.move_to_end(image_key)
                    self.crossing_data=cached[1]
                    return
                data=src.resolve(replay,members,size,masked)
            else:
                if direct:
                    try:
                        from .motion_contact import UNAVAILABLE
                        result=self.contacts.build(context,live[0],members,settings,plan,live[1],live[2],live[3],replay,live[4] if len(live)>4 else None,
                                                   live[5] if len(live)>5 else None)
                    except (ValueError, TypeError, KeyError, IndexError, MemoryError, RuntimeError,
                            ZeroDivisionError, OverflowError, AttributeError, ReferenceError) as exc:
                        self.contacts.disable(exc)
                    else:
                        if result is not UNAVAILABLE and (result is not None or not live[3]):
                            self.crossing_data=result
                            return
                    if self.contacts.mode in ('0','off') and not live[3] and replay is None:return
                    from .playback_cache import motion_crossings
                    geometry=motion_crossings(context,live[0],members,live[1],settings,plan,replay=replay)
                    if geometry is None:
                        self.crossing_key=None
                        return
                if replay is not None:
                    original=tuple((ptr,data_id,replay.surface_rows[ptr].source.name)
                                   for ptr,data_id,_ in members)
                    data=motion_table(geometry,plan,settings,replay.overlay['amounts'],
                                      replay.overlay['dashes'],original,size)
                else:
                    data=motion_table(geometry,plan,settings,_map_amounts(context.scene,plan),
                                      _dash_patterns(context.scene,plan),members,size)
            if data is not None:
                table,least,count=data
                image=_image(table)
                self.crossing_data=(image,count,least)
                charge=image.width*image.height*16+512
                if replay is not None and not direct and charge<=self.crossing_limit:
                    while self.crossing_cost+charge>self.crossing_limit:
                        self.crossing_cost-=self.crossing_images.popitem(last=False)[1][2]
                    self.crossing_images[image_key]=(src,self.crossing_data,charge)
                    self.crossing_cost+=charge
        except (ValueError, TypeError, KeyError, IndexError, MemoryError, RuntimeError,
                ZeroDivisionError, OverflowError, AttributeError, ReferenceError) as exc:
            import warnings
            self.crossing_key=None
            warnings.warn('Motion intersection fallback: '+str(exc),RuntimeWarning)

    def _crossings(self,view,gain,perspective):
        texture,count,least=self.crossing_data
        s,b=self.program
        s.uniform_float('mvp',view.perspective_matrix)
        s.uniform_float('eyeDepth',-view.view_matrix[2])
        eye=view.view_matrix.inverted_safe()
        facing=eye.translation if perspective else eye.col[2].xyz
        s.uniform_float('baseInk',(*facing,float(least)))
        s.uniform_sampler('topology',texture)
        s.uniform_sampler('locations',texture)
        s.uniform_sampler('paintMap',texture)
        capacity=65536 if texture is self.contacts.texture else count
        indirect=texture is self.contacts.texture
        route=-2. if indirect else -1.
        if self.local is not None and self.local.atlas is not None:
            s.uniform_sampler('nearTree',self.local.atlas)
            route-=2.
        s.uniform_float('policy',(float(capacity),float(perspective),gain,route))
        b.draw_instanced(s,instance_count=count)

    def _coordinates(self,pos,field,cache):
        token=id(pos),id(field)
        saved=self.positions.get(token) if cache else None
        if saved is not None and saved[0] is pos and saved[1] is field:
            self.positions.move_to_end(token)
            return saved[2]
        if (not cache and type(pos) is np.ndarray and pos.dtype==np.float32
                and len(pos)>=2048 and pos.shape==(len(pos),3)
                and (field is None or (type(field) is np.ndarray and field.dtype==np.float32
                     and field.ndim==2 and len(field)==len(pos) and field.shape[1]>0))):
            image=_live_coordinates(pos,field)
        elif field is None:
            image=_image(pos)
        else:
            inputs=np.empty((len(pos),4),np.float32)
            inputs[:,:3]=pos
            inputs[:,3]=field[:,0]
            image=_image(inputs)
        if cache:
            cost=image.width*image.height*16
            limit=136*1024**2
            if cost<=limit:
                while self.position_cost+cost>limit:
                    self.position_cost-=self.positions.popitem(last=False)[1][-1]
                self.positions[token]=(pos,field,image,cost)
                self.position_cost+=cost
        return image

    def bind(self, batches, members, key, replay, active, palette, prefetched=None):
        key = key, active
        if self.error is not None or key == self.prepared:
            return
        try:
            assets, rows = {}, []
            # Live mirrors and replay topology share the 24 MiB allowance.
            # Two generations, at most 12 MiB each; never retain replay rows.
            old_flips,self.flip_rows=self.flip_rows,{}
            if replay is not None:old_flips.clear()
            flip_budget=12*1024**2
            offsets = {}
            if replay is None and (self.replay or self.positions):
                self.positions.clear()
                self.position_cost = 0
                self.replay.clear()
                self.replay_cost = 0
            remaining = 400_000
            available = 48 * 1024**2
            wanted = set(active)
            for ordinal, (ptr, _, name) in enumerate(members, 1):
                if ptr not in wanted:
                    continue
                batch = batches.get(ptr)
                if batch is None:
                    continue
                if replay is not None:
                    source = replay.surface_rows.get(ptr)
                    if source is None:
                        continue
                    pos, tri = source.positions, source.triangles
                else:
                    pos, tri = batch[0]
                if len(tri) > remaining or len(pos) > 1 << 21:
                    continue
                # Open edges consume one half-edge. Reserve an upper bound
                # for coordinates + fold records including both row paddings.
                field = palette.get(ptr)
                profile = getattr(palette,'profiles',{}).get(ptr)
                if field is not None and len(field) != len(pos):
                    raise ValueError('Motion vertex field changed during evaluation')
                required = 16 * ((2 if field is not None else 1)*len(pos) + 3*len(tri) + 3*2047)
                # Preserve the geometry admission budget even if all brushes
                # have profiles. Profile storage has its own bounded allowance.
                if required > available:
                    continue
                available -= required
                remaining -= len(tri)
                old = self.assets.get(ptr)
                # Replays already intern exact triangle arrays. A blink can
                # flip a quad diagonal for one frame. Keep its own fold table
                # without evicting all adjacent poses, bounded to 24 MiB.
                gate=getattr(palette,'gates',{}).get(ptr)
                fan=ptr in getattr(palette,'fans',{})
                token = (id(tri),len(pos),gate,fan)
                saved = self.replay.get(token) if replay is not None else None
                mirror=None
                previous=old_flips.pop(ptr,None)
                eligible=(replay is None and 8192<=len(tri)<=400000
                          and (not fan or gate is not None) and type(tri) is np.ndarray
                          and tri.dtype==np.int32 and tri.flags.owndata and tri.flags.c_contiguous
                          and (gate is None or type(gate) is bytes))
                compatible=(eligible and previous is not None and old is not None
                            and old[7]==gate and fan==(ptr in self.fan_styles)
                            and len(old[3])==len(pos) and old[2]==len(previous))
                if saved is not None and saved[0] is tri:
                    self.replay.move_to_end(token)
                    indices, count = saved[1:3]
                elif (old and old[7]==gate and fan==(ptr in self.fan_styles)
                      and len(old[3])==len(pos) and (old[0] is tri or np.array_equal(old[0],tri))):
                    indices, count = old[1], old[2]
                    if compatible:mirror=previous
                else:
                    work=prefetched.get(ptr) if prefetched else None
                    folds=None
                    if compatible and work is None:
                        self.flip_trials+=1
                        folds=_flip_rows(old[0],tri,previous,len(pos),gate,fan)
                        if folds is not None:self.flip_hits+=1
                    if folds is None:
                        folds = work.result() if work is not None else _rows(tri,len(pos),True,gate,fan)
                    if eligible:mirror=folds
                    indices, count = (None,0) if folds is None else (_image(folds),len(folds))
                    if replay is not None and count:
                        cost = indices.width*indices.height*16 + tri.nbytes + (len(gate) if gate else 0)
                        limit = 24*1024**2
                        if cost <= limit:
                            while self.replay_cost + cost > limit:
                                self.replay_cost -= self.replay.popitem(last=False)[1][-1]
                            self.replay[token] = (tri, indices, count, cost)
                            self.replay_cost += cost
                coords = ink = None
                if count:
                    same = old and old[5] is field
                    if same and old[4] is not None and old[3] is pos:
                        coords=old[4]
                    else:
                        coords=self._coordinates(pos,field,replay is not None)
                    if field is not None:
                        if profile is not None:
                            offsets[ptr]=len(field)
                        if same and old[6] is not None:
                            ink=old[6]
                        else:
                            colors=field[:,1:]
                            ink=_image(colors if profile is None else np.vstack((colors,profile)))
                    rows.append((ptr,-ordinal if gate else ordinal,indices,coords,ink,count))
                assets[ptr] = tri, indices, count, pos, coords,field,ink,gate
                if (mirror is not None and mirror.flags.owndata and mirror.flags.c_contiguous
                        and mirror.nbytes+512<=flip_budget):
                    try:
                        mirror.setflags(write=False)
                        self.flip_rows[ptr]=mirror
                        flip_budget-=mirror.nbytes+512
                    except (MemoryError,ValueError):
                        pass
            self.assets, self.rows = assets, rows
            self.profile_offsets=offsets
            self.fan_styles=getattr(palette,'fans',{})
            self.prepared = key
            self.generation += 1
        except (RuntimeError, ValueError, TypeError, MemoryError, OverflowError) as exc:
            self._disable(exc)

    def draw(self, *args, orders=None):
        try:
            if self.precise and self.mask_image is None and self.assets and self.rows:
                try:
                    if self.local is None:
                        from .motion_occlusion import LocalTrees
                        self.local=LocalTrees()
                        self.program=_shader(shadows=True)
                    self.local.prepare(self.assets,self.prepared,orders)
                    self.local.pack(self.assets,self.worlds)
                    self._draw(*args)
                    return
                except (AttributeError, RuntimeError, ValueError, TypeError, MemoryError, OverflowError) as exc:
                    import warnings
                    self.program=self.local=None
                    self.precise=False
                    self.local_error=str(exc)
                    warnings.warn('Local visibility unavailable: '+str(exc),RuntimeWarning)
            elif self.local is not None:
                self.local=self.program=None
            self._draw(*args)
        except (RuntimeError, ValueError, TypeError, MemoryError, OverflowError) as exc:
            self._disable(exc)

    def _draw(self,surfaces,matrices,target,line_width,footprint,perspective,gain,ink,opened,view,visibility='VISIBLE'):
        from .motion_distance import lens_values
        self.output=None
        if (not self.rows and self.crossing_data is None and self.underlay is None) or line_width<=0.:return
        if self.program is None:self.program=_shader()
        lens=lens_values(view.window_matrix,perspective) if self.profile_offsets else (1.,1.,0.,0.)
        if lens!=self.lens_key:
            self.lens=_lens_buffer(lens)
            self.lens_key=lens
        if self.size!=target:
            self.framebuffer=self.color=self.depth=None
            self.color=gpu.types.GPUTexture(target,format='RGBA8')
            self.depth=gpu.types.GPUTexture(target,format='DEPTH_COMPONENT32F')
            self.framebuffer=gpu.types.GPUFrameBuffer(color_slots=(self.color,),depth_slot=self.depth)
            self.size=target
        with _gpu_state(*target),self.framebuffer.bind():
            gpu.state.viewport_set(0,0,*target)
            gpu.state.depth_test_set('LESS_EQUAL')
            gpu.state.depth_mask_set(True)
            gpu.state.blend_set('NONE')
            self.framebuffer.clear(color=(0,0,0,0),depth=1.0)
            self._submit(surfaces,matrices,target,line_width,footprint,perspective,gain,ink,opened,visibility)
            if self.crossing_data is not None:
                try:
                    self._crossings(view,gain,perspective)
                except (ValueError, TypeError, MemoryError, RuntimeError, OverflowError, ReferenceError) as exc:
                    # Preserve every contour already submitted into this
                    # attachment. Retry the isolated crossing path next draw.
                    if self.crossing_data[0] is self.contacts.texture:
                        self.contacts.disable(exc)
                    else:
                        import warnings
                        self.crossing_images.clear()
                        self.crossing_cost=0
                        warnings.warn('Motion crossing submission failed: '+str(exc),RuntimeWarning)
                    self.crossing_key=self.crossing_data=None
                    self.generation+=1
            if self.underlay is not None:
                try:
                    self.underlay.submit(self.program,perspective,gain)
                    self.submit_error=None
                except (ValueError,IndexError,KeyError,MemoryError,TypeError,AttributeError,
                        ReferenceError,OverflowError,RuntimeError) as exc:
                    # A failed optional layer must not disable the visible
                    # strokes already in this attachment.
                    if str(exc)!=getattr(self,'submit_error',None):
                        import warnings
                        warnings.warn('Motion hidden-line submission failed: '+str(exc),RuntimeWarning)
                    self.submit_error=str(exc)
                    self.underlay=None
        self.output=self.color

    def _submit(self,surfaces,matrices,target,line_width,footprint,perspective,gain,ink,opened,visibility):
        s,b=self.program
        s.bind()
        s.uniform_block('motionCamera',self.lens)
        s.uniform_float('dimensions',(*target,min(12.,.5*line_width),footprint))
        s.uniform_sampler('surfaces',surfaces)
        s.uniform_float('baseInk',ink)
        s.uniform_sampler('blockers',self.mask_image if self.mask_image is not None else surfaces)
        if self.local is not None:
            s.uniform_sampler('nearFaces',surfaces)
            s.uniform_sampler('nearTree',surfaces)
        mode={'VISIBLE':0.,'HIDDEN':2.,'BOTH':4.}[visibility]
        active_style=None
        for ptr,ordinal,indices,pos,ink_map,count in self.rows:
            if ptr not in matrices or (self.mask_image is not None and ink_map is None):continue
            mvp,depth=matrices[ptr]
            s.uniform_float('mvp',mvp)
            s.uniform_float('eyeDepth',depth)
            s.uniform_sampler('topology',indices)
            s.uniform_sampler('locations',pos)
            s.uniform_sampler('paintMap',ink_map if ink_map is not None else pos)
            style=self.fan_styles.get(ptr) if ink_map is not None else None
            if style!=active_style:
                scale,base=style if style is not None else (min(12.,.5*line_width),ink)
                s.uniform_float('dimensions',(*target,scale,footprint))
                s.uniform_float('baseInk',base)
                active_style=style
            route=mode+1. if ink_map is not None else mode
            if self.local is not None and route==1. and ptr in self.local.rows:
                entry=self.local.rows[ptr]
                s.uniform_sampler('nearFaces',entry[3])
                s.uniform_sampler('nearTree',entry[4])
                route=6.
            offset=self.profile_offsets.get(ptr,0)
            projection=1.+offset if perspective else -float(offset)
            s.uniform_float('policy',(ordinal,projection,gain if ink_map is not None else float(opened),route))
            b.draw_instanced(s,instance_count=count)
