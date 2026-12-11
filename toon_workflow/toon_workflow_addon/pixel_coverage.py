# SPDX-License-Identifier: GPL-3.0-or-later
"""Mother-owned screen-pixel footprint, without changing the Pencil backend.

The circular-source distance gets a normalized one-pixel box cross-section.
Long straight bands conserve Alpha-equivalent width, including widths below
one pixel. Capsule endpoints are an autonomous distance approximation, not an
exact two-dimensional area integral or a commercial Pencil coverage claim.
"""
import math
import numpy as np

PROFILE = 'pixel_box.v1'
_BACKEND_PROFILES = ('round_capsule.v1', 'extent_falloff.v1')
_MARKER = 'if(strokeCoverage.x>0.5){\n                    // Outer-extent diameter:'
_REPLACEMENT = '''if(strokeCoverage.x>1.5){
                    float footprint=strokeCoverage.y;
                    float halfFootprint=footprint*0.5;
                    coverage=clamp((radius+halfFootprint-distance)/footprint,0.0,1.0)
                            -clamp((halfFootprint-radius-distance)/footprint,0.0,1.0);
                    // Visibility cuts truncate the original stroke; they do
                    // not create new circular caps. Integrate each artificial
                    // longitudinal boundary over the same pixel footprint.
                    if(intervalClip.x>0.5 || intervalClip.y>0.5){
                        vec2 runDelta=intervalBounds.zw-intervalBounds.xy;
                        float runLength=length(runDelta);
                        if(runLength==0.0){coverage=0.0;}
                        else{
                            float along=dot(samplePosition-intervalBounds.xy,runDelta)/runLength;
                            float firstBox=clamp((along+halfFootprint)/footprint,0.0,1.0);
                            float lastBox=clamp((along-runLength+halfFootprint)/footprint,0.0,1.0);
                            float axial=intervalClip.x>0.5 && intervalClip.y>0.5
                                ?firstBox-lastBox:intervalClip.x>0.5?firstBox:1.0-lastBox;
                            coverage*=axial;
                        }
                    }
                }else if(strokeCoverage.x>0.5){
                    // Outer-extent diameter:'''


def footprint(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value != 1.0:
        raise ValueError('Pixel box uses a fixed one-output-pixel footprint')
    return float(value)


def validate_brushes(plan, group_ids):
    """The new distance footprint is qualified for circular simple brushes."""
    aliases = plan['raw']['request'].get('boundary_aliases', []) + plan['raw']['request'].get('intersection_aliases', [])
    active = {row['brush_id'] for row in aliases if row['group'] in group_ids}
    effects = plan['raw']['request'].get('brush_effects', {}).get('brushes', {})
    for actual in active:
        row = effects.get(actual)
        if row is None:
            continue  # The unmodified backend's plain circular stroke.
        shape, stroke = row['shape'], row['stroke']
        if (shape['type'] != 'SIMPLE' or shape['stretch'] != 1.0 or shape['stretch_random'] != 0.0
                or stroke['size'] != 1.0 or stroke['size_random'] != 0.0
                or stroke['stroke_size_random'] != 0.0 or stroke['distortion_enabled']):
            raise ValueError('Pixel box footprint requires an unscaled circular SIMPLE brush: '+actual)


def validate_dashes(plan, group_ids, patterns):
    """Dash endpoints need their own provenance before interval clipping."""
    aliases=plan['raw']['request'].get('boundary_aliases',[])+plan['raw']['request'].get('intersection_aliases',[])
    active={row['brush_id'] for row in aliases if row['group'] in group_ids}
    if any(patterns[actual]['mode']=='DASHED' and patterns[actual]['gap_length_px']>0
           for actual in active if actual in patterns):
        raise ValueError('Pixel box interval caps do not yet support dashed brush endpoints')


_DEFAULT_NUMPY_ERRORS = dict(divide='warn', over='warn', under='ignore', invalid='warn')


def _run_endpoints(order, edge_ids, lo, hi, epsilon):
    """Return each ordered piece's outer source interval endpoints."""
    edge = edge_ids[order]
    ordered_lo, ordered_hi, tolerance = lo[order], hi[order], epsilon[order]
    starts = np.ones(len(order),bool)
    starts[1:] = edge[1:] != edge[:-1]
    edge_starts = np.flatnonzero(starts)
    limit = int(np.diff(edge_starts,append=len(order)).max())
    prefix_end = np.arange(len(order),dtype=np.intp)
    stride = 1
    while stride < limit:
        earlier, present = prefix_end[:-stride],prefix_end[stride:]
        same_edge = edge[stride:] == edge[:-stride]
        # An equal endpoint keeps the first contributing primitive, exactly
        # as the scalar loop's strict "hi > run_hi" comparison.
        take_earlier = same_edge & (ordered_hi[earlier] >= ordered_hi[present])
        prefix_end[stride:] = np.where(take_earlier,earlier,present)
        stride *= 2
    previous = prefix_end[:-1]
    starts[1:] |= (ordered_lo[1:] > ordered_hi[previous] + np.maximum(tolerance[1:],tolerance[previous]))
    run_starts = np.flatnonzero(starts)
    run_stops = np.r_[run_starts[1:]-1,len(order)-1]
    ranks = np.cumsum(starts)-1
    # A positive gap starts above the entire preceding prefix. Thus no
    # earlier run can contribute the maximum endpoint of a new run.
    return order[run_starts[ranks]],order[prefix_end[run_stops[ranks]]]


def interval_layers(geometry, layers):
    """Mark artificial Object/Outline cut ends without modifying source rows.

    Union touching intervals of the same source edge before computing caps:
    fragments share a run footprint, so maximum-Alpha arbitration does not
    attenuate dense style subdivisions. Recompute after element selection;
    never bridge actual hidden gaps or borrow another category's support.
    Original captured Mesh-edge ends retain round joins even for short edges.
    This is continuous coverage, not a short-line or pixel-length rejection.
    Named paint, source alpha, width and category arrays are never rewritten.
    """
    result=[]
    for layer in layers:
        count=len(layer['world'])
        clips=np.zeros((count,2),np.float32)
        bounds=np.zeros((count,4),np.float32)
        if layer.get('coverage_profile') == PROFILE and 'preclassified' in layer:
            ids=np.flatnonzero(layer['preclassified'])
            if len(ids):
                meshes=np.asarray(layer['source_mesh_indices'])
                sources=np.asarray(layer['source_indices'])
                for mi in np.unique(meshes[ids]):
                    if not 0<=mi<len(geometry.meshes):
                        raise ValueError('Pixel interval needs captured source-mesh identity')
                    mesh=geometry.meshes[int(mi)]
                    selected=ids[meshes[ids]==mi]
                    edge_ids=sources[selected]
                    if np.any(edge_ids<0) or np.any(edge_ids>=len(mesh.edges)):
                        raise ValueError('Pixel interval source edge is outside captured mesh')
                    parent=np.asarray(mesh.vertices[mesh.edges[edge_ids]],np.float64)
                    ends=np.asarray(layer['world'][selected],np.float64)
                    delta=parent[:,1]-parent[:,0]
                    length2=np.einsum('ij,ij->i',delta,delta)
                    if np.any(length2==0):
                        raise ValueError('Pixel visibility interval requires a nonzero captured source edge')
                    u=np.einsum('ijk,ik->ij',ends-parent[:,0,None,:],delta)/length2[:,None]
                    forward=u[:,0]<=u[:,1]
                    lo=np.min(u,axis=1);hi=np.max(u,axis=1)
                    p=np.asarray(layer['projected'][selected,:,:2],np.float32)
                    first=np.where(forward[:,None],p[:,0],p[:,1])
                    last=np.where(forward[:,None],p[:,1],p[:,0])
                    # Bound arithmetic roundoff in source-u. There is no
                    # world-distance, output-pixel or short-line threshold.
                    scale=np.max(np.abs(parent),axis=(1,2))
                    epsilon=64*np.finfo(np.float64).eps*(1.+scale/np.sqrt(length2))
                    if (not np.isfinite(u).all() or not np.isfinite(epsilon).all()
                            or np.any(epsilon>=.5) or np.any(lo < -epsilon) or np.any(hi > 1.+epsilon)):
                        raise ValueError('Pixel interval source coordinates are nonfinite, out of range or numerically unresolved')
                    order=np.lexsort((lo,edge_ids))
                    if len(order)>=128 and np.geterr()==_DEFAULT_NUMPY_ERRORS:
                        start,end=_run_endpoints(order,edge_ids,lo,hi,epsilon)
                        rows=selected[order]
                        bounds[rows,:2]=first[start]
                        bounds[rows,2:]=last[end]
                        clips[rows,0]=np.abs(lo[start])>epsilon[start]
                        clips[rows,1]=np.abs(hi[end]-1.)>epsilon[end]
                        continue
                    members=[];edge=None;run_lo=run_hi=0.;start=end=0
                    def flush():
                        if not members:return
                        rows=selected[members]
                        bounds[rows]=np.r_[first[start],last[end]]
                        clips[rows]=(abs(run_lo)>epsilon[start],abs(run_hi-1.)>epsilon[end])
                    for index in order:
                        if edge!=edge_ids[index] or lo[index]>run_hi+max(epsilon[index],epsilon[end]):
                            flush();members=[index];edge=edge_ids[index]
                            run_lo,run_hi=lo[index],hi[index];start=end=index
                        else:
                            members.append(index)
                            if hi[index]>run_hi:run_hi=hi[index];end=index
                    flush()
        result.append(dict(layer,_toon_interval_clip=clips,_toon_interval_bounds=bounds))
    return result


def renderer_class(base):
    """Attach the box profile and two interval columns to the shared stroke shader."""
    if tuple(base.coverage_profiles) != _BACKEND_PROFILES:
        raise ValueError('Pixel coverage needs review for this backend profile inventory')

    class PixelRenderer(base):
        coverage_profiles = (*base.coverage_profiles, PROFILE)
        line_fields = (*base.line_fields, ('VEC2', 'intervalClip'), ('VEC4', 'intervalBounds'))

        def build_line_shader(self, inputs, constants, vertex, fragment, interface, samplers, **options):
            if fragment.count(_MARKER) != 1:
                raise ValueError('Unexpected line shader footprint marker count')
            fragment = fragment.replace(_MARKER, _REPLACEMENT, 1)
            shader = super().build_line_shader(inputs, constants, vertex, fragment, interface, samplers, **options)
            self._toon_pixel_profile = PROFILE
            return shader

        def layer_coverage(self, layer):
            if layer.get('coverage_profile') == PROFILE:
                return dict(coverage_profile=PROFILE, feather_px=footprint(layer.get('feather_px', 1.0)))
            return super().layer_coverage(layer)

        def prepare_line_layers(self, geometry, layers):
            return interval_layers(geometry, super().prepare_line_layers(geometry, layers))

        def extra_columns(self, layer, first, end):
            return (*super().extra_columns(layer, first, end),
                    layer['_toon_interval_clip'][first:end], layer['_toon_interval_bounds'][first:end])

    return PixelRenderer


def verify_renderer(renderer):
    if getattr(renderer, '_toon_pixel_profile', None) != PROFILE:
        raise ValueError('Missing pixel coverage shader in the joint renderer')
