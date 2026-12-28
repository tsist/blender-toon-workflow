# SPDX-License-Identifier: GPL-3.0-or-later
"""Complete projected source Alpha references, independent of stroke cuts.

References follow the existing full-source xy/knots contract. The sampler is
float32; original knots remain float64 until the upload boundary. Equal knots
created by float32 rounding use the right-hand value, without deleting rows.
"""
import numpy as np
from . import alpha_function, source_alpha_columns as columns

LIMIT=2**24

def reference(clip,positions,alphas,width,height):
    """Return a finite positive-w source reference, or the explicit old fallback."""
    if not np.all(clip[:,3]>0):return None
    xy=(clip[:,:2]/clip[:,3,None]+1)*np.array([width,height])*.5
    if not np.isfinite(xy).all() or np.any(abs(xy)>np.finfo(np.float32).max):return None
    return dict(xy=xy,knots=np.column_stack((positions,np.clip(alphas,0,1))))

def function_reference(clip,phase,attribute,curve,scale,width,height):
    """Preserve the original Alpha function, independent of width cuts."""
    base=reference(clip,np.array([0.,1.]),np.zeros(2),width,height)
    if base is None:return None
    weights=np.asarray(clip[:,3],np.float64);weights=weights/weights.max()
    return dict(xy=base['xy'],function=dict(map=attribute,weights=weights,
                phase=phase,curve=curve,scale=scale))

def function_references(clip,parameters,alpha_map,curve,alpha_scale,width,height,*,_columns=None):
    """Bounded complete-source references, with the scalar path as fallback.

    Speculation touches only ordinary finite f64 arrays and plain dimensions.
    Any numerical uncertainty retries in original row order, without emitting
    new warnings/callbacks or changing the caller's floating-error policy.
    XY/weights retain separate owned row storage; map/phase remain row views.
    """
    def scalar():
        return [function_reference(clip[j],parameters[j],alpha_map[j],curve,
                    alpha_scale,width,height) for j in range(len(clip))]
    if (type(clip) is not np.ndarray or clip.dtype!=np.dtype(np.float64)
            or clip.ndim!=3 or clip.shape[1:]!=(2,4) or len(clip)>128):return scalar()
    count=len(clip)
    if any(type(value) is not np.ndarray or value.dtype!=np.dtype(np.float64)
            or value.shape!=(count,2) for value in (parameters,alpha_map)):return scalar()
    # No coercion of arbitrary dimensions or user-supplied numeric objects.
    if any(type(value) not in (int,float) for value in (width,height)):return scalar()
    if any(abs(value)>2**53 for value in (width,height)):return scalar()
    if (not np.isfinite(clip).all() or not np.isfinite(parameters).all()
            or not np.isfinite(alpha_map).all() or not np.isfinite([width,height]).all()):return scalar()
    positive=np.all(clip[:,:,3]>0,axis=1)
    indices=np.flatnonzero(positive)
    references=[None]*count
    if not len(indices):return references
    try:
        # Preserve reference()'s f64 expression order, including final *.5.
        # Raising privately also detects silent underflow; the scalar retry
        # then preserves whichever error/warning policy the caller requested.
        with np.errstate(all='raise'):
            sources=clip[positive]
            xy=(sources[:,:,:2]/sources[:,:,3,None]+1)*np.array([width,height])*.5
            if not np.isfinite(xy).all():raise FloatingPointError('Speculative nonfinite projected source')
            valid=~np.any(abs(xy)>np.finfo(np.float32).max,axis=(1,2))
            weights=np.asarray(sources[:,:,3],np.float64)
            weights=weights/weights.max(axis=1)[:,None]
    except FloatingPointError:
        return scalar()
    if (_columns is not None and type(alpha_scale) is float and 0. <= alpha_scale <= 1.
            and not np.any((alpha_map < 0.) | (alpha_map > 1.))):
        code = _columns.code(curve, _PLAIN_CURVE_SCALARS)
        if code is not None:
            return columns.from_projection(_columns, code, indices, valid, xy, weights,
                                           parameters, alpha_map, alpha_scale)
    for row,j in enumerate(indices):
        if valid[row]:
            references[j]=dict(xy=xy[row].copy(),function=dict(map=alpha_map[j],
                weights=weights[row].copy(),phase=parameters[j],curve=curve,scale=alpha_scale))
    return references


def merge(rows, *, owned_ids=False):
    if not owned_ids and len(rows)==1:
        from . import stream_index as si
        if si.active.get():
            item=rows[0]
            refs=item.get('alpha_references')
            column=item.get('alpha_source_ids')
            if (type(refs) is columns.References and len(refs) and
                si.valid(column,(len(item['projected']),),np.int64) and
                column.min(initial=-1)>=-1 and column.max(initial=-1)<len(refs)):
                return dict(alpha_references=refs,alpha_source_ids=column)
    references=[];ids=[];count=0
    for row in rows:
        refs=row.get('alpha_references',[])
        if not isinstance(refs,(list,tuple,columns.References)):raise ValueError('Source Alpha references must be a sequence')
        local=row.get('alpha_source_ids')
        if (local is None)!=('alpha_references' not in row):raise ValueError('Incomplete source Alpha reference fields')
        if local is None:local=np.full(len(row['projected']),-1,np.int64)
        local=np.asarray(local)
        if local.dtype.kind not in 'iu' or local.shape!=(len(row['projected']),):raise ValueError('Integer source Alpha IDs required')
        if np.any(local < -1) or np.any(local >= len(refs)):raise ValueError('Source Alpha reference ID out of range')
        ids.append(np.where(local>=0,local+count,-1))
        if len(refs):
            references.append(refs)
        count += len(refs)
    first = references[0] if references else None
    if isinstance(first, columns.References) and all(
        isinstance(block, columns.References) and block.curves is first.curves for block in references
    ):
        merged = columns.References.concatenate(references)
    else:
        merged = [ref for block in references for ref in block]
    return dict(alpha_references=merged,alpha_source_ids=np.concatenate(ids) if ids else np.empty(0,np.int64))

def archive_layers(layers):
    """Return the existing row contract for detached frame archives."""
    return [dict(layer, alpha_references=list(layer['alpha_references']))
            if isinstance(layer.get('alpha_references'), columns.References) else layer
            for layer in layers]


def pack(layers):
    job=pack_steps(layers)
    while True:
        try:next(job)
        except StopIteration as done:return done.value

_PLAIN_CURVE_SCALARS = frozenset((int,float,bool,np.int8,np.int16,np.int32,np.int64,
    np.uint8,np.uint16,np.uint32,np.uint64,np.float16,np.float32,np.float64,np.longdouble))

def _function_batch(refs, first, end, curve_cache):
    """Speculative plain-data validation; never mutate scalar cache on refusal.

    One existing 128-reference batch only. Any unsupported/mixed/invalid batch
    falls back to the unmodified scalar order, preserving first-error priority.
    Curve metadata/packed bytes are cached only within this no-yield batch, so
    the old pack's observable curve mutation at a later yield is not hidden.
    """
    xys=[];maps=[];weights=[];phases=[];scales=[];curves=[];pending={}
    checked_sequences = set()
    for ref in refs[first:end]:
        if type(ref) is not dict or set(ref)!={'xy','function'}:return None
        xy=ref['xy'];function=ref['function']
        if (type(xy) is not np.ndarray or xy.shape!=(2,2) or xy.dtype.kind!='f' or xy.dtype.itemsize>8
                or type(function) is not dict or set(function)!={'map','weights','phase','curve','scale'}):return None
        pairs=[]
        for key in ('map','weights','phase'):
            pair=function[key]
            if type(pair) is not np.ndarray or pair.shape!=(2,) or pair.dtype.kind not in 'iuf' or pair.dtype.itemsize>8:return None
            pairs.append(pair)
        scale=function['scale']
        if type(scale) not in (int,float,np.float32,np.float64,np.int32,np.int64):return None
        curve=function['curve']
        if curve is not None:
            if type(curve) not in (np.ndarray,list,tuple):return None
            key=id(curve)
            if type(curve) in (list,tuple) and key not in checked_sequences:
                # No arbitrary __array__/conversion callbacks or sequence
                # subclasses. A plain flat numeric sequence is the only new
                # admission; dtype, copying and range remain checked()'s.
                if not 1<=len(curve)<=1024 or any(type(value) not in _PLAIN_CURVE_SCALARS for value in curve):return None
                checked_sequences.add(key)
            if key not in curve_cache and key not in pending:
                try:values=np.asarray(curve)
                except (ValueError,OverflowError,TypeError):return None
                if (values.ndim!=1 or not 1<=len(values)<=1024 or values.dtype.kind not in 'iuf'
                        or values.dtype.itemsize>8):return None
                pending[key]=values
        xys.append(xy);maps.append(pairs[0]);weights.append(pairs[1]);phases.append(pairs[2]);scales.append(scale);curves.append(curve)
    # checked() casts each map/weights/phase to f64 before bounds tests. Preserve
    # that order. XY is float-only here to avoid int64->f64->f32 double rounding.
    try:
        xy=np.asarray(xys,dtype=np.float64);am=np.asarray(maps,dtype=np.float64)
        w=np.asarray(weights,dtype=np.float64);phase=np.asarray(phases,dtype=np.float64)
        scale=np.asarray(scales,dtype=np.float64)
    except (ValueError,OverflowError,TypeError):return None
    if (not np.isfinite(xy).all() or np.any(abs(xy)>np.finfo(np.float32).max)
            or not np.isfinite(am).all() or np.any(am<0) or np.any(am>1)
            or not np.isfinite(w).all() or np.any(w<=0) or np.any(w.max(axis=1)!=1)
            or not np.isfinite(phase).all() or not np.isfinite(scale).all() or np.any(scale<0) or np.any(scale>1)):return None
    for values in pending.values():
        if not np.isfinite(values).all() or np.any(values<0) or np.any(values>1):return None
    metadata={};rows=[]
    for curve in curves:
        key=id(curve)
        if key not in metadata:
            values=np.ones(1) if curve is None else (curve_cache[key] if key in curve_cache else pending[key])
            # A cached curve can have been reshaped by a caller between yields.
            # Such unusual inputs retain the old scalar path rather than being
            # normalized to a new behavior by the speculative implementation.
            if values.ndim!=1 or not len(values) or not np.isfinite(values).all() or np.any(values<0) or np.any(values>1):return None
            constant=float(values[0]) if np.all(values==values[0]) else None
            packed=values.astype(np.float32,copy=False)
            metadata[key]=(values,constant,packed,packed.tobytes())
        rows.append(metadata[key])
    constant=np.asarray([np.nan if row[1] is None else row[1] for row in rows],np.float64)
    for j in np.flatnonzero(phase[:,0]==phase[:,1]):
        values=rows[j][0]
        constant[j]=float(np.interp(phase[j,0],np.linspace(0,1,len(values)),values))
    uniform=np.full(end-first,-1.,np.float64)
    zeros=(scale==0)|np.all(am==0,axis=1)
    same=(am[:,0]==am[:,1]) & ~np.isnan(constant) & ~zeros
    uniform[zeros]=0.
    uniform[same]=am[same,0]*constant[same]*scale[same]
    gpu_xy=xy.astype(np.float32).astype(np.float64)
    point=np.max(abs(gpu_xy[:,1]-gpu_xy[:,0]),axis=1)<=np.finfo(np.float32).tiny
    maximum=np.where(uniform>=0,uniform,1.)
    for j in np.flatnonzero(point & (uniform<0)):
        function=dict(map=am[j],weights=w[j],phase=phase[j],curve=curves[j],scale=float(scale[j]))
        maximum[j]=alpha_function.maximum(function)
    curve_cache.update(pending)
    return xy,am,w,phase,scale,rows,uniform,point,maximum

def _write_function_batch(batch, first, end, descriptors, knots, offset, curve_tables):
    xy,am,w,phase,scale,rows,uniform,point,maximum=batch
    index=np.arange(first,end)*4
    descriptors[index]=xy.reshape((-1,4))
    descriptors[index+1,2]=maximum;descriptors[index+1,3]=uniform
    descriptors[index+2,:2]=am;descriptors[index+2,2:]=w
    descriptors[index+3,:2]=phase;descriptors[index+3,2]=scale;descriptors[index+3,3]=1.
    for j,row in enumerate(rows):
        start=count=0
        if uniform[j]<0:
            values,_,packed_values,key=row
            if key not in curve_tables:
                count=len(values)
                if offset+count>=LIMIT:raise ValueError('Source Alpha table exceeds exact float32 indexing')
                packed=np.zeros((count,4),np.float32);packed[:,1]=packed_values
                curve_tables[key]=(offset,count);knots.append(packed);offset+=count
            start,count=curve_tables[key]
        descriptors[4*(first+j)+1,:2]=(start,count)
    return offset,int(np.count_nonzero(point))

def _compact_descriptors(descriptors,ids):
    """Build a draw-local table, keeping the caller's raw source IDs intact."""
    used=ids>=0
    source_ids,relative=np.unique(ids[used],return_inverse=True)
    rows=descriptors.reshape(-1,4,4)[source_ids.astype(np.intp,copy=False)]
    if not len(source_ids):
        return rows.reshape(-1,4),0
    # Byte identity includes signed zero and the exact knot address. Keep the
    # first referenced copy in original descriptor order.
    keys=rows.reshape(-1,16).view(np.dtype((np.void,16*rows.dtype.itemsize))).ravel()
    _,first,duplicates=np.unique(keys,return_index=True,return_inverse=True)
    order=np.argsort(first)
    ranks=np.empty(len(order),np.int64)
    ranks[order]=np.arange(len(order))
    ids[used]=ranks[duplicates[relative]]
    return rows[first[order]].reshape(-1,4),len(source_ids)


def _live_descriptors(descriptors,ids):
    """Compact validated references in linear time, retaining variable rows.

    A uniform reference returns its constant before using xy or any other
    field in completeSourceAlpha. Share only bit-identical scalar results.
    """
    valid=ids>=0
    if valid.all():
        valid=slice(None)
    keys=ids[valid].astype(np.intp,copy=False)
    block=descriptors.reshape(-1,4,4)
    used=np.zeros(len(block),bool)
    used[keys]=True
    present=np.flatnonzero(used)
    scalars=block[present,1,3]
    constants=scalars>=0.
    locations=present[constants]
    if not len(locations) and len(present)==len(block):
        return block.copy().reshape(-1,4),len(present)
    bits=scalars[constants].view(np.uint32)
    if len(bits) and (bits==bits[0]).all():
        first,inverse=slice(0,1),np.zeros(len(bits),np.int32)
    else:
        _,first,inverse=np.unique(bits,return_index=True,return_inverse=True)
    selected=np.concatenate((locations[first],present[~constants]))
    remap=np.empty(len(block),np.int32)
    remap[selected]=np.arange(len(selected),dtype=np.int32)
    remap[locations]=inverse.ravel()
    ids[valid]=remap[keys]
    return block[selected].reshape(-1,4),len(present)


def pack_steps(layers,*,live=False):
    """Validate and pack one frame in bounded reference batches."""
    merged = merge(layers, owned_ids=True)
    refs = merged['alpha_references']
    ids = merged['alpha_source_ids']
    if 4 * len(refs) >= LIMIT:
        raise ValueError('Source Alpha descriptor exceeds exact float32 indexing')
    descriptors = np.zeros((4 * len(refs), 4), np.float32)
    knots = []
    offset = 0
    curve_cache = {}
    curve_tables = {}
    function_count = point_count = 0
    columnar = isinstance(refs, columns.References)
    batch_size = 1024 if columnar else 128
    for first in range(0, len(refs), batch_size):
        if first:
            yield dict(stage='alpha-pack', references_done=first, references_total=len(refs))
        end = min(first + batch_size, len(refs))
        if columnar:
            offset, points = columns.write_block(refs, first, end, descriptors, curve_tables, knots, offset,
                                                  LIMIT, alpha_function.maximum)
            function_count += end - first
            point_count += points
            continue
        batch = _function_batch(refs, first, end, curve_cache)
        if batch is not None:
            offset, points = _write_function_batch(batch, first, end, descriptors, knots, offset, curve_tables)
            function_count += end - first
            point_count += points
            continue
        for index in range(first, end):
            ref = refs[index]
            if not isinstance(ref, dict) or set(ref) not in ({'xy', 'knots'}, {'xy', 'function'}):
                raise ValueError('Source Alpha requires xy and complete knots or function')
            xy = np.asarray(ref['xy'])
            if xy.dtype.kind not in 'iuf' or xy.shape != (2, 2) or (not np.isfinite(xy).all()):
                raise ValueError('Finite source Alpha xy required')
            if np.any(abs(xy) > np.finfo(np.float32).max):
                raise ValueError('Source Alpha xy exceeds float32')
            descriptors[4 * index] = xy.reshape(4)
            if 'function' in ref:
                function_count += 1
                function = alpha_function.checked(ref['function'], curve_cache)
                curve = function['curve']
                values = np.ones(1) if curve is None else curve_cache[id(curve)]
                constant_curve = float(values[0]) if np.all(values == values[0]) else None
                if function['phase'][0] == function['phase'][1]:
                    constant_curve = float(np.interp(function['phase'][0], np.linspace(0, 1, len(values)), values))
                uniform = -1.0
                if function['scale'] == 0 or np.all(function['map'] == 0):
                    uniform = 0.0
                elif function['map'][0] == function['map'][1] and constant_curve is not None:
                    uniform = float(function['map'][0]) * constant_curve * function['scale']
                gpu_xy = xy.astype(np.float32).astype(np.float64)
                delta = gpu_xy[1] - gpu_xy[0]
                point = bool(np.max(abs(delta)) <= np.finfo(np.float32).tiny)
                maximum = uniform if uniform >= 0 else alpha_function.maximum(function) if point else 1.0
                point_count += int(point)
                start = count = 0
                if uniform < 0:
                    packed_values = values.astype(np.float32, copy=False)
                    key = packed_values.tobytes()
                    if key not in curve_tables:
                        count = len(values)
                        if offset + count >= LIMIT:
                            raise ValueError('Source Alpha table exceeds exact float32 indexing')
                        packed = np.zeros((count, 4), np.float32)
                        packed[:, 1] = packed_values
                        curve_tables[key] = (offset, count)
                        knots.append(packed)
                        offset += count
                    start, count = curve_tables[key]
                descriptors[4 * index + 1] = (start, count, maximum, uniform)
                descriptors[4 * index + 2] = (*function['map'], *function['weights'])
                descriptors[4 * index + 3] = (*function['phase'], function['scale'], 1.0)
                continue
            values = np.asarray(ref['knots'])
            if values.dtype.kind not in 'iuf' or values.ndim != 2 or values.shape[1] != 2 or (len(values) < 2) or (not np.isfinite(values).all()):
                raise ValueError('Finite complete source Alpha knots required')
            if values[0, 0] != 0 or values[-1, 0] != 1 or np.any(np.diff(values[:, 0]) <= 0) or np.any(values[:, 1] < 0) or np.any(values[:, 1] > 1):
                raise ValueError('Source Alpha knots must increase over [0,1] with Alpha in [0,1]')
            maximum = float(values[:, 1].max())
            uniform = maximum if np.all(values[:, 1] == maximum) else -1.0
            count = len(values) if uniform < 0 else 0
            if offset + count >= LIMIT:
                raise ValueError('Source Alpha knots exceed exact float32 indexing')
            descriptors[4 * index + 1] = (offset, count, maximum, uniform)
            if count:
                packed = np.zeros((count, 4), np.float32)
                packed[:, :2] = values
                knots.append(packed)
                offset += count
    compact = _live_descriptors if live else _compact_descriptors
    descriptors, used_count = compact(descriptors, ids)
    packed_count = len(descriptors)//4
    ids_by_layer = []
    start = 0
    for layer in layers:
        end = start + len(layer['projected'])
        ids_by_layer.append(ids[start:end].astype(np.float32))
        start = end
    return (descriptors, np.concatenate(knots) if knots else np.empty((0, 4), np.float32), ids_by_layer, dict(references=len(refs), knots=offset, referenced_primitives=int(np.count_nonzero(ids >= 0)), legacy_primitives=int(np.count_nonzero(ids < 0)), model='full_source_alpha_function_and_knots.v2', packed_references=packed_count, unused_references=len(refs)-used_count, duplicate_references=used_count-packed_count, function_references=function_count, knots_references=len(refs) - function_count, shared_curve_tables=len(curve_tables), point_function_references=point_count, cross_eye_policy='explicit_legacy_fragment_fallback'))

GLSL='''
vec4 alphaRecord(int index){
    int width=textureSize(sourceAlphaReferences,0).x;
    return texelFetch(sourceAlphaReferences,ivec2(index%width,index/width),0);
}
vec2 alphaKnot(int index){
    int width=textureSize(sourceAlphaKnots,0).x;
    return texelFetch(sourceAlphaKnots,ivec2(index%width,index/width),0).xy;
}
float completeSourceAlpha(vec2 samplePosition,float fallback){
    if(alphaSourceId<0.0)return fallback;
    int index=int(alphaSourceId)*4;
    vec4 xy=alphaRecord(index),range=alphaRecord(index+1);
    if(range.w>=0.0)return range.w;
    // Finite endpoints can still overflow when subtracted in float32.
    // Scale before that subtraction only in the extreme range, preserving
    // the ordinary viewport path's precision.
    float scale=max(max(abs(xy.x),abs(xy.y)),max(abs(xy.z),abs(xy.w)));
    // A dynamic reciprocal near float32 max can itself flush to zero.
    // This fixed normal factor bounds the largest possible difference while
    // keeping every subsequent reciprocal in the normal float32 range.
    if(scale>1e18){xy*=1e-18;samplePosition*=1e-18;}
    vec2 delta=xy.zw-xy.xy;float span=max(abs(delta.x),abs(delta.y));
    if(span<=1.17549435e-38)return range.z;
    vec2 unit=delta/span;
    float u=clamp(dot((samplePosition-xy.xy)/span,unit)/dot(unit,unit),0.0,1.0);
    vec4 function=alphaRecord(index+3);
    if(function.w>0.5){
        vec4 source=alphaRecord(index+2);
        float mapValue;
        if(u<=0.0)mapValue=source.x;
        else if(u>=1.0)mapValue=source.y;
        else{
            float first=source.w*(1.0-u),last=source.z*u;
            mapValue=(source.x*first+source.y*last)/(first+last);
        }
        float phase=clamp(mix(function.x,function.y,u),0.0,1.0);
        float position=phase*(range.y-1.0);
        int first=int(floor(position)),last=min(first+1,int(range.y)-1);
        float curve=mix(alphaKnot(int(range.x)+first).y,alphaKnot(int(range.x)+last).y,position-float(first));
        return clamp(mapValue*curve*function.z,0.0,1.0);
    }
    int offset=int(range.x),last=int(range.y)-1;
    if(u>=1.0)return alphaKnot(offset+last).y;
    int lower=0,upper=last;
    // upper_bound handles knots that become equal only after float32 upload.
    for(int step=0;step<24 && lower+1<upper;step++){
        int mid=(lower+upper)/2;
        if(alphaKnot(offset+mid).x<=u)lower=mid;else upper=mid;
    }
    vec2 a=alphaKnot(offset+lower),b=alphaKnot(offset+upper);
    return b.x>a.x?mix(a.y,b.y,clamp((u-a.x)/(b.x-a.x),0.0,1.0)):b.y;
}
'''
