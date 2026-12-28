# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure captured-Mesh adapter to the affine Object/Outline interval core.

ORTHO is passed directly. PERSP is mapped to an affine screen/reciprocal-w
envelope so the same frozen-float64 interval kernel can be reused. An optional
``domain`` callable groups captured instances into one explicit object domain;
the default keeps every instance independent.
"""
from fractions import Fraction
import json
import math
import numpy as np
from ._object_core.geometry import (_camera_parameters, _triangle_topology, _triangle_edge_topology,
                                    _triangle_facing, _rank_edges, _parent_masks, classify_project,
                                    _depth_intervals, _chord_points, _chord_transform, _NUMERIC_EPS)
from ._native_runtime.viewport.capture_prepare import active_batch
from ._object_core.hidden_categories import visible_and_hidden_categories
from ._object_core.intervals import union_intervals
from ._object_core.source_records import _SourceColumns


def _need(value, message):
    if not value:
        raise ValueError(message)


def _array(value, shape, label, integer=False):
    value=np.asarray(value)
    _need(value.shape==shape and value.dtype.kind in ('iu' if integer else 'iuf')
          and bool(np.isfinite(value).all()), 'Invalid Object '+label)
    return value


def _prepared(mesh, index, *, topology=None, world_face_normals=None, outline_group=None, triangle_connectivity=None):
    vertices=np.asarray(mesh['vertices']);edges=np.asarray(mesh['edges']);triangles=np.asarray(mesh['triangles'])
    _need(vertices.ndim==2 and vertices.shape[1]==3 and edges.ndim==2 and edges.shape[1]==2
          and triangles.ndim==2 and triangles.shape[1]==3, 'Invalid Object geometry shapes')
    vertices=_array(vertices,vertices.shape,'vertices');edges=_array(edges,edges.shape,'edges',True)
    triangles=_array(triangles,triangles.shape,'triangles',True)
    nv=len(vertices);original=mesh['original_edge_count']
    _need(type(original) is int and 0<=original<=len(edges), 'Invalid Object original edge prefix')
    for name,values in (('edges',edges),('triangles',triangles)):
        _need(bool(np.all((values>=0)&(values<nv))), 'Object '+name+' index outside vertices')
    starts=np.asarray(mesh['face_start']);normals=np.asarray(mesh['normals'])
    _need(starts.ndim==1, 'Invalid Object polygon starts')
    starts=_array(starts,starts.shape,'face_start',True);nf=len(starts)
    normals=_array(normals,(nf,3),'polygon normals')
    if world_face_normals is not None:
        normals=_array(world_face_normals,(nf,3),'polygon normals')
    loop=np.asarray(mesh['loop_vertex']);_need(loop.ndim==1,'Invalid Object loops')
    loop=_array(loop,loop.shape,'loop_vertex',True)
    totals=np.diff(np.r_[starts,len(loop)]) if nf else np.empty(0,np.int64)
    _need((bool(np.all(totals>=3)) and starts[0]==0) if nf else len(loop)==0,
          'Invalid Object polygon loop ranges')
    _need(bool(np.all((loop>=0)&(loop<nv))), 'Object loop index outside vertices')
    materials=_array(mesh['face_material'],(nf,),'face_material',True)
    _need(bool(np.all(materials>=0)), 'Negative Object material ID')
    mapping=_array(mesh['triangle_polygons'],(len(triangles),),'triangle_polygons',True)
    _need(bool(np.all((mapping>=0)&(mapping<nf))), 'Object triangle polygon outside mesh')
    following=np.arange(len(loop))+1
    if nf:following[starts+totals-1]=starts
    if 'loop_edge' in mesh:
        loop_edge=_array(mesh['loop_edge'],(len(loop),),'loop_edge',True)
        _need(bool(np.all((loop_edge>=0)&(loop_edge<original))), 'Object loop edge outside original prefix')
        if len(loop):
            other = loop[following]
            if edges.flags.c_contiguous and len(loop)>=4096 and loop_edge.dtype in (np.int32,np.int64):
                boundary=np.take(edges,loop_edge,axis=0,mode='clip')
            else:
                boundary=edges[loop_edge]
            a, b = boundary.T
            matches = ((a == loop) & (b == other)) | ((b == loop) & (a == other))
            _need(bool(matches.all()), 'Object loop edge ownership differs')
    else:
        lookup={}
        for ei,pair in enumerate(edges[:original]):
            key=tuple(sorted(map(int,pair)))
            _need(key not in lookup,'Duplicate original edge needs explicit loop_edge')
            lookup[key]=ei
        keys=[tuple(sorted((int(a),int(b)))) for a,b in zip(loop,loop[following])]
        _need(all(k in lookup for k in keys),'Object polygon boundary absent from original edges')
        loop_edge=np.asarray([lookup[k] for k in keys],np.int64)
    if topology is None:
        topology=_triangle_topology(vertices,triangles,connectivity=triangle_connectivity)
    if (len(edges)>=4096 and vertices.flags.c_contiguous and vertices.dtype in (np.float32,np.float64)
            and edges.dtype in (np.int32,np.int64)):
        delta=np.take(vertices,edges[:original,1],axis=0,mode='clip')
        delta-=np.take(vertices,edges[:original,0],axis=0,mode='clip')
        zero=(delta[:,0]==0)&(delta[:,1]==0)&(delta[:,2]==0)
    else:
        delta=vertices[edges[:original,1]]-vertices[edges[:original,0]]
        zero=np.all(delta==0,axis=1)
    # All positions/normals are already captured in world space. No invented
    # authored corner normals or reconstructed raw Blender attributes are used.
    arrays=dict(co=vertices,edges=edges[:original],triangles=triangles,triangle_polygon=mapping,
                face_start=starts,loop_edge=loop_edge,face_material=materials)
    key=mesh.get('instance_key')
    object_id='mesh:'+str(index) if key is None else 'instance:'+json.dumps(key,separators=(',',':'),allow_nan=False)
    row=dict(id=object_id,arrays=arrays,world_vertices=vertices,world_face_normals=normals,
                _object_owned_geometry=True,
                material_culling=[False]*max(1,int(materials.max(initial=0))+1),
                _triangle_topology=topology,_geometry_diagnostics=dict(
                    zero_length_edge_ids=np.flatnonzero(zero).tolist(),
                    zero_normal_face_ids=np.flatnonzero(np.linalg.norm(normals,axis=1)==0).tolist(),
                    negative_transform_determinant=False))
    if outline_group is not None:
        row['outline_group']=outline_group
    return row


def _parents(obj, mesh, toward):
    """Standalone parent-only inspection for uncropped, captured edges."""
    topology = obj['_triangle_topology']
    _, _, silhouette, opened, _ = _triangle_facing(topology, toward)
    _, ranks, present = _rank_edges(np.asarray(mesh['edges']), len(mesh['vertices']), topology['keys'])
    return _parent_masks(ranks, present, silhouette, opened)


def _selector_key(ref):
    _need(type(ref) is dict and set(ref)=={'name','library'},
          'Merge domain collection requires name and library identity')
    _need(type(ref['name']) is str and 0<len(ref['name'])<=1024,
          'Invalid merge domain collection name')
    _need(ref['library'] is None or type(ref['library']) is str and 0<len(ref['library'])<=8192,
          'Invalid merge domain library')
    return json.dumps(ref,sort_keys=True,separators=(',',':'),ensure_ascii=False)


def _merge_declaration(merge_domains):
    if merge_domains is None:
        return None,None
    _need(type(merge_domains) in (list,tuple),'merge_domains must be a list or tuple')
    declared=[];refs={}
    for spec in merge_domains:
        _need(type(spec) is dict and set(spec)=={'id','collections'},
              'Merge domain requires id and collections')
        did=spec['id']
        _need(type(did) is str and bool(did) and did not in declared,
              'Merge domain ids must be unique nonempty strings')
        _need(type(spec['collections']) in (list,tuple),
              'Merge domain collections must be a list or tuple')
        for ref in spec['collections']:
            key=_selector_key(ref)
            _need(key not in refs,'Collection belongs to more than one merge domain')
            refs[key]=did
        declared.append(did)
    return tuple(declared),refs


def _mesh_merge_domain(mesh,index,declared,refs):
    value=mesh.get('merge_domain')
    if value is not None:
        _need(type(value) is str and bool(value),
              'mesh.merge_domain must be a nonempty string or None')
        if declared is not None:
            _need(value in declared,'mesh.merge_domain is not declared')
        return value
    if refs is None:
        return None
    meta=mesh.get('selector_meta')
    if not isinstance(meta,dict) or 'collections' not in meta:
        return None
    collections=meta['collections']
    if isinstance(collections,str):
        # Accept either one canonical selector JSON string or a JSON list of them.
        text=collections.strip()
        if text.startswith('['):
            try:
                collections=json.loads(text)
            except ValueError as error:
                raise ValueError('Invalid captured collection list JSON') from error
        else:
            collections=(collections,)
    _need(type(collections) in (list,tuple),
          'mesh.selector_meta.collections must be a list or tuple')
    matched=set()
    for raw in collections:
        _need(type(raw) is str,'Captured collection identity must be a JSON string')
        try:
            ref=json.loads(raw)
        except ValueError as error:
            raise ValueError('Invalid captured collection identity JSON') from error
        did=refs.get(_selector_key(ref))
        if did is not None:
            matched.add(did)
    _need(len(matched)<=1,'Mesh collections resolve to multiple merge domains')
    return next(iter(matched)) if matched else None


def _perspective_parameters(view,mvp):
    """Validate a standard perspective camera and return its view depth range."""
    world=np.linalg.inv(view)
    projection=mvp@world
    _need(bool(np.isfinite(projection).all()),'Object perspective projection is not finite')
    _need(np.array_equal(world[3],[0,0,0,1]),'Object camera world matrix must be affine')
    rotation=world[:3,:3]
    pose_eps=64*np.finfo(np.float32).eps
    _need(bool(np.allclose(rotation.T@rotation,np.eye(3),atol=pose_eps,rtol=0))
          and np.linalg.det(rotation)>0,'Object perspective camera pose must be rigid')
    eps=_NUMERIC_EPS
    _need(abs(projection[3,0])<=eps and abs(projection[3,1])<=eps
          and abs(projection[3,3])<=eps and projection[3,2]<-eps,
          'Object perspective projection is not a standard camera')
    _need(abs(projection[2,2])>eps,'Object perspective depth projection is singular')
    near_denominator=projection[2,2]+projection[3,2]
    far_denominator=projection[2,2]-projection[3,2]
    _need(abs(near_denominator)>eps and abs(far_denominator)>eps,
          'Object perspective clip range is not finite')
    z_near=(-projection[2,3]-projection[3,3])/near_denominator
    z_far=(projection[3,3]-projection[2,3])/far_denominator
    near,far=-z_near,-z_far
    _need(bool(np.isfinite([near,far]).all()) and 0<near<far,
          'Object perspective clip range is invalid')
    w_near=projection[3,2]*z_near+projection[3,3]
    w_far=projection[3,2]*z_far+projection[3,3]
    _need(bool(np.isfinite([w_near,w_far]).all()) and 0<w_near<=w_far,
          'Object perspective eye depth range is invalid')
    return dict(world=world,projection=projection,near=near,far=far,
                w_near=w_near,w_far=w_far,camera_origin=world[:3,3].copy())


def _perspective_topology(mesh,synthetic_vertices,camera_origin,world_vertices=None):
    triangles=np.asarray(mesh['triangles'])
    if not len(triangles):
        return _triangle_topology(synthetic_vertices,triangles)
    # The projected winding normals are discarded. Keep the previous overflow
    # validation for extreme coordinates beyond the safe cross-product range.
    if max(synthetic_vertices.max(initial=0),-synthetic_vertices.min(initial=0))>1e75:
        topology=_triangle_topology(synthetic_vertices,triangles)
    else:
        topology=_triangle_edge_topology(len(synthetic_vertices),triangles)
    if world_vertices is None:
        world_vertices=np.asarray(mesh['vertices'],dtype=np.float64)
    points=world_vertices[triangles]
    normals=np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0])
    lengths=np.linalg.norm(normals,axis=1)
    valid=lengths>0
    facing=np.zeros(len(triangles),dtype=np.float64)
    if bool(valid.any()):
        unit=normals[valid]/lengths[valid,None]
        to_camera=camera_origin-points[valid].mean(axis=1)
        distance=np.linalg.norm(to_camera,axis=1)
        good=distance>0
        direction=np.zeros_like(to_camera)
        direction[good]=to_camera[good]/distance[good,None]
        facing[valid]=np.einsum('ij,ij->i',unit,direction)
    topology['normals']=np.column_stack((np.zeros(len(triangles)),np.zeros(len(triangles)),facing))
    topology['valid']=valid
    topology['zero_area_triangle_ids']=np.flatnonzero(~valid).tolist()
    return topology


def _perspective_face_normals(mesh,camera_origin,world_vertices=None):
    starts=np.asarray(mesh['face_start'],dtype=np.int64)
    loops=np.asarray(mesh['loop_vertex'],dtype=np.int64)
    normals=np.asarray(mesh['normals'],dtype=np.float64)
    if not len(starts):
        return np.empty((0,3),dtype=np.float64)
    totals=np.diff(np.r_[starts,len(loops)])
    if world_vertices is None:
        world_vertices=np.asarray(mesh['vertices'],dtype=np.float64)
    centers=np.add.reduceat(world_vertices[loops],starts,axis=0)/totals[:,None]
    to_camera=camera_origin-centers
    distance=np.linalg.norm(to_camera,axis=1)
    direction=np.zeros_like(to_camera)
    good=distance>0
    direction[good]=to_camera[good]/distance[good,None]
    length=np.linalg.norm(normals,axis=1)
    facing=np.zeros(len(starts),dtype=np.float64)
    good&=length>0
    facing[good]=np.einsum('ij,ij->i',normals[good]/length[good,None],direction[good])
    return np.column_stack((np.zeros(len(starts)),np.zeros(len(starts)),facing))


def _clip_polygon_depth(points,depths,bound,keep_above):
    """Sutherland-Hodgman clip of a 3D polygon against one view-depth plane."""
    result=[]
    count=len(points)
    for index in range(count):
        p0,p1=points[index],points[(index+1)%count]
        d0,d1=depths[index],depths[(index+1)%count]
        inside0=(d0>=bound) if keep_above else (d0<=bound)
        inside1=(d1>=bound) if keep_above else (d1<=bound)
        if inside0:
            result.append((p0,d0))
        if inside0 != inside1:
            if d0==d1:
                continue
            exact=((Fraction.from_float(float(bound))-Fraction.from_float(float(d0)))
                   /(Fraction.from_float(float(d1))-Fraction.from_float(float(d0))))
            t=float(exact)
            t=min(1.0,max(0.0,t))
            point=p0+t*(p1-p0)
            result.append((point,bound))
    deduplicated=[]
    for point,depth in result:
        if not deduplicated or not np.array_equal(point,deduplicated[-1][0]):
            deduplicated.append((point,depth))
    if len(deduplicated)>1 and np.array_equal(deduplicated[0][0],deduplicated[-1][0]):
        deduplicated.pop()
    return deduplicated


def _clip_triangle_depth(points,depths,near,far):
    if bool(np.all(depths>far)) or bool(np.all(depths<near)):
        return []
    polygon=[(points[i],depths[i]) for i in range(3)]
    polygon=_clip_polygon_depth([p for p,d in polygon],[d for p,d in polygon],near,True)
    if len(polygon)<3:
        return []
    polygon=_clip_polygon_depth([p for p,d in polygon],[d for p,d in polygon],far,False)
    return [p for p,d in polygon] if len(polygon)>=3 else []


def _perspective_triangle_fans(vertices,triangles,depth,near,far,mvp,w_scale,checkpoint=None):
    """Project unchanged triangles in batches and clip depth crossings exactly."""
    positions=[]
    source_triangles=[]
    for first in range(0,len(triangles),32768):
        if checkpoint is not None:checkpoint()
        rows=triangles[first:first+32768]
        points=vertices[rows]
        depths=depth[rows]
        inside=((depths>=near)&(depths<=far)).all(axis=1)
        # The clipper removes consecutive and closing duplicates even when all
        # vertices are inside. Such triangles stay on its original path.
        for a,b in ((0,1),(1,2),(2,0)):
            inside&=(points[:,a]!=points[:,b]).any(axis=1)
        intersects=~((depths<near).all(axis=1)|(depths>far).all(axis=1))
        counts=inside.astype(np.int64)
        clipped=[]
        for ordinal,i in enumerate(np.flatnonzero(intersects&~inside)):
            if checkpoint is not None and ordinal%128==0:checkpoint()
            polygon=_clip_triangle_depth(points[i],depths[i],near,far)
            if len(polygon)<3:
                continue
            counts[i]=len(polygon)-2
            clipped.extend((polygon[0],polygon[k],polygon[k+1]) for k in range(1,len(polygon)-1))
        source=np.repeat(np.arange(len(rows)),counts)
        if not len(source):
            continue
        # Preserve fan order and distinct synthetic support IDs per triangle.
        fan_points=np.empty((len(source),3,3),np.float64)
        regular=inside[source]
        fan_points[regular]=points[source[regular]]
        if clipped:
            fan_points[~regular]=clipped
        homogeneous=np.concatenate((fan_points,np.ones((len(source),3,1))),axis=2)
        # Matmul operates on independent 3x4 blocks as in the scalar fan
        # projection. A single Nx4 multiply can choose a different FP kernel.
        clip=homogeneous@mvp.T
        w=clip[:,:,3]
        _need(bool(np.isfinite(clip).all()) and bool(np.all(w>0)),
              'Object perspective clipped occluder has nonpositive homogeneous w')
        positions.append(np.concatenate((clip[:,:,:2]/w[:,:,None],(w_scale/w-2.)[:,:,None]),axis=2).reshape(-1,3))
        source_triangles.append(source+first)
    return (np.concatenate(positions) if positions else np.empty((0,3),np.float64),
            np.concatenate(source_triangles) if source_triangles else np.empty(0,np.int64))


def _indexed_occluder(vertices, triangles, mvp, w_scale, near, far, checkpoint, *, valid=None):
    """Project each mesh vertex once when the depth clipper emits only original triangles."""
    count = len(vertices)
    if not count or not len(triangles):
        return None
    # Match the original 3x4 triangle matmul. A wide Nx4 BLAS multiply may round differently.
    padded = ((count + 2) // 3) * 3
    points = np.ones((padded, 4), dtype=np.float64)
    points[:count, :3] = vertices
    clip = (points.reshape(-1, 3, 4) @ mvp.T).reshape(-1, 4)[:count]
    w = clip[:, 3]
    if not np.isfinite(clip).all() or not ((w >= near) & (w <= far) & (w > 0)).all():
        return None
    projected = np.column_stack((clip[:, :2] / w[:, None], w_scale / w - 2.))
    omitted = []
    for first in range(0, len(triangles), 32768):
        if checkpoint is not None:
            checkpoint()
        # Nonzero world area already proves that all three coordinates differ.
        # Collinear triangles with distinct endpoints still follow the old path.
        candidates = (np.arange(first, min(first + 32768, len(triangles))) if valid is None else
                      np.flatnonzero(~valid[first:first + 32768]) + first)
        if len(candidates):
            pts = vertices[triangles[candidates]]
            repeated = ((pts[:, 0] == pts[:, 1]).all(axis=1) | (pts[:, 1] == pts[:, 2]).all(axis=1)
                        | (pts[:, 2] == pts[:, 0]).all(axis=1))
            omitted.append(candidates[repeated])
    if not omitted:
        return projected, triangles, np.arange(len(triangles), dtype=np.int64)
    keep = np.ones(len(triangles), dtype=bool)
    keep[np.concatenate(omitted)] = False
    source = np.flatnonzero(keep)
    return projected, triangles[source], source



def _verified_fans(vertices, triangles, depth, near, far, mvp, scale, checkpoint, published):
    # A published frame has passed native bounds and incidence validation.
    # Require the original 3x4 arithmetic on this exact input, including -0.
    if published is None or len(triangles) < 2048 or len(vertices) > 3*len(triangles):
        return None
    projected, repeats = published
    if (not len(vertices) or not 0 < near < far or mvp.shape != (4,4)
            or mvp.dtype != np.float64 or not mvp.flags.c_contiguous
            or projected.shape != vertices.shape or projected.dtype != np.float64
            or not projected.flags.c_contiguous or repeats.shape != (len(triangles),)
            or repeats.dtype != np.bool_):
        return None
    for first in range(0,len(vertices),32766):
        if checkpoint is not None:checkpoint()
        points=vertices[first:first+32766]
        n=len(points)
        block=np.ones((((n+2)//3)*3,4),np.float64)
        block[:n,:3]=points
        clip=(block.reshape(-1,3,4)@mvp.T).reshape(-1,4)[:n]
        w=clip[:,3]
        inside=(depth[first:first+n]>=near)&(depth[first:first+n]<=far)
        if not np.isfinite(clip).all() or np.any(inside & (w<=0)):
            return None
        # Ignore placeholders behind the eye and vertices outside either plane.
        if not inside.all():
            clip=clip[inside]
            w=clip[:,3]
            expected=projected[first:first+n][inside]
        else:
            expected=projected[first:first+n]
        check=np.column_stack((clip[:,:2]/w[:,None],scale/w-2.))
        if not np.array_equal(check.view(np.uint64), expected.view(np.uint64)):
            return None
    positions=[]
    sources=[]
    for first in range(0,len(triangles),32768):
        if checkpoint is not None:checkpoint()
        rows=triangles[first:first+32768]
        depths=depth[rows]
        below=depths<near
        above=depths>far
        regular=~((below|above).any(axis=1)|repeats[first:first+len(rows)])
        if regular.all():
            positions.append(projected[rows].reshape(-1,3))
            sources.append(np.arange(first,first+len(rows),dtype=np.int64))
            continue
        # Let the exact original routine handle every crossing and duplicate.
        # Reinsert its fans at the same source row, never sorted by depth.
        special=np.flatnonzero(~(regular|below.all(axis=1)|above.all(axis=1)))
        if not len(special):
            kept=np.flatnonzero(regular)
            positions.append(projected[rows[kept]].reshape(-1,3))
            sources.append(first+kept)
            continue
        if len(special)>4096:
            part,source=_perspective_triangle_fans(vertices,rows,depth,near,far,mvp,scale,checkpoint)
        else:
            extra,ids=_perspective_triangle_fans(vertices,rows[special],depth,near,far,mvp,scale,checkpoint)
            counts=regular.astype(np.int64)
            counts[special]=np.bincount(ids,minlength=len(special))
            source=np.repeat(np.arange(len(rows)),counts)
            fans=projected[rows[source]]
            fans[~regular[source]]=extra.reshape(-1,3,3)
            part=fans.reshape(-1,3)
        positions.append(part)
        sources.append(first+source)
    return np.concatenate(positions), np.concatenate(sources)


def _perspective_index_objects(meshes,prepared,parameters,w_scale,mvp,checkpoint=None,*,indexed=False,clips=None,_published=None):
    """Build near/far-clipped occluder geometry with original support identities."""
    index_objects=[]
    for index,(prepared_object,mesh) in enumerate(zip(prepared,meshes)):
        if checkpoint is not None:checkpoint()
        vertices=np.asarray(mesh['vertices'],dtype=np.float64)
        if clips is None:
            homogeneous=np.column_stack((vertices,np.ones(len(vertices))))
            clip=homogeneous@mvp.T
        else:
            clip=clips[index]
        w=clip[:,3]
        triangles=np.asarray(mesh['triangles'],dtype=np.int64)
        near, far = float(parameters['w_near']), float(parameters['w_far'])
        # The depth clipper tests w from this Nx4 transform, then projects emitted triangles in 3x4 blocks.
        valid=prepared_object.get('_triangle_topology',{}).get('valid')
        shared = (_indexed_occluder(vertices, triangles, mvp, w_scale, near, far, checkpoint, valid=valid)
                  if indexed and ((w >= near) & (w <= far)).all() else None)
        if shared is not None:
            coordinates, kept, source = shared
            zeros = np.broadcast_to(np.int64(0), (len(kept),))
            row = dict(id=prepared_object['id'], arrays=dict(triangles=kept, face_material=zeros,
                       triangle_polygon=zeros, edges=np.asarray(mesh['edges'], dtype=np.int64)),
                       world_vertices=coordinates, material_culling=[False], index_source_triangles=source,
                       fan_vertex_base=len(vertices), _indexed_affine_f64=True)
            if prepared_object.get('outline_group') is not None:
                row['outline_group'] = prepared_object['outline_group']
            index_objects.append(row)
            continue
        verified=(_verified_fans(vertices,triangles,w,near,far,mvp,w_scale,checkpoint,_published)
                  if indexed and clips is not None and len(meshes)==1 and _published is not None else None)
        clipped_positions,clipped_source_triangles=(verified if verified is not None else
            _perspective_triangle_fans(vertices,triangles,w,near,far,mvp,w_scale,checkpoint))
        clipped_triangles=np.arange(len(vertices),len(vertices)+len(clipped_positions),dtype=np.int64).reshape(-1,3)
        world_vertices=np.concatenate((np.asarray(prepared_object['world_vertices']),
                                       clipped_positions))
        row=dict(id=prepared_object['id'],
                 arrays=dict(triangles=clipped_triangles,
                             face_material=np.zeros(len(clipped_triangles),dtype=np.int64),
                             triangle_polygon=np.zeros(len(clipped_triangles),dtype=np.int64),
                             edges=np.asarray(mesh['edges'],dtype=np.int64)),
                 world_vertices=world_vertices,
                 material_culling=[False],
                 index_support_vertices=triangles[clipped_source_triangles],
                 index_source_triangles=clipped_source_triangles)
        # The viewport's packed fans use consecutive, already allocated
        # vertex IDs. Keep the original triangle supports for self-occlusion.
        if indexed:
            from ._object_core.analytic_visibility import _live_projection
            if _live_projection.get():
                row['_live_fan_base'] = len(vertices)
        if prepared_object.get('outline_group') is not None:
            row['outline_group']=prepared_object['outline_group']
        index_objects.append(row)
    return index_objects


def _perspective_prepared(meshes,view,mvp,width,height,domain_keys,checkpoint=None,*,parent_rows=None):
    """Map captured perspective geometry to the affine screen-depth kernel.

    The kernel receives NDC x/y and a monotone affine function of reciprocal
    clip-w. Along any projected line both coordinates and 1/w are affine in the
    screen parameter, so triangle halfplanes and depth gaps remain exact in the
    frozen float64 input domain. Source edges and occluder triangles are clipped
    against near/far. Unreferenced behind-eye vertices are placeholders only.
    """
    parameters=_perspective_parameters(view,mvp)
    clips=[]
    for mesh in meshes:
        if checkpoint is not None:checkpoint()
        vertices=np.asarray(mesh['vertices'],dtype=np.float64)
        homogeneous=np.column_stack((vertices,np.ones(len(vertices))))
        clip=homogeneous@mvp.T
        _need(bool(np.isfinite(clip).all()),'Object perspective clip coordinates are not finite')
        clips.append(clip)
    w_min=float(parameters['w_near'])
    prepared=[]
    for index,(mesh,clip) in enumerate(zip(meshes,clips)):
        if checkpoint is not None:checkpoint()
        w=clip[:,3]
        safe_w=np.where(w>0,w,1.0)
        ndc=clip[:,:2]/safe_w[:,None]
        ndc=np.where((w>0)[:,None],ndc,0.0)
        synthetic_z=np.where(w>0,w_min/safe_w-2.0,-2.0)
        synthetic_vertices=np.column_stack((ndc,synthetic_z))
        world_vertices=np.asarray(mesh['vertices'],dtype=np.float64)
        if (parent_rows is None
                or max(synthetic_vertices.max(initial=0),-synthetic_vertices.min(initial=0))>1e75):
            topology=_perspective_topology(mesh,synthetic_vertices,parameters['camera_origin'],world_vertices)
        else:
            topology=parent_rows[index][0]
        face_normals=_perspective_face_normals(mesh,parameters['camera_origin'],world_vertices)
        synthetic_mesh=dict(mesh)
        synthetic_mesh['vertices']=synthetic_vertices
        prepared.append(_prepared(
            synthetic_mesh,index,topology=topology,world_face_normals=face_normals,
            outline_group=domain_keys[index]))
    index_objects=_perspective_index_objects(meshes,prepared,parameters,w_min,mvp,checkpoint,indexed=True,clips=clips)
    camera=dict(kind='ORTHO',world=np.eye(4),projection=np.eye(4),width=width,height=height,
                margin_px=0,clip_start=0.0,clip_end=3.0)
    return prepared,camera,parameters,w_min,index_objects


def _perspective_sources(records,meshes,object_mesh,mvp,parameters,w_min,width,height,checkpoint=None,*,
                         _compact_sources=False):
    """Clip each source against near/far and install reciprocal-w screen data.

    ``window`` supplies the clipped absolute source-u interval and endpoint
    clip-w values, so phase and paint receive the same source-u spans.
    Core records and their witnesses remain in this internal screen-parameter
    domain. Only the final adapter intervals are remapped; no screen-domain
    witness is returned as a captured-source proof.
    """
    window={};filtered=[];stats=dict(clipped=0,rejected=0)
    vertices={}
    near,far=float(parameters['w_near']),float(parameters['w_far'])
    for first in range(0,len(records),512):
        if checkpoint is not None:checkpoint()
        batch=records[first:first+512]
        owners=np.asarray([object_mesh[row['object_id']] for row in batch],np.int64)
        pairs=np.asarray([row['vertex_ids'] for row in batch],np.int64)
        endpoints=np.empty((len(batch),2,3),np.float64)
        # Chord batches normally stay inside one captured mesh.
        mesh_ids = owners[:1] if (owners == owners[0]).all() else np.unique(owners)
        for mesh_index in mesh_ids:
            if mesh_index not in vertices:
                vertices[mesh_index]=np.asarray(meshes[mesh_index]['vertices'],dtype=np.float64)
            selected=owners==mesh_index
            endpoints[selected]=vertices[mesh_index][pairs[selected]]
        clip=_chord_transform(endpoints,mvp)
        interval,alive=_depth_intervals(clip[:,:,3],near,far)
        keep=np.flatnonzero(alive&(interval[:,1]>interval[:,0]))
        stats['rejected']+=len(batch)-len(keep)
        interval=interval[keep]
        stats['clipped']+=int(np.count_nonzero((interval[:,0]!=0.)|(interval[:,1]!=1.)))
        clipped_clip=_chord_transform(_chord_points(endpoints[keep],interval),mvp)
        w=clipped_clip[:,:,3]
        _need(bool(np.isfinite(clipped_clip).all()) and bool(np.all(w>0)),
              'Object perspective clipped source has nonpositive homogeneous w')
        ndc=clipped_clip[:,:,:2]/w[:,:,None]
        reciprocal=w_min/w
        world=np.concatenate((ndc,(reciprocal-2.)[:,:,None]),axis=2)
        xy=(ndc+1.0)*[width/2,height/2]
        depth=2.0-reciprocal
        if _compact_sources:
            columns=_SourceColumns(world,xy,depth,interval=interval,clip_w=w)
            for i,source in enumerate(keep):
                record=batch[source]
                record.replace_projection(columns,i)
                filtered.append(record)
            continue
        for i,source in enumerate(keep):
            record=batch[source]
            record['world'],record['xy'],record['depth']=world[i].copy(),xy[i].copy(),depth[i].copy()
            record['u0'],record['u1']=0.0,1.0
            window[(record['object_id'],record['edge_id'])]=tuple(map(float,(*interval[i],*w[i])))
            filtered.append(record)
    return filtered,window,stats


def _perspective_source_u(value,u0,u1,w0,w1):
    """Map a screen-parameter interval back to absolute original source-u."""
    _need(math.isfinite(value) and 0<=value<=1,'Invalid Object screen parameter')
    # t = s*w0 / (w0 + (1-s)*(w1-w0)); s=0 -> t=0, s=1 -> t=1.
    denominator=w0+(1-value)*(w1-w0)
    _need(math.isfinite(denominator) and denominator>0,
          'Object perspective reciprocal-w interpolation is singular')
    t=value*w0/denominator
    return u0+t*(u1-u0)


def _perspective_source_span(a,b,u0,u1,w0,w1):
    """Keep ordered screen endpoints ordered without a geometric tolerance.

    Independently rounded rational evaluations can reverse adjacent float64
    endpoints by one ulp. Preserve the historical values on the ordinary path;
    only an invalid mapped span is recomputed exactly from its captured floats.
    Correct rounding of that monotone rational map cannot reverse the interval.
    A genuinely reversed input remains an error, never a request to sort it.
    """
    _need(a<=b,'Invalid Object screen interval order')
    lo=_perspective_source_u(a,u0,u1,w0,w1)
    hi=_perspective_source_u(b,u0,u1,w0,w1)
    if u0<=lo<=hi<=u1:
        return lo,hi
    _need(np.isfinite([u0,u1,w0,w1]).all() and 0<=u0<=u1<=1
          and w0>0 and w1>0,'Invalid Object perspective source window')
    start,end,x,y=(Fraction(float(v)) for v in (u0,u1,w0,w1))
    def exact(value):
        s=Fraction(float(value))
        return start+(end-start)*s*x/(s*x+(1-s)*y)
    lo,hi=exact(a),exact(b)
    _need(start<=lo<=hi<=end,'Invalid exact Object source-u span')
    return float(lo),float(hi)


def _prepare_classification(meshes,view,mvp,width,height,perspective,merge_domains,merge_outline,
                            margin_px,*,checkpoint=None,parent_owner=None,index_ready=None):
    """Return production source records and visibility inputs from one detached view."""
    _need(type(perspective) is bool,'Object perspective must be boolean')
    _need(type(merge_outline) is bool,'merge_outline must be boolean')
    _need(type(margin_px) in (int,float) and np.isfinite(margin_px) and margin_px>=0,'Invalid Object off-screen margin')
    _need(type(meshes) in (list,tuple),'Object meshes must be a sequence')
    if checkpoint is not None:checkpoint()
    view=_array(view,(4,4),'view').astype(np.float64,copy=False)
    mvp=_array(mvp,(4,4),'mvp').astype(np.float64,copy=False)
    declared,refs=_merge_declaration(merge_domains)
    domain_keys=[_mesh_merge_domain(mesh,i,declared,refs) for i,mesh in enumerate(meshes)]
    merge=bool(merge_outline and any(key is not None for key in domain_keys))
    prepared_groups=[key if merge else None for key in domain_keys]
    parent_rows = (parent_owner.fetch(meshes,view,mvp,width,height,perspective,margin_px,checkpoint)
                   if parent_owner is not None else None)
    index_objects=None
    if perspective:
        prepared,camera,perspective_parameters,w_min,index_objects=_perspective_prepared(
            meshes,view,mvp,width,height,prepared_groups,checkpoint,parent_rows=parent_rows)
    else:
        world=np.linalg.inv(view)
        camera=dict(kind='ORTHO',world=world,projection=mvp@world,width=width,height=height,margin_px=0)
        camera['clip_depth_policy']='signed_ortho_view'
        perspective_parameters=None;w_min=None
        batch = active_batch.get() if parent_rows is None else None
        prepared = []
        for i, mesh in enumerate(meshes):
            if checkpoint is not None:
                checkpoint()
            row = batch.get(mesh, i) if batch is not None else None
            if row is None:
                # Use the same bounded, content-checked topology provider
                # as perspective when capture-time preparation is unavailable.
                # Winding, visibility and the full mesh checks are still current.
                row = _prepared(mesh, i, outline_group=prepared_groups[i],
                                topology=parent_rows[i][0] if parent_rows is not None else None,
                                triangle_connectivity=_triangle_edge_topology)
            elif prepared_groups[i] is not None:
                row = dict(row, outline_group=prepared_groups[i])
            prepared.append(row)
    camera['margin_px']=float(margin_px)
    camera['projected_tangent_policy']='nonblocking'
    cp=_camera_parameters(camera)  # Validate before captured identity checks.
    domain_indices={obj['id']:i for i,obj in enumerate(prepared)}
    _need(len(domain_indices)==len(prepared),'Duplicate Object instance identity in captured geometry')
    if index_ready is not None and index_objects is not None:
        index_ready(index_objects,cp,float(margin_px),merge)
    sources,source_report,parent_masks=classify_project(
        prepared,camera,include_open=True,checkpoint=checkpoint,_compact_sources=True,
        _captured_edges=[np.asarray(mesh['edges']) for mesh in meshes],_parent_rows=parent_rows)
    parents=[rows[0] for rows in parent_masks]
    opened=[rows[1] for rows in parent_masks]
    perspective_source_stats=None
    if perspective:
        sources,_,perspective_source_stats=_perspective_sources(
            sources,meshes,domain_indices,mvp,perspective_parameters,w_min,width,height,checkpoint,
            _compact_sources=True)
    return (prepared,camera,domain_indices,merge,index_objects,sources,source_report,
            parents,opened,perspective_source_stats,domain_keys,perspective_parameters,w_min)


def classify(meshes,view,mvp,width,height,perspective,merge_domains=None,merge_outline=False,margin_px=0.,
             *,checkpoint=None,parent_owner=None,parents_ready=None):
    """Full-parent masks plus V/H category spans in captured edge source-u.

    Explicit merge domains group authorized object instances. The default keeps
    each captured instance independent. A parent owner may prepare detached
    triangle threshold signs while the existing projection and visibility pass
    preserves the source geometry and its signed CPU predicates.
    """
    (prepared,camera,domain_indices,merge,index_objects,sources,source_report,
     parents,opened,perspective_source_stats,domain_keys,perspective_parameters,w_min) = _prepare_classification(
        meshes,view,mvp,width,height,perspective,merge_domains,merge_outline,margin_px,
        checkpoint=checkpoint,parent_owner=parent_owner)
    if parents_ready is not None:
        # Chain construction reads these masks. Screen-space occlusion only
        # reads the prepared sources and cannot change either mask.
        parents_ready(dict(parents=parents, opened=opened))
    (visible,v_report),(hidden,h_report)=visible_and_hidden_categories(
        prepared,sources,camera,merge=merge,index_objects=index_objects,checkpoint=checkpoint,
        _compact=True,_owned_sources=True)
    virtual=[]
    for mesh in meshes:
        count=mesh['original_edge_count']
        pairs=np.sort(np.asarray(mesh['edges'])[count:],axis=1)
        n=len(mesh['vertices'])
        keys=pairs[:,0].astype(np.int64)*n+pairs[:,1]
        order=np.argsort(keys,kind='stable')
        keys=keys[order]
        _need(not bool(np.any(keys[:-1]==keys[1:])),'Duplicate captured virtual edge')
        virtual.append((keys,order+count,n))
    intervals={}
    rows=((row,channel) for channel,values in (('VISIBLE',visible),('HIDDEN',hidden)) for row in values)
    for ordinal,((row,category,a,b),channel) in enumerate(rows):
        if checkpoint is not None and ordinal%128==0:checkpoint()
        mi=domain_indices[row['object_id']];source_eid=row['edge_id'];eid=row['original_edge_id']
        if eid is None:
            keys,edge_ids,n=virtual[mi]
            left,right=sorted(row['vertex_ids'])
            key=int(left)*n+int(right)
            rank=int(np.searchsorted(keys,key))
            _need(rank<len(keys) and keys[rank]==key,'Object virtual source has no captured edge')
            eid=edge_ids[rank]
        pair=tuple(map(int,np.asarray(meshes[mi]['edges'])[eid]));source_pair=tuple(map(int,row['vertex_ids']))
        _need(pair==source_pair or pair==source_pair[::-1],'Object source vertex orientation differs')
        a,b=float(a),float(b)
        source_span=(a,b)
        if perspective:
            window=row.original_window()
            _need(window is not None,'Object perspective source is missing its window')
            u0,u1,w0,w1=window
            a,b=_perspective_source_span(a,b,u0,u1,w0,w1)
        if pair!=source_pair:a,b=1-b,1-a
        if not 0<=a<=b<=1:
            raise ValueError('Invalid Object source-u span '+repr((a,b,*source_span,source_eid,perspective)))
        if a==b:continue
        key=(mi,int(eid))
        entry=intervals.get(key)
        if entry is None:
            entry={ch:{c:[] for c in ('outline','object')} for ch in ('VISIBLE','HIDDEN')}
            intervals[key]=entry
        entry[channel][category].append((a,b))
    for ordinal,entry in enumerate(intervals.values()):
        if checkpoint is not None and ordinal%128==0:checkpoint()
        for values in entry.values():
            for category,spans in values.items():
                if len(spans)>1:
                    values[category]=union_intervals(spans,max_pieces=100000)
    scope=('autonomous PERSP reciprocal-w opaque double-sided; merge='+str(merge) if perspective else
           'autonomous ORTHO opaque double-sided '+
           ('explicit_domain' if merge else 'object_id_only')+'; merge='+str(merge))
    domains=[]
    for i,obj in enumerate(prepared):
        row=dict(mesh_index=i,object_id=obj['id'],instance_key=meshes[i].get('instance_key'))
        if domain_keys[i] is not None:row['merge_domain']=domain_keys[i]
        domains.append(row)
    report=dict(
        scope=scope,native_equivalent=False,parent_counts=[int(a.sum()) for a in parents],
        domains=domains,
        prepared_domain=('captured perspective screen NDC and reciprocal clip-w; '
                         'source edges and occluder triangles clipped against near/far' if perspective else
                         'captured world geometry; identity transform, original transform diagnostic not reconstructed'),
        candidate_scope='current_m1_silhouette_open; full parent masks before clipping',
        source=source_report,visible=v_report,hidden=h_report)
    if perspective:
        report['perspective']=dict(
            domain='screen-space affine x/y and reciprocal clip-w',
            near=float(perspective_parameters['near']),far=float(perspective_parameters['far']),
            w_near=float(perspective_parameters['w_near']),w_far=float(perspective_parameters['w_far']),
            w_scale=float(w_min),u_map='projective t=s*w0/(w0+(1-s)*(w1-w0))',
            source_clipping=perspective_source_stats,
            limitation='source edges and occluder triangles are clipped against near/far; unreferenced behind-eye vertices are ignored')
    if merge_domains is not None or merge_outline:
        report['merge']=dict(declared=None if declared is None else list(declared),
                             merge_outline=merge_outline,applied=merge,
                             domains=[dict(mesh_index=i,object_id=obj['id'],merge_domain=domain_keys[i])
                                      for i,obj in enumerate(prepared)])
    return dict(parents=parents,opened=opened,intervals=intervals,report=report)
