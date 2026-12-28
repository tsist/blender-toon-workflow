# SPDX-License-Identifier: GPL-3.0-or-later
"""One native frame owns captured-edge joins, Object sources, and diagnostics."""

import ctypes as ct
from time import perf_counter
from ..... import tape
from unittest.mock import patch

import numpy as np

from ....viewport.cancel_request.ticket import native_cancel_address
from ....object_job.ortho_source import source_hooks as ortho
from ....object_job.source_stream import stream_hooks as stream


I, P, F = ct.c_int64, ct.c_void_p, ct.c_double


class _Mesh(ct.Structure):
    pointer_names = ('vertices','captured','original','loops','keys','counts','inverse','directions',
                     'valid','facing','face_facing','face_valid')
    size_names = ('vertex_count','captured_count','original_count','loop_count','key_count','triangles','faces',
                  'vertex_width','captured_width','original_width','loop_width')
    _fields_ = [(name,P) for name in pointer_names]+[(name,I) for name in size_names]


class _Camera(ct.Structure):
    _fields_ = [('view',P),('mvp',P)]+[(name,F) for name in ('near','far','width','height','epsilon')]
    _fields_ += [(name,I) for name in ('orthographic','include_open','worker_count')]


class _Stats(ct.Structure):
    _fields_ = [(name,I) for name in ('candidates','silhouette','opened','original_candidates',
                                    'virtual_candidates','both','rejected','clipped')]


class _View(ct.Structure):
    _fields_ = [(name,P) for name in ('pairs','originals','silhouette','both','support','parent_masks',
                                    'open_masks','duplicates','loose','nonmanifold','nonmanifold_pairs',
                                    'tangent_triangles','tangent_faces','world','xy','depth','window')]
    _fields_ += [(name,I) for name in ('rows','duplicate_count','loose_count','nonmanifold_count',
                                     'nonmanifold_pair_count','tangent_triangle_count','tangent_face_count')]
    _fields_ += [('stats',_Stats)]


def _bind(dll, name, result, *arguments):
    fn = getattr(dll,name)
    fn.restype = result
    fn.argtypes = list(arguments)
    return fn


def _storage(value, shape, *dtypes):
    return (type(value) is np.ndarray and value.shape == shape and value.dtype in dtypes
            and value.flags.c_contiguous and value.flags.aligned)


def _read(ptr, count, dtype, dimensions=(), *, copy=False):
    shape = (count,*dimensions)
    if not count:
        return np.empty(shape,dtype)
    size = int(np.prod(shape))*np.dtype(dtype).itemsize
    array = np.frombuffer((ct.c_char*size).from_address(ptr),dtype).reshape(shape)
    return array.copy() if copy else array


def _host_transform_matches():
    # The frozen per-chord matmul uses independent 2x4 products. A host with
    # different multiply-accumulate semantics stays on the NumPy path.
    rng = np.random.default_rng(931)
    xyz = rng.uniform(-2.,2.,(128,2,3))
    matrix = rng.uniform(-1.,1.,(4,4))
    chord = np.concatenate((xyz,np.ones((len(xyz),2,1))),axis=2)
    terms = chord[:,:,:,None]*matrix.T
    reg = ((terms[:,:,0]+terms[:,:,1])+terms[:,:,2])+terms[:,:,3]
    return np.array_equal(chord@matrix.T,reg)


def descriptor(obj,mapping,toward):
    topology = obj.get('_triangle_topology')
    if not obj.get('_object_owned_geometry') or topology is None or any(obj['material_culling']):
        return None
    arrays, vertices = obj['arrays'],obj['world_vertices']
    original, loops = arrays['edges'],arrays['loop_edge']
    if any(key not in topology for key in ('keys','counts','inverse','direction_sign','valid','normals')):
        return None
    keys, counts, inverse, directions, valid, normals = (topology[key] for key in (
        'keys','counts','inverse','direction_sign','valid','normals'))
    polygon_normals = obj['world_face_normals']
    E,T,Fc = len(keys),len(valid),len(polygon_normals)
    for data,shape,types in (
        (vertices,(len(vertices),3),(np.float32,np.float64)),
        (mapping,(len(mapping),2),(np.int32,np.int64)),
        (original,(len(original),2),(np.int32,np.int64)),
        (loops,(len(loops),),(np.int32,np.int64)),
        (keys,(E,),(np.int64,)), (counts,(E,),(np.int64,)),
        (inverse,(3*T,),(np.int64,)), (directions,(3*T,),(np.int8,)), (valid,(T,),(np.bool_,)),
        (normals,(T,3),(np.float32,np.float64)), (polygon_normals,(Fc,3),(np.float32,np.float64)),
    ):
        if not _storage(data,shape,*types):
            return None
    # Use the existing NumPy camera-facing operation for equality at the
    # tangent threshold. The reducer consumes exactly those signed values.
    axes = tape.normals(normals,polygon_normals,toward)
    if axes is None:
        facing = normals @ toward
        face_facing = polygon_normals @ toward
        face_valid = np.linalg.norm(polygon_normals,axis=1)>0.
    else:
        facing,face_facing,face_valid=axes
    columns = (vertices,mapping,original,loops,keys,counts,inverse,directions,
               valid,facing,face_facing,face_valid)
    native = _Mesh(*(col.ctypes.data for col in columns),len(vertices),len(mapping),len(original),
                   len(loops),E,T,Fc,*(col.itemsize for col in columns[:4]))
    return native,columns


def install(pencil,dll,stack,metrics,*,workers=4,cancel_token=None,borrow_sources=False):
    """Install behind the existing perspective and orthographic source hooks."""
    geometry = pencil('_object_core.geometry')
    columns_type = pencil('_object_core.source_records')._SourceColumns
    cancel_error = pencil('phase_jobs').PhaseCancelled
    if _bind(dll,'toon_object_source_columns_abi',ct.c_uint32)()!=1:
        raise RuntimeError('Unexpected source-column frame ABI')
    submit = _bind(dll,'toon_object_source_columns',P,ct.POINTER(_Mesh),I,ct.POINTER(_Camera),P,ct.POINTER(I))
    read = _bind(dll,'toon_object_source_columns_view',ct.c_int,P,I,ct.POINTER(_View))
    close = _bind(dll,'toon_object_source_columns_close',None,P)
    compiled=None
    if tape.lib:
        compiled=tuple(_bind(tape.lib,'toon_object_source_columns'+suffix,fn.restype,*fn.argtypes)
                       for suffix,fn in zip(('','_view','_close'),(submit,read,close),strict=True))
        stack.callback(tape.clear)
    borrower = None
    if borrow_sources:
        from ....object_job.frame_projection.source_borrow import SourceFrameBorrow
        borrower = SourceFrameBorrow(dll, columns_type)
    compatible_projection = _host_transform_matches()
    metrics.update(source_frame_column_calls=0,source_frame_column_ortho_calls=0,source_frame_column_rows=0,
                   source_frame_column_pack_seconds=0.,source_frame_column_native_seconds=0.,
                   source_frame_column_detach_seconds=0.,source_frame_column_declines=0)

    def run(objects,camera,captured,include_open,orthographic,checkpoint):
        if (len(objects)!=len(captured) or not objects or np.geterr()!={'divide':'warn','over':'warn','under':'ignore','invalid':'warn'}
                or (orthographic and not compatible_projection)):
            return None
        cp = geometry._camera_parameters(camera)
        if not orthographic and not (np.array_equal(cp['view'],np.eye(4)) and
                                     np.array_equal(cp['view_projection'],np.eye(4))):
            return None
        start = perf_counter()
        rows = (_Mesh*len(objects))()
        keep = []
        for i,(obj,mapping) in enumerate(zip(objects,captured,strict=True)):
            if checkpoint is not None:
                checkpoint()
            item = descriptor(obj,mapping,cp['toward_camera'])
            if item is None:
                return None
            rows[i],columns = item
            keep.append(columns)
        mv,mvp = (np.require(cp[key],dtype=np.float64,requirements=['C','A']) for key in ('view','view_projection'))
        inputs = _Camera(mv.ctypes.data,mvp.ctypes.data,cp['near'],cp['far'],cp['width'],cp['height'],
                         geometry._NUMERIC_EPS,orthographic,bool(include_open),workers)
        metrics['source_frame_column_pack_seconds']+=perf_counter()-start
        status = I()
        started = perf_counter()
        use=compiled is not None and tape.object_scope.get() and not orthographic
        push,fetch,release=compiled if use else (submit,read,close)
        handle = push(rows,len(rows),ct.byref(inputs),native_cancel_address(cancel_token),ct.byref(status))
        if not handle and use and status.value!=-1:
            fetch,release=read,close
            handle=submit(rows,len(rows),ct.byref(inputs),native_cancel_address(cancel_token),ct.byref(status))
        elif handle and use:
            tape.record()
        metrics['source_frame_column_native_seconds']+=perf_counter()-started
        if not handle:
            if status.value==-1:
                raise cancel_error('Source columns cancelled')
            return None
        lease = None
        try:
            if orthographic and borrower is not None:
                lease = borrower.take(handle)
            started = perf_counter()
            blocks,masks = [],[]
            report = dict(object_count=len(objects),candidate_edges=0,projected_edges=0,near_far_rejected=0,
                          near_far_clipped=0,screen_border_clipping='deferred; complete offscreen extent retained',
                          normal_domain='actual input triangle geometric winding normals',
                          tangent_policy='non-front; explicitly counted',objects=[])
            for i,obj in enumerate(objects):
                if checkpoint is not None:
                    checkpoint()
                got = _View()
                if not fetch(handle,i,ct.byref(got)):
                    return None
                count = got.rows
                stats = got.stats
                detail = dict(obj['_geometry_diagnostics'],object_id=obj['id'],edge_count=rows[i].original_count,
                              triangle_edge_count=rows[i].key_count,candidate_count=stats.candidates,
                              silhouette_count=stats.silhouette,open_count=stats.opened,
                              original_edge_candidate_count=stats.original_candidates,
                              internal_diagonal_candidate_count=stats.virtual_candidates,
                              local_both_side_candidate_count=stats.both,
                              local_surface_domain_method='culling-aware incident triangle projected side; no candidate removal',
                              loose_edge_ids=_read(got.loose,got.loose_count,np.int64).tolist(),
                              nonmanifold_edge_ids=_read(got.nonmanifold,got.nonmanifold_count,np.int64).tolist(),
                              nonmanifold_triangle_edge_vertex_ids=_read(got.nonmanifold_pairs,
                                  got.nonmanifold_pair_count,np.int64,(2,)).tolist(),
                              duplicate_original_edge_ids=_read(got.duplicates,got.duplicate_count,np.int64).tolist(),
                              zero_area_triangle_ids=obj['_triangle_topology']['zero_area_triangle_ids'],
                              tangent_triangle_ids=_read(got.tangent_triangles,got.tangent_triangle_count,np.int64).tolist(),
                              tangent_face_ids=_read(got.tangent_faces,got.tangent_face_count,np.int64).tolist(),
                              tangent_face_ids_scope='preserved polygon-normal diagnostic only; not used for classification',
                              culled_open_edge_ids=[])
                report['objects'].append(detail)
                report['candidate_edges']+=stats.candidates
                report['projected_edges']+=count
                report['near_far_rejected']+=stats.rejected
                report['near_far_clipped']+=stats.clipped
                masks.append(tuple(_read(ptr,rows[i].captured_count,np.bool_,copy=True)
                                   for ptr in (got.parent_masks,got.open_masks)))
                if not count:
                    continue
                if lease is not None:
                    values, columns = borrower.block(lease, got)
                    blocks.append(ortho._OrthographicBlock(obj['id'], *values, columns))
                    continue
                values = (_read(got.pairs,count,np.int64,(2,),copy=True),
                          _read(got.originals,count,np.int64,copy=True),
                          _read(got.silhouette,count,np.bool_,copy=True),
                          _read(got.both,count,np.bool_,copy=True),
                          _read(got.support,count,np.int64,(6,),copy=True))
                if orthographic:
                    columns = columns_type(_read(got.world,count,np.float64,(2,3)),
                                           _read(got.xy,count,np.float64,(2,2)),
                                           _read(got.depth,count,np.float64,(2,)),
                                           interval=_read(got.window,count,np.float64,(2,)),
                                           clip_w=np.ones((count,2),np.float64))
                    if not columns.geometry_is_certified():
                        return None
                    blocks.append(ortho._OrthographicBlock(obj['id'],*values,columns))
                else:
                    blocks.append(stream._Block(obj['id'],*values))
            metrics['source_frame_column_detach_seconds']+=perf_counter()-started
            metrics['source_frame_column_rows']+=report['projected_edges']
            metrics['source_frame_column_calls']+=1
            metrics['source_frame_column_ortho_calls']+=int(orthographic)
            return stream._Rows(blocks),report,masks
        finally:
            if lease is None:
                release(handle)
            # Returned blocks own their leases, including after DLL retirement.
            blocks = values = columns = lease = None


    if compatible_projection and ct.sizeof(P)==8:
        # The detached host matrix is often column-major. Check the actual
        # independent 2x4 products for BOTH layouts before adapting the ABI.
        try:
            rng_ax=np.random.default_rng(417)
            p_ax=rng_ax.uniform(-2.,2.,(509,2,4))
            p_ax[:,:,3]=1.
            p_ax[:2,:,:3]=np.array([0.,-0.,0.])
            m_ax=rng_ax.uniform(-1.,1.,(4,4))
            t_ax=p_ax[:,:,:,None]*m_ax.T
            r_ax=(((t_ax[:,:,0]+t_ax[:,:,1])+t_ax[:,:,2])+t_ax[:,:,3]).tobytes()
            passed_ax=all((p_ax@mat.T).tobytes()==r_ax for mat in (m_ax,m_ax.copy(order='F')))
        except (MemoryError,FloatingPointError,ValueError):
            passed_ax=False
        def submit_ax(job):
            op=getattr(dll,'toon_chords_ax',None)
            if op is None:return False
            op.argtypes=[P,P]
            op.restype=ct.c_int
            return op(ct.addressof(job),native_cancel_address(cancel_token))==1
        if passed_ax:stack.enter_context(patch.object(stream,'_run_ax',submit_ax))
    previous_project = stream._project_columns
    previous_ortho = ortho._collect

    def perspective_columns(objects,camera,captured,open_edges,geom,reduce_incidence,checkpoint):
        if geom is geometry:
            result = run(objects,camera,captured,open_edges,False,checkpoint)
            if result is not None:
                return result
            metrics['source_frame_column_declines']+=1
        return previous_project(objects,camera,captured,open_edges,geom,reduce_incidence,checkpoint)

    def orthographic_columns(objects,camera,include_open,captured,parent_rows,geom,columns,reduce,checkpoint):
        if geom is geometry and parent_rows is None:
            result = run(objects,camera,captured,include_open,True,checkpoint)
            if result is not None:
                return result
            metrics['source_frame_column_declines']+=1
        return previous_ortho(objects,camera,include_open,captured,parent_rows,geom,columns,reduce,checkpoint)

    stack.enter_context(patch.object(stream,'_project_columns',perspective_columns))
    stack.enter_context(patch.object(ortho,'_collect',orthographic_columns))
