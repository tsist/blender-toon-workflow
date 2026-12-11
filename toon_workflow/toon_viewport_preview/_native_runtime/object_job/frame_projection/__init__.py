# SPDX-License-Identifier: GPL-3.0-or-later
"""Write orthographic occluder arrays and CSR directly to native frame storage."""

import ctypes as ct
from time import perf_counter
from unittest.mock import patch

import numpy as np

from ...viewport.cancel_request.ticket import native_cancel_address
from .borrow import Destructor, Lease


P, I, F = ct.c_void_p, ct.c_int64, ct.c_double
OFFSET_MAX = np.iinfo(np.int64).max


class _Object(ct.Structure):
    _fields_ = [(name,P) for name in ('points','triangles','valid')]
    _fields_ += [(name,I) for name in ('point_count','triangle_count','point_width','triangle_width','offset','domain')]


class _Camera(ct.Structure):
    _fields_ = [('view',P),('mvp',P)]
    _fields_ += [(name,F) for name in ('width','height','xmin','ymin','xmax','ymax','pixel')]
    _fields_ += [(name,I) for name in ('nx','ny','reference_limit','byte_limit','workers')]


class _View(ct.Structure):
    _fields_ = [(name,P) for name in ('xy','depth','bounds','vertices','starts','items','domain','object','source')]
    _fields_ += [(name,I) for name in ('count','references','degenerates','bytes')]


def _bind(dll,name,result,*parameters):
    function=getattr(dll,name)
    function.argtypes=list(parameters)
    function.restype=result
    return function


def _host_projection_matches():
    # The frozen occluder projection is flat N×4 matmul, unlike the source
    # 2×4 chords. Probe both short and long flattened inputs on this host.
    rng=np.random.default_rng(57)
    projection=rng.uniform(-1.,1.,(4,4))
    for count in (2,127,4097):
        vertices=np.column_stack((rng.uniform(-2.,2.,(count,3)),np.ones(count)))
        terms=vertices[:,:,None]*projection.T
        deterministic=((terms[:,0]+terms[:,1])+terms[:,2])+terms[:,3]
        if not np.array_equal(vertices@projection.T,deterministic):
            return False
    return True


def _storage(array,shape,*dtypes):
    return (type(array) is np.ndarray and array.shape==shape and array.dtype in dtypes
            and array.flags.c_contiguous and array.flags.aligned)


def describe(objects,checkpoint):
    rows=(_Object*len(objects))()
    offsets,domains,owners={}, {}, []
    offset=0
    for i,obj in enumerate(objects):
        if checkpoint is not None:
            checkpoint()
        if (not obj.get('_object_owned_geometry') or obj.get('_indexed_affine_f64')
                or any(obj['material_culling']) or any(key in obj for key in
                    ('index_source_triangles','index_support_vertices','fan_vertex_base'))):
            return None
        identifier=obj['id']
        vertices=obj['world_vertices']
        triangles=obj['arrays']['triangles']
        valid=(obj.get('_triangle_topology') or {}).get('valid')
        if (identifier in domains or not _storage(vertices,(len(vertices),3),np.float32,np.float64)
                or not _storage(triangles,(len(triangles),3),np.int32,np.int64)
                or not _storage(valid,(len(triangles),),np.bool_) or offset>OFFSET_MAX-len(vertices)):
            return None
        offsets[identifier]=offset
        domains[identifier]=i
        rows[i]=_Object(vertices.ctypes.data,triangles.ctypes.data,valid.ctypes.data,len(vertices),
                        len(triangles),vertices.itemsize,triangles.itemsize,offset,i)
        owners.append((vertices,triangles,valid))
        offset+=len(vertices)
    return rows,offsets,domains,owners


def install(pencil,dll,stack,metrics,*,workers=4,byte_limit=192*1024**2,cancel_token=None):
    """Install after the shared Object kernel; perspective and owner paths fall back."""
    if not 1<=workers<=8 or not 1024**2<=byte_limit<=256*1024**2:
        raise ValueError('Source projection worker/memory limits are outside the supported range')
    module=pencil('_object_core.compact_projected')
    cancelled_error=pencil('phase_jobs').PhaseCancelled
    previous=module.prepare_index
    if _bind(dll,'toon_projected_frame_abi',ct.c_uint32)()!=1:
        raise RuntimeError('Unexpected orthographic projected frame ABI')
    project=_bind(dll,'toon_projected_ortho_frame',P,ct.POINTER(_Object),I,ct.POINTER(_Camera),P,
                  ct.POINTER(_View),ct.POINTER(I))
    destroy=Destructor(dll,'toon_projected_frame_close')
    compatible=_host_projection_matches()
    metrics.update(projected_ortho_host_compatible=compatible,projected_ortho_calls=0,
                   projected_ortho_declines=0,projected_ortho_triangles=0,projected_ortho_grid_references=0,
                   projected_ortho_input_seconds=0.,projected_ortho_native_seconds=0.,
                   projected_ortho_publish_seconds=0.,projected_ortho_peak_frame_bytes=0)

    def prepare(index,objects,cp,merge,max_refs,stats,checkpoint):
        if not compatible or merge or not objects or module._EXPECTED_ERRORS!=np.geterr():
            return previous(index,objects,cp,merge,max_refs,stats,checkpoint)
        start=perf_counter()
        detached=describe(objects,checkpoint)
        if detached is None:
            return previous(index,objects,cp,merge,max_refs,stats,checkpoint)
        rows,offsets,domains,owners=detached
        view,mvp=(np.require(cp[k],dtype=np.float64,requirements=['C','A']) for k in ('view','view_projection'))
        camera=_Camera(view.ctypes.data,mvp.ctypes.data,cp['width'],cp['height'],index.xmin,index.ymin,
                       index.xmax,index.ymax,index.grid_px,index.nx,index.ny,max_refs,byte_limit,workers)
        output,status=_View(),I()
        metrics['projected_ortho_input_seconds']+=perf_counter()-start
        started=perf_counter()
        handle=project(rows,len(owners),ct.byref(camera),native_cancel_address(cancel_token),
                       ct.byref(output),ct.byref(status))
        metrics['projected_ortho_native_seconds']+=perf_counter()-started
        if not handle:
            if status.value==-1:
                raise cancelled_error('Orthographic projected frame cancelled')
            metrics['projected_ortho_declines']+=1
            return previous(index,objects,cp,merge,max_refs,stats,checkpoint)
        lease=Lease(handle,destroy)
        if checkpoint is not None:
            checkpoint()
        start=perf_counter()
        count=output.count
        vertices=lease.array(output.vertices,np.int64,(count,3))
        columns=dict(
            xy=lease.array(output.xy,np.float64,(count,3,2)),depth=lease.array(output.depth,np.float64,(count,3)),
            bounds=lease.array(output.bounds,np.float64,(count,4)),vertices=vertices,support_vertices=vertices,
            domain=lease.array(output.domain,np.int32,(count,)),
            source_object_index=lease.array(output.object,np.int32,(count,)),
            source_triangle_index=lease.array(output.source,np.int32,(count,)),
            starts=lease.array(output.starts,np.int64,(index.nx*index.ny+1,)),
            items=lease.array(output.items,np.int64,(output.references,)),
        )
        columns.update(offsets=offsets,domains=domains)
        for name,value in columns.items():
            setattr(index,name,value)
        stats['triangle_count']=count
        stats['world_degenerate_triangles']+=output.degenerates
        if count:
            stats['grid_references']=output.references
            stats['grid_bytes']=index.starts.nbytes+index.items.nbytes
        metrics['projected_ortho_calls']+=1
        metrics['projected_ortho_triangles']+=count
        metrics['projected_ortho_grid_references']+=output.references
        metrics['projected_ortho_peak_frame_bytes']=max(metrics['projected_ortho_peak_frame_bytes'],output.bytes)
        metrics['projected_ortho_publish_seconds']+=perf_counter()-start
        return True

    stack.enter_context(patch.object(module,'prepare_index',prepare))
