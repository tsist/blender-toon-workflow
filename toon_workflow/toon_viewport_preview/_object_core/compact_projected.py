# SPDX-License-Identifier: GPL-3.0-or-later
"""Build indexed affine perspective columns and their exact ordered grid."""

from contextlib import contextmanager
import ctypes
from functools import lru_cache
from pathlib import Path
import sys
import sysconfig

import numpy as np


_POINTER = ctypes.c_void_p
_I64 = ctypes.c_int64
_F64 = ctypes.c_double
_CHECKPOINT = ctypes.CFUNCTYPE(ctypes.c_int)
_EXPECTED_ERRORS = dict(divide='warn', over='warn', under='ignore', invalid='warn')
_ALLOCATION_LIMIT = 256 * 1024**2
_BYTES_PER_TRIANGLE = 164


@lru_cache(maxsize=1)
def library():
    if sys.platform != 'win32' or sysconfig.get_platform() != 'win-amd64':
        return None
    dll = None
    bound = False
    try:
        path = Path(__file__).resolve(strict=True).with_name('compact_projected.dll')
        if path.resolve(strict=True) != path or not path.is_file():
            return None
        dll = ctypes.CDLL(str(path), winmode=0x800)
        abi = dll.compact_projected_abi
        abi.argtypes = []
        abi.restype = ctypes.c_uint32
        if abi() != 1:
            return None
        dll.compact_projected_object.argtypes = [_I64] * 6 + [_F64] * 2 + [_POINTER] * 11 + [_CHECKPOINT]
        dll.compact_projected_object.restype = _I64
        dll.compact_grid_csr.argtypes = [_I64] * 4 + [_POINTER] * 8 + [_CHECKPOINT]
        dll.compact_grid_csr.restype = _I64
        bound = True
        return dll
    except (AttributeError, OSError):
        return None
    finally:
        if dll is not None and not bound:
            from _ctypes import FreeLibrary
            FreeLibrary(dll._handle)


@contextmanager
def cooperative(checkpoint):
    failure = None

    @_CHECKPOINT
    def callback():
        nonlocal failure
        try:
            if checkpoint is not None:
                checkpoint()
        except BaseException as error:
            failure = error
            return 1
        return 0

    yield callback
    if failure is not None:
        raise failure


def _array(value, dtype, shape):
    return (type(value) is np.ndarray and value.dtype == dtype and value.shape == shape
            and value.flags.c_contiguous and value.flags.aligned)


def _eligible(objects, cp, checkpoint):
    if not objects or not all(obj.get('_indexed_affine_f64') is True or '_live_fan_base' in obj for obj in objects):
        return False
    identity = np.eye(4)
    if not np.array_equal(cp['view'], identity) or not np.array_equal(cp['view_projection'], identity):
        return False
    for obj in objects:
        if checkpoint is not None:
            checkpoint()
        world, triangles = obj['world_vertices'], obj['arrays']['triangles']
        if (not _array(world, np.float64, (len(world), 3))
                or not _array(triangles, np.int64, (len(triangles), 3))
                or not _array(obj.get('index_source_triangles'), np.int64, (len(triangles),))
                or obj.get('material_culling') != [False]
                or not np.isfinite(world).all()
                or max(world.max(initial=0), -world.min(initial=0)) > 1e70):
            return False
        if '_live_fan_base' in obj:
            base = obj['_live_fan_base']
            support = obj.get('index_support_vertices')
            if (type(base) is not int or base < 0 or len(world) != base + 3 * len(triangles)
                    or 'fan_vertex_base' in obj or not _array(support, np.int64, triangles.shape)
                    or np.any(support < 0) or np.any(support >= base)
                    or not np.array_equal(triangles.ravel(), np.arange(base, len(world), dtype=np.int64))):
                return False
        elif obj.get('fan_vertex_base') != len(world) or 'index_support_vertices' in obj:
            return False
    return True


def _project_range(call, half, result, part, stop):
    """Write one exclusive interval, retaining absolute fan and source IDs."""
    obj, offset, domain, i, start, lo, hi = part
    points = obj['world_vertices']
    triangles = obj['arrays']['triangles']
    fan = '_live_fan_base' in obj
    base = obj['_live_fan_base'] if fan else obj['fan_vertex_base']
    written = call(len(points), hi-lo, offset, base+3*lo, domain, i, *half,
                   points.ctypes.data, triangles[lo:hi].ctypes.data,
                   obj['index_source_triangles'][lo:hi].ctypes.data,
                   *(value[start:start+hi-lo].ctypes.data for value in result.values()), stop)
    if not 0 <= written <= hi-lo:
        return None
    if fan and written:
        # The native writer may skip degenerate rows. Reconstruct the
        # original support from the emitted ID, never the output rank.
        target = slice(start, start+written)
        rows = (result['vertices'][target, 0]-offset-base)//3
        result['support_vertices'][target] = obj['index_support_vertices'][rows]+offset
    return written


def _project_jobs(call, half, result, parts, checkpoint):
    """Only immutable, detached inputs and disjoint owned buffers cross threads.

    The caller alone makes the job's cancellation checks. A worker sees a
    local stop flag and always finishes before the DLL or its arrays can
    be released. A missing pool leaves the serial path available.
    """
    from concurrent.futures import ThreadPoolExecutor, wait
    from threading import Event
    flag=Event()
    stop=_CHECKPOINT(lambda: int(flag.is_set()))
    pool=None
    try:
        try:
            pool=ThreadPoolExecutor(max_workers=4, thread_name_prefix='toon-project')
            jobs=[pool.submit(_project_range,call,half,result,part,stop) for part in parts]
        except (OSError,RuntimeError):
            return None
        pending=jobs
        while pending:
            if checkpoint is not None:checkpoint()
            _,pending=wait(pending,timeout=.003)
        if checkpoint is not None:checkpoint()
        return [job.result() for job in jobs]
    finally:
        flag.set()
        if pool is not None:pool.shutdown(wait=True,cancel_futures=True)


def _build_columns(dll, objects, cp, merge, size, checkpoint):
    from .analytic_visibility import _live_projection
    import os
    parallel = (size>=81920 and len(objects)<=128 and _live_projection.get()
                and (getattr(os,'process_cpu_count',os.cpu_count)() or 1)>=12
                and os.environ.get('TOON_VIEWPORT_COLUMN_JOBS')!='0')
    result = {
        'xy': np.empty((size, 3, 2), np.float64),
        'depth': np.empty((size, 3), np.float64),
        'bounds': np.empty((size, 4), np.float64),
        'vertices': np.empty((size, 3), np.int64),
        'support_vertices': np.empty((size, 3), np.int64),
        'domain': np.empty(size, np.int32),
        'source_object_index': np.empty(size, np.int32),
        'source_triangle_index': np.empty(size, np.int32),
    }
    offset, start = 0, 0
    offsets, domains, domain_ids = {}, {}, {}
    parts=[]
    call=dll.compact_projected_object
    half=cp['width']/2., cp['height']/2.
    for i, obj in enumerate(objects):
        oid = obj['id']
        if checkpoint is not None:
            checkpoint()
        if oid in offsets:
            return None
        key = ('group', obj['outline_group']) if merge and obj.get('outline_group') else ('object', oid)
        domain = domain_ids.setdefault(key, len(domain_ids))
        offsets[oid] = offset
        domains[oid] = domain
        points, triangles = obj['world_vertices'], obj['arrays']['triangles']
        packed = '_live_fan_base' in obj
        stride=32768 if parallel else max(1,len(triangles))
        for lo in range(0,len(triangles),stride):
            hi=min(lo+stride,len(triangles))
            parts.append((obj,offset,domain,i,start,lo,hi))
            start+=hi-lo
        offset += len(points) + (0 if packed else 3 * len(triangles))
    if start!=size:return None
    counts=_project_jobs(call,half,result,parts,checkpoint) if parallel else None
    if counts is None:
        with cooperative(checkpoint) as stop:
            counts=[]
            for part in parts:
                count=_project_range(call,half,result,part,stop)
                if count is None:break
                counts.append(count)
        if len(counts)!=len(parts):return None
    # Degenerate faces leave gaps. Compact only after all writers have
    # joined, preserving global order even across adjacent short ranges.
    start=0
    for part,count in zip(parts,counts,strict=True):
        if count is None:return None
        source=part[4]
        if start!=source and count:
            if checkpoint is not None:checkpoint()
            for column in result.values():
                column[start:start+count]=column[source:source+count]
        start+=count
    columns = {key: value[:start] for key, value in result.items()}
    return dict(columns, offsets=offsets, domains=domains)



def _cells_ba(dll,index,bounds,max_refs,remaining_bytes,checkpoint):
    nx,ny=index.nx,index.ny
    if (type(nx) is not int or type(ny) is not int or not 1<=nx<=65535 or not 1<=ny<=65535
            or nx*ny>20000000 or type(max_refs) is not int or not 0<=max_refs<=20000000
            or type(remaining_bytes) is not int or not 0<remaining_bytes<=_ALLOCATION_LIMIT
            or type(bounds) is not np.ndarray or bounds.ndim!=2 or bounds.shape[1]!=4
            or bounds.dtype!=np.float64 or not bounds.flags.c_contiguous or not bounds.flags.aligned
            or not 1024<=len(bounds)<=1500000 or index.grid_px!=4
            or np.geterr()!=_EXPECTED_ERRORS or ctypes.sizeof(_POINTER)!=8):
        return None
    n=len(bounds)
    entries=nx*ny
    charge=8*(n+2*entries+1)
    if charge>remaining_bytes:return None
    try:
        fn=getattr(dll,'toon_cells_ba',None)
        if fn is None:return None
        fn.argtypes=[_POINTER,_CHECKPOINT]
        fn.restype=_I64
        rect=np.array((index.xmin,index.ymin,index.xmax,index.ymax,index.grid_px),np.float64)
        if rect.shape!=(5,):return None
        packed=np.empty((n,4),np.uint16)
        starts=np.empty(entries+1,np.int64)
        cursor=np.empty(entries,np.int64)
        job=(_I64*12)(0,n,nx,ny,max_refs,*(x.ctypes.data for x in
                       (rect,bounds,packed,starts,cursor)),0,0)
    except (MemoryError,OverflowError,AttributeError):
        return None
    # The caller's cancellation must propagate, even if it is a MemoryError.
    with cooperative(checkpoint) as stop:
        total=fn(ctypes.addressof(job),stop)
    if not 0<=total<=max_refs or charge+8*total>remaining_bytes:return None
    try:
        items=np.empty(total,np.int64)
        job[0],job[4],job[10]=1,total,items.ctypes.data if total else 0
    except (MemoryError,OverflowError):return None
    with cooperative(checkpoint) as stop:
        written=fn(ctypes.addressof(job),stop)
    if written!=total:return None
    if checkpoint is not None:checkpoint()
    return starts,items

def _build_grid(dll, index, bounds, max_refs, remaining_bytes, checkpoint):
    fresh=_cells_ba(dll,index,bounds,max_refs,remaining_bytes,checkpoint)
    return fresh if fresh is not None else _legacy_ba(dll,index,bounds,max_refs,remaining_bytes,checkpoint)

def _legacy_ba(dll, index, bounds, max_refs, remaining_bytes, checkpoint):
    cell_count = index.nx * index.ny
    if not len(bounds):
        if (cell_count+1) * 8 > remaining_bytes:
            return None
        return np.zeros(cell_count+1, np.int64), np.empty(0, np.int64)
    lower, upper = bounds[:, :2], bounds[:, 2:]
    selected = np.flatnonzero((upper[:, 0] >= index.xmin) & (lower[:, 0] <= index.xmax)
                              & (upper[:, 1] >= index.ymin) & (lower[:, 1] <= index.ymax))
    if checkpoint is not None:
        checkpoint()
    px = index.grid_px
    take=slice(None) if len(selected)==len(bounds) else selected
    def cell(data,axis,origin,last):
        # Positive truncation is floor. Clip in floating point first so
        # off-screen coordinates of any magnitude cannot overflow int64.
        work=data[take,axis]-origin
        work/=px
        np.clip(work,0,last,out=work)
        return work.astype(np.int64)
    x0=cell(lower,0,index.xmin,index.nx-1)
    x1=cell(upper,0,index.xmin,index.nx-1)
    y0=cell(lower,1,index.ymin,index.ny-1)
    y1=cell(upper,1,index.ymin,index.ny-1)
    total = int(((x1-x0+1)*(y1-y0+1)).sum())
    if not 0 <= total <= max_refs or (total+2*cell_count+1) * 8 > remaining_bytes:
        return None
    starts = np.empty(cell_count+1, np.int64)
    cursor = np.empty(cell_count, np.int64)
    items = np.empty(total, np.int64)
    with cooperative(checkpoint) as stop:
        written = dll.compact_grid_csr(
            len(selected), index.nx, index.ny, total,
            *(array.ctypes.data for array in (selected, x0, x1, y0, y1, starts, cursor, items)), stop)
    if written != total:
        return None
    return starts, items


def prepare_index(index, objects, cp, merge, max_refs, stats, checkpoint):
    """Return false without publishing columns when the optional kernel declines."""
    if np.geterr() != _EXPECTED_ERRORS:
        return False
    dll = library()
    if dll is None or not _eligible(objects, cp, checkpoint):
        return False
    size = sum(len(obj['arrays']['triangles']) for obj in objects)
    column_bytes = size * _BYTES_PER_TRIANGLE
    if column_bytes > _ALLOCATION_LIMIT:
        return False
    columns = _build_columns(dll, objects, cp, merge, size, checkpoint)
    if columns is None:
        return False
    grid = _build_grid(dll, index, columns['bounds'], max_refs, _ALLOCATION_LIMIT-column_bytes, checkpoint)
    if grid is None:
        return False
    for key, value in columns.items():
        setattr(index, key, value)
    index.starts, index.items = grid
    stats['triangle_count'] = len(index.xy)
    stats['world_degenerate_triangles'] += size - len(index.xy)
    if len(index.xy):
        stats['grid_references'] = len(index.items)
        stats['grid_bytes'] = index.items.nbytes + index.starts.nbytes
    return True
