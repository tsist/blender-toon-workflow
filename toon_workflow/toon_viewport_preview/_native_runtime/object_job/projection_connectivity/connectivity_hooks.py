# SPDX-License-Identifier: GPL-3.0-or-later
"""Bound compact connectivity lifetime to the installed native Object core."""

import ctypes as ct
from threading import RLock
from time import perf_counter
from unittest.mock import patch

import numpy as np


class _Stats(ct.Structure):
    _fields_=[(name,ct.c_int64) for name in ('keys','retained_bytes','entry_bytes','entries','hit','evicted')]


def _bind(dll,name,returns,*args):
    function=getattr(dll,name)
    function.restype=returns
    function.argtypes=list(args)
    return function


class _Connectivity:
    def __init__(self,dll,baseline,budget,slots,metrics):
        integer,pointer=ct.c_int64,ct.c_void_p
        if _bind(dll,'toon_object_connectivity_abi',ct.c_uint32)()!=1:
            raise RuntimeError('Unexpected projection connectivity ABI')
        open_cache=_bind(dll,'toon_object_connectivity_open',pointer,integer,integer)
        self._clear=_bind(dll,'toon_object_connectivity_clear',integer,pointer)
        self._close=_bind(dll,'toon_object_connectivity_close',None,pointer)
        self._get=_bind(dll,'toon_object_connectivity_acquire',pointer,pointer,pointer,integer,integer,integer,ct.POINTER(_Stats))
        self._copy=_bind(dll,'toon_object_connectivity_columns',ct.c_int,pointer,integer,integer,pointer,pointer,pointer,pointer)
        self._release=_bind(dll,'toon_object_connectivity_release',None,pointer)
        self.baseline=baseline
        self.metrics=metrics
        self.lock=RLock()
        self.cache=open_cache(budget,slots)
        if not self.cache:
            raise MemoryError('Cannot allocate projection connectivity cache')
        metrics.update(connectivity_budget_bytes=budget,connectivity_retained_bytes=0,connectivity_peak_retained_bytes=0,
                       connectivity_entries=0,connectivity_hits=0,connectivity_builds=0,connectivity_evictions=0,
                       connectivity_declines=0,connectivity_released_bytes=0,connectivity_acquire_seconds=0.,
                       connectivity_columns_seconds=0.)

    def clear(self):
        with self.lock:
            if self.cache:
                released=self._clear(self.cache)
                self.metrics['connectivity_released_bytes']+=released
                self.metrics['connectivity_retained_bytes']=self.metrics['connectivity_entries']=0
                return released
            return 0

    def close(self):
        with self.lock:
            if self.cache:
                self.clear()
                self._close(self.cache)
                self.cache=None

    def __call__(self,vertex_count,triangles):
        if (type(vertex_count) is not int or not 0<vertex_count<=3_037_000_499 or type(triangles) is not np.ndarray
                or triangles.ndim!=2 or triangles.shape[1]!=3 or not 0<len(triangles)<=1_048_576
                or triangles.dtype not in (np.dtype(np.int32),np.dtype(np.int64))
                or not triangles.flags.c_contiguous or not triangles.flags.aligned):
            return self.baseline(vertex_count,triangles)
        with self.lock:
            if not self.cache:
                return self.baseline(vertex_count,triangles)
            report=_Stats()
            started=perf_counter()
            lease=self._get(self.cache,triangles.ctypes.data,vertex_count,len(triangles),triangles.itemsize,ct.byref(report))
            acquired=perf_counter()
            self.metrics['connectivity_acquire_seconds']+=acquired-started
            if not lease:
                self.metrics['connectivity_declines']+=1
                return self.baseline(vertex_count,triangles)
            try:
                keys=np.empty(report.keys,np.int64)
                inverse=np.empty(triangles.size,np.int64)
                counts=np.empty(report.keys,np.int64)
                direction=np.empty(triangles.size,np.int8)
                columns=(keys,inverse,counts,direction)
                accepted=self._copy(lease,len(keys),len(inverse),*(array.ctypes.data for array in columns))
            finally:
                self._release(lease)
            self.metrics['connectivity_columns_seconds']+=perf_counter()-acquired
            if not accepted:
                self.metrics['connectivity_declines']+=1
                return self.baseline(vertex_count,triangles)
            self.metrics['connectivity_hits' if report.hit else 'connectivity_builds']+=1
            self.metrics['connectivity_evictions']+=report.evicted
            self.metrics['connectivity_entries']=report.entries
            self.metrics['connectivity_retained_bytes']=report.retained_bytes
            self.metrics['connectivity_peak_retained_bytes']=max(self.metrics['connectivity_peak_retained_bytes'],report.retained_bytes)
        return dict(keys=keys,inverse=inverse,counts=counts,direction_sign=direction)


def install(pencil,dll,stack,metrics,*,budget=32*1024*1024,slots=128):
    """Install after the geometry adapter. This owns no Python topology arrays."""
    adapter=pencil('object_adapter')
    cache=_Connectivity(dll,adapter._triangle_edge_topology,budget,slots,metrics)
    stack.callback(cache.close)
    stack.enter_context(patch.object(adapter,'_triangle_edge_topology',cache))
    return cache
