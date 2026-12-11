# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only frame slabs whose NumPy views keep the native allocation alive."""

import ctypes as ct
from math import prod
from threading import Lock
from weakref import finalize, ref

import numpy as np

from ...lifecycle.platform_loader import open_options, release_reference


class Destructor:
    """Pin the existing binary while borrowed buffers outlive the hook scope."""

    def __init__(self,dll,export):
        # Keep a second loader reference until the final view releases
        # the allocation, even if the guarded NativeLibrary has retired.
        loaded = ct.CDLL(str(getattr(dll, '_name', dll)), **open_options())
        try:
            self._release = getattr(loaded, export)
            self._release.argtypes = [ct.c_void_p]
            self._release.restype = None
            self._unpin = finalize(self, release_reference, loaded._handle)
        except BaseException:
            release_reference(loaded._handle)
            raise

    def __call__(self,address):
        self._release(address)


class Lease:
    def __init__(self,address,destructor):
        self._close = finalize(self,destructor,address)

    def array(self,address,dtype,shape):
        shape = tuple(shape)
        count = prod(shape)
        dtype = np.dtype(dtype)
        if not count:
            return np.frombuffer(b'',dtype).reshape(shape)
        if not address:
            raise ValueError('Native frame column has no backing allocation')
        storage = (ct.c_char*(count*dtype.itemsize)).from_address(address)
        # The readonly buffer's base holds this ctypes array, and its lease.
        # NumPy slices may survive the Index, wrapper scope, and scheduler job.
        storage._lease = self
        return np.frombuffer(memoryview(storage).toreadonly(),dtype,count=count).reshape(shape)


class LeaseFactory:
    """Pin the binary only while leases actually own native buffers."""

    def __init__(self, dll, export):
        self._path = dll._name
        self._export = export
        self._guard = Lock()
        self._destructor = None

    def __call__(self, address):
        with self._guard:
            destroy = self._destructor() if self._destructor is not None else None
            if destroy is None:
                destroy = Destructor(self._path, self._export)
                self._destructor = ref(destroy)
            return Lease(address, destroy)


def orthographic_columns(columns_type,lease,view):
    """Optional bridge for an existing native, finite, orthographic source view."""
    n = view.rows
    world = lease.array(view.world,np.float64,(n,2,3))
    xy = lease.array(view.xy,np.float64,(n,2,2))
    depth = lease.array(view.depth,np.float64,(n,2))
    window = lease.array(view.window,np.float64,(n,2))
    # Existing source-column ABI stores orthographic w implicitly.
    ones = np.frombuffer(np.ones((n,2),np.float64).tobytes(),np.float64).reshape(n,2)
    item = columns_type.__new__(columns_type)
    for name,value in (
        ('world',world),('xy',xy),('depth',depth),('interval',window),('clip_w',ones),
        ('_certificate',(world,xy,depth)),('row_count',n),
    ):
        object.__setattr__(item,name,value)
    return item
