# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only views keep a same-DLL intersection frame alive through both consumers."""
import ctypes as ct

import numpy as np

from ...object_job.frame_projection.borrow import LeaseFactory


I, P = ct.c_int64, ct.c_void_p
CONTACT = np.dtype([('clip', ('f8', (2, 4))), ('xy', ('f8', (2, 2))),
                    ('bary', ('f8', (2, 2, 3))), ('overshoot', ('f8', (2,))), ('valid', 'u1')], align=True)


class Input(ct.Structure):
    _fields_ = [('world', P), ('pairs', P), ('triangles', P), ('projection', P), ('contacts', I),
                ('triangle_count', I), ('width', ct.c_double), ('height', ct.c_double)]


class View(ct.Structure):
    _fields_ = [('rows', P), ('count', I)]


class ContactFrameError(ValueError):
    def __init__(self, status):
        super().__init__(f'Native contact-frame submit status {status}')
        self.status = status


class ContactFrame:
    def __init__(self, dll, data, projection, width, height, token):
        self.source = data
        self.create = dll.toon_contact_frame_submit
        self.create.argtypes = [ct.POINTER(Input), P, ct.POINTER(P)]
        self.create.restype = ct.c_int
        read = dll.toon_contact_frame_read
        read.argtypes, read.restype = [P, ct.POINTER(View)], ct.c_int
        release = dll.toon_contact_frame_release
        release.argtypes, release.restype = [P], None
        arrays = (np.asarray(data['world']), np.asarray(data['pair']), np.asarray(data['triangles']),
                  np.ascontiguousarray(projection, np.float64))
        count, triangle_count = len(arrays[0]), len(arrays[2])
        for array, shape, dtype in zip(arrays, ((count, 2, 3), (count, 2), (triangle_count, 3, 3), (4, 4)),
                                      (np.float64, np.int64, np.float64, np.float64), strict=True):
            if not (array.dtype == dtype and array.shape == shape and array.flags.c_contiguous and array.flags.aligned):
                raise ValueError('Unsupported detached contact-frame columns')
        arguments = Input(*(array.ctypes.data for array in arrays), count, triangle_count, width, height)
        owner = P()
        status = self.create(ct.byref(arguments), token, ct.byref(owner))
        if status or not owner:
            raise ContactFrameError(status)
        transmitted = None
        try:
            view = View()
            if read(owner, ct.byref(view)) or view.count != count:
                raise RuntimeError('Invalid native contact-frame view')
            lease = LeaseFactory(dll, 'toon_contact_frame_release')(owner.value)
            transmitted = lease
            self.rows = lease.array(view.rows, CONTACT, (count,))
            self._lease, self.handle = lease, owner.value
        finally:
            if transmitted is None:
                release(owner)
