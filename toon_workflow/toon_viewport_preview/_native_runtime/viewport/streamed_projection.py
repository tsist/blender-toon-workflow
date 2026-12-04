# SPDX-License-Identifier: GPL-3.0-or-later
"""Own orthographic projection work submitted by the current mesh capture."""

import ctypes as ct
from math import ceil
from threading import Lock
from time import perf_counter_ns

import numpy as np

from ..object_job.frame_projection import _Camera, _Object, _View, _bind, _host_projection_matches, _storage


I, P, F = ct.c_int64, ct.c_void_p, ct.c_double
SWITCH = 'TOON_VIEWPORT_STREAMED_PROJECTION'
OBJECT_FIELDS = tuple(name for name, _ in _Object._fields_)
MAX_REFERENCES = 20_000_000
PROJECTION_BYTES = 192 * 1024**2
PROJECTION_WORKERS = 4


def camera_signature(cp, margin):
    return (cp['view'].tobytes(), cp['view_projection'].tobytes(),
            cp['width'], cp['height'], margin)


def native_camera(cp, margin):
    view, mvp = (np.require(cp[key], dtype=np.float64, requirements=['C', 'A'])
                 for key in ('view', 'view_projection'))
    width, height = cp['width'], cp['height']
    # Match the ordinary grid's arithmetic order, including a fractional margin.
    xmax, ymax = width + margin, height + margin
    nx, ny = (max(1, ceil((value - (-margin))/4)) for value in (xmax, ymax))
    if nx * ny > MAX_REFERENCES:
        return None, ()
    camera = _Camera(view.ctypes.data, mvp.ctypes.data, width, height, -margin, -margin, xmax, ymax, 4,
                     nx, ny, MAX_REFERENCES, PROJECTION_BYTES, PROJECTION_WORKERS)
    return camera, (view, mvp)


class Api:
    def __init__(self, dll):
        if _bind(dll, 'toon_projected_stream_abi', ct.c_uint32)() != 1:
            raise RuntimeError('Unexpected streamed projection ABI')
        self.compatible = _host_projection_matches()
        self._begin = _bind(dll, 'toon_projected_stream_begin', P, ct.POINTER(_Camera), I)
        self.stage = _bind(dll, 'toon_projected_stream_stage', I, P, I, ct.POINTER(_Object))
        self.finish = _bind(dll, 'toon_projected_stream_finish', P, P, I, ct.POINTER(_View), ct.POINTER(I))
        self.cancel = _bind(dll, 'toon_projected_stream_cancel', None, P)
        self.close = _bind(dll, 'toon_projected_stream_close', None, P)
        self.close_frame = _bind(dll, 'toon_projected_stream_frame_close', None, P)

    def begin(self, cp, margin, count):
        if not self.compatible or not 1 <= count <= 4096:
            return None
        camera, storage = native_camera(cp, margin)
        if not storage:
            return None
        handle = self._begin(ct.byref(camera), count)
        return Projection(self, handle, camera_signature(cp, margin), count) if handle else None


class Projection:
    def __init__(self, api, handle, signature, count):
        self.api = api
        self._handle = handle
        self._signature = signature
        self._count = count
        self._guard = Lock()
        self._records = {}
        self._active = 0
        self._closed = self._finishing = self._adopted = False
        self._capture_end = None
        self._seal_ms = 0.

    def stage(self, prepared, ordinal, offset):
        vertices, triangles = prepared['world_vertices'], prepared['arrays']['triangles']
        valid = prepared['_triangle_topology']['valid']
        if not (_storage(vertices, (len(vertices), 3), np.float32, np.float64)
                and _storage(triangles, (len(triangles), 3), np.int32, np.int64)
                and _storage(valid, (len(triangles),), np.bool_)):
            return
        descriptor = _Object(vertices.ctypes.data, triangles.ctypes.data, valid.ctypes.data,
                             len(vertices), len(triangles), vertices.itemsize, triangles.itemsize, offset, ordinal)
        with self._guard:
            if self._closed or self._finishing:
                return
            self._active += 1
            handle = self._handle
        started = perf_counter_ns()
        try:
            accepted = self.api.stage(handle, ordinal, ct.byref(descriptor)) == 1
            ended = perf_counter_ns()
            with self._guard:
                if accepted and not self._closed:
                    self._records[ordinal] = (descriptor, (vertices, triangles, valid), started, ended)
        finally:
            self._leave()

    def mark_capture_end(self, end):
        with self._guard:
            self._capture_end = end

    def finish(self, cp, margin, objects):
        if self._signature != camera_signature(cp, margin) or len(objects) != self._count:
            return None, 0
        with self._guard:
            if (self._closed or self._finishing or self._active or len(self._records) != self._count
                    or any(not self._same_slot(i, obj) for i, obj in enumerate(objects))):
                return None, 0
            self._finishing = True
            self._active += 1
            handle = self._handle
        view, status = _View(), I()
        started = perf_counter_ns()
        try:
            output = self.api.finish(handle, self._count, ct.byref(view), ct.byref(status))
            return output, status.value
        finally:
            with self._guard:
                self._seal_ms = (perf_counter_ns() - started) / 1e6
            self._leave()

    def _same_slot(self, ordinal, obj):
        expected = self._records[ordinal][0]
        return all(getattr(expected, key) == getattr(obj, key) for key in OBJECT_FIELDS)

    def adopt(self):
        with self._guard:
            self._adopted = True

    def receipt(self):
        with self._guard:
            spans = [(a, b) for _, _, a, b in self._records.values()]
            end = self._capture_end
            stage = sum(b-a for a, b in spans)
            early = 0
            latest = 0
            if end is not None:
                for a, b in sorted(spans):
                    clipped = min(end, b)
                    early += max(0, clipped - max(a, latest))
                    latest = max(latest, clipped)
            return dict(streamed_projection_enabled=1, streamed_projection_adopted=int(self._adopted),
                        streamed_projection_fallback=int(not self._adopted),
                        streamed_projection_staged_meshes=len(spans), streamed_projection_stage_ms=stage/1e6,
                        streamed_projection_early_ms=early/1e6, streamed_projection_seal_ms=self._seal_ms)

    def close(self):
        with self._guard:
            if self._closed:
                return
            self._closed = True
            self.api.cancel(self._handle)
            self._retire_idle()

    def _leave(self):
        with self._guard:
            self._active -= 1
            self._retire_idle()

    def _retire_idle(self):
        if self._closed and self._active == 0 and self._handle:
            self.api.close(self._handle)
            self._handle = None
            self._records.clear()
