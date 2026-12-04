# SPDX-License-Identifier: GPL-3.0-or-later
"""Run world intersections on the current geometry before author inputs finish."""

from concurrent.futures import CancelledError, wait
from dataclasses import dataclass
from threading import Lock
from time import perf_counter_ns

import numpy as np


FLAG = 'TOON_VIEWPORT_EARLY_WORLD_CAPTURE'


class NativeWorldCall:
    """Let the capture owner cancel an intersection even while C++ owns it."""

    def __init__(self, operation, capture=None):
        self._operation = operation
        self._capture = capture or operation._capture
        self._handle = operation.create()
        if not self._handle:
            raise MemoryError('Cannot allocate early world intersection job')
        self._lock = Lock()
        self._running = False

    def run(self, meshes):
        with self._lock:
            handle = self._handle
            if handle is None or self._running:
                raise self._operation.cancelled('Early world capture no longer owns a job')
            self._running = True
        try:
            return self._capture(meshes, handle)
        finally:
            with self._lock:
                self._handle = None
            self._operation.close(handle)

    def cancel(self):
        with self._lock:
            handle = self._handle
            if handle is None:
                return
            self._operation.cancel(handle)
            if self._running:
                return
            self._handle = None
        self._operation.close(handle)


@dataclass(frozen=True, slots=True)
class WorldMesh:
    vertices: np.ndarray
    triangles: np.ndarray
    face_offset: int

    def matches(self, vertices, triangles, face_offset):
        return (self.face_offset == face_offset and _same(self.vertices, vertices)
                and _same(self.triangles, triangles))


def _same(left, right):
    return (left.ctypes.data == right.ctypes.data and left.dtype == right.dtype
            and left.shape == right.shape and left.strides == right.strides)


class EarlyWorld:
    """Retain provisional columns until the complete capture confirms them."""

    def __init__(self, count, executor, begin, cancelled):
        self._count = count
        self._executor = executor
        self._begin = begin
        self._cancelled = cancelled
        self._rows = []
        self._confirmed = 0
        self._face_offset = 1
        self._future = self._job = None
        self._closed = False
        self._finished = self._started = self._scheduled = 0
        self._early_count = 0
        self._adopted = False

    def offer(self, spatial):
        if self._closed or not self._confirmed < self._count:
            return None
        if len(self._rows) > self._confirmed:
            self._discard_last(self._rows[-1])
        packet = WorldMesh(spatial.vertices, spatial.triangles, self._face_offset)
        self._append(packet)
        self._early_count += 1
        self._schedule()
        return lambda: self._discard_last(packet)

    def _append(self, packet):
        self._rows.append(packet)

    def _discard_last(self, packet):
        if len(self._rows) > self._confirmed and self._rows[-1] is packet:
            self._rows.pop()
            self._cancel_job()

    def confirm(self, mesh, ordinal):
        if self._closed:
            return
        if ordinal != self._confirmed or not ordinal < self._count or mesh.face_offset != self._face_offset:
            self.close()
            return
        if ordinal < len(self._rows) and not self._rows[ordinal].matches(mesh.vertices, mesh.triangles, mesh.face_offset):
            self._discard_last(self._rows[ordinal])
        if ordinal == len(self._rows):
            self._append(WorldMesh(mesh.vertices, mesh.triangles, mesh.face_offset))
        self._confirmed += 1
        self._face_offset += len(mesh.triangles)
        self._schedule()

    def _schedule(self):
        if len(self._rows) != self._count or self._future is not None:
            return
        job = None
        stamp = [0, 0]

        def compute(meshes):
            stamp[0] = perf_counter_ns()
            try:
                return job.run(meshes)
            finally:
                stamp[1] = perf_counter_ns()

        try:
            job = self._begin()
            self._scheduled = perf_counter_ns()
            future = self._executor.submit(compute, tuple(self._rows))
        except (MemoryError, RuntimeError):
            if job is not None:
                job.cancel()
            self._closed = True
            self._rows.clear()
            return
        self._future, self._job, self._stamp = future, job, stamp

    def consume(self, checkpoint):
        future = self._future
        if self._closed or self._confirmed != self._count or future is None:
            return None
        while not future.done():
            checkpoint()
            wait((future,), timeout=.012)
        checkpoint()
        if self._closed:
            raise self._cancelled('Early world capture was retired')
        try:
            result = future.result()
        except (self._cancelled, CancelledError, ValueError, MemoryError, RuntimeError):
            return None
        self._started, self._finished = self._stamp
        self._adopted = True
        return result

    def receipt(self, capture_end, *, enabled=True):
        overlap = 0
        if self._started and self._finished and capture_end:
            overlap = max(0, min(capture_end, self._finished) - self._started)
        return dict(world_early_enabled=int(enabled), world_early_adopted=int(self._adopted),
                    world_early_spatial_rows=self._early_count,
                    world_early_world_ms=(self._finished-self._started)/1e6,
                    world_early_queue_ms=(self._started-self._scheduled)/1e6 if self._started else 0.,
                    world_early_overlap_ms=overlap/1e6)

    def _cancel_job(self):
        if self._job is not None:
            self._job.cancel()
            self._future.cancel()
        self._future = self._job = None

    def close(self):
        self._closed = True
        self._cancel_job()
        self._rows.clear()
