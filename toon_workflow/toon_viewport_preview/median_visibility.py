# SPDX-License-Identifier: GPL-3.0-or-later
"""One draw's cancellable CPU preparation of the original median visibility tree."""

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from hashlib import sha256
from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np

from .visibility import build_bvh_steps


_WORK_BUDGET = 192 * 1024**2


def _mesh_key(meshes):
    def column(array):
        contiguous = np.ascontiguousarray(array)
        return contiguous.dtype.str, contiguous.shape, sha256(contiguous.ravel().view(np.uint8)).digest()

    return tuple((mesh.instance_key, mesh.holdout, mesh.face_offset, column(mesh.vertices), column(mesh.triangles))
                 for mesh in meshes)


def _prepare(meshes, cancelled):
    # The existing builder yields between bounded geometry, partition and packing batches.
    with closing(build_bvh_steps(meshes)) as steps:
        while not cancelled.is_set():
            try:
                next(steps)
            except StopIteration as complete:
                if cancelled.is_set():
                    return None
                for table in complete.value:
                    table.flags.writeable = False
                return complete.value
    return None


class MedianVisibility:
    """Keep the worker detached from Blender; publish only on the initiating thread."""

    def __init__(self, geometry, frozen_tables, *, max_bytes=_WORK_BUDGET):
        self._geometry = geometry
        self._frozen_tables = frozen_tables
        self._max_bytes = max_bytes
        self._owner = get_ident()
        self._cancelled = Event()
        self._pool = None
        self._job = None
        self._key = None

    def _require_owner(self):
        if get_ident() != self._owner:
            raise RuntimeError('The drawing thread owns the median visibility job')

    def __enter__(self):
        self._require_owner()
        geometry = self._geometry
        if (getattr(geometry, 'evaluation', None) != 'RENDER'
                or hasattr(geometry, 'visibility_bvh')
                or getattr(self._frozen_tables, 'visibility_bvh', None) is not None
                or getattr(geometry, 'visibility_refit_cache', None) is not None):
            return self

        meshes = geometry.meshes
        triangles = sum(len(mesh.triangles) for mesh in meshes)
        input_bytes = sum(mesh.vertices.nbytes + mesh.triangles.nbytes for mesh in meshes)
        # Estimate the owned copies plus median scratch, nodes and packed triangles.
        if not triangles or input_bytes + triangles * 224 + 32 * 1024**2 > self._max_bytes:
            return self

        try:
            detached = []
            for mesh in meshes:
                vertices = mesh.vertices.copy(order='C')
                faces = mesh.triangles.copy(order='C')
                vertices.flags.writeable = faces.flags.writeable = False
                detached.append(SimpleNamespace(instance_key=mesh.instance_key, holdout=mesh.holdout,
                    face_offset=mesh.face_offset, vertices=vertices, triangles=faces))
            self._key = _mesh_key(detached)
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='toon-visibility-median')
            self._job = self._pool.submit(_prepare, detached, self._cancelled)
        except (MemoryError, RuntimeError):
            self.close()
        return self

    def take_steps(self, geometry):
        self._require_owner()
        job = self._job
        if job is None:
            return None
        if geometry is not self._geometry:
            self.close()
            return None

        try:
            if _mesh_key(geometry.meshes) != self._key:
                self.close()
                return None
        except MemoryError:
            self.close()
            return None

        while not wait((job,), timeout=.025).done:
            yield dict(stage='visibility-prefetch-wait')
        try:
            tables = job.result()
        except Exception:
            self.close()
            return None
        if tables is None:
            self.close()
            return None

        # A progress callback may cancel or replace geometry before the renderer takes it.
        yield dict(stage='visibility-prefetch-ready')
        try:
            current = (not self._cancelled.is_set() and geometry is self._geometry
                       and not hasattr(geometry, 'visibility_bvh') and _mesh_key(geometry.meshes) == self._key)
        except MemoryError:
            current = False
        self.close()
        return tables if current else None

    def frozen_steps(self, geometry, build, _meshes):
        tables = yield from self.take_steps(geometry)
        return tables if tables is not None else (yield from build(geometry.meshes))

    def close(self):
        self._require_owner()
        self._cancelled.set()
        if self._job is not None:
            self._job.cancel()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
        self._job = self._pool = self._key = self._geometry = self._frozen_tables = None

    def __exit__(self, *_error):
        self.close()
