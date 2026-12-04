# SPDX-License-Identifier: GPL-3.0-or-later
"""Move per-mesh materialization after the synchronous current-frame RNA read."""

from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from ...capture_job.raw_mesh.reader import read
from ...capture_job.raw_mesh.cold_proof import _materialize
from ...capture_job.derived_columns.hook import Columns


FLAG = 'TOON_VIEWPORT_DETACH_MESH_ROWS'
_sync = ContextVar('toon_viewport_synchronous_row', default=False)
_MESH_ERRORS = (AttributeError, KeyError, IndexError, ReferenceError, RuntimeError, TypeError, ValueError)


@contextmanager
def synchronous():
    token = _sync.set(True)
    try:
        yield
    finally:
        _sync.reset(token)


@dataclass(frozen=True, slots=True)
class Detached:
    raw: object
    selector_meta: dict
    material_names: tuple


@dataclass(slots=True)
class Pending:
    data: Detached
    target: object
    future: Future
    holdout: bool
    face_offset: int
    submitted_ns: int
    raw_ns: int


class Pipeline:
    def __init__(self, pencil, dll):
        self.pencil = pencil
        self.geometry = geometry = pencil('geometry')
        self.namespace = dict(build_topology=geometry.build_topology, smoothing_flags=geometry.smoothing_flags,
                              _derive_apply=Columns(dll, threads=1).apply)

    def read(self, row, obj, graph, options, *, borrowed):
        if _sync.get() or graph.mode != 'VIEWPORT' or options.get('connectivity_cache') is not None:
            return False
        selectors = options.get('selector_context')
        if selectors is None:
            return False
        started = perf_counter_ns()
        geo = self.geometry

        def positions(mesh, _native, _graph):
            return geo._array(mesh.vertices, 'co', 3, np.float32)

        def triangles(mesh, *_args):
            return (geo._array(mesh.loop_triangles, 'vertices', 3, np.int32),
                    geo._array(mesh.loop_triangles, 'polygon_index', 1, np.int32))

        try:
            raw = read(geo, obj, graph, options, borrowed=borrowed, positions=positions, triangles=triangles)
            evaluated = obj.evaluated_get(graph)
            blocks = options.get('material_blocks')
            if blocks is None:
                blocks = [slot.material for slot in evaluated.material_slots]
            material_names = options.get('material_names')
            if material_names is None:
                material_names = [slot.material.name if slot.material else '' for slot in obj.material_slots]
            subject = options.get('selector_object')
            metadata = selectors.metadata(obj if subject is None else subject, blocks, raw.materials,
                                          parent=options.get('selector_parent'))
        except _MESH_ERRORS:
            return False
        row._toon_detached = Detached(raw, metadata, tuple(material_names))
        row._toon_raw_ns = perf_counter_ns() - started
        row.triangles = raw.triangles
        return True

    def build(self, pending):
        detached = pending.data
        row = object.__new__(type(pending.target))
        _materialize(row, detached.raw, None, {}, self.namespace, self.pencil, cache=None,
                     detached=(detached.selector_meta, detached.material_names))
        row.holdout, row.face_offset = pending.holdout, pending.face_offset
        return row


class Rows:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.pending = {}
        self.events = []

    def begin(self, row, ordinal):
        detached = vars(row).pop('_toon_detached', None)
        if detached is None:
            return None
        pending = Pending(detached, row, Future(), row.holdout, row.face_offset, perf_counter_ns(),
                          vars(row).pop('_toon_raw_ns', 0))
        self.pending[ordinal] = pending
        return {}

    def prepare(self, payload, ordinal, snapshot):
        pending = self.pending.get(ordinal)
        if pending is None:
            return True
        promise = pending.future
        if not promise.set_running_or_notify_cancel():
            return False
        started = perf_counter_ns()
        try:
            row = self.pipeline.build(pending)
            payload.update(snapshot(row, readonly=True))
        except Exception as error:
            promise.set_exception(error)
            return False
        finished = perf_counter_ns()
        promise.set_result((row, started, finished))
        return True

    def finish(self, meshes, objects, batch, recapture):
        remaining = dict(self.pending)
        while remaining:
            for ordinal, pending in tuple(remaining.items()):
                promise = pending.future
                if not promise.done() and batch.pending_entry(ordinal):
                    continue
                old = meshes[ordinal]
                if old is not pending.target:
                    raise RuntimeError('Detached capture changed mesh ownership')
                if promise.done() and not promise.cancelled() and promise.exception() is None:
                    resolved, started, finished = promise.result()
                    vars(old).update(vars(resolved))
                    self.events.append(dict(ordinal=ordinal, raw_ns=pending.raw_ns,
                                            submitted_ns=pending.submitted_ns, started_ns=started,
                                            finished_ns=finished))
                else:
                    with synchronous():
                        restored = recapture(objects[ordinal])
                    restored.holdout, restored.face_offset = pending.holdout, pending.face_offset
                    if len(restored.triangles) != len(old.triangles):
                        raise RuntimeError('Viewport triangles changed during fallback')
                    vars(old).update(vars(restored))
                    batch.rows[ordinal] = batch._snapshot(old, readonly=True)
                    self.events.append(dict(ordinal=ordinal, fallback=True, raw_ns=pending.raw_ns))
                del remaining[ordinal]
                del self.pending[ordinal]
            if remaining:
                yield dict(stage='geometry-derive-wait', meshes_pending=len(remaining))

    def close(self):
        for pending in self.pending.values():
            pending.future.cancel()
