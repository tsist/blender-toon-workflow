# SPDX-License-Identifier: GPL-3.0-or-later
"""Materialize the currently captured Mesh once, then prepare its consumers."""

from concurrent.futures import Future
from dataclasses import dataclass
from threading import local
from time import perf_counter_ns

from .detached import Pipeline as CaptureReader
from ...capture_job.derived_columns.hook import Columns
from ...capture_job.raw_mesh.cold_proof import _materialize


FLAG = 'TOON_VIEWPORT_DETACH_MESH_ROWS'


class Pipeline:
    def __init__(self, pencil, dll):
        self.pencil = pencil
        self.geometry = pencil('geometry')
        self.dll = dll
        self.worker = local()

    def read(self, row, obj, graph, options, *, borrowed):
        return CaptureReader.read(self, row, obj, graph, options, borrowed=borrowed)

    def build(self, pending, *, spatial=None):
        if not hasattr(self.worker, 'namespace'):
            self.worker.namespace = dict(build_topology=self.geometry.build_topology,
                                         smoothing_flags=self.geometry.smoothing_flags,
                                         _derive_apply=Columns(self.dll, threads=1).apply)
        data = pending.data
        row = object.__new__(pending.mesh_type)
        row.face_offset = pending.face_offset
        _materialize(row, data.raw, None, {}, self.worker.namespace, self.pencil, cache=None,
                     detached=(data.selector_meta, data.material_names), spatial=spatial)
        row.holdout = pending.holdout
        return row


@dataclass(frozen=True, slots=True)
class Pending:
    data: object
    mesh_type: type
    target_id: int
    holdout: bool
    face_offset: int
    raw_ns: int
    submitted_ns: int
    result: Future


class FrameRows:
    def __init__(self, pipeline, snapshot, world):
        self.pipeline = pipeline
        self.snapshot = snapshot
        self.world = world
        self.pending = {}
        self.events = []

    def stage(self, mesh, ordinal):
        data = vars(mesh).pop('_toon_detached', None)
        if data is None:
            self.publish_world(mesh, ordinal)
            return self.snapshot(mesh, readonly=True), len(mesh.vertices)
        pending = Pending(data, type(mesh), id(mesh), mesh.holdout, mesh.face_offset,
                          vars(mesh).pop('_toon_raw_ns'), perf_counter_ns(), Future())
        self.pending[ordinal] = pending
        return {}, len(data.raw.local)

    def publish_world(self, mesh, ordinal):
        if self.world is not None:
            self.world.publish(mesh, ordinal)

    def prepare(self, target, pending, ordinal):
        if not pending.result.set_running_or_notify_cancel():
            return False
        started = perf_counter_ns()
        spatial_at = None

        def publish(row):
            nonlocal spatial_at
            spatial_at = perf_counter_ns()
            self.publish_world(row, ordinal)

        try:
            row = self.pipeline.build(pending, spatial=publish)
            target.update(self.snapshot(row, readonly=True))
        except Exception as error:
            if self.world is not None:
                self.world.close()
            pending.result.set_exception(error)
            raise
        pending.result.set_result((row, started, spatial_at, perf_counter_ns()))
        return True

    def finish(self, meshes, batch):
        while self.pending:
            for ordinal, pending in tuple(self.pending.items()):
                promise = pending.result
                if not promise.done() and batch.pending_entry(ordinal):
                    continue
                target = meshes[ordinal]
                if id(target) != pending.target_id:
                    raise RuntimeError('Current capture changed mesh ownership')
                fallback = not promise.done() or promise.cancelled() or promise.exception() is not None
                if fallback:
                    if self.world is not None:
                        self.world.close()
                    # The already detached source is still the input. Do not evaluate Blender again.
                    started = perf_counter_ns()
                    row = self.pipeline.build(pending)
                    finished, spatial = perf_counter_ns(), None
                    batch.rows[ordinal] = self.snapshot(row, readonly=True)
                else:
                    row, started, spatial, finished = promise.result()
                vars(target).update(vars(row))
                self.events.append(dict(ordinal=ordinal, raw_ns=pending.raw_ns, submitted_ns=pending.submitted_ns,
                                        started_ns=started, spatial_ns=spatial, finished_ns=finished,
                                        fallback=fallback))
                del self.pending[ordinal]
            if self.pending:
                yield dict(stage='geometry-derive-wait', meshes_pending=len(self.pending))

    def close(self):
        if self.world is not None:
            self.world.close()
        for pending in self.pending.values():
            pending.result.cancel()
        self.pending.clear()
