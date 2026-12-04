# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare detached Object input while Blender captures the remaining meshes."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from contextvars import ContextVar
from os import environ
from queue import SimpleQueue
from threading import get_ident, local
from time import perf_counter_ns

import numpy as np

from ..streamed_projection import SWITCH
from .batch import Batch
from .current import FLAG as DETACH_FLAG, FrameRows, Pipeline
from .ordered_world import OrderedWorld
from ..early_world import EarlyWorld, FLAG, NativeWorldCall
from ..mesh_stage import MESH_FLAG, StagedWorld


active_batch = ContextVar('viewport_capture_prepare', default=None)


class _Capture(Batch):
    def __init__(self, executor, prepare, stamp, snapshot, state, mesh_workers, projection, enabled, early_world=None,
                 pipeline=None):
        super().__init__(executor, self._complete_mesh)
        world = OrderedWorld(early_world) if pipeline is not None and early_world is not None else None
        self.detached = FrameRows(pipeline, snapshot, world) if pipeline is not None else None
        self._prepare_mesh = prepare
        self.projection = projection
        self.early_world = early_world
        self.projection_enabled = enabled
        self._vertex_offsets = []
        self._vertex_count = 0
        self._snapshot = snapshot
        self.stamp = stamp
        self.rows = []
        self.mesh_ids = []
        self.timing = dict(state_id=id(state), request=state.request, frame=list(state.key[8]),
                           started_ns=perf_counter_ns(), finished_ns=None, mesh_workers=mesh_workers)

    def add_mesh(self, mesh, ordinal):
        if self.detached is None:
            if self.early_world is not None:
                self.early_world.confirm(mesh, ordinal)
            row = self._snapshot(mesh, readonly=True)
            count = len(row['vertices'])
        else:
            row, count = self.detached.stage(mesh, ordinal)
        self.rows.append(row)
        self.mesh_ids.append(id(mesh))
        self._vertex_offsets.append(self._vertex_count)
        self._vertex_count += count
        if self.detached is not None and not row:
            row['_pending_capture'] = self.detached.pending[ordinal]
        self.submit(row, ordinal)

    def _complete_mesh(self, row, ordinal):
        pending = row.pop('_pending_capture', None)
        if pending is not None and not self.detached.prepare(row, pending, ordinal):
            return None
        prepared = self._prepare_mesh(row, ordinal)
        if self.projection is not None and prepared is not None:
            self.projection.stage(prepared, ordinal, self._vertex_offsets[ordinal])
        return prepared

    def finish_rows(self, meshes, _objects, _recapture):
        if self.detached is not None:
            yield from self.detached.finish(meshes, self)

    def finish_capture(self):
        self.timing['finished_ns'] = perf_counter_ns()
        if self.projection is not None:
            self.projection.mark_capture_end(self.timing['finished_ns'])

    def projection_receipt(self):
        if self.projection is not None:
            return self.projection.receipt()
        return dict(streamed_projection_enabled=int(self.projection_enabled), streamed_projection_adopted=0,
                    streamed_projection_fallback=int(self.projection_enabled))

    def close(self):
        self.cancel()
        if self.detached is not None:
            self.detached.close()
        elif self.early_world is not None:
            self.early_world.close()
        if self.projection is not None:
            self.projection.close()
        self.rows.clear()

    def receipt(self):
        result = self.timing | self.profile
        if self.detached is not None:
            result['detached_rows'] = list(self.detached.events)
        return result


class CapturePrepare:
    def __init__(self, addon, dispatch, pencil, native_connectivity, new_scratch, stack, projection_api, world_engine=None, dll=None):
        self.enabled = environ.get('TOON_VIEWPORT_CAPTURE_PREPARE') == '1'
        self.profile = deque(maxlen=64)
        self._addon = addon
        self._dispatch = dispatch
        self._view = pencil('object_view')
        self._projection_api = projection_api
        self._world_engine = world_engine
        self._row_pipeline = Pipeline(pencil, dll) if dll is not None else None
        self._intersection_plan = pencil('intersection_strokes')._plan
        self._cancelled = pencil('phase_jobs').PhaseCancelled
        self._world_executor = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix='toon-early-world'))
        self._camera_parameters = pencil('_object_core.geometry')._camera_parameters
        self._active_groups = pencil('line_hierarchy').active_groups
        self._input_error = pencil('_object_core.contract').InputError
        self._adapter = pencil('object_adapter')
        self._native_connectivity = native_connectivity
        self._executor = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix='toon-capture-object'))
        self._owner = get_ident()
        self._parallel_enabled = environ.get('TOON_VIEWPORT_CAPTURE_MESH_PARALLEL') == '1'
        worker_count = environ.get('TOON_VIEWPORT_CAPTURE_MESH_WORKERS', '2')
        if worker_count not in {'2', '3'}:
            raise ValueError('Capture mesh parallel mode supports 2 or 3 workers')
        self.parallel_workers = int(worker_count)
        self._generation = 0
        self._new_scratch = new_scratch
        self._worker = local()
        self._parallel = None
        self._parallel_scope = ExitStack()
        stack.callback(self._close_parallel)

    @property
    def parallel_enabled(self):
        return self._parallel_enabled

    @parallel_enabled.setter
    def parallel_enabled(self, value):
        if get_ident() != self._owner:
            raise RuntimeError('Capture mesh policy must be set on the owning thread')
        value = bool(value)
        if value != self._parallel_enabled:
            self._parallel_enabled = value
            self._generation += 1

    def _open_parallel(self):
        if self._parallel is None:
            with ExitStack() as pending:
                slots = SimpleQueue()
                for _ in range(self.parallel_workers):
                    scratch = self._new_scratch()
                    pending.callback(scratch.close)
                    slots.put(scratch)

                def bind_scratch():
                    self._worker.scratch = slots.get_nowait()

                executor = ThreadPoolExecutor(max_workers=self.parallel_workers,
                                              thread_name_prefix='toon-capture-mesh', initializer=bind_scratch)
                pending.callback(executor.shutdown, wait=True, cancel_futures=True)
                self._parallel_scope.enter_context(pending.pop_all())
                self._parallel = executor
        return self._parallel

    def _prepare_parallel(self, row, ordinal):
        return self._adapter._prepared(row, ordinal, triangle_connectivity=self._worker.scratch)

    def _close_parallel(self):
        self._parallel_scope.close()
        self._parallel = None

    def _stamp(self, state, context):
        return (self._addon._reset_epoch, self._addon._state_key(context), state.request, state.key,
                context.space_data.shading.type, self._generation)

    def _eligible(self, state, context, plan):
        playback = self._addon.playback_cache.active_frame(context.scene)
        return (self.enabled and plan is not None and state.key is not None
                and not state.key[7] and context.mode == 'OBJECT'
                and self._dispatch._ordinary_context(context, playback)
                and not self._dispatch._output_waiting(self._addon._state_key(context))
                and self._view.object_sources_active(plan))

    def _prepare(self, row, ordinal):
        return self._adapter._prepared(row, ordinal, triangle_connectivity=self._native_connectivity)

    def _begin_projection(self, state):
        key = state.key
        width, height = key[2:4]
        if width <= 0 or height <= 0:
            return None
        scale = min(1., 2048/max(width, height))
        rw, rh = max(1, round(width*scale)), max(1, round(height*scale))
        view = np.asarray(key[4], dtype=np.float64).reshape(4, 4)
        mvp = np.asarray(key[5], dtype=np.float64).reshape(4, 4)
        try:
            world = np.linalg.inv(view)
            cp = self._camera_parameters(dict(kind='ORTHO', world=world, projection=mvp@world,
                  width=rw, height=rh, clip_depth_policy='signed_ortho_view'))
            plan = state.effective_plan
            margin = self._view.orthographic_margin(plan, scale, self._active_groups(plan))
            if not np.isfinite(margin) or margin < 0.:
                return None
            return self._projection_api.begin(cp, margin, len(key[1][0]))
        except (self._input_error, np.linalg.LinAlgError, ValueError, MemoryError):
            return None

    def begin(self, state, context, prior):
        if prior is not None or not self._eligible(state, context, state.effective_plan):
            return None
        if self.parallel_enabled:
            executor, prepare, workers = self._open_parallel(), self._prepare_parallel, self.parallel_workers
        else:
            executor, prepare, workers = self._executor, self._prepare, 1
        enabled = environ.get(SWITCH) == '1'
        projection = self._begin_projection(state) if enabled else None
        world = None
        if (self._world_engine is not None and environ.get(FLAG) == '1'
                and getattr(context.scene, self._addon.PROP).intersection_enabled
                and self._intersection_plan(state.effective_plan) is not None
                and not self._addon._navigation_active(context.window)):
            count = len(state.key[1][0])
            world = (StagedWorld(count, self._world_executor, self._world_engine)
                     if environ.get(MESH_FLAG) == '1' else
                     EarlyWorld(count, self._world_executor,
                                lambda: NativeWorldCall(self._world_engine), self._cancelled))
        pipeline = self._row_pipeline if environ.get(DETACH_FLAG) == '1' else None
        return _Capture(executor, prepare, self._stamp(state, context), self._view.capture_row,
                        state, workers, projection, enabled, world, pipeline=pipeline)

    def take(self, state, context, plan):
        geometry = state.geometry
        capture = vars(geometry).pop('_capture_prepare', None)
        if capture is not None and (not self._eligible(state, context, plan)
                or capture.stamp != self._stamp(state, context)
                or [id(mesh) for mesh in geometry.meshes] != capture.mesh_ids):
            self.retire(capture)
            return None
        return capture

    def retire(self, capture):
        capture.close()
        self.profile.append(capture.receipt())


def retire_geometry(controller, geometry):
    if controller is not None and geometry is not None:
        capture = vars(geometry).pop('_capture_prepare', None)
        if capture is not None:
            controller.retire(capture)
